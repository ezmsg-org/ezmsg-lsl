import asyncio
import time
import typing
import warnings
from collections import deque
from dataclasses import dataclass, field, fields

import ezmsg.core as ez
import numpy as np
import numpy.typing as npt
import pylsl
import pylsl.util
from ezmsg.baseproc import BaseProducerUnit, BaseStatefulProducer, processor_state
from ezmsg.util.messages.axisarray import AxisArray, chain_config_id, compute_config_id
from ezmsg.util.messages.util import replace

from .timing import StreamTiming
from .util import ClockSync

# ``<desc>`` scalars parsed as numbers: the digitization ezmsg-sigproc's
# ``Digitize`` records (``value = sample * conversion + offset``).
_NUMERIC_DESC_ATTRS = frozenset({"conversion", "offset"})


def _parse_stream_attrs(desc) -> dict[str, typing.Any]:
    """Collect a stream ``<desc>``'s top-level text elements as message attrs.

    The inverse of :func:`ezmsg.lsl.outlet.populate_desc_from_axisarray`, which
    writes each ``message.attrs`` entry as ``<key>str(value)</key>``. Values stay
    strings, except ``conversion`` and ``offset``, which are parsed as floats
    (left as strings if they are not finite numbers). Nested blocks such as
    ``<channels>`` are not attrs and are skipped; a repeated key keeps its first
    value.
    """
    attrs: dict[str, typing.Any] = {}
    elem = desc.first_child()
    while not elem.empty():
        text = elem.first_child()
        if not text.empty() and text.is_text() and text.next_sibling().empty():
            key, value = elem.name(), elem.child_value()
            if key in _NUMERIC_DESC_ATTRS:
                try:
                    number = float(value)
                except ValueError:
                    number = None
                if number is not None and np.isfinite(number):
                    value = number
            attrs.setdefault(key, value)
        elem = elem.next_sibling()
    return attrs


def digitization(attrs: typing.Mapping[str, typing.Any]) -> typing.Optional[tuple[float, float]]:
    """``(conversion, offset)`` from attrs recording a digitization, else ``None``.

    A missing ``offset`` means 0. Both must be numbers, as
    :func:`_parse_stream_attrs` and ezmsg-sigproc's ``Digitize`` leave them.
    """
    conversion = attrs.get("conversion")
    offset = attrs.get("offset", 0.0)
    if isinstance(conversion, (int, float)) and isinstance(offset, (int, float)):
        return float(conversion), float(offset)
    return None


def _parse_channel_metadata(chans_elem, n_ch: int) -> typing.Optional[np.ndarray]:
    """Parse a ``<channels>`` XML element into a structured numpy array.

    The inverse of :func:`ezmsg.lsl.outlet.populate_desc_from_axisarray`: each
    child element becomes a field and ``<location><X|Y|Z>`` becomes ``x``/``y``/``z``.
    Field dtypes are inferred from the text by :func:`_infer_channel_field`.

    Returns ``None`` if the element is empty or the channel count doesn't match.
    """
    if chans_elem.empty():
        return None

    # Collect all channel records and discover field names in insertion order.
    ch_records: list[dict[str, str]] = []
    field_order: list[str] = []

    ch_elem = chans_elem.first_child()
    while not ch_elem.empty():
        rec: dict[str, str] = {}
        child = ch_elem.first_child()
        while not child.empty():
            tag = child.name()
            if tag == "location":
                # Flatten: <location><X>→x, <Y>→y, <Z>→z
                loc_child = child.first_child()
                while not loc_child.empty():
                    key = loc_child.name().lower()
                    rec[key] = loc_child.child_value()
                    if key not in field_order:
                        field_order.append(key)
                    loc_child = loc_child.next_sibling()
            else:
                rec[tag] = child.child_value()
                if tag not in field_order:
                    field_order.append(tag)
            child = child.next_sibling()
        ch_records.append(rec)
        ch_elem = ch_elem.next_sibling()

    if not ch_records or len(ch_records) != n_ch:
        return None

    columns = {f: _infer_channel_field([rec.get(f, "") for rec in ch_records], f) for f in field_order}
    ch_data = np.zeros(len(ch_records), dtype=[(f, dt) for f, (dt, _) in columns.items()])
    for fname, (_, values) in columns.items():
        ch_data[fname] = values
    return ch_data


# XDF's conventional channel text fields: kept as strings whatever they look like.
_STRING_CHANNEL_FIELDS = frozenset({"label", "unit", "type"})


def _as_int(text: str) -> typing.Optional[int]:
    try:
        return int(text)
    except ValueError:
        return None


def _infer_channel_field(vals: list[str], fname: str) -> tuple[str, list]:
    """Infer a dtype for one ``<channel>`` field from its texts (``""`` = absent).

    Returns ``(dtype, values)``. A value is converted only when the conversion
    loses nothing: integers (``i8``, or ``u8`` above its range) must read back as
    the same text (``"007"`` stays a string), floats are ``f8``, bools need
    every channel to say ``True``/``False``, and a numeric field absent on some
    channels becomes ``f8`` with ``NaN`` for the gaps (a bool one stays text).
    """
    as_text = (f"U{max(map(len, vals), default=1) or 1}", vals)
    non_empty = [v for v in vals if v]
    if fname in _STRING_CHANNEL_FIELDS or not non_empty:
        return as_text
    complete = len(non_empty) == len(vals)
    if complete and all(v in ("True", "False") for v in vals):
        return "?", [v == "True" for v in vals]
    ints = [_as_int(v) for v in non_empty]
    if any(i is not None and str(i) != v for i, v in zip(ints, non_empty)):
        return as_text  # "007", "+1", " 1": formatting would be lost
    if all(i is not None for i in ints):
        if complete and all(-(2**63) <= i < 2**63 for i in ints):
            return "i8", [int(v) for v in vals]
        if complete and all(0 <= i < 2**64 for i in ints):
            return "u8", [int(v) for v in vals]
        if not all(float(i) == i for i in ints):
            return as_text  # beyond 64 bits, or gaps with ints a float can't hold
    try:
        return "f8", [float(v) if v else np.nan for v in vals]
    except ValueError:
        return as_text


fmt2npdtype = {
    pylsl.cf_double64: float,  # Prefer native type for float64
    pylsl.cf_int64: int,  # Prefer native type for int64
    pylsl.cf_float32: np.float32,
    pylsl.cf_int32: np.int32,
    pylsl.cf_int16: np.int16,
    pylsl.cf_int8: np.int8,
    # pylsl.cf_string:  # For now we don't provide a pre-allocated buffer for string data type.
}

# Mapping from LSLInfo.channel_format string values to pylsl channel format constants.
_string2cf = {
    "float32": pylsl.cf_float32,
    "double64": pylsl.cf_double64,
    "float64": pylsl.cf_double64,
    "string": pylsl.cf_string,
    "int32": pylsl.cf_int32,
    "int16": pylsl.cf_int16,
    "int8": pylsl.cf_int8,
    "int64": pylsl.cf_int64,
}


@dataclass
class LSLInfo:
    name: str = ""
    type: str = ""
    host: str = ""  # Use socket.gethostname() for local host.
    channel_count: typing.Optional[int] = None
    nominal_srate: float = 0.0
    channel_format: typing.Optional[str] = None


# Never let liblsl recover a lost stream on its own. Its recovery matches on
# source_id alone, so it ignores the `host` criterion and can silently re-attach
# to a same-named stream on a different machine; it also retries forever, so an
# upstream that returns with a different shape is never found and the inlet
# stalls silently. Reconnecting here instead costs no data -- a dropped
# connection discards the outlet's per-consumer queue either way -- and makes
# the loss observable. See `_produce`.
_RECOVER = False

# Bound on fetching the full StreamInfo after opening. The description arrives
# over the wire (discovery results carry only the bare fields), and pylsl would
# otherwise wait forever, stranding a connect attempt that can no longer be
# cancelled.
_INFO_TIMEOUT = 5.0


def _describe_target(info: LSLInfo) -> str:
    """Human-readable form of what an inlet is looking for, for log messages."""
    named = (("name", info.name), ("type", info.type), ("host", info.host))
    parts = [f"{key}={value!r}" for key, value in named if value]
    if info.channel_count is not None:
        parts.append(f"channel_count={info.channel_count}")
    if info.channel_format is not None:
        parts.append(f"channel_format={info.channel_format!r}")
    return ", ".join(parts) if parts else "any stream"


def _sanitize_kwargs(kwargs: dict) -> dict:
    if "info" not in kwargs:
        replace_keys = set()
        for k, v in kwargs.items():
            if k.startswith("stream_"):
                replace_keys.add(k)
        if len(replace_keys) > 0:
            ez.logger.warning(
                f"LSLInlet kwargs beginning with 'stream_' deprecated. Found {replace_keys}. See LSLInfo dataclass."
            )
            for k in replace_keys:
                kwargs[k[7:]] = kwargs.pop(k)

        known_fields = [_.name for _ in fields(LSLInfo)]
        info_kwargs = {k: v for k, v in kwargs.items() if k in known_fields}
        for k in info_kwargs.keys():
            kwargs.pop(k)
        kwargs["info"] = LSLInfo(**info_kwargs)
    return kwargs


class LSLInletSettings(ez.Settings):
    info: LSLInfo = field(default_factory=LSLInfo)

    local_buffer_dur: float = 1.0

    use_arrival_time: bool = False
    """
    Whether to ignore the LSL timestamps and use the arrival time of the pull (True).
    If False (default), the LSL (send) timestamps are used.
    Send times may be converted from LSL clock to ``time.monotonic`` clock. See `use_lsl_clock`.
    """

    use_lsl_clock: bool = False
    """
    Whether the AxisArray.Axis.offset should use LSL's clock (True) or ``time.monotonic``'s clock (False -- default).
    """

    processing_flags: int = pylsl.proc_ALL
    """
    Which of liblsl's timestamp post-processing steps to apply. Default is proc_ALL which includes all flags.
    Many users will want to set this to pylsl.proc_clocksync to disable dejittering.

    For a regularly sampled stream, ``proc_dejitter`` is carried out here and not by liblsl
    (and ``proc_monotonize``, which only makes sense with it, is dropped): liblsl's smoothing
    runs straight through a break in the stream, hiding it and mis-timing the samples that
    follow. See ``jitter_break_threshold_seconds``.
    """

    jitter_break_threshold_seconds: float = 1.0
    """
    An interruption in a regularly sampled stream longer than both this and
    ``jitter_break_threshold_samples`` sample periods is a break: the pulled chunk is cut
    there, the first message after it starts a new
    :attr:`~ezmsg.util.messages.axisarray.AxisArray.segment` (on which stateful processors
    downstream reset), and jitter removal restarts. These are pyxdf's thresholds and
    defaults, so a live stream and its recording break in the same places.

    A reconnect starts a new segment only if the timestamps show a break by this rule,
    measured across the reconnect: a reconnect may have missed nothing. Landing on a
    different stream (another ``source_id`` or host, or a changed shape, format or rate)
    changes the messages' ``config_id`` instead. Set both thresholds to 0 to never break
    on timestamps.
    """

    jitter_break_threshold_samples: float = 500
    """See ``jitter_break_threshold_seconds``."""

    dejitter_halftime: float = 90.0
    """
    How quickly jitter removal forgets: a sample this many seconds old counts half as much
    as the newest when the stream's timing is fitted. liblsl's own default.
    """

    pull_timeout: float = 0.1
    """
    Maximum seconds to wait for the first sample during each steady-state pull.
    Once a sample arrives, ``pull_chunk(min_samples=1)`` immediately drains any
    other available samples up to ``max_pull_samples`` without waiting for the
    buffer to fill. The 0.1 second default therefore reduces idle wakeups
    without adding batching latency.

    Pulling runs on a worker thread via ``asyncio.to_thread``; the liblsl C call
    releases the GIL, so the event loop stays free while the inlet waits.
    """

    try_convert: bool = False
    """
    Whether to undo a digitization the stream's ``<desc>`` declares.

    Top-level ``<desc>`` text elements always arrive in ``attrs`` (see
    ``_parse_stream_attrs``); ``conversion`` and ``offset`` among them record how
    to recover values from integer samples, ``value = sample * conversion +
    offset`` (what ezmsg-sigproc's ``Digitize`` stamps and an ezmsg-lsl outlet
    publishes). With this set, a stream that declares ``conversion`` is emitted
    as float64 values and ``conversion`` / ``offset`` are dropped from ``attrs``,
    so they are not applied twice; ``unit``, if declared, stays. A stream that
    declares none is emitted unchanged.
    """

    max_pull_samples: typing.Optional[int] = None
    """
    Total cap on samples returned per ``pull_chunk``. ``None`` (default) uses the
    full local fetch buffer. The inlet waits only for the first sample and then
    drains immediately available data up to this cap; it does not wait for the
    cap to be reached. A smaller value limits message size when clearing a large
    backlog, but may split that backlog across successive messages.
    """

    reconnect_grace_dur: float = 5.0
    """
    Seconds after losing a stream during which only the *same* stream (matching
    ``source_id``) is accepted. Afterwards any stream matching ``info`` is taken.

    This reproduces liblsl's own recovery, which re-acquires by ``source_id``
    alone, but bounds it: liblsl retries indefinitely, so an upstream that comes
    back with a different shape (and therefore a different ``source_id``) would
    never be found. The grace period prefers the original stream while it might
    still be coming back, then falls back to the resolver criteria so a
    restarted, reconfigured upstream is picked up. Set to 0 to always take the
    first match; the ``host`` criterion is honoured either way, which liblsl's
    recovery does not do.
    """

    distinct_key_per_connection: bool = False
    """
    Whether ``key`` gains a ``#<n>`` suffix that increments each time the inlet
    attaches to a *different outlet instance* (a changed StreamInfo ``uid``).

    Downstream processors key their state on ``(shape, rate, key)``, so a
    restarted upstream that keeps the same name and shape is otherwise invisible
    to them: filter state and partial windows carry across the discontinuity as
    if no gap occurred. Enabling this forces those resets.

    Off by default because it changes the identity that ``key`` denotes: NWB
    writers name containers by it and pipelines route on it, so a reconnect would
    fork the recording. A dropped socket that re-attaches to the *same* outlet
    instance never bumps the suffix, so a brief blip preserves state either way.

    .. deprecated::
        Messages now carry a ``segment`` that changes when the stream does not continue in
        time, and a ``config_id`` that changes when the inlet lands on a different stream;
        either resets downstream state without renaming the stream.
    """

    max_chunklen: int = 1
    """
    Maximum samples per transmission chunk requested from liblsl. The default
    of 1 requests immediate transmission even if the sender buffers samples.
    Set to 0 to use the sender's chunking, for example on high-rate streams
    whose outlet explicitly flushes each push. A positive limit can split a
    sender's burst into smaller writes. Independent of ``max_pull_samples``.
    """

    def __post_init__(self) -> None:
        if type(self.max_chunklen) is not int or not 0 <= self.max_chunklen <= 2**31 - 1:
            raise ValueError("max_chunklen must be an integer between 0 and 2147483647")
        if self.distinct_key_per_connection:
            warnings.warn(
                "distinct_key_per_connection is deprecated: a reconnect that breaks the stream now starts "
                "a new AxisArray.segment, which resets downstream state without changing the key.",
                DeprecationWarning,
                stacklevel=3,
            )


@processor_state
class LSLInletProducerState:
    resolver: typing.Optional[pylsl.ContinuousResolver] = None
    inlet: typing.Optional[pylsl.StreamInlet] = None
    clock_sync: typing.Optional[ClockSync] = None
    msg_template: typing.Optional[AxisArray] = None
    fetch_buffer: typing.Optional[npt.NDArray] = None
    conversion: typing.Optional[tuple[float, float]] = None
    """``(conversion, offset)`` applied to pulled samples (``try_convert``), or None."""
    hash: int = -1

    def __init__(self) -> None:
        self.resolver = None
        self.inlet = None
        self.clock_sync = None
        self.msg_template = None
        self.fetch_buffer = None
        self.conversion = None
        self.hash = -1


@dataclass(frozen=True)
class _PullSnapshot:
    """References and scalar settings used by one pull operation."""

    inlet: pylsl.StreamInlet
    fetch_buffer: typing.Optional[npt.NDArray]
    clock_sync: ClockSync
    msg_template: AxisArray
    max_pull_samples: typing.Optional[int]
    use_arrival_time: bool
    use_lsl_clock: bool
    nominal_srate: float
    conversion: typing.Optional[tuple[float, float]] = None
    timing: typing.Optional[StreamTiming] = None


class LSLInletProducer(BaseStatefulProducer[LSLInletSettings, typing.Optional[AxisArray], LSLInletProducerState]):
    def __init__(self, *args, settings: typing.Optional[LSLInletSettings] = None, **kwargs):
        kwargs = _sanitize_kwargs(kwargs)
        # Also set in _reset_state, which only runs on the first __acall__.
        self._logged_searching = False
        self._logged_lost = False
        self._lost = False
        # Describes the *previous* connection, so unlike the flags above these
        # deliberately survive _reset_state -- that reset is how a reconnect
        # happens, and comparing against the old stream is the point.
        self._connection_epoch = 0
        self._last_uid: typing.Optional[str] = None
        self._last_source_id: typing.Optional[str] = None
        self._last_signature: typing.Optional[tuple] = None
        self._reconnect_source_id: typing.Optional[str] = None
        self._reconnect_deadline = 0.0
        # The output `segment`, and the timing of the stream it counts breaks in. Both
        # outlive a reconnect: only a break measured in the timestamps starts a segment.
        self._segment = 0
        self._timing: typing.Optional[StreamTiming] = None
        # Messages cut from one pull and not yet produced.
        self._pending: deque[AxisArray] = deque()
        super().__init__(*args, settings=settings, **kwargs)

    def _inlet_flags(self, nominal_srate: float) -> int:
        """liblsl post-processing for the inlet: without its smoothing where ours replaces it."""
        flags = self.settings.processing_flags
        if nominal_srate > 0:
            flags &= ~(pylsl.proc_dejitter | pylsl.proc_monotonize)
        return flags

    def update_settings(self, new_settings: LSLInletSettings) -> None:
        # New settings may retarget the inlet entirely, so holding out for the
        # previous stream's source_id would delay connecting to the one just
        # asked for. Both paths reach _reset_state, hence clearing it here.
        self._clear_reconnect_preference()
        super().update_settings(new_settings)

    def _clear_reconnect_preference(self) -> None:
        self._reconnect_source_id = None
        self._reconnect_deadline = 0.0

    def _reset_state(self) -> None:
        # Drop any existing connection and its derived state so a settings
        # change (e.g. a new target stream pushed via INPUT_SETTINGS) forces a
        # fresh resolve/connect. Without this, `_produce` sees a non-None inlet
        # and keeps pulling the previously-connected stream — the settings
        # change would appear to do nothing. An in-flight pull snapshot keeps
        # the old inlet and buffers alive until its bounded wait completes; its
        # result is discarded by `_apull` once this live reference changes.
        self._state.inlet = None
        self._state.msg_template = None
        self._state.fetch_buffer = None
        self._state.conversion = None
        self._pending.clear()
        self._warmed_up = False
        # Log-once flags: both conditions are polled every tick, so log on transition only.
        self._logged_searching = False
        self._logged_lost = False
        self._lost = False
        self._state.resolver = pylsl.ContinuousResolver(pred=None, forget_after=30.0)
        self._state.clock_sync = ClockSync()

    def _try_connect(self) -> None:
        """Attempt to find and connect to a matching LSL stream.

        If all required fields (name, type, channel_count, channel_format) are provided,
        construct a StreamInfo directly and attempt open_stream with a finite timeout.
        Some streams won't appear via resolve and can only be connected to this way.
        Otherwise, use the ContinuousResolver to discover streams.
        """
        info = self.settings.info
        # Direct-connect path: all required fields are provided.
        if all(
            [
                info.name,
                info.type,
                info.channel_count is not None,
                info.channel_format is not None,
            ]
        ):
            strm_info = pylsl.StreamInfo(
                name=info.name,
                type=info.type,
                channel_count=info.channel_count,
                channel_format=info.channel_format,
            )
            inlet = pylsl.StreamInlet(
                strm_info,
                max_chunklen=self.settings.max_chunklen,
                recover=_RECOVER,
                processing_flags=self._inlet_flags(info.nominal_srate),
            )
            try:
                inlet.open_stream(timeout=2.0)
            except (pylsl.util.TimeoutError, pylsl.util.LostError):
                return
            self._state.inlet = inlet
            if not self._setup_after_open():
                self._state.inlet = None
            return

        # Resolver-based path: match on whichever fields are provided.
        if self._state.resolver is None:
            return
        results: list[pylsl.StreamInfo] = self._state.resolver.results()
        matches = [strm_info for strm_info in results if self._matches_criteria(strm_info)]
        if not matches:
            return

        # Within the grace window after a loss, hold out for the stream we were
        # on. Matching on source_id is what liblsl's own recovery does; doing it
        # here keeps the `host` criterion applied, which that recovery ignores.
        if self._reconnect_source_id and time.monotonic() < self._reconnect_deadline:
            same_source = [_ for _ in matches if _.source_id() == self._reconnect_source_id]
            if not same_source:
                return
            matches = same_source

        self._open_inlet(matches[0])

    def _matches_criteria(self, strm_info: pylsl.StreamInfo) -> bool:
        """Whether a discovered stream satisfies every field set on ``settings.info``."""
        info = self.settings.info
        if info.name and strm_info.name() != info.name:
            return False
        if info.type and strm_info.type() != info.type:
            return False
        if info.host and strm_info.hostname() != info.host:
            return False
        if info.channel_count is not None and strm_info.channel_count() != info.channel_count:
            return False
        if info.channel_format is not None:
            expected_cf = _string2cf.get(info.channel_format)
            if expected_cf is not None and strm_info.channel_format() != expected_cf:
                return False
        return True

    def _open_inlet(self, strm_info: pylsl.StreamInfo) -> None:
        """Create a StreamInlet from a discovered StreamInfo and set up buffers/template."""
        self._state.inlet = pylsl.StreamInlet(
            strm_info,
            max_chunklen=self.settings.max_chunklen,
            recover=_RECOVER,
            processing_flags=self._inlet_flags(strm_info.nominal_srate()),
        )
        self._state.inlet.open_stream(timeout=5.0)
        if not self._setup_after_open():
            self._state.inlet = None

    def _setup_after_open(self) -> bool:
        """Configure fetch buffer and message template after a stream is opened.

        Returns False if the stream's full description could not be fetched, in
        which case the caller drops the inlet and the connect is retried.
        """
        # Re-thread the first-data warmup on every (re)connect.
        self._warmed_up = False
        # Resolver is no longer needed once connected. Destroy it now (while we're
        # in a background thread via _try_connect) so its destructor doesn't
        # run during shutdown.
        self._state.resolver = None

        self._logged_searching = False
        self._logged_lost = False

        try:
            inlet_info = self._state.inlet.info(timeout=_INFO_TIMEOUT)
        except (pylsl.util.TimeoutError, pylsl.util.LostError) as exc:
            ez.logger.warning("LSL inlet could not fetch the stream description (%s); retrying.", exc)
            return False

        # Fill in nominal_srate on settings (it may have been left at default).
        self.settings.info.nominal_srate = inlet_info.nominal_srate()
        # If possible, create a destination buffer for faster pulls.
        fmt = inlet_info.channel_format()
        n_ch = inlet_info.channel_count()

        # `uid` identifies the outlet *instance* and is regenerated whenever an
        # outlet is constructed, so it -- not `source_id`, which is deliberately
        # stable across restarts so consumers can re-acquire -- is what tells a
        # dropped socket apart from a restarted upstream.
        uid = inlet_info.uid()
        source_id = inlet_info.source_id()
        hostname = inlet_info.hostname()
        if self._last_uid is not None and uid != self._last_uid:
            self._connection_epoch += 1
        # Does this connection continue the stream the last one was reading? Only if it is
        # demonstrably the same stream; then its timing fit carries on. A stream without a
        # source_id cannot be told from another of the same name. Either way, whether data
        # was missed in between is for the timestamps to say (see `StreamTiming`); a
        # different stream shows in `config_id`, not `segment`.
        srate = inlet_info.nominal_srate()
        signature = (n_ch, fmt, srate, hostname)
        continues = bool(source_id) and source_id == self._last_source_id and signature == self._last_signature
        if srate <= 0:
            # Irregular: per-sample timestamps go out as they are, and no gap is a break.
            self._timing = None
        elif self._timing is None or not continues:
            last = self._timing.last if self._timing is not None else None
            self._timing = StreamTiming(
                srate,
                break_seconds=self.settings.jitter_break_threshold_seconds,
                break_samples=self.settings.jitter_break_threshold_samples,
                dejitter=bool(self.settings.processing_flags & pylsl.proc_dejitter),
                halftime=self.settings.dejitter_halftime,
            )
            # A fresh fit, but a gap across the reconnect is still measured.
            self._timing.last = last
        self._last_uid = uid
        self._last_source_id = source_id
        self._clear_reconnect_preference()

        # Name the resolved stream: resolution can cross machines and find the
        # wrong one, which otherwise looks like a stream that is merely quiet.
        ez.logger.info(
            "LSL inlet connected to name=%r type=%r on host %r: %d ch @ %g Hz",
            inlet_info.name(),
            inlet_info.type(),
            hostname,
            n_ch,
            inlet_info.nominal_srate(),
        )

        # A reconnect that lands on a different shape or a different machine is
        # still a valid match on the configured criteria, so nothing else will
        # complain -- but it silently changes what the data means.
        if self._last_signature is not None and signature != self._last_signature:
            changes = [
                f"{label}: {old!r} -> {new!r}"
                for label, old, new in zip(
                    ("channel_count", "channel_format", "nominal_srate", "host"),
                    self._last_signature,
                    signature,
                )
                if old != new
            ]
            ez.logger.warning("LSL inlet reconnected to a changed stream (%s).", "; ".join(changes))
        self._last_signature = signature
        if fmt in fmt2npdtype:
            dtype = fmt2npdtype[fmt]
            n_buff = int(self.settings.local_buffer_dur * inlet_info.nominal_srate()) or 1000
            self._state.fetch_buffer = np.zeros((n_buff, n_ch), dtype=dtype)
        # Parse channel metadata into a structured array when possible.
        chans = inlet_info.desc().child("channels")
        ch_info = _parse_channel_metadata(chans, n_ch)
        if ch_info is not None:
            # Fill any missing labels with 1-based indices.
            if "label" in ch_info.dtype.names:
                for i in range(n_ch):
                    if not ch_info[i]["label"]:
                        ch_info[i]["label"] = str(i + 1)
            ch_ax = AxisArray.CoordinateAxis(data=ch_info, dims=["ch"])
        else:
            # No structured metadata — fall back to numeric string labels.
            ch_labels = [str(i + 1) for i in range(n_ch)]
            ch_ax = AxisArray.CoordinateAxis(data=np.array(ch_labels), dims=["ch"])
        # Compute the channel fingerprint once, now. It is cached on the axis and
        # pickled with it, and every message from this connection reuses this same
        # axis object, so one checksum covers the whole stream. Left cold it would
        # be computed by the first stateful consumer in this process -- and, since
        # unpickling builds a new axis object per message, by the first consumer in
        # every other process, on every message, until the inlet reconnects.
        ch_ax.fingerprint
        # Pre-allocate a message template.
        fs = inlet_info.nominal_srate()
        time_ax = (
            AxisArray.TimeAxis(fs=fs) if fs else AxisArray.CoordinateAxis(data=np.array([]), dims=["time"], unit="s")
        )
        # Epoch 0 renders as the bare name so the common case is unchanged.
        key = inlet_info.name()
        if self.settings.distinct_key_per_connection and self._connection_epoch:
            key = f"{key}#{self._connection_epoch}"
        attrs = self._stream_attrs(inlet_info, fmt, uid=uid, source_id=source_id, hostname=hostname)
        # The dtype `_pull` emits, which config_id covers: float64 once converted.
        dtype = np.float64 if self._state.conversion is not None else fmt2npdtype.get(fmt, str)
        template = AxisArray(
            data=np.empty((0, n_ch), dtype=dtype),
            dims=["time", "ch"],
            axes={"time": time_ax, "ch": ch_ax},
            key=key,
            # Messages append along `time` whether the stream is regular (a
            # LinearAxis whose offset advances) or irregular (a CoordinateAxis of
            # per-sample timestamps). Either way its extent is just however many
            # samples arrived, and consumers must leave it out of the state they
            # cache against the stream's configuration.
            stream_dim="time",
            attrs=attrs,
        )
        # Digested once per connection; every message reuses it through `replace`. The
        # stream's identity is folded in, so landing on another stream of the same layout
        # changes config_id.
        config_id = chain_config_id(compute_config_id(template), source_id, hostname)
        self._state.msg_template = replace(template, config_id=config_id)
        return True

    def _stream_attrs(self, inlet_info: pylsl.StreamInfo, fmt: int, **identity: str) -> dict[str, typing.Any]:
        """The message attrs for a newly opened stream; also sets ``state.conversion``.

        ``<desc>`` scalars first, then the connection's ``lsl_*`` identity, which
        a ``<desc>`` element of the same name cannot override.
        """
        attrs = _parse_stream_attrs(inlet_info.desc())
        conversion = digitization(attrs) if self.settings.try_convert and fmt != pylsl.cf_string else None
        self._state.conversion = conversion
        if conversion is not None:
            attrs.pop("conversion", None)
            attrs.pop("offset", None)
        attrs.update({f"lsl_{key}": value for key, value in identity.items()})
        return attrs

    def _snapshot_pull_state(self) -> typing.Optional[_PullSnapshot]:
        """Capture strong references needed by a pull before entering a worker."""
        state = self._state
        if state.inlet is None or state.clock_sync is None or state.msg_template is None:
            return None

        settings = self.settings
        return _PullSnapshot(
            inlet=state.inlet,
            fetch_buffer=state.fetch_buffer,
            clock_sync=state.clock_sync,
            msg_template=state.msg_template,
            max_pull_samples=settings.max_pull_samples,
            use_arrival_time=settings.use_arrival_time,
            use_lsl_clock=settings.use_lsl_clock,
            nominal_srate=settings.info.nominal_srate,
            conversion=state.conversion,
            timing=self._timing,
        )

    def _pull(self, snapshot: _PullSnapshot, timeout: float = 0.0) -> typing.Optional[AxisArray]:
        """Pull available data from the inlet.

        ``timeout`` is the maximum wait for the first sample. ``min_samples=1``
        then makes pylsl drain whatever else is immediately available, up to the
        configured cap, without waiting for the remainder of the chunk. Run via
        ``asyncio.to_thread`` so the event-loop thread remains free to service
        co-located units while liblsl waits.
        """
        inlet = snapshot.inlet
        fetch_buffer = snapshot.fetch_buffer
        cap = snapshot.max_pull_samples
        try:
            if fetch_buffer is not None:
                # `as_numpy` returns a view of `fetch_buffer` trimmed to the
                # samples received, and float64 timestamps, so neither needs
                # rebuilding from Python lists. The view aliases the buffer the
                # next pull overwrites, hence the copy below.
                buf_samples = fetch_buffer.shape[0]
                samples, timestamps = inlet.pull_chunk(
                    timeout=timeout,
                    max_samples=min(buf_samples, cap) if cap else buf_samples,
                    dest_obj=fetch_buffer,
                    min_samples=1,
                    as_numpy=True,
                )
            else:
                # String streams have no fetch buffer. Left as the list path so
                # pylsl decodes the values; `as_numpy` would hand back raw,
                # undecoded bytes.
                kwargs = {"max_samples": cap} if cap else {}
                samples, timestamps = inlet.pull_chunk(timeout=timeout, min_samples=1, **kwargs)
                samples = np.array(samples)
                timestamps = np.asarray(timestamps)
        except pylsl.util.LostError:
            # Terminal for this connection: liblsl only raises this once the
            # stream is gone for good (`recover=False`), and every later pull
            # raises too. Flag it for `_produce` to act on rather than tearing
            # down here -- this runs on a worker thread.
            #
            # Nothing is salvageable at this point. liblsl checks the lost state
            # before draining, so buffered samples are unreachable even though
            # `samples_available()` still counts them.
            if self._state.inlet is inlet:
                self._lost = True
                if not self._logged_lost:
                    self._logged_lost = True
                    ez.logger.warning(
                        "LSL inlet lost the stream %r; will re-resolve.",
                        snapshot.msg_template.key,
                    )
            return None
        except Exception:
            # Some other failure -- a closed handle, a malformed chunk. Not known
            # to be terminal, so keep pulling. Log once per connection; stay quiet
            # if this inlet is no longer the live one, which is shutdown or reset
            # racing an in-flight pull.
            if not self._logged_lost and self._state.inlet is inlet:
                self._logged_lost = True
                ez.logger.warning(
                    "LSL inlet pull failed for %r.",
                    snapshot.msg_template.key,
                    exc_info=True,
                )
            return None

        if not len(timestamps):
            return None

        # Detach from the reused fetch buffer; the list path already owns its data.
        if snapshot.conversion is not None:
            # try_convert: the arithmetic allocates a new float64 array, which
            # detaches from the fetch buffer too.
            conversion, offset = snapshot.conversion
            data = np.asarray(samples, dtype=np.float64) * conversion + offset
        else:
            data = samples.copy() if fetch_buffer is not None else samples

        # This runs on a worker thread, so a reset may have replaced the inlet meanwhile. Its
        # samples must not advance the timing of the stream that replaced it.
        if self._state.inlet is not inlet:
            return None

        # `timestamps` is in the LSL clock, as stamped by the sender. For a regular stream,
        # cut the chunk at any break and time each run by its (dejittered) first sample.
        timing = snapshot.timing if snapshot.nominal_srate > 0.0 else None
        last_raw = float(timestamps[-1])
        if timing is not None:
            runs = timing.split(timestamps)
            times = np.array([t for _, _, t, _ in runs])
        else:
            runs = [(0, len(timestamps), 0.0, False)]
            times = np.array(timestamps, dtype=float)

        if snapshot.use_arrival_time:
            # Drop the sender stamps: the newest sample arrived "now" and the rest keep their
            # spacing before it. Useful when playing back old XDF files.
            now = pylsl.local_clock() if snapshot.use_lsl_clock else time.monotonic()
            times = now - (last_raw - times)
        elif not snapshot.use_lsl_clock:
            # Keep the sender clock but convert to system time.
            times = snapshot.clock_sync.lsl2system(times)

        template = snapshot.msg_template
        if timing is None:
            # Irregular rate stream uses CoordinateAxis for time so each sample has a timestamp.
            time_ax = replace(template.axes["time"], data=times)
            return replace(template, data=data, axes={**template.axes, "time": time_ax}, segment=self._segment)

        # Regular rate uses a LinearAxis for time so we only need the time of each run's first sample.
        messages = []
        for (start, stop, _, is_break), t0 in zip(runs, times):
            if is_break:
                self._segment += 1
            time_ax = replace(template.axes["time"], offset=float(t0))
            messages.append(
                replace(template, data=data[start:stop], axes={**template.axes, "time": time_ax}, segment=self._segment)
            )
        self._pending.extend(messages[1:])
        return messages[0]

    async def _apull(self, timeout: float = 0.0) -> typing.Optional[AxisArray]:
        """Pull on a worker and discard data from an inlet replaced meanwhile."""
        snapshot = self._snapshot_pull_state()
        if snapshot is None:
            return None

        result = await asyncio.to_thread(self._pull, snapshot, timeout)

        # Reset and shutdown invalidate the live inlet. The snapshot keeps the
        # old inlet and its buffers alive until the worker has safely returned,
        # but data from that old connection must not be published.
        if self._state.inlet is not snapshot.inlet:
            self._pending.clear()
            return None
        return result

    async def _produce(self) -> typing.Optional[AxisArray]:
        if self._pending:
            # The rest of a pull that was cut at a break.
            return self._pending.popleft()
        if self._lost:
            # `_reset_state` already drops the inlet, its buffers and template,
            # and rebuilds the ContinuousResolver that `_setup_after_open`
            # destroyed -- exactly the teardown a reconnect needs. Requesting a
            # reset runs it at the top of the next `__acall__`, on this thread.
            # The old inlet is released rather than closed, so an in-flight pull
            # holding it via its snapshot stays valid until it returns.
            self._lost = False
            self._reconnect_source_id = self._last_source_id or None
            self._reconnect_deadline = time.monotonic() + self.settings.reconnect_grace_dur
            self._request_reset()
            return None

        if self._state.inlet is None:
            await asyncio.to_thread(self._try_connect)
            if self._state.inlet is None:
                # Said once, on the first failed attempt. This line without a
                # later "connected" line is the diagnosis.
                if not self._logged_searching:
                    self._logged_searching = True
                    ez.logger.info(
                        "LSL inlet found no stream matching %s; still looking.",
                        _describe_target(self.settings.info),
                    )
                await asyncio.sleep(0.01)
                return None

        # Update clock sync if its rate limiter has expired.
        if self._state.clock_sync is not None:
            await self._state.clock_sync.arun_once()

        # Re-check after the await — shutdown may have closed the inlet.
        if self._state.inlet is None:
            return None

        if not getattr(self, "_warmed_up", False):
            result = await self._apull(1.0)
            if result is not None:
                self._warmed_up = True
            return result
        # Steady state: block in liblsl on a worker thread up to `pull_timeout`.
        # min_samples=1 returns as soon as data arrives and then drains whatever
        # is available, so a large timeout only caps the idle wait.
        return await self._apull(self.settings.pull_timeout)

    def shutdown(self) -> None:
        # Invalidate in-flight pulls and release the live state. A pull snapshot
        # retains these objects until its bounded wait safely completes, after
        # which `_apull` discards its stale result.
        self._state.inlet = None
        self._state.msg_template = None
        self._state.fetch_buffer = None
        self._state.conversion = None
        # ClockSync is a singleton shared across all LSL units in the process.
        # Don't stop() it — just drop our reference.
        self._state.clock_sync = None


class LSLInletGenerator(LSLInletProducer):
    """Deprecated: use LSLInletProducer instead."""

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "LSLInletGenerator is deprecated. Use LSLInletProducer instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


class LSLInletUnit(BaseProducerUnit[LSLInletSettings, typing.Optional[AxisArray], LSLInletProducer]):
    """
    Represents a node in a graph that creates an LSL inlet and
    forwards the pulled data to the unit's output.

    Args:
        stream_name: The `name` of the created LSL outlet.
        stream_type: The `type` of the created LSL outlet.
    """

    SETTINGS = LSLInletSettings

    def create_producer(self) -> None:
        if hasattr(self, "producer") and self.producer is not None:
            self.producer.shutdown()
        super().create_producer()

    def shutdown(self) -> None:
        if hasattr(self, "producer") and self.producer is not None:
            self.producer.shutdown()
