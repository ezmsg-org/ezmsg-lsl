import asyncio
import threading
import time
import typing

import numpy as np
import numpy.typing as npt
import pylsl
from ezmsg.baseproc.util.clocksync import SteadyClockSync, get_steady_clock_sync


def _sample_clock_pair(i: int) -> typing.Tuple[float, float]:
    """Sample one LSL/system clock pair, alternating order to reduce bias."""
    if i % 2:
        y, x = time.monotonic(), pylsl.local_clock()
    else:
        x, y = pylsl.local_clock(), time.monotonic()
    return x, y


def collect_timestamp_pairs(
    npairs: int = 4,
) -> typing.Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(npairs):
        x, y = _sample_clock_pair(i)
        xs.append(x)
        ys.append(y)
        time.sleep(0.001)  # Usually sleeps more than 1 msec.
    return np.array(xs), np.array(ys)


async def acollect_timestamp_pairs(
    npairs: int = 4,
) -> typing.Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(npairs):
        x, y = _sample_clock_pair(i)
        xs.append(x)
        ys.append(y)
        await asyncio.sleep(0)
    return np.array(xs), np.array(ys)


class ClockSync:
    """Singleton converter between LSL's ``local_clock()`` and Python's ``time.monotonic()``.

    Backed by :class:`ezmsg.baseproc.SteadyClockSync` (``liblsl`` uses C++
    ``std::chrono::steady_clock``), which selects the minimal platform-appropriate
    strategy (identity on Linux and Windows Python >= 3.12; bracketed median with
    immediate sleep-jump detection on macOS; tick-edge-aligned drift tracking on
    Windows Python < 3.12) without a background thread or EMA jitter.

    Offset convention (preserved for backward compatibility)::

        offset = time.monotonic() - pylsl.local_clock()
        system_ts = lsl_ts + offset
        lsl_ts = system_ts - offset
    """

    _instance: typing.Optional["ClockSync"] = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, alpha: float = 0.1, min_interval: float = 0.1, run_thread: bool = False):
        # Parameters kept for backward compatibility; SteadyClockSync requires no
        # EMA smoothing or background polling thread.
        with self._lock:
            if not hasattr(self, "_sync"):
                self._sync: SteadyClockSync = get_steady_clock_sync()

    def run_once(self, n: int = 4, force: bool = False) -> None:
        if force:
            self._sync.recalibrate()

    async def arun_once(self, n: int = 4, force: bool = False) -> None:
        if force:
            self._sync.recalibrate()

    def start(self) -> None:
        pass

    async def astart(self) -> None:
        pass

    async def astop(self) -> None:
        pass

    def stop(self) -> None:
        pass

    @property
    def offset(self) -> float:
        """Current ``time.monotonic() - pylsl.local_clock()`` offset in seconds."""
        return -self._sync.offset

    @typing.overload
    def lsl2system(self, lsl_timestamp: float) -> float: ...

    @typing.overload
    def lsl2system(self, lsl_timestamp: npt.NDArray[float]) -> npt.NDArray[float]: ...

    def lsl2system(self, lsl_timestamp):
        return self._sync.steady_to_monotonic(lsl_timestamp)

    @typing.overload
    def system2lsl(self, system_timestamp: float) -> float: ...

    @typing.overload
    def system2lsl(self, system_timestamp: npt.NDArray[float]) -> npt.NDArray[float]: ...

    def system2lsl(self, system_timestamp):
        return self._sync.monotonic_to_steady(system_timestamp)
