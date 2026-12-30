Using ezmsg-lsl
===============

This guide explains how to use ezmsg-lsl to receive and send data via Lab Streaming Layer (LSL).

.. contents:: On this page
   :local:
   :depth: 2


Overview
--------

ezmsg-lsl provides two main components:

- **LSLInletUnit**: Receives data from an LSL stream and publishes it as ``AxisArray`` messages
- **LSLOutletUnit**: Subscribes to ``AxisArray`` messages and sends them to an LSL outlet

Both components handle clock synchronization between LSL time and system time automatically.


Receiving Data with LSLInletUnit
--------------------------------

Basic Usage
^^^^^^^^^^^

To receive data from an LSL stream:

.. code-block:: python

   import ezmsg.core as ez
   from ezmsg.lsl.inlet import LSLInletUnit, LSLInletSettings, LSLInfo

   # Create the inlet
   inlet = LSLInletUnit(
       LSLInletSettings(
           info=LSLInfo(
               name="MyEEGStream",  # Name of the LSL stream
               type="EEG",          # Type of the LSL stream
           ),
       )
   )

   # Use in a pipeline
   components = {"INLET": inlet, ...}
   connections = ((inlet.OUTPUT_SIGNAL, next_unit.INPUT_SIGNAL), ...)
   ez.run(components=components, connections=connections)


Finding Streams
^^^^^^^^^^^^^^^

You can match streams by various criteria. All fields are optional - leave empty to match any:

.. code-block:: python

   LSLInfo(
       name="MyStream",        # Match by stream name
       type="EEG",             # Match by stream type
       host="localhost",       # Match by hostname
       channel_count=8,        # Match by number of channels
       nominal_srate=500.0,    # Match by sampling rate
       channel_format="float32",  # Match by data format
   )

If multiple streams match, the first one found is used.


Output Format
^^^^^^^^^^^^^

``LSLInletUnit`` produces ``AxisArray`` messages with:

- **dims**: ``["time", "ch"]``
- **data**: numpy array of shape ``(n_samples, n_channels)``
- **axes**:
  - ``time``: ``TimeAxis`` for regular streams, ``CoordinateAxis`` for irregular streams
  - ``ch``: ``CoordinateAxis`` with channel labels from the LSL stream metadata


Regular vs Irregular Streams
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

LSL streams can have regular sampling (e.g., EEG at 500 Hz) or irregular sampling
(e.g., event markers). ezmsg-lsl handles both:

**Regular streams** (``nominal_srate > 0``):

.. code-block:: python

   # Output axes["time"] is a TimeAxis
   axes["time"] = AxisArray.TimeAxis(fs=500.0, offset=start_time)

**Irregular streams** (``nominal_srate == 0``):

.. code-block:: python

   # Output axes["time"] is a CoordinateAxis with individual timestamps
   axes["time"] = AxisArray.CoordinateAxis(
       data=np.array([t1, t2, t3, ...]),  # Timestamp per sample
       dims=["time"],
       unit="s",
   )


Clock Synchronization
^^^^^^^^^^^^^^^^^^^^^

By default, timestamps are converted from LSL clock to system time (``time.monotonic()``).
You can control this behavior:

.. code-block:: python

   LSLInletSettings(
       info=LSLInfo(name="MyStream"),
       use_arrival_time=False,   # Use LSL send timestamps (default)
       use_lsl_clock=False,      # Convert to system time (default)
   )

   # Alternative: Use arrival time instead of send time
   LSLInletSettings(
       info=LSLInfo(name="MyStream"),
       use_arrival_time=True,    # Use time.monotonic() when data arrives
   )

   # Alternative: Keep LSL clock (useful when both ends use LSL)
   LSLInletSettings(
       info=LSLInfo(name="MyStream"),
       use_lsl_clock=True,       # Don't convert to system time
   )


Transmission and pull sizes
^^^^^^^^^^^^^^^^^^^^^^^^^^^

``max_chunklen`` controls the transmission chunk size requested from liblsl.
The default of 0 follows the outlet's chunking. This can reduce overhead
for high-rate streams whose outlets flush each push.

.. important::

   Earlier versions always requested ``max_chunklen=1``. If your outlet uses
   ``pushthrough=False``, the new default may delay a partial burst until the
   outlet flushes it. Set ``max_chunklen=1`` to restore the previous behavior.

Each pull waits for one sample and drains available samples up to
``max_pull_samples`` or the local buffer capacity, whichever is smaller.
It can return a partial burst or several bursts together.

.. code-block:: python

   LSLInletSettings(
       info=LSLInfo(name="MyStream"),
       max_chunklen=0,
       max_pull_samples=None,  # Use the full local fetch buffer
       local_buffer_dur=1.0,
   )


Sending Data with LSLOutletUnit
-------------------------------

Basic Usage
^^^^^^^^^^^

To send data to an LSL outlet:

.. code-block:: python

   import ezmsg.core as ez
   from ezmsg.lsl.outlet import LSLOutletUnit, LSLOutletSettings

   outlet = LSLOutletUnit(
       LSLOutletSettings(
           stream_name="MyOutput",
           stream_type="Markers",
       )
   )

   # Use in a pipeline
   components = {..., "OUTLET": outlet}
   connections = (..., (prev_unit.OUTPUT_SIGNAL, outlet.INPUT_SIGNAL))
   ez.run(components=components, connections=connections)


Input Format
^^^^^^^^^^^^

``LSLOutletUnit`` accepts any ``AxisArray``. It automatically:

- Detects sampling rate from ``TimeAxis`` (or uses irregular rate for ``CoordinateAxis``)
- Flattens multi-dimensional data to channels
- Extracts channel labels from the ``ch`` axis if present


Channel Metadata
^^^^^^^^^^^^^^^^

The outlet writes the ``ch`` axis into the stream description as conventional
LSL/XDF channel metadata, and the inlet rebuilds a structured ``ch`` axis from it:

- a plain label array becomes one ``<channel><label>`` per channel;
- in a structured array, the ``label`` field (or, if there is none, ``name``)
  becomes ``<label>``; ``x``/``y``/``z`` become ``<location><X|Y|Z>``; every other
  field becomes an element of the same name holding ``str(value)`` (``bytes`` are
  decoded). Field names must be valid XML element names, else the outlet raises
  ``ValueError``.

The inlet reads every child of each ``<channel>`` back as a field (flattening
``<location>`` to ``x``/``y``/``z``) and infers each field's dtype from the text,
so field names and values survive the trip but dtypes may not:

- ``label``, ``unit`` and ``type`` are always strings, even if they look numeric;
- a field becomes an integer (``int64``; ``uint64`` above its range) only if every
  value reads back as the same text, so ``"007"`` stays a string;
- other numeric fields become ``float64``, and a numeric field missing on some
  channels becomes ``float64`` with ``NaN`` for the gaps;
- a field whose values are all ``True``/``False`` becomes ``bool`` (it stays text
  if missing on some channels);
- everything else is a string of the longest value's width (``U16`` may come back
  as ``U3``).

Expect these differences: a ``name`` field comes back as ``label``; a plain label
array comes back as a one-field structured array (``label``); ``x``/``y``/``z``
move next to ``label``; integer dtypes widen to 64 bits; and float values
written without a decimal point (``"3"``, as other applications may) come back as
integers. Do not rely on the ``ch`` axis dtype being
identical across an LSL hop.


Timestamp Handling
^^^^^^^^^^^^^^^^^^

By default, the incoming message timestamps are preserved and converted to LSL clock:

.. code-block:: python

   LSLOutletSettings(
       stream_name="MyOutput",
       stream_type="Data",
       use_message_timestamp=True,   # Use timestamps from AxisArray (default)
       assume_lsl_clock=False,       # Convert from system time to LSL (default)
   )

   # Alternative: Ignore message timestamps, use current time
   LSLOutletSettings(
       stream_name="MyOutput",
       stream_type="Data",
       use_message_timestamp=False,  # Use current pylsl.local_clock()
   )


Complete Example
----------------

Here's a complete pipeline that receives EEG, processes it, and sends results:

.. code-block:: python

   import ezmsg.core as ez
   from ezmsg.lsl.inlet import LSLInletUnit, LSLInletSettings, LSLInfo
   from ezmsg.lsl.outlet import LSLOutletUnit, LSLOutletSettings
   from ezmsg.sigproc.butterworthfilter import ButterworthFilter, ButterworthFilterSettings

   components = {
       "INLET": LSLInletUnit(
           LSLInletSettings(
               info=LSLInfo(name="RawEEG", type="EEG"),
           )
       ),
       "FILTER": ButterworthFilter(
           ButterworthFilterSettings(order=4, cuton=1.0, cutoff=40.0)
       ),
       "OUTLET": LSLOutletUnit(
           LSLOutletSettings(stream_name="FilteredEEG", stream_type="EEG")
       ),
   }

   connections = (
       (components["INLET"].OUTPUT_SIGNAL, components["FILTER"].INPUT_SIGNAL),
       (components["FILTER"].OUTPUT_SIGNAL, components["OUTLET"].INPUT_SIGNAL),
   )

   if __name__ == "__main__":
       ez.run(components=components, connections=connections)


Multiple Streams
----------------

You can receive from multiple LSL streams by creating multiple inlet units:

.. code-block:: python

   components = {
       "EEG": LSLInletUnit(
           LSLInletSettings(info=LSLInfo(name="EEGStream", type="EEG"))
       ),
       "MARKERS": LSLInletUnit(
           LSLInletSettings(info=LSLInfo(name="MarkerStream", type="Markers"))
       ),
       # ... processing units ...
   }

Each inlet runs independently and produces messages as data becomes available.


Using Without ezmsg Pipeline
----------------------------

You can also use the generator directly for scripting or testing:

.. code-block:: python

   from ezmsg.lsl.inlet import LSLInletGenerator, LSLInletSettings, LSLInfo

   # Create generator
   gen = LSLInletGenerator(
       settings=LSLInletSettings(
           info=LSLInfo(name="MyStream"),
       )
   )

   # Pull data
   for _ in range(100):
       msg = next(gen)
       if msg is not None and msg.data.size > 0:
           print(f"Received {msg.data.shape[0]} samples")

   # Clean up
   gen.shutdown()


Troubleshooting
---------------

**Stream not found**:
  - Verify the stream is running with ``pylsl.resolve_streams()``
  - Check that name/type match exactly (case-sensitive)
  - Ensure no firewall is blocking LSL traffic (UDP ports)

**High latency**:
  - Check the sender's flush behavior and the inlet's ``max_chunklen``
  - Check system load and network conditions

**Clock drift**:
  - Use ``use_arrival_time=True`` if send timestamps are unreliable
  - Ensure both systems have synchronized clocks for best results

**Empty messages**:
  - This is normal when no new data is available
  - Downstream units should handle empty arrays gracefully
