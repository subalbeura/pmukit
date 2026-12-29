# pmukit

**IEEE C37.118.2 synchrophasor frames in Python: parse, build, stream.**

`pmukit` reads and writes the frames that PMUs and PDCs exchange. It has no dependencies, it checks every frame, and it gives you values in engineering units (complex volts and amperes, Hz, Hz/s) instead of raw integers.

> Status: early development (0.1.0.dev0). Frames are done; the PMU simulator and attack injection come next (see Roadmap).

```python
import cmath
from pmukit import ConfigFrame, DataFrame, PMUConfig, PMUData, PhasorUnit, decode, encode

cfg = ConfigFrame(idcode=7, pmus=[PMUConfig("Delft 380 kV", 7, ["VA"], [PhasorUnit("V")])], data_rate=50)
frame = DataFrame(7, [PMUData(phasors=[cmath.rect(230e3, 0.1)], freq=50.012, rocof=-0.05)])

raw = encode(frame, cfg)             # bytes, ready to send
back = decode(raw, cfg).pmus[0]      # checksum, size and sync are checked
print(abs(back.phasors[0]), back.freq)
```

Reading from a TCP stream:

```python
from pmukit import FrameBuffer, FrameType, decode, peek

buf, cfg = FrameBuffer(), None
for chunk in iter(lambda: sock.recv(4096), b""):
    for raw in buf.feed(chunk):                      # complete frames only; noise is skipped
        if peek(raw)[0] in (FrameType.CFG1, FrameType.CFG2):
            cfg = decode(raw)
        elif peek(raw)[0] == FrameType.DATA and cfg:
            print(decode(raw, cfg).pmus[0].freq)
```

## What is supported

| Frame | Encode | Decode |
|---|---|---|
| Data (all 16 format combinations, several PMUs per stream) | yes | yes |
| Configuration CFG-1 and CFG-2 | yes | yes |
| Command (including extended frames) | yes | yes |
| Header | yes | yes |
| Configuration CFG-3 | not yet | not yet |

Both protocol versions: 2005 (version 1) and 2011 (version 2).

## Tested against an independent implementation

The tests compare `pmukit` with [pyPMU](https://github.com/iicsys/pypmu): for integer formats both produce **identical bytes**, and float frames from pyPMU decode to the same values.

The pyPMU release on PyPI (1.0.0-alpha) and its `master` branch still contain two known issues, which `pmukit` handles according to the standard. Both are fixed on pyPMU's `bugfix-v1.0.1` branch:

- In floating-point format, FREQ is the actual frequency in Hz. The release accepts only values between -32.767 and 32.767, so it cannot read a float frame that reports, for example, 50.01 Hz ([pyPMU #29](https://github.com/iicsys/pypmu/issues/29), [#4](https://github.com/iicsys/pypmu/issues/4)).
- The fraction of a second has 24 bits. The release keeps 23, so with a time base above 2^23 the fraction is wrong: 9,000,000 is read back as 611,392 ([pyPMU #10](https://github.com/iicsys/pypmu/issues/10)).

## Install

```bash
pip install pmukit    # PyPI release 
```

## Roadmap

1. **Frames**: done, except CFG-3.
2. **PMU and PDC simulator**: stream synthetic or recorded phasors over TCP and UDP.
3. **Attack injection**: false data, replay, delay and time-synchronisation attacks on a live stream.
4. **Detectors and a benchmark dataset** for event and attack detection.
5. Export to pandas and Parquet.

## Licence

MIT
