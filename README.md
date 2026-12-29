# pmukit

**IEEE C37.118.2 synchrophasor frames in Python: parse, build, stream, simulate a PMU, and attack the stream.**

`pmukit` reads and writes the frames that PMUs and PDCs exchange, runs a simulated PMU and a PDC client over TCP, and injects cyberattacks into a live stream or a recording. It has no dependencies, it checks every frame, and it gives you values in engineering units (complex volts and amperes, Hz, Hz/s) instead of raw integers.

> Status: early development (0.3.0). Frames, the TCP PMU simulator and attack injection are done; detectors and a benchmark dataset come next (see Roadmap).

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

## A PMU in one command

```bash
pmukit serve --port 4712 --rate 50 --step 5 -0.2   # PMU 7: 50 Hz, then a 0.2 Hz dip after 5 s
pmukit listen 127.0.0.1 --port 4712 --count 400    # or point any C37.118 PDC at port 4712
```

```
PMU 7 pmukit PMU: VA, VB, VC, IA, IB, IC, 50 frames/s
     time (UTC)  freq (Hz)    ROCOF  first phasor
   21:42:23.500    50.0000    0.000      132790.6 at    0.00 deg
   21:42:23.520    50.0000    0.000      132790.6 at    0.00 deg
```

The same in Python, with any signal you can write as a function of time:

```python
from pmukit import ConfigFrame, PDCClient, PhasorUnit, PMUConfig, PMUServer, ThreePhaseSource

cfg = ConfigFrame(7, [PMUConfig("Delft 380 kV", 7, ["VA", "VB", "VC", "IA"], [PhasorUnit("V")] * 3 + [PhasorUnit("I")])])
dip = ThreePhaseSource(freq=lambda t: 50 - 0.2 * (t % 60 > 30), noise=1e-4)

with PMUServer(cfg, dip, port=4712) as pmu, PDCClient(*pmu.address) as pdc:
    for frame in pdc.frames(count=100):
        print(frame.pmus[0].freq)
```

- `PMUServer` answers the commands a PDC sends (configuration CFG-1 and CFG-2, header, data on and off), serves several PDCs at once, and time-stamps each data frame on the multiples of 1 / DATA_RATE, as a real PMU does.
- `ThreePhaseSource` makes balanced three-phase phasors whose angles turn with the frequency deviation from nominal, and reports ROCOF as the derivative of the frequency. `Replay` sends recorded frames instead.
- `PDCClient` reads the configuration and header and yields decoded data frames.

## Attacking the stream

`pmukit attack` sits between a PMU and its PDCs as a man-in-the-middle. Commands and configuration pass
through; data frames are attacked and sent on with a valid checksum, so the PDC sees nothing wrong with them.

```bash
pmukit serve --port 4712
pmukit attack 127.0.0.1 --upstream-port 4712 --port 4713 \
    --bias freq 0.5 10 5 --time-shift 0.0001 20 10 --replay 35 10
pmukit listen 127.0.0.1 --port 4713     # +0.5 Hz from 10 s, angles -1.8 deg from 20 s, a replay from 35 s
```

| Attack | What it does |
|---|---|
| `FalseData` | bias, scaling or ramp on frequency, ROCOF, a phasor's magnitude or angle, or an analog value |
| `ReplayAttack` | records the stream just before the attack and plays it back with fresh time stamps |
| `TimeSyncAttack` | GPS spoofing: a clock offset or drift turns every angle by -2&pi; f<sub>nom</sub> &Delta;t and shifts the frequency, while time stamps stay on the grid |
| `Delay` | holds frames back (live streams) |
| `Drop` | drops frames, all or at random (denial of service, packet loss) |

The same attacks label a recording frame by frame, for training and testing detectors:

```python
from pmukit import FalseData, ReplayAttack, TimeSyncAttack, inject

records = inject(frames, cfg, [FalseData("magnitude", ramp=50.0, start=10, duration=5),
                               TimeSyncAttack(offset=100e-6, start=20, duration=10),
                               ReplayAttack(start=35, duration=10, record=5)])
for r in records:
    print(r.time, r.attacks, r.frame.pmus[0].freq)   # r.attacks names the attacks active on that frame
```

In Python, `AttackProxy(pmu.address, attacks, port=4713)` runs the man-in-the-middle; `proxy.counts` says how
many frames each attack changed.

## What is supported

| Frame | Encode | Decode |
|---|---|---|
| Data (all 16 format combinations, several PMUs per stream) | yes | yes |
| Configuration CFG-1 and CFG-2 | yes | yes |
| Command (including extended frames) | yes | yes |
| Header | yes | yes |
| Configuration CFG-3 | not yet | not yet |

| Transport | PMU (server) | PDC (client) |
|---|---|---|
| TCP | yes | yes |
| UDP | not yet | not yet |

Both protocol versions: 2005 (version 1) and 2011 (version 2).

## Tested against an independent implementation

The tests compare `pmukit` with [pyPMU](https://github.com/iicsys/pypmu): for integer formats both produce **identical bytes**, float frames from pyPMU decode to the same values, and pyPMU's PDC client reads a `pmukit` PMU server over TCP.

The pyPMU release on PyPI (1.0.0-alpha) and its `master` branch still contain two known issues, which `pmukit` handles according to the standard. Both are fixed on pyPMU's `bugfix-v1.0.1` branch:

- In floating-point format, FREQ is the actual frequency in Hz. The release accepts only values between -32.767 and 32.767, so it cannot read a float frame that reports, for example, 50.01 Hz ([pyPMU #29](https://github.com/iicsys/pypmu/issues/29), [#4](https://github.com/iicsys/pypmu/issues/4)).
- The fraction of a second has 24 bits. The release keeps 23, so with a time base above 2^23 the fraction is wrong: 9,000,000 is read back as 611,392 ([pyPMU #10](https://github.com/iicsys/pypmu/issues/10)).

## Install

```bash
pip install pmukit    # PyPI release 
```

## Roadmap

1. **Frames**: done, except CFG-3.
2. **PMU and PDC simulator**: done for TCP (`PMUServer`, `PDCClient`, `pmukit serve` and `listen`); UDP next.
3. **Attack injection**: done (`AttackProxy`, `inject`, `pmukit attack`): false data, replay, time synchronisation, delay and drop.
4. **Detectors and a benchmark dataset** for event and attack detection.
5. Export to pandas and Parquet.

## Licence

MIT
