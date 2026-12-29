import cmath
import math
import time

import pytest

from pmukit import (AttackProxy, ConfigFrame, DataFrame, Delay, Drop, FalseData, PDCClient, PhasorUnit, PMUConfig,
                    PMUServer, ReplayAttack, ThreePhaseSource, Time, TimeSyncAttack, inject)

RATE = 50


def config():
    pmu = PMUConfig("Delft 380 kV", 7, ["VA", "VB", "VC", "IA"], [PhasorUnit("V")] * 3 + [PhasorUnit("I")])
    return ConfigFrame(7, [pmu], data_rate=RATE)


def recording(seconds=4.0, freq=lambda t: 50 + 0.01 * t):
    """Frames of a ThreePhaseSource, one per reporting period, starting at t = 1000 s."""
    cfg, src = config(), ThreePhaseSource(voltage=1000, current=10, freq=freq)
    frames = []
    for k in range(int(seconds * RATE)):
        t = 1000 + k / RATE
        frames.append(DataFrame(7, src(t, cfg), Time.from_seconds(t, cfg.time_base)))
    return cfg, frames


def window(records, a, b):
    return [r for r in records if a <= r.time < b]


def test_false_data_bias_only_in_window():
    cfg, frames = recording()
    out = inject(frames, cfg, [FalseData("freq", bias=0.5, start=1.0, duration=1.0)])
    for r, f in zip(out, frames):
        expected = f.pmus[0].freq + (0.5 if 1.0 <= r.time < 2.0 else 0.0)
        assert r.frame.pmus[0].freq == pytest.approx(expected)
        assert r.attacks == (["false_data"] if 1.0 <= r.time < 2.0 else [])
    assert frames[60].pmus[0].freq == pytest.approx(50 + 0.01 * 1000 + 0.01 * 1.2)  # input not changed


def test_false_data_ramp_on_magnitude_and_angle_bias():
    cfg, frames = recording()
    ramp = inject(frames, cfg, [FalseData("magnitude", ramp=100.0, start=1.0, phasor=3)])
    r = window(ramp, 3.0, 3.01)[0]
    assert abs(r.frame.pmus[0].phasors[3]) == pytest.approx(10 + 200)
    assert abs(r.frame.pmus[0].phasors[0]) == pytest.approx(1000)
    shifted = inject(frames, cfg, [FalseData("angle", bias=0.1, start=0.0)])
    z0, z1 = frames[10].pmus[0].phasors[0], shifted[10].frame.pmus[0].phasors[0]
    assert cmath.phase(z1 / z0) == pytest.approx(0.1)


def test_replay_plays_back_recorded_values_with_new_time_stamps():
    cfg, frames = recording()
    out = inject(frames, cfg, [ReplayAttack(start=2.0, duration=1.0, record=1.0)])
    replayed = window(out, 2.0, 3.0)
    original = window(inject(frames, cfg, []), 1.0, 2.0)
    assert [r.frame.pmus[0].freq for r in replayed] == [r.frame.pmus[0].freq for r in original]
    assert replayed[0].frame.time.seconds(cfg.time_base) == pytest.approx(1002.0)


def test_time_sync_attack_turns_angles_and_shifts_frequency():
    cfg, frames = recording()
    offset = 100e-6  # 100 microseconds: 1.8 degrees at 50 Hz
    out = inject(frames, cfg, [TimeSyncAttack(offset=offset, start=0.0)])
    z0, z1 = frames[5].pmus[0].phasors[2], out[5].frame.pmus[0].phasors[2]
    assert math.degrees(cmath.phase(z1 / z0)) == pytest.approx(-1.8)
    drift = inject(frames, cfg, [TimeSyncAttack(drift=1e-4, start=0.0)])
    assert drift[5].frame.pmus[0].freq == pytest.approx(frames[5].pmus[0].freq - 50 * 1e-4)
    assert out[5].frame.time == frames[5].time  # time stamps stay on the grid


def test_drop():
    cfg, frames = recording()
    out = inject(frames, cfg, [Drop(start=1.0, duration=0.5)])
    assert all(r.frame is None for r in window(out, 1.0, 1.5))
    assert all(r.frame is not None for r in window(out, 0.0, 1.0) + window(out, 1.5, 4.0))
    some = inject(frames, cfg, [Drop(0.5, seed=1)])
    assert 60 < sum(r.frame is None for r in some) < 140


def test_proxy_false_data_on_live_stream():
    cfg = config()
    with PMUServer(cfg, ThreePhaseSource(freq=50.0), port=0) as pmu, \
            AttackProxy(pmu.address, [FalseData("freq", bias=0.5, start=0.6)], port=0) as proxy, \
            PDCClient(*proxy.address) as pdc:
        assert pdc.config.pmus[0].station == "Delft 380 kV"  # configuration passes through
        freqs = [f.pmus[0].freq for f in pdc.frames(count=50)]  # 1 s of data, checksums valid
    assert freqs[0] == pytest.approx(50.0) and freqs[-1] == pytest.approx(50.5)
    assert proxy.counts["false_data"] > 5


def test_proxy_delay():
    cfg = config()
    with PMUServer(cfg, ThreePhaseSource(), port=0) as pmu, \
            AttackProxy(pmu.address, [Delay(0.2)], port=0) as proxy, PDCClient(*proxy.address) as pdc:
        lags = []
        for f in pdc.frames(count=10):
            lags.append(time.time() - f.time.seconds(cfg.time_base))
    assert min(lags) >= 0.19 and proxy.counts["delay"] >= 10
