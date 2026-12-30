import cmath
import math

import pytest

np = pytest.importorskip("numpy")

from pmukit import DataFrame, FalseData, PMUData, ThreePhaseSource, Time, TimeSyncAttack, inject  # noqa: E402
from pmukit.detect import HInfDetector, KalmanDetector, _chi2_quantile  # noqa: E402
from test_attacks import config  # noqa: E402

NOISE = 1e-3 / math.sqrt(2)  # 0.1 % TVE
STD = (NOISE, 5e-4, 1e-3, NOISE)


def recording(seconds=20.0, seed=0, rate=50):
    cfg = config()
    src = ThreePhaseSource(freq=lambda t: 50 + 0.02 * math.sin(2 * math.pi * 0.2 * t), noise=NOISE, seed=seed)
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(int(seconds * rate)):
        t = 1000 + k / rate
        pmus = src(t, cfg)
        pmus[0].freq += rng.normal(0, STD[1])
        pmus[0].rocof += rng.normal(0, STD[2])
        frames.append(DataFrame(7, pmus, Time.from_seconds(t, cfg.time_base)))
    return cfg, frames


@pytest.fixture(params=[KalmanDetector, HInfDetector])
def detector(request):
    cfg, _ = recording(1)
    return request.param(cfg, meas_std=STD)


def test_chi2_quantile():
    assert _chi2_quantile(0.99, 40) == pytest.approx(63.69, rel=0.01)
    assert _chi2_quantile(0.5, 100) == pytest.approx(99.33, rel=0.01)


def test_no_alarm_on_clean_data(detector):
    _, frames = recording(seed=1)
    detector.calibrate(recording(seed=2)[1], false_alarm=0.01)
    alarms = [s.alarm for s in detector.run(frames)][50:]
    assert np.mean(alarms) < 0.05


def test_alarm_on_frequency_bias(detector):
    cfg, frames = recording(seed=3)
    detector.calibrate(recording(seed=4)[1], false_alarm=0.01)
    attacked = [r.frame for r in inject(frames, cfg, [FalseData("freq", bias=0.05, start=10)])]
    alarms = [s.alarm for s in detector.run(attacked)]
    assert np.mean(alarms[50:495]) < 0.05
    assert np.mean(alarms[500:]) > 0.9


def test_alarm_on_clock_offset(detector):
    cfg, frames = recording(seed=5)
    detector.calibrate(recording(seed=6)[1], false_alarm=0.01)
    attacked = [r.frame for r in inject(frames, cfg, [TimeSyncAttack(offset=100e-6, start=10)])]
    assert any(s.alarm for s in detector.run(attacked)[500:550])


def test_angle_residual_wraps(detector):
    """A phasor turning through +-180 degrees at 1 Hz off nominal gives small residuals, not 2 pi jumps."""
    cfg = config()
    detector.config = cfg
    frames = []
    for k in range(200):
        t = k / 50
        frames.append(DataFrame(7, [PMUData([cmath.rect(1.0, 2 * math.pi * 1.0 * t)] * 4, 51.0, 0.0)],
                                Time.from_seconds(1000 + t, cfg.time_base)))
    residuals = [s.residual for s in detector.run(frames)[20:]]
    assert max(abs(r[0]) for r in residuals) < 0.01


def test_missing_frames_do_not_alarm(detector):
    _, frames = recording(seed=7)
    detector.calibrate(recording(seed=8)[1], false_alarm=0.01)
    holed = [None if 300 <= k < 305 else f for k, f in enumerate(frames)]
    alarms = [s.alarm for s in detector.run(holed)]
    assert np.mean(alarms[50:]) < 0.05 and np.mean(alarms[305:340]) < 0.2


def test_hinf_gamma_is_feasible():
    cfg, _ = recording(1)
    det = HInfDetector(cfg, meas_std=STD)
    assert det._riccati_ok(1 / det.gamma ** 2)
    assert not det._riccati_ok(1 / (0.5 * det.gamma / 1.2) ** 2)
