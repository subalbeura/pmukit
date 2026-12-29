"""Cross-check with pyPMU (pip package `synchrophasor`), an independent implementation of the standard.

Integer formats must give identical bytes. Float formats are compared by value. pyPMU is only a test
dependency; the test is skipped when it is not installed.
"""
import cmath
import collections
import collections.abc

import pytest

pyframe = pytest.importorskip("synchrophasor.frame")
collections.Sequence = collections.abc.Sequence  # pyPMU still uses an alias removed in Python 3.10

from pmukit import DataFrame, PMUData, Time, decode, encode  # noqa: E402
from conftest import make_pmu  # noqa: E402
from pmukit import ConfigFrame  # noqa: E402

SOC, FRAC = 1_700_000_000, 480_000  # pyPMU keeps only 23 fraction bits, so stay below 2**23
PH_INT = [(2301, 3000), (2298, -17944), (2304, 23944), (12055, -2000)]  # polar: magnitude, angle x 1e4
RECT_INT = [(2190, 700), (-1500, -1700), (-700, 2200), (11800, -2400)]


def configs(polar, phasor_float):
    ours = ConfigFrame(7, [make_pmu(polar=polar, phasor_float=phasor_float, analog_float=False, freq_float=False)],
                       50, 1_000_000, Time(SOC, FRAC), version=1)
    p = ours.pmus[0]
    theirs = pyframe.ConfigFrame2(
        7, 1_000_000, 1, p.station, 7, (polar, phasor_float, False, False), 4, 2, 1,
        p.phasor_names + p.analog_names + p.digital_names[0],
        [(10000, "v")] * 3 + [(1000, "i")], [(1, "pow"), (-5, "rms")], [(0x0000, 0xFFFF)],
        50, 3, 50, soc=SOC, frasec=FRAC, version=1)
    return ours, theirs


@pytest.mark.parametrize("polar", [True, False])
def test_config_bytes_identical(polar):
    ours, theirs = configs(polar, False)
    assert encode(ours) == theirs.convert2bytes()


@pytest.mark.parametrize("polar", [True, False])
def test_integer_data_bytes_identical(polar):
    ours_cfg, theirs_cfg = configs(polar, False)
    raw = PH_INT if polar else RECT_INT
    scale = [0.1] * 3 + [0.01]
    phasors = [cmath.rect(m * s, a * 1e-4) for (m, a), s in zip(raw, scale)] if polar else \
              [complex(re * s, im * s) for (re, im), s in zip(raw, scale)]
    ours = DataFrame(7, [PMUData(phasors, 50.012, -0.15, [1500, -40], [0b1010])], Time(SOC, FRAC), version=1)
    theirs = pyframe.DataFrame(7, ("ok", True, "timestamp", False, False, False, 0, "<10", 0), raw, 12, -15,
                               [1500, -40], [0b1010], theirs_cfg, soc=SOC, frasec=FRAC)
    b = theirs.convert2bytes()
    assert encode(ours, ours_cfg) == b
    back = decode(b, ours_cfg).pmus[0]
    assert back.freq == pytest.approx(50.012) and back.rocof == pytest.approx(-0.15)


def test_float_phasors_decoded_by_value():
    ours_cfg, theirs_cfg = configs(True, True)
    raw = [(230.1, 0.3), (229.8, -1.7944), (230.4, 2.3944), (120.55, -0.2)]
    theirs = pyframe.DataFrame(7, ("ok", True, "timestamp", False, False, False, 0, "<10", 0), raw, 12, -15,
                               [1500, -40], [0b1010], theirs_cfg, soc=SOC, frasec=FRAC)
    back = decode(theirs.convert2bytes(), ours_cfg).pmus[0]
    for z, (m, a) in zip(back.phasors, raw):
        assert abs(z) == pytest.approx(m, rel=1e-6) and cmath.phase(z) == pytest.approx(a, abs=1e-6)
    ours = DataFrame(7, [back], Time(SOC, FRAC), version=1)
    parsed = pyframe.CommonFrame.convert2frame(encode(ours, ours_cfg), theirs_cfg)
    assert parsed.get_freq() == 12 and parsed.get_digital() == [0b1010]


def test_pypmu_pdc_reads_pmukit_server():
    """pyPMU's PDC client talks to a pmukit PMUServer (integer FREQ: see the README on pyPMU's float FREQ)."""
    from synchrophasor.pdc import Pdc

    from pmukit import PhasorUnit, PMUConfig, PMUServer, ThreePhaseSource

    cfg = ConfigFrame(7, [PMUConfig("Delft", 7, ["VA"], [PhasorUnit("V")], freq_float=False)], 50)
    with PMUServer(cfg, ThreePhaseSource(voltage=230e3, freq=49.95), port=0) as pmu:
        pdc = Pdc(pdc_id=7, pmu_ip=pmu.address[0], pmu_port=pmu.address[1])
        pdc.run()
        assert "pmukit simulated PMU" in str(pdc.get_header().get_header())
        assert pdc.get_config().get_station_name().strip() == "Delft"
        pdc.start()
        m = pdc.get().get_measurements()["measurements"][0]
        pdc.stop()
        pdc.quit()
    assert m["frequency"] == pytest.approx(49.95)
    assert m["phasors"][0][0] == pytest.approx(230e3, rel=1e-6)
