import pytest

from pmukit import AnalogUnit, ConfigFrame, PhasorUnit, PMUConfig, Time


def make_pmu(idcode=7, polar=True, phasor_float=True, analog_float=True, freq_float=True, fnom=50):
    return PMUConfig(
        station=f"Station {idcode}", idcode=idcode,
        phasor_names=["VA", "VB", "VC", "IA"],
        phasor_units=[PhasorUnit("V", 0.1)] * 3 + [PhasorUnit("I", 0.01)],
        analog_names=["P", "Q"], analog_units=[AnalogUnit(0, 1), AnalogUnit(1, -5)],
        digital_names=[[f"BRK{i}" for i in range(16)]], digital_units=[(0x0000, 0xFFFF)],
        nominal_freq=fnom, cfgcnt=3, polar=polar, phasor_float=phasor_float,
        analog_float=analog_float, freq_float=freq_float)


@pytest.fixture
def make_config():
    def build(**kw):
        return ConfigFrame(idcode=7, pmus=[make_pmu(**kw)], data_rate=50, time_base=1_000_000,
                           time=Time(1_700_000_000, 250_000))
    return build
