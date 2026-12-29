import cmath
import math
import socket
import time

import pytest

from pmukit import (Command, CommandFrame, ConfigFrame, DataFrame, FrameBuffer, FrameType, PDCClient, PhasorUnit,
                    PMUConfig, PMUData, PMUServer, Replay, ThreePhaseSource, decode, encode, peek)


def config(rate=100, fnom=50):
    pmu = PMUConfig("Delft 380 kV", 7, ["VA", "VB", "VC", "IA"], [PhasorUnit("V")] * 3 + [PhasorUnit("I")],
                    nominal_freq=fnom)
    return ConfigFrame(7, [pmu], data_rate=rate)


def angle_steps(frames):
    a = [cmath.phase(f.pmus[0].phasors[0]) for f in frames]
    return [math.remainder(y - x, 2 * math.pi) for x, y in zip(a, a[1:])]


def test_three_phase_source():
    cfg = config()
    src = ThreePhaseSource(voltage=1000, current=10, freq=50.5, power_factor_angle=-0.5)
    first, second = src(10.0, cfg)[0], src(10.01, cfg)[0]
    va, vb, vc, ia = first.phasors
    assert [abs(z) for z in first.phasors] == pytest.approx([1000, 1000, 1000, 10])
    assert cmath.phase(vb / va) == pytest.approx(-2 * math.pi / 3)
    assert cmath.phase(vc / va) == pytest.approx(2 * math.pi / 3)
    assert cmath.phase(ia / va) == pytest.approx(-0.5)
    assert first.freq == 50.5 and first.rocof == pytest.approx(0)
    # 0.5 Hz above nominal: the phasors turn by 2 pi 0.5 0.01 rad in 10 ms
    assert cmath.phase(second.phasors[0] / va) == pytest.approx(2 * math.pi * 0.5 * 0.01)


def test_frequency_ramp_gives_rocof():
    src = ThreePhaseSource(freq=lambda t: 50 - 0.1 * t)
    assert src(2.0, config())[0].rocof == pytest.approx(-0.1)


def test_server_and_client():
    cfg = config(rate=100)
    with PMUServer(cfg, ThreePhaseSource(freq=50.2), port=0, header="test PMU") as pmu:
        with PDCClient(*pmu.address) as pdc:
            assert pdc.config.pmus[0].station == "Delft 380 kV" and pdc.config.data_rate == 100
            assert pdc.get_header() == "test PMU"
            frames = list(pdc.frames(count=20))
    times = [f.time.seconds(cfg.time_base) for f in frames]
    # one frame per reporting period, time-stamped on the multiples of 10 ms
    assert all(abs(t * 100 - round(t * 100)) < 1e-6 for t in times)
    assert [round(b - a, 6) for a, b in zip(times, times[1:])] == [0.01] * 19
    assert frames[0].pmus[0].freq == pytest.approx(50.2)
    assert angle_steps(frames) == pytest.approx([2 * math.pi * 0.2 * 0.01] * 19, abs=1e-5)


def test_cfg1_request():
    with PMUServer(config(), port=0) as pmu:
        with PDCClient(*pmu.address) as pdc:
            assert pdc.get_config(cfg=1).cfg_type == 1


def test_each_pdc_turns_its_own_stream_on_and_off():
    with PMUServer(config(rate=100), port=0) as pmu:
        with PDCClient(*pmu.address) as a, PDCClient(*pmu.address) as b:
            assert len(list(a.frames(5))) == 5 and len(list(b.frames(5))) == 5
            a.stop()
            time.sleep(0.1)
            a._sock.settimeout(0.3)
            a._pending.clear()
            with pytest.raises((TimeoutError, socket.timeout)):  # nothing more after TURN_OFF (once drained)
                while True:
                    a._next_raw()
            assert len(list(b.frames(5))) == 5


def test_replay():
    recorded = [DataFrame(7, [PMUData([1, 2, 3, 4j], 50 + i / 100)]) for i in range(5)]
    with PMUServer(config(rate=100), Replay(recorded), port=0) as pmu:
        with PDCClient(*pmu.address) as pdc:
            freqs = [f.pmus[0].freq for f in pdc.frames(5)]
    assert freqs == pytest.approx([50.0, 50.01, 50.02, 50.03, 50.04])


def test_raw_socket_commands():
    """A bare socket speaking the protocol gets exactly what the standard prescribes."""
    with PMUServer(config(), port=0) as pmu:
        s = socket.create_connection(pmu.address, timeout=2)
        s.sendall(encode(CommandFrame(99, Command.SEND_CFG2)))
        buf, got = FrameBuffer(), []
        while not got:
            got = buf.feed(s.recv(4096))
        assert peek(got[0])[0] == FrameType.CFG2 and decode(got[0]).idcode == 7
        s.close()
