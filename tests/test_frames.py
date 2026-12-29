import cmath
import itertools

import pytest

from pmukit import (Command, CommandFrame, ConfigFrame, DataFrame, FrameBuffer, FrameError, FrameType, HeaderFrame,
                    PMUData, Time, crc_ccitt, decode, encode, peek)
from conftest import make_pmu

FORMATS = list(itertools.product([True, False], repeat=4))  # polar, phasor_float, analog_float, freq_float


def sample_data(config, freq=50.012):
    pmus = [PMUData([cmath.rect(230.1, 0.3), cmath.rect(229.8, 0.3 - 2.0944), cmath.rect(230.4, 0.3 + 2.0944),
                     cmath.rect(120.55, -0.2)], freq, -0.15, [1500.0, -40.0], [0b1010], stat=0)
            for _ in config.pmus]
    return DataFrame(config.idcode, pmus, Time(1_700_000_000, 480_000))


def test_crc_reference_value():
    assert crc_ccitt(b"123456789") == 0x29B1  # CRC-16/CCITT-FALSE check value


@pytest.mark.parametrize("fmt", FORMATS)
def test_config_round_trip(make_config, fmt):
    cfg = make_config(polar=fmt[0], phasor_float=fmt[1], analog_float=fmt[2], freq_float=fmt[3])
    raw = encode(cfg)
    assert peek(raw) == (FrameType.CFG2, 2, len(raw))
    back = decode(raw)
    assert back.pmus[0].phasor_units[3].kind == "I"
    assert back.pmus[0].phasor_units[3].scale == pytest.approx(0.01)
    back.pmus[0].phasor_units = cfg.pmus[0].phasor_units  # scale is stored in 1e-5 steps
    assert back == cfg


@pytest.mark.parametrize("fmt", FORMATS)
def test_data_round_trip(make_config, fmt):
    cfg = make_config(polar=fmt[0], phasor_float=fmt[1], analog_float=fmt[2], freq_float=fmt[3])
    df = sample_data(cfg)
    raw = encode(df, cfg)
    assert len(raw) == 16 + cfg.pmus[0].data_size
    back = decode(raw, cfg).pmus[0]
    want = df.pmus[0]
    tol = 1e-4 if fmt[1] else 0.11  # integer phasors are quantised by their scale (0.1 V, 0.01 A)
    for z, w in zip(back.phasors, want.phasors):
        assert abs(z - w) < tol * max(1, abs(w)) if fmt[1] else abs(z - w) < 0.1
    assert back.freq == pytest.approx(want.freq, abs=1e-3)
    assert back.rocof == pytest.approx(want.rocof, abs=1e-2)
    assert back.analogs == pytest.approx(want.analogs, abs=0.5)
    assert back.digitals == want.digitals and back.stat == want.stat
    assert decode(raw, cfg).time == df.time


def test_several_pmus_in_one_stream():
    cfg = ConfigFrame(1, [make_pmu(11), make_pmu(12, polar=False, phasor_float=False, freq_float=False, fnom=60)])
    df = sample_data(cfg, freq=60.02)
    back = decode(encode(df, cfg), cfg)
    assert [p.freq for p in back.pmus] == pytest.approx([60.02, 60.02], abs=1e-3)
    assert decode(encode(cfg)).pmus[1].nominal_freq == 60


def test_command_and_header_frames():
    cmd = CommandFrame(7, Command.SEND_CFG2, time=Time(5, 6))
    assert decode(encode(cmd)) == cmd
    ext = CommandFrame(7, Command.EXTENDED, b"\x00\x01\x02\x03")
    assert decode(encode(ext)).extended == b"\x00\x01\x02\x03"
    hdr = HeaderFrame(7, "pmukit test PMU, 50 Hz")
    assert decode(encode(hdr)) == hdr


def test_cfg1_and_2005_version(make_config):
    cfg = make_config()
    cfg.cfg_type, cfg.version = 1, 1
    raw = encode(cfg)
    assert peek(raw)[:2] == (FrameType.CFG1, 1)
    assert decode(raw).cfg_type == 1


def test_corrupt_frames_are_rejected(make_config):
    raw = bytearray(encode(make_config()))
    with pytest.raises(FrameError, match="checksum"):
        raw[20] ^= 1
        decode(bytes(raw))
    with pytest.raises(FrameError, match="sync"):
        decode(b"\x00" + bytes(raw[1:]))
    with pytest.raises(FrameError, match="declares"):
        decode(bytes(raw[:-5]))
    cfg = make_config()
    with pytest.raises(FrameError, match="configuration"):
        decode(encode(sample_data(cfg), cfg))


def test_integer_overflow_is_an_error(make_config):
    cfg = make_config(phasor_float=False)
    df = sample_data(cfg)
    df.pmus[0].phasors[0] = 1e6
    with pytest.raises(ValueError, match="16-bit"):
        encode(df, cfg)


def test_time_conversion():
    t = Time.from_seconds(1_700_000_000.999_999_9, 1_000_000)
    assert (t.soc, t.fraction) == (1_700_000_001, 0)
    assert Time.from_seconds(10.25, 1_000_000).seconds(1_000_000) == 10.25
    assert Time.from_fracsec(0, 0x0F07A120).quality == 0x0F


def test_frame_buffer_splits_a_noisy_stream(make_config):
    cfg = make_config()
    frames = [encode(cfg)] + [encode(sample_data(cfg), cfg) for _ in range(3)]
    corrupt = bytearray(frames[2])
    corrupt[-1] ^= 0xFF
    stream = b"\x01\x02garbage\xaa" + frames[0] + frames[1] + bytes(corrupt) + frames[3]
    buf, out = FrameBuffer(), []
    for i in range(0, len(stream), 7):  # arrives in small TCP chunks
        out += buf.feed(stream[i:i + 7])
    assert out == [frames[0], frames[1], frames[3]]
    assert buf.dropped > 0


def test_frame_buffer_survives_random_noise(make_config):
    import random
    cfg = make_config()
    good = [encode(sample_data(cfg), cfg) for _ in range(20)]
    rng = random.Random(1)
    stream = b"".join(bytes(rng.randrange(256) for _ in range(rng.randrange(40))) + g for g in good)
    out = FrameBuffer().feed(stream)
    assert out[-19:] == good[-19:] and len(out) >= 19
