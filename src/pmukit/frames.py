"""Encode and decode IEEE C37.118.2 frames: data, header, CFG-1, CFG-2 and command.

Values are kept in engineering units: phasors as complex volts or amperes, frequency in Hz,
ROCOF in Hz/s. Integer formats are scaled with the factors in the configuration frame.
"""
from __future__ import annotations

import cmath
import math
import struct
from dataclasses import dataclass, field
from enum import IntEnum

from .crc import crc_ccitt

SYNC_BYTE = 0xAA
HEADER_SIZE = 14  # SYNC, FRAMESIZE, IDCODE, SOC, FRACSEC


class FrameError(ValueError):
    """A frame that cannot be decoded: wrong sync, size, checksum or content."""


class FrameType(IntEnum):
    DATA = 0
    HEADER = 1
    CFG1 = 2
    CFG2 = 3
    COMMAND = 4
    CFG3 = 5


class Command(IntEnum):
    TURN_OFF = 1
    TURN_ON = 2
    SEND_HEADER = 3
    SEND_CFG1 = 4
    SEND_CFG2 = 5
    SEND_CFG3 = 6
    EXTENDED = 8


@dataclass
class Time:
    """SOC (seconds since 1970, UTC) and FRACSEC: fraction of a second plus the time quality byte."""

    soc: int = 0
    fraction: int = 0  # 24 bits, in units of 1 / TIME_BASE
    quality: int = 0  # 8 bits: leap second flags and time quality code

    def fracsec(self) -> int:
        return (self.quality << 24) | self.fraction

    @classmethod
    def from_fracsec(cls, soc: int, fracsec: int) -> "Time":
        return cls(soc, fracsec & 0xFFFFFF, fracsec >> 24)

    def seconds(self, time_base: int) -> float:
        return self.soc + self.fraction / time_base

    @classmethod
    def from_seconds(cls, t: float, time_base: int, quality: int = 0) -> "Time":
        soc = math.floor(t)
        fraction = round((t - soc) * time_base)
        if fraction >= time_base:  # rounding up to the next second
            soc, fraction = soc + 1, 0
        return cls(soc, fraction, quality)


@dataclass
class PhasorUnit:
    kind: str = "V"  # "V" or "I"
    scale: float = 1e-5  # volts or amperes per bit, used only for integer phasors

    def encode(self) -> int:
        factor = round(self.scale * 1e5)
        if not 0 <= factor < 1 << 24:
            raise ValueError(f"phasor scale {self.scale} does not fit in 24 bits of 1e-5 units")
        return ({"V": 0, "I": 1}[self.kind.upper()] << 24) | factor

    @classmethod
    def decode(cls, word: int) -> "PhasorUnit":
        kind = {0: "V", 1: "I"}.get(word >> 24)
        if kind is None:
            raise FrameError(f"unknown phasor unit type {word >> 24}")
        return cls(kind, (word & 0xFFFFFF) * 1e-5)


@dataclass
class AnalogUnit:
    kind: int = 0  # 0 single point-on-wave, 1 rms, 2 peak
    scale: int = 1  # signed 24-bit user-defined scale

    def encode(self) -> int:
        if not -(1 << 23) <= self.scale < 1 << 23:
            raise ValueError("analog scale does not fit in 24 bits")
        return (self.kind << 24) | (self.scale & 0xFFFFFF)

    @classmethod
    def decode(cls, word: int) -> "AnalogUnit":
        scale = word & 0xFFFFFF
        return cls(word >> 24, scale - (1 << 24) if scale & 0x800000 else scale)


@dataclass
class PMUConfig:
    """One PMU block of a configuration frame."""

    station: str
    idcode: int
    phasor_names: list[str] = field(default_factory=list)
    phasor_units: list[PhasorUnit] = field(default_factory=list)
    analog_names: list[str] = field(default_factory=list)
    analog_units: list[AnalogUnit] = field(default_factory=list)
    digital_names: list[list[str]] = field(default_factory=list)  # 16 names per status word
    digital_units: list[tuple[int, int]] = field(default_factory=list)  # (normal status mask, valid inputs mask)
    nominal_freq: int = 50
    cfgcnt: int = 0
    polar: bool = True
    phasor_float: bool = True
    analog_float: bool = True
    freq_float: bool = True

    def __post_init__(self):
        if len(self.phasor_units) != len(self.phasor_names):
            raise ValueError("one phasor unit per phasor name")
        if len(self.analog_units) != len(self.analog_names):
            raise ValueError("one analog unit per analog name")
        if len(self.digital_units) != len(self.digital_names) or any(len(w) != 16 for w in self.digital_names):
            raise ValueError("each digital word needs 16 names and one (mask, mask) unit")
        if self.nominal_freq not in (50, 60):
            raise ValueError("nominal frequency must be 50 or 60 Hz")

    @property
    def format_word(self) -> int:
        return self.freq_float << 3 | self.analog_float << 2 | self.phasor_float << 1 | self.polar

    @property
    def data_size(self) -> int:
        """Bytes this PMU takes in a data frame."""
        return (2 + len(self.phasor_names) * (8 if self.phasor_float else 4) + 2 * (4 if self.freq_float else 2)
                + len(self.analog_names) * (4 if self.analog_float else 2) + 2 * len(self.digital_names))


@dataclass
class ConfigFrame:
    idcode: int
    pmus: list[PMUConfig]
    data_rate: int = 50  # frames per second; negative = seconds per frame
    time_base: int = 1_000_000
    time: Time = field(default_factory=Time)
    cfg_type: int = 2  # 1 or 2: both have the same layout
    version: int = 2  # 1 = C37.118-2005, 2 = C37.118.2-2011

    @property
    def frame_type(self) -> FrameType:
        return FrameType.CFG1 if self.cfg_type == 1 else FrameType.CFG2


@dataclass
class PMUData:
    phasors: list[complex] = field(default_factory=list)
    freq: float = 50.0  # Hz
    rocof: float = 0.0  # Hz/s
    analogs: list[float] = field(default_factory=list)
    digitals: list[int] = field(default_factory=list)
    stat: int = 0


@dataclass
class DataFrame:
    idcode: int
    pmus: list[PMUData]
    time: Time = field(default_factory=Time)
    version: int = 2
    frame_type = FrameType.DATA


@dataclass
class CommandFrame:
    idcode: int
    command: int
    extended: bytes = b""
    time: Time = field(default_factory=Time)
    version: int = 2
    frame_type = FrameType.COMMAND


@dataclass
class HeaderFrame:
    idcode: int
    text: str
    time: Time = field(default_factory=Time)
    version: int = 2
    frame_type = FrameType.HEADER


# ---------------------------------------------------------------- encoding

def _name(text: str) -> bytes:
    raw = text.encode("ascii")
    if len(raw) > 16:
        raise ValueError(f"name longer than 16 characters: {text!r}")
    return raw.ljust(16)


def _wrap(frame_type: int, version: int, idcode: int, time: Time, body: bytes) -> bytes:
    size = HEADER_SIZE + len(body) + 2
    if size > 0xFFFF:
        raise ValueError("frame larger than 65535 bytes")
    head = struct.pack(">BBHHII", SYNC_BYTE, (frame_type << 4) | version, size, idcode, time.soc, time.fracsec())
    data = head + body
    return data + struct.pack(">H", crc_ccitt(data))


def _encode_config(f: ConfigFrame) -> bytes:
    body = struct.pack(">IH", f.time_base & 0xFFFFFF, len(f.pmus))
    for p in f.pmus:
        names = p.phasor_names + p.analog_names + [n for word in p.digital_names for n in word]
        body += _name(p.station) + struct.pack(">HHHHH", p.idcode, p.format_word, len(p.phasor_names),
                                               len(p.analog_names), len(p.digital_names))
        body += b"".join(_name(n) for n in names)
        body += b"".join(struct.pack(">I", u.encode()) for u in p.phasor_units)
        body += b"".join(struct.pack(">I", u.encode()) for u in p.analog_units)
        body += b"".join(struct.pack(">HH", *u) for u in p.digital_units)
        body += struct.pack(">HH", 1 if p.nominal_freq == 50 else 0, p.cfgcnt)
    body += struct.pack(">h", f.data_rate)
    return _wrap(f.frame_type, f.version, f.idcode, f.time, body)


def _int16(x: float, what: str, unsigned: bool = False) -> int:
    v = round(x)
    lo, hi = (0, 0xFFFF) if unsigned else (-0x8000, 0x7FFF)
    if not lo <= v <= hi:
        raise ValueError(f"{what} = {x} does not fit in a 16-bit {'unsigned' if unsigned else 'signed'} integer")
    return v


def _encode_pmu_data(c: PMUConfig, d: PMUData) -> bytes:
    if (len(d.phasors), len(d.analogs), len(d.digitals)) != (len(c.phasor_names), len(c.analog_names), len(c.digital_names)):
        raise ValueError(f"data for {c.station!r} does not match its configuration")
    out = struct.pack(">H", d.stat)
    for z, unit in zip(d.phasors, c.phasor_units):
        if c.phasor_float:
            out += struct.pack(">ff", abs(z), cmath.phase(z)) if c.polar else struct.pack(">ff", z.real, z.imag)
        elif c.polar:
            out += struct.pack(">Hh", _int16(abs(z) / unit.scale, "magnitude", True), _int16(cmath.phase(z) * 1e4, "angle"))
        else:
            out += struct.pack(">hh", _int16(z.real / unit.scale, "real part"), _int16(z.imag / unit.scale, "imaginary part"))
    if c.freq_float:
        out += struct.pack(">ff", d.freq, d.rocof)
    else:
        out += struct.pack(">hh", _int16((d.freq - c.nominal_freq) * 1000, "frequency deviation [mHz]"),
                           _int16(d.rocof * 100, "ROCOF x 100"))
    for a in d.analogs:
        out += struct.pack(">f", a) if c.analog_float else struct.pack(">h", _int16(a, "analog"))
    return out + b"".join(struct.pack(">H", w) for w in d.digitals)


def encode(frame, config: ConfigFrame | None = None) -> bytes:
    """Encode a frame object to bytes. Data frames need the configuration frame that describes them."""
    if isinstance(frame, ConfigFrame):
        return _encode_config(frame)
    if isinstance(frame, DataFrame):
        if config is None:
            raise ValueError("a data frame needs its configuration frame")
        if len(frame.pmus) != len(config.pmus):
            raise ValueError("number of PMU blocks differs from the configuration")
        body = b"".join(_encode_pmu_data(c, d) for c, d in zip(config.pmus, frame.pmus))
        return _wrap(FrameType.DATA, frame.version, frame.idcode, frame.time, body)
    if isinstance(frame, CommandFrame):
        return _wrap(FrameType.COMMAND, frame.version, frame.idcode, frame.time, struct.pack(">H", frame.command) + frame.extended)
    if isinstance(frame, HeaderFrame):
        return _wrap(FrameType.HEADER, frame.version, frame.idcode, frame.time, frame.text.encode("ascii"))
    raise TypeError(f"cannot encode {type(frame).__name__}")


# ---------------------------------------------------------------- decoding

def peek(data: bytes) -> tuple[FrameType, int, int]:
    """Frame type, version and declared size from the first 4 bytes."""
    if len(data) < 4 or data[0] != SYNC_BYTE:
        raise FrameError("frame does not start with the sync byte 0xAA")
    kind = (data[1] >> 4) & 0x7
    try:
        frame_type = FrameType(kind)
    except ValueError:
        raise FrameError(f"unknown frame type {kind}") from None
    return frame_type, data[1] & 0xF, struct.unpack_from(">H", data, 2)[0]


class _Reader:
    def __init__(self, data: bytes, start: int, end: int):
        self.data, self.pos, self.end = data, start, end

    def take(self, fmt: str):
        size = struct.calcsize(fmt)
        if self.pos + size > self.end:
            raise FrameError("frame body is shorter than its content requires")
        values = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return values

    def name(self) -> str:
        return self.take(">16s")[0].decode("ascii", errors="replace").rstrip(" \x00")


def _decode_config(r: _Reader, idcode, time, version, frame_type) -> ConfigFrame:
    time_base, num_pmu = r.take(">IH")
    pmus = []
    for _ in range(num_pmu):
        station = r.name()
        pid, fmt, nph, nan, ndg = r.take(">HHHHH")
        names = [r.name() for _ in range(nph + nan + 16 * ndg)]
        ph_units = [PhasorUnit.decode(w) for w in r.take(f">{nph}I")]
        an_units = [AnalogUnit.decode(w) for w in r.take(f">{nan}I")]
        dg = r.take(f">{2 * ndg}H")
        fnom, cfgcnt = r.take(">HH")
        pmus.append(PMUConfig(
            station, pid, names[:nph], ph_units, names[nph:nph + nan], an_units,
            [names[nph + nan + 16 * i: nph + nan + 16 * (i + 1)] for i in range(ndg)],
            [(dg[2 * i], dg[2 * i + 1]) for i in range(ndg)],
            50 if fnom & 1 else 60, cfgcnt,
            bool(fmt & 1), bool(fmt & 2), bool(fmt & 4), bool(fmt & 8)))
    (rate,) = r.take(">h")
    return ConfigFrame(idcode, pmus, rate, time_base & 0xFFFFFF, time, 1 if frame_type == FrameType.CFG1 else 2, version)


def _decode_pmu_data(r: _Reader, c: PMUConfig) -> PMUData:
    (stat,) = r.take(">H")
    phasors = []
    for unit in c.phasor_units:
        if c.phasor_float:
            a, b = r.take(">ff")
            phasors.append(cmath.rect(a, b) if c.polar else complex(a, b))
        elif c.polar:
            mag, ang = r.take(">Hh")
            phasors.append(cmath.rect(mag * unit.scale, ang * 1e-4))
        else:
            re, im = r.take(">hh")
            phasors.append(complex(re * unit.scale, im * unit.scale))
    if c.freq_float:
        freq, rocof = r.take(">ff")
    else:
        df, dr = r.take(">hh")
        freq, rocof = c.nominal_freq + df / 1000, dr / 100
    analogs = list(r.take(f">{len(c.analog_names)}{'f' if c.analog_float else 'h'}"))
    digitals = list(r.take(f">{len(c.digital_names)}H"))
    return PMUData(phasors, freq, rocof, [float(a) for a in analogs], digitals, stat)


def decode(data: bytes, config: ConfigFrame | None = None):
    """Decode one complete frame. Checks sync, size and checksum. Data frames need their configuration frame."""
    frame_type, version, size = peek(data)
    if size < HEADER_SIZE + 2 or len(data) < size:
        raise FrameError(f"frame declares {size} bytes but {len(data)} are available")
    if len(data) > size:
        raise FrameError(f"{len(data) - size} extra bytes after the frame; use FrameBuffer for streams")
    (chk,) = struct.unpack_from(">H", data, size - 2)
    if chk != crc_ccitt(data[: size - 2]):
        raise FrameError("checksum (CHK) does not match")
    _, _, _, idcode, soc, fracsec = struct.unpack_from(">BBHHII", data)
    time = Time.from_fracsec(soc, fracsec)
    r = _Reader(data, HEADER_SIZE, size - 2)

    if frame_type in (FrameType.CFG1, FrameType.CFG2):
        frame = _decode_config(r, idcode, time, version, frame_type)
    elif frame_type == FrameType.DATA:
        if config is None:
            raise FrameError("a data frame can only be decoded with its configuration frame")
        frame = DataFrame(idcode, [_decode_pmu_data(r, c) for c in config.pmus], time, version)
    elif frame_type == FrameType.COMMAND:
        (cmd,) = r.take(">H")
        frame = CommandFrame(idcode, cmd, data[r.pos: size - 2], time, version)
        r.pos = size - 2
    elif frame_type == FrameType.HEADER:
        frame = HeaderFrame(idcode, data[HEADER_SIZE: size - 2].decode("ascii", errors="replace"), time, version)
        r.pos = size - 2
    else:
        raise FrameError("CFG-3 frames are not supported yet")
    if r.pos != size - 2:
        raise FrameError(f"{size - 2 - r.pos} unexpected bytes at the end of the frame body")
    return frame


def _plausible(second_byte: int, size: int) -> bool:
    """A real frame has bit 7 clear, a known frame type, version 1-3 and a size of at least 16 bytes."""
    return (not second_byte & 0x80 and (second_byte >> 4) in FrameType._value2member_map_
            and 1 <= (second_byte & 0xF) <= 3 and size >= HEADER_SIZE + 2)


class FrameBuffer:
    """Split a byte stream (for example from TCP) into complete frames.

    Bytes before a sync byte, and frames with a bad checksum, are skipped and counted in `dropped`.
    """

    def __init__(self):
        self._buf = bytearray()
        self.dropped = 0

    def feed(self, chunk: bytes) -> list[bytes]:
        self._buf += chunk
        frames = []
        while True:
            start = self._buf.find(SYNC_BYTE)
            if start < 0:
                self.dropped += len(self._buf)
                self._buf.clear()
                return frames
            if start:
                self.dropped += start
                del self._buf[:start]
            if len(self._buf) < 4:
                return frames
            size = struct.unpack_from(">H", self._buf, 2)[0]
            if not _plausible(self._buf[1], size):  # not a real frame start: skip this byte
                self.dropped += 1
                del self._buf[:1]
                continue
            if len(self._buf) < size:
                return frames
            frame = bytes(self._buf[:size])
            if struct.unpack_from(">H", frame, size - 2)[0] == crc_ccitt(frame[:-2]):
                frames.append(frame)
                del self._buf[:size]
            else:  # false sync or corrupted frame: resynchronise one byte later
                self.dropped += 1
                del self._buf[:1]
