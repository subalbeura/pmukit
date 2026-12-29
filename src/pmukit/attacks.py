"""Cyberattacks on a synchrophasor stream, for testing detectors and building labelled datasets.

Each attack acts in a time window, ``start`` to ``start + duration`` seconds, counted from a reference time:
the first frame's time stamp for `inject`, the proxy's start for `AttackProxy`.

- `FalseData`: bias, scaling or a ramp on frequency, ROCOF, a phasor's magnitude or angle, or an analog value.
- `ReplayAttack`: records the stream just before the attack and plays it back with fresh time stamps.
- `TimeSyncAttack`: a GPS spoofing attack. The PMU's clock is off by ``offset + drift * (t - start)`` seconds,
  so every phase angle turns by ``-2 pi f_nom`` times that, and a drift shifts the reported frequency.
- `Delay`: holds frames back (a man-in-the-middle delay). It only acts on a live stream.
- `Drop`: drops frames (denial of service or packet loss).

`inject` applies attacks to recorded frames and labels every frame; `AttackProxy` is a man-in-the-middle
between a live PMU and its PDCs, and recomputes each frame's checksum, so the attacked frames are valid.
"""
from __future__ import annotations

import copy
import heapq
import itertools
import math
import random
import socket
import threading
import time
from dataclasses import dataclass, field

from .frames import ConfigFrame, DataFrame, FrameBuffer, FrameError, FrameType, PMUData, decode, encode, peek


class Attack:
    """Base class: active from ``start`` for ``duration`` seconds. Subclasses change frames in `apply`."""

    name = "attack"

    def __init__(self, start: float = 0.0, duration: float = math.inf):
        self.start, self.duration = start, duration

    def active(self, t: float) -> bool:
        return self.start <= t < self.start + self.duration

    def observe(self, t: float, frame: DataFrame, config: ConfigFrame) -> None:
        """See every frame before any attack changes it (used to record a replay)."""

    def apply(self, t: float, frame: DataFrame, config: ConfigFrame) -> DataFrame | None:
        return frame

    def delay(self, t: float) -> float:
        return 0.0

    def _pmus(self, frame: DataFrame, pmu: int | None) -> list[PMUData]:
        return frame.pmus if pmu is None else [frame.pmus[pmu]]


class FalseData(Attack):
    """False data injection: ``value * scale + bias + ramp * (t - start)`` on one quantity.

    ``target`` is "freq" (Hz), "rocof" (Hz/s), "magnitude" or "angle" (radians) of phasor number ``phasor``,
    or "analog" number ``analog``. ``pmu`` picks one PMU of the stream; ``None`` attacks all of them.
    """

    name = "false_data"
    TARGETS = ("freq", "rocof", "magnitude", "angle", "analog")

    def __init__(self, target: str = "freq", bias: float = 0.0, scale: float = 1.0, ramp: float = 0.0,
                 start: float = 0.0, duration: float = math.inf, phasor: int = 0, analog: int = 0,
                 pmu: int | None = None):
        if target not in self.TARGETS:
            raise ValueError(f"target must be one of {', '.join(self.TARGETS)}")
        super().__init__(start, duration)
        self.target, self.bias, self.scale, self.ramp = target, bias, scale, ramp
        self.phasor, self.analog, self.pmu = phasor, analog, pmu

    def _change(self, value: float, t: float) -> float:
        return value * self.scale + self.bias + self.ramp * (t - self.start)

    def apply(self, t, frame, config):
        for d in self._pmus(frame, self.pmu):
            if self.target == "freq":
                d.freq = self._change(d.freq, t)
            elif self.target == "rocof":
                d.rocof = self._change(d.rocof, t)
            elif self.target == "analog":
                d.analogs[self.analog] = self._change(d.analogs[self.analog], t)
            else:
                z = d.phasors[self.phasor]
                mag, ang = abs(z), math.atan2(z.imag, z.real)
                if self.target == "magnitude":
                    mag = self._change(mag, t)
                else:
                    ang = self._change(ang, t)
                d.phasors[self.phasor] = complex(mag * math.cos(ang), mag * math.sin(ang))
        return frame


class ReplayAttack(Attack):
    """Record ``record`` seconds of the stream before ``start``, then replay it in a loop with current time stamps."""

    name = "replay"

    def __init__(self, start: float = 0.0, duration: float = math.inf, record: float = 5.0):
        super().__init__(start, duration)
        self.record = record
        self._tape: list[list[PMUData]] = []
        self._i = 0

    def observe(self, t, frame, config):
        if self.start - self.record <= t < self.start:
            self._tape.append(copy.deepcopy(frame.pmus))

    def apply(self, t, frame, config):
        if self._tape:  # nothing recorded (the attack started with the stream): pass the frame through
            frame.pmus = copy.deepcopy(self._tape[self._i % len(self._tape)])
            self._i += 1
        return frame


class TimeSyncAttack(Attack):
    """GPS spoofing: the PMU's clock is ahead by ``offset + drift * (t - start)`` seconds.

    The PMU then samples the waveform early, so each phasor angle changes by ``-2 pi f_nom`` times the clock
    error, and with a drift (seconds per second) the frequency it reports is ``f_nom * drift`` lower. The time
    stamps stay on the reporting grid, which is what makes the attack hard to see.
    """

    name = "time_sync"

    def __init__(self, offset: float = 0.0, drift: float = 0.0, start: float = 0.0, duration: float = math.inf,
                 pmu: int | None = None):
        super().__init__(start, duration)
        self.offset, self.drift, self.pmu = offset, drift, pmu

    def apply(self, t, frame, config):
        error = self.offset + self.drift * (t - self.start)
        indices = range(len(frame.pmus)) if self.pmu is None else [self.pmu]
        for i in indices:
            fnom = config.pmus[i].nominal_freq
            turn = complex(math.cos(-2 * math.pi * fnom * error), math.sin(-2 * math.pi * fnom * error))
            d = frame.pmus[i]
            d.phasors = [z * turn for z in d.phasors]
            d.freq -= fnom * self.drift
        return frame


class Delay(Attack):
    """Hold frames back by ``seconds`` before they reach the PDC (live streams only)."""

    name = "delay"

    def __init__(self, seconds: float, start: float = 0.0, duration: float = math.inf):
        super().__init__(start, duration)
        self.seconds = seconds

    def delay(self, t):
        return self.seconds


class Drop(Attack):
    """Drop each frame with ``probability`` (1 drops them all)."""

    name = "drop"

    def __init__(self, probability: float = 1.0, start: float = 0.0, duration: float = math.inf,
                 seed: int | None = None):
        super().__init__(start, duration)
        self.probability, self._rng = probability, random.Random(seed)

    def apply(self, t, frame, config):
        return None if self._rng.random() < self.probability else frame


@dataclass
class Record:
    """One frame after the attacks: ``frame`` is None when it was dropped; ``attacks`` names those active."""

    time: float  # seconds from the reference time
    frame: DataFrame | None
    delay: float = 0.0
    attacks: list[str] = field(default_factory=list)

    @property
    def attacked(self) -> bool:
        return bool(self.attacks)


class Injector:
    """Apply attacks to frames one at a time, in time order."""

    def __init__(self, attacks: list[Attack], t0: float | None = None):
        self.attacks, self.t0 = list(attacks), t0

    def process(self, frame: DataFrame, config: ConfigFrame) -> Record:
        stamp = frame.time.seconds(config.time_base)
        if self.t0 is None:
            self.t0 = stamp
        t = stamp - self.t0
        for a in self.attacks:
            a.observe(t, frame, config)
        out: DataFrame | None = copy.deepcopy(frame)
        delay, names = 0.0, []
        for a in self.attacks:
            if a.active(t):
                names.append(a.name)
                delay += a.delay(t)
                out = a.apply(t, out, config)
                if out is None:
                    break
        return Record(t, out, delay, names)


def inject(frames, config: ConfigFrame, attacks: list[Attack], t0: float | None = None) -> list[Record]:
    """Apply attacks to recorded data frames, in order. Times count from ``t0`` (default: the first frame's)."""
    injector = Injector(attacks, t0)
    return [injector.process(f, config) for f in frames]


class AttackProxy:
    """Man-in-the-middle between a PMU (or PDC) at ``upstream`` and the PDCs that connect to this proxy.

    Commands pass to the PMU unchanged. Configuration frames pass unchanged and are used to decode data frames,
    which are attacked, re-encoded with a valid checksum, and sent on, after any `Delay`. Times count from the
    proxy's start (``start()`` or entering the ``with`` block). ``counts`` holds how many frames each attack hit.
    """

    def __init__(self, upstream: tuple[str, int], attacks: list[Attack], host: str = "127.0.0.1", port: int = 4713,
                 clock=time.time):
        self.upstream, self.attacks, self.clock = upstream, attacks, clock
        self.counts: dict[str, int] = {}
        self.t0: float | None = None
        self._sock = socket.create_server((host, port))
        self._sock.settimeout(0.1)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._conns: list[socket.socket] = []
        self._lock = threading.Lock()

    @property
    def address(self) -> tuple[str, int]:
        return self._sock.getsockname()[:2]

    def start(self) -> "AttackProxy":
        self.t0 = self.clock()
        self._spawn(self._accept_loop)
        return self

    def serve_forever(self) -> None:
        self.start()
        try:
            while not self._stop.wait(0.5):
                pass
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            for c in self._conns:
                try:
                    c.close()
                except OSError:
                    pass
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(timeout=2)
        self._sock.close()

    def __enter__(self) -> "AttackProxy":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _spawn(self, target, *args) -> None:
        t = threading.Thread(target=target, args=args, daemon=True)
        t.start()
        self._threads.append(t)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                pdc, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            try:
                pmu = socket.create_connection(self.upstream, timeout=5)
            except OSError:
                pdc.close()
                continue
            for s in (pdc, pmu):
                s.settimeout(0.2)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._lock:
                self._conns += [pdc, pmu]
            # each PDC gets its own copy of the attacks (a replay records its own tape)
            outbox: list = []
            cond = threading.Condition()
            self._spawn(self._forward_commands, pdc, pmu)
            self._spawn(self._attack_data, pmu, outbox, cond, Injector(copy.deepcopy(self.attacks), self.t0))
            self._spawn(self._send_loop, pdc, outbox, cond)

    def _recv(self, s: socket.socket) -> bytes | None:
        """Bytes from a socket; b"" on timeout, None when it is closed."""
        try:
            chunk = s.recv(65536)
        except TimeoutError:
            return b""
        except OSError:
            return None
        return chunk or None

    def _forward_commands(self, pdc: socket.socket, pmu: socket.socket) -> None:
        while not self._stop.is_set():
            chunk = self._recv(pdc)
            if chunk is None:
                break
            if chunk:
                try:
                    pmu.sendall(chunk)
                except OSError:
                    break
        for s in (pdc, pmu):
            try:
                s.close()
            except OSError:
                pass

    def _attack_data(self, pmu: socket.socket, outbox: list, cond: threading.Condition, injector: Injector) -> None:
        buf, config, seq = FrameBuffer(), None, itertools.count()
        while not self._stop.is_set():
            chunk = self._recv(pmu)
            if chunk is None:
                break
            for raw in buf.feed(chunk):
                kind, delay = peek(raw)[0], 0.0
                if kind in (FrameType.CFG1, FrameType.CFG2):
                    config = decode(raw)
                elif kind == FrameType.DATA and config is not None:
                    try:  # time windows count from the proxy's start, on the PMU's clock
                        rec = injector.process(decode(raw, config), config)
                    except FrameError:
                        rec = None
                    if rec is not None:
                        for name in rec.attacks:
                            self.counts[name] = self.counts.get(name, 0) + 1
                        if rec.frame is None:
                            continue
                        raw, delay = encode(rec.frame, config), rec.delay
                with cond:
                    heapq.heappush(outbox, (time.monotonic() + delay, next(seq), raw))
                    cond.notify()
        with cond:
            heapq.heappush(outbox, (time.monotonic(), next(seq), None))  # end of stream
            cond.notify()

    def _send_loop(self, pdc: socket.socket, outbox: list, cond: threading.Condition) -> None:
        while not self._stop.is_set():
            with cond:
                while not outbox or outbox[0][0] > time.monotonic():
                    wait = 0.2 if not outbox else min(0.2, outbox[0][0] - time.monotonic())
                    cond.wait(max(wait, 0.0))
                    if self._stop.is_set():
                        return
                _, _, raw = heapq.heappop(outbox)
            if raw is None:
                break
            try:
                pdc.sendall(raw)
            except OSError:
                break
        try:
            pdc.close()
        except OSError:
            pass
