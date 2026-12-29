"""Stream C37.118.2 frames over TCP: a simulated PMU (server) and a PDC client.

A PMU server answers the PDC's commands (send configuration, send header, start and stop data) and
sends one data frame per reporting period, time-stamped on the multiples of 1 / DATA_RATE, as a real
PMU does. The values come from a *source*: any callable ``source(t, config) -> list[PMUData]``,
such as `ThreePhaseSource`, or recorded frames wrapped in `Replay`.
"""
from __future__ import annotations

import cmath
import math
import random
import select
import socket
import threading
import time
from collections.abc import Callable, Iterable, Iterator

from .frames import (Command, CommandFrame, ConfigFrame, DataFrame, FrameBuffer, FrameError, FrameType, HeaderFrame,
                     PMUConfig, PMUData, Time, decode, encode, peek)

Source = Callable[[float, ConfigFrame], list[PMUData]]
DEFAULT_PORT = 4712


def _rate(config: ConfigFrame) -> float:
    """Frames per second: DATA_RATE > 0 is frames per second, < 0 is seconds per frame."""
    if config.data_rate == 0:
        raise ValueError("DATA_RATE must not be zero")
    return config.data_rate if config.data_rate > 0 else -1 / config.data_rate


class ThreePhaseSource:
    """Balanced three-phase voltage and current phasors at a given frequency.

    ``freq`` is a constant in Hz or a function of time ``f(t)``, so events are easy to script, for example a
    frequency dip: ``lambda t: 50 - 0.2 * (t > t_event)``. The phase angles advance with the frequency
    deviation from nominal, as a PMU reports them, and ROCOF is the derivative of ``freq``. Phasors are given
    in the order of the configuration: voltages and currents take phases A, B, C in turn, as RMS values.
    """

    def __init__(self, voltage: float = 230e3 / math.sqrt(3), current: float = 1000.0, freq=50.0,
                 power_factor_angle: float = -0.3, noise: float = 0.0, seed: int | None = None):
        self.voltage, self.current, self.power_factor_angle, self.noise = voltage, current, power_factor_angle, noise
        self._freq = freq if callable(freq) else (lambda t, f=float(freq): f)
        self._theta: float | None = None  # angle of the A phase, integrated from the frequency deviation
        self._last_t: float | None = None
        self._last_f = 0.0
        self._rng = random.Random(seed)

    def freq(self, t: float) -> float:
        return self._freq(t)

    def rocof(self, t: float, h: float = 1e-3) -> float:
        return (self._freq(t + h / 2) - self._freq(t - h / 2)) / h

    def __call__(self, t: float, config: ConfigFrame) -> list[PMUData]:
        f = self._freq(t)
        fnom = config.pmus[0].nominal_freq if config.pmus else 50
        if self._theta is None:
            self._theta = 2 * math.pi * (f - fnom) * (t % 1.0)  # start anywhere; only the advance matters
        else:
            dt = t - self._last_t
            self._theta += math.pi * (f + self._last_f - 2 * fnom) * dt  # trapezoidal integration
            self._theta = math.remainder(self._theta, 2 * math.pi)
        self._last_t, self._last_f = t, f
        return [self._pmu(p, f, self.rocof(t)) for p in config.pmus]

    def _pmu(self, p: PMUConfig, f: float, rocof: float) -> PMUData:
        phasors, count = [], {"V": 0, "I": 0}
        for unit in p.phasor_units:
            kind = unit.kind.upper()
            shift = -2 * math.pi / 3 * (count[kind] % 3)
            count[kind] += 1
            mag = self.voltage if kind == "V" else self.current
            angle = self._theta + shift + (self.power_factor_angle if kind == "I" else 0.0)
            if self.noise:
                mag *= 1 + self._rng.gauss(0, self.noise)
                angle += self._rng.gauss(0, self.noise)
            phasors.append(cmath.rect(mag, angle))
        return PMUData(phasors, f, rocof, [0.0] * len(p.analog_names), [0] * len(p.digital_names))


class Replay:
    """Replay recorded values: an iterable of `DataFrame` or of ``list[PMUData]``, one item per reporting period.

    The time stamps are replaced by the server's. With ``loop=True`` the recording starts again at its end;
    otherwise the server stops sending data when it runs out.
    """

    def __init__(self, frames: Iterable, loop: bool = False):
        self._items = [f.pmus if isinstance(f, DataFrame) else list(f) for f in frames]
        if not self._items:
            raise ValueError("nothing to replay")
        self.loop, self._i = loop, 0

    def __call__(self, t: float, config: ConfigFrame) -> list[PMUData]:
        if self._i >= len(self._items):
            if not self.loop:
                raise StopIteration
            self._i = 0
        item = self._items[self._i]
        self._i += 1
        return item


class PMUServer:
    """A simulated PMU that serves one configuration to any number of PDCs over TCP.

    Use it as a context manager to run it in a background thread::

        with PMUServer(config, ThreePhaseSource(freq=49.98), port=4712) as pmu:
            ...  # PDCs connect to pmu.address

    or call `serve_forever()` to run it in the current thread. Data are computed once per reporting period
    and sent to every PDC that has turned the data stream on. The commands' IDCODE is not checked.
    """

    def __init__(self, config: ConfigFrame, source: Source | None = None, host: str = "127.0.0.1",
                 port: int = DEFAULT_PORT, header: str = "", clock: Callable[[], float] = time.time):
        self.config, self.source = config, source or ThreePhaseSource()
        self.header = header or f"pmukit simulated PMU, IDCODE {config.idcode}"
        self.clock, self.period = clock, 1 / _rate(config)
        self.frames_sent = 0
        self._sock = socket.create_server((host, port))
        self._sock.settimeout(0.1)
        self._clients: dict[socket.socket, bool] = {}  # socket -> data stream on
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def address(self) -> tuple[str, int]:
        return self._sock.getsockname()[:2]

    # -- running
    def start(self) -> "PMUServer":
        for target in (self._accept_loop, self._data_loop):
            t = threading.Thread(target=target, daemon=True)
            t.start()
            self._threads.append(t)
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
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(timeout=2)
        with self._lock:
            for c in self._clients:
                c.close()
            self._clients.clear()
        self._sock.close()

    def __enter__(self) -> "PMUServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- connections and commands
    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                return
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._lock:
                self._clients[conn] = False
            t = threading.Thread(target=self._client_loop, args=(conn,), daemon=True)
            t.start()

    def _client_loop(self, conn: socket.socket) -> None:
        buf = FrameBuffer()
        try:
            while not self._stop.is_set():
                ready, _, _ = select.select([conn], [], [], 0.1)
                if not ready:
                    continue
                chunk = conn.recv(4096)
                if not chunk:
                    break
                for raw in buf.feed(chunk):
                    if peek(raw)[0] == FrameType.COMMAND:
                        self._command(conn, decode(raw))
        except (OSError, FrameError):
            pass
        finally:
            with self._lock:
                self._clients.pop(conn, None)
            conn.close()

    def _command(self, conn: socket.socket, cmd: CommandFrame) -> None:
        now = Time.from_seconds(self.clock(), self.config.time_base)
        if cmd.command == Command.TURN_ON:
            with self._lock:
                self._clients[conn] = True
        elif cmd.command == Command.TURN_OFF:
            with self._lock:
                self._clients[conn] = False
        elif cmd.command in (Command.SEND_CFG1, Command.SEND_CFG2):
            self.config.time = now
            self.config.cfg_type = 1 if cmd.command == Command.SEND_CFG1 else 2
            self._send(conn, encode(self.config))
        elif cmd.command == Command.SEND_HEADER:
            self._send(conn, encode(HeaderFrame(self.config.idcode, self.header, now, self.config.version)))
        # CFG-3 and extended commands are ignored, as the standard allows for unsupported commands

    def _send(self, conn: socket.socket, data: bytes) -> bool:
        try:
            conn.sendall(data)
            return True
        except OSError:
            with self._lock:
                self._clients.pop(conn, None)
            return False

    # -- data
    def _data_loop(self) -> None:
        k = math.floor(self.clock() / self.period) + 1  # next reporting instant
        while not self._stop.is_set():
            t = k * self.period
            delay = t - self.clock()
            if delay > 0 and self._stop.wait(delay):
                return
            with self._lock:
                listeners = [c for c, on in self._clients.items() if on]
            if listeners:
                try:
                    pmus = self.source(t, self.config)
                except StopIteration:  # a Replay that has run out
                    return
                raw = encode(DataFrame(self.config.idcode, pmus, Time.from_seconds(t, self.config.time_base),
                                       self.config.version), self.config)
                for c in listeners:
                    self._send(c, raw)
                self.frames_sent += 1
            k = max(k + 1, math.floor(self.clock() / self.period) + 1)  # skip instants missed while late


class PDCClient:
    """Connect to a PMU or PDC over TCP, read its configuration and receive its data frames::

        with PDCClient("127.0.0.1", 4712) as pdc:
            print(pdc.config.pmus[0].station)
            for frame in pdc.frames(count=50):
                print(frame.time.seconds(pdc.config.time_base), frame.pmus[0].freq)
    """

    def __init__(self, host: str, port: int = DEFAULT_PORT, idcode: int = 1, timeout: float = 5.0,
                 version: int = 2):
        self.idcode, self.timeout, self.version = idcode, timeout, version
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._buf = FrameBuffer()
        self._pending: list[bytes] = []
        self.config: ConfigFrame | None = None

    def send_command(self, command: int) -> None:
        cmd = CommandFrame(self.idcode, command, time=Time.from_seconds(time.time(), 1_000_000), version=self.version)
        self._sock.sendall(encode(cmd))

    def _next_raw(self) -> bytes:
        while not self._pending:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise ConnectionError("the PMU closed the connection")
            self._pending.extend(self._buf.feed(chunk))
        return self._pending.pop(0)

    def _wait_for(self, types: tuple[FrameType, ...]) -> bytes:
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            raw = self._next_raw()
            if peek(raw)[0] in types:
                return raw
        raise TimeoutError(f"no {', '.join(t.name for t in types)} frame within {self.timeout} s")

    def get_config(self, cfg: int = 2) -> ConfigFrame:
        self.send_command(Command.SEND_CFG1 if cfg == 1 else Command.SEND_CFG2)
        self.config = decode(self._wait_for((FrameType.CFG1, FrameType.CFG2)))
        return self.config

    def get_header(self) -> str:
        self.send_command(Command.SEND_HEADER)
        return decode(self._wait_for((FrameType.HEADER,))).text

    def start(self) -> None:
        if self.config is None:
            self.get_config()
        self.send_command(Command.TURN_ON)

    def stop(self) -> None:
        self.send_command(Command.TURN_OFF)

    def frames(self, count: int | None = None) -> Iterator[DataFrame]:
        """Turn the data stream on and yield decoded data frames. A new configuration frame replaces the old one."""
        self.start()
        n = 0
        while count is None or n < count:
            raw = self._next_raw()
            kind = peek(raw)[0]
            if kind == FrameType.DATA:
                yield decode(raw, self.config)
                n += 1
            elif kind in (FrameType.CFG1, FrameType.CFG2):
                self.config = decode(raw)

    def close(self) -> None:
        try:
            self.stop()
        except OSError:
            pass
        self._sock.close()

    def __enter__(self) -> "PDCClient":
        self.get_config()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
