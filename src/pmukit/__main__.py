"""Command line: ``pmukit serve`` runs a simulated PMU, ``pmukit listen`` prints what a PMU sends, and
``pmukit attack`` runs a man-in-the-middle that attacks the stream between them."""
from __future__ import annotations

import argparse
import cmath
import datetime as dt
import math
import sys
import time

from .attacks import AttackProxy, Delay, Drop, FalseData, ReplayAttack, TimeSyncAttack
from .frames import ConfigFrame, PhasorUnit, PMUConfig
from .stream import DEFAULT_PORT, PDCClient, PMUServer, ThreePhaseSource


def demo_config(idcode: int, rate: int, fnom: int, station: str) -> ConfigFrame:
    """One PMU with three phase voltages and three phase currents, all floating point."""
    return ConfigFrame(idcode, [PMUConfig(station, idcode, ["VA", "VB", "VC", "IA", "IB", "IC"],
                                          [PhasorUnit("V")] * 3 + [PhasorUnit("I")] * 3, nominal_freq=fnom)],
                       data_rate=rate)


def serve(args) -> None:
    cfg = demo_config(args.idcode, args.rate, args.fnom, args.station)
    freq = args.freq if args.freq is not None else float(args.fnom)
    if args.step:
        at, size = args.step
        at += time.time()
        source = ThreePhaseSource(args.voltage, args.current, lambda t: freq + size * (t >= at), noise=args.noise)
    else:
        source = ThreePhaseSource(args.voltage, args.current, freq, noise=args.noise)
    server = PMUServer(cfg, source, args.host, args.port)
    host, port = server.address
    print(f"PMU {args.idcode} ({args.station}) on {host}:{port}, {args.rate} frames/s. Ctrl+C stops it.")
    server.serve_forever()


def listen(args) -> None:
    with PDCClient(args.host, args.port, idcode=args.idcode) as pdc:
        cfg = pdc.config
        for p in cfg.pmus:
            print(f"PMU {p.idcode} {p.station}: {', '.join(p.phasor_names)}, {cfg.data_rate} frames/s")
        print(f"{'time (UTC)':>15} {'freq (Hz)':>10} {'ROCOF':>8}  first phasor")
        for frame in pdc.frames(args.count):
            d = frame.pmus[0]
            z = d.phasors[0] if d.phasors else 0j
            stamp = dt.datetime.fromtimestamp(frame.time.seconds(cfg.time_base), dt.timezone.utc)
            print(f"{stamp:%H:%M:%S.%f}"[:-3].rjust(15) + f" {d.freq:10.4f} {d.rocof:8.3f}  "
                  f"{abs(z):12.1f} at {math.degrees(cmath.phase(z)):7.2f} deg")


def attack(args) -> None:
    attacks = []
    for target, size, start, duration in args.bias or []:
        attacks.append(FalseData(target, bias=float(size), start=float(start), duration=float(duration)))
    for start, duration in args.replay or []:
        attacks.append(ReplayAttack(start, duration, record=min(start, 5.0)))
    for offset, start, duration in args.time_shift or []:
        attacks.append(TimeSyncAttack(offset, start=start, duration=duration))
    for seconds, start, duration in args.delay or []:
        attacks.append(Delay(seconds, start, duration))
    for probability, start, duration in args.drop or []:
        attacks.append(Drop(probability, start, duration))
    if not attacks:
        sys.exit("pmukit attack: give at least one attack, for example --bias freq 0.5 10 5")
    proxy = AttackProxy((args.upstream, args.upstream_port), attacks, args.host, args.port)
    host, port = proxy.address
    print(f"Attacking {args.upstream}:{args.upstream_port} for PDCs on {host}:{port}. Times count from now.")
    for a in attacks:
        print(f"  {a.name:10} from {a.start:g} s for {a.duration:g} s")
    proxy.serve_forever()
    print("Frames attacked:", proxy.counts)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="pmukit", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run a simulated PMU over TCP")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=DEFAULT_PORT)
    s.add_argument("--idcode", type=int, default=7)
    s.add_argument("--station", default="pmukit PMU")
    s.add_argument("--rate", type=int, default=50, help="frames per second")
    s.add_argument("--fnom", type=int, default=50, choices=(50, 60), help="nominal frequency")
    s.add_argument("--freq", type=float, help="frequency in Hz (default: nominal)")
    s.add_argument("--step", type=float, nargs=2, metavar=("AT", "SIZE"),
                   help="frequency step of SIZE Hz, AT seconds after the start")
    s.add_argument("--voltage", type=float, default=230e3 / math.sqrt(3), help="phase voltage, V RMS")
    s.add_argument("--current", type=float, default=1000.0, help="phase current, A RMS")
    s.add_argument("--noise", type=float, default=0.0, help="relative noise on magnitudes and angles")
    s.set_defaults(func=serve)
    li = sub.add_parser("listen", help="connect to a PMU and print its data frames")
    li.add_argument("host")
    li.add_argument("--port", type=int, default=DEFAULT_PORT)
    li.add_argument("--idcode", type=int, default=1, help="IDCODE of this PDC in its commands")
    li.add_argument("--count", type=int, help="stop after this many frames")
    li.set_defaults(func=listen)
    at = sub.add_parser("attack", help="man-in-the-middle that attacks a PMU stream (START, DURATION in seconds)")
    at.add_argument("upstream", help="host of the PMU to attack")
    at.add_argument("--upstream-port", type=int, default=DEFAULT_PORT)
    at.add_argument("--host", default="127.0.0.1")
    at.add_argument("--port", type=int, default=4713, help="port where PDCs connect")
    at.add_argument("--bias", nargs=4, action="append", metavar=("TARGET", "SIZE", "START", "DURATION"),
                    help="false data: add SIZE to freq, rocof, magnitude or angle (phasor 0)")
    at.add_argument("--replay", nargs=2, type=float, action="append", metavar=("START", "DURATION"),
                    help="replay the data recorded just before START")
    at.add_argument("--time-shift", nargs=3, type=float, action="append", metavar=("SECONDS", "START", "DURATION"),
                    help="GPS spoofing: PMU clock ahead by SECONDS")
    at.add_argument("--delay", nargs=3, type=float, action="append", metavar=("SECONDS", "START", "DURATION"))
    at.add_argument("--drop", nargs=3, type=float, action="append", metavar=("PROBABILITY", "START", "DURATION"))
    at.set_defaults(func=attack)
    args = ap.parse_args(argv)
    try:
        args.func(args)
    except (ConnectionError, OSError) as e:
        sys.exit(f"pmukit: {e}")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
