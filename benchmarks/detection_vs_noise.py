"""Kalman and H-infinity detection of pmukit attacks against PMU measurement noise.

Writes detection_results.csv and detection_vs_noise.png next to this script. Takes about two minutes.
Needs: pip install "pmukit[detect]" matplotlib pandas
"""
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator

from pmukit import (ConfigFrame, DataFrame, FalseData, PhasorUnit, PMUConfig, ReplayAttack, ThreePhaseSource, Time,
                    TimeSyncAttack, inject)
from pmukit.detect import HInfDetector, KalmanDetector

HERE = Path(__file__).parent
RATE, SECONDS, START, DUR, RUNS = 50, 40.0, 20.0, 15.0, 20
TVE = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]  # total vector error; 1e-2 is the 1 % limit of IEEE C37.118.1
SETTLE, PERSIST = RATE, 10  # leave out the first second; a detection is 10 alarm frames in a row
cfg = ConfigFrame(7, [PMUConfig("PMU", 7, ["VA"], [PhasorUnit("V")])], data_rate=RATE)

ATTACKS = {
    "frequency bias +0.05 Hz": lambda: FalseData("freq", bias=0.05, start=START, duration=DUR),
    "magnitude bias +2 %": lambda: FalseData("magnitude", scale=1.02, start=START, duration=DUR),
    "angle ramp 1 deg/s": lambda: FalseData("angle", ramp=math.radians(1), start=START, duration=DUR),
    "clock offset 100 us": lambda: TimeSyncAttack(offset=100e-6, start=START, duration=DUR),
    "clock drift 1 us/s": lambda: TimeSyncAttack(drift=1e-6, start=START, duration=DUR),
    "replay of 7 s": lambda: ReplayAttack(start=START, duration=DUR, record=7.0),
}


def noise_std(tve):
    """Angle (rad), frequency (Hz), ROCOF (Hz/s) and relative magnitude noise for a given TVE."""
    s = tve / math.sqrt(2)  # equal relative magnitude and angle noise give this TVE
    return s, 0.005 * tve / 1e-2, 0.01 * tve / 1e-2, s


def record(tve, seed):
    a, fe, rfe, _ = noise_std(tve)
    src = ThreePhaseSource(freq=lambda t: 50 + 0.02 * math.sin(2 * math.pi * 0.2 * t), noise=a, seed=seed)
    rng = random.Random(seed + 10_000)
    frames = []
    for k in range(int(SECONDS * RATE)):
        t = 1000 + k / RATE
        pmus = src(t, cfg)
        pmus[0].freq += rng.gauss(0, fe)
        pmus[0].rocof += rng.gauss(0, rfe)
        frames.append(DataFrame(7, pmus, Time.from_seconds(t, cfg.time_base)))
    return frames


def first_persistent(alarm, start):
    run = 0
    for i in range(start, len(alarm)):
        run = run + 1 if alarm[i] else 0
        if run == PERSIST:
            return i - PERSIST + 1
    return None


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def benchmark():
    rows = []
    k0, k1 = int(START * RATE), int((START + DUR) * RATE)
    for tve in TVE:
        dets = {"Kalman": KalmanDetector(cfg, meas_std=noise_std(tve)),
                "H-infinity": HInfDetector(cfg, meas_std=noise_std(tve))}
        clean = [record(tve, seed) for seed in range(RUNS)]
        attacked = {name: [[r.frame for r in inject(record(tve, 100 + 37 * j + seed), cfg, [make()])]
                           for seed in range(RUNS)] for j, (name, make) in enumerate(ATTACKS.items())}
        for fname, det in dets.items():
            scores = np.concatenate([[s.score for s in det.run(f)][SETTLE:] for f in clean])
            thr = float(np.quantile(scores, 0.99))  # 1 % of attack-free frames alarm
            for name, runs in attacked.items():
                for frames in runs:
                    alarm = np.array([s.score for s in det.run(frames)]) > thr
                    j = first_persistent(alarm[:k1], k0)
                    rows.append(dict(tve_percent=tve * 100, filter=fname, attack=name, threshold=thr,
                                     frames_flagged=alarm[k0:k1].mean(),
                                     delay_s=np.nan if j is None else (j - k0) / RATE))
        print(f"TVE {tve * 100:g} % done")
    runs = pd.DataFrame(rows)
    g = runs.assign(within_1s=runs.delay_s <= 1.0).groupby(["attack", "filter", "tve_percent"])
    summary = g.agg(runs=("within_1s", "size"), detected_within_1s=("within_1s", "sum"),
                    frames_flagged=("frames_flagged", "mean"), frames_flagged_sd=("frames_flagged", "std"),
                    median_delay_s=("delay_s", "median")).reset_index()
    ci = [wilson(k, n) for k, n in zip(summary.detected_within_1s, summary.runs)]
    summary["within_1s_ci_low"], summary["within_1s_ci_high"] = zip(*ci)
    return summary


def plot(summary, path):
    order = list(ATTACKS)
    order = [order[i] for i in (0, 1, 2, 3, 5, 4)]
    style = {"Kalman": dict(color="#1f5fa8", marker="o"), "H-infinity": dict(color="#c4661f", marker="s")}
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.6), sharex=True, sharey=True, layout="constrained")
    for ax, att in zip(axes.flat, order):
        for f, st in style.items():
            d = summary[(summary.attack == att) & (summary["filter"] == f)].sort_values("tve_percent")
            x = d.tve_percent * (0.93 if f == "Kalman" else 1.07)
            share = d.detected_within_1s / d.runs
            ax.errorbar(x, share, yerr=[share - d.within_1s_ci_low, d.within_1s_ci_high - share],
                        lw=1.4, ms=4, capsize=2, **st)
            half = 2.093 * d.frames_flagged_sd / np.sqrt(d.runs)  # t(0.975, 19)
            ax.errorbar(x, d.frames_flagged, yerr=half, lw=1.0, ms=3, ls="--", mfc="white", capsize=1.5, **st)
        ax.set_title(att)
        ax.set_xscale("log")
        ax.set_ylim(-0.05, 1.05)
        ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1]))
        ax.xaxis.set_major_formatter(FixedFormatter(["0.01", "0.1", "1"]))
        ax.grid(axis="y", color="0.9", lw=0.6)
    for ax in axes[1]:
        ax.set_xlabel("Noise, TVE (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Share detected")
    handles = [Line2D([], [], lw=1.4, **style["Kalman"]), Line2D([], [], lw=1.4, **style["H-infinity"]),
               Line2D([], [], color="0.3", lw=1.4, marker="o", ms=4),
               Line2D([], [], color="0.3", lw=1.0, ls="--", marker="o", ms=3, mfc="white")]
    fig.legend(handles, ["Kalman", "H∞", "runs detected within 1 s (95 % CI)", "attack frames flagged (95 % CI)"],
               loc="outside lower center", ncols=2)
    fig.savefig(path, dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    summary = benchmark()
    summary.to_csv(HERE / "detection_results.csv", index=False, float_format="%.4g")
    plot(summary, HERE / "detection_vs_noise.png")
