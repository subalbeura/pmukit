"""Model-based attack detectors for a PMU stream: a Kalman filter and an H-infinity filter.

Both track one PMU with a four-state model, frame by frame:

    x = [angle of a voltage phasor against nominal (rad), frequency deviation (Hz), ROCOF (Hz/s),
         its magnitude (per unit of the first frame)]

    angle(k+1) = angle(k) + 2 pi T df(k) + pi T^2 rocof(k)
    df(k+1)    = df(k) + T rocof(k)
    rocof and magnitude: random walks

with T = 1 / DATA_RATE, and measure all four states. A PMU reports angle, frequency and ROCOF separately,
so an attack that changes one without the others breaks the model, and the residuals grow. An attack that
changes them consistently (a slow clock drift, a replay that splices smoothly) does not, and no detector of
this kind can see it.

`KalmanDetector` scores each frame by its normalised innovation squared (NIS); `HInfDetector` by its residual
energy weighted by the inverse measurement covariance. Both average the score over ``window`` frames and alarm
above ``threshold``. Set the threshold with `calibrate` on attack-free frames for a chosen false-alarm rate.

Needs NumPy: ``pip install pmukit[detect]``.
"""
from __future__ import annotations

import cmath
import math
from collections import deque
from dataclasses import dataclass

try:
    import numpy as np
except ImportError as e:  # pragma: no cover
    raise ImportError("pmukit.detect needs NumPy: pip install pmukit[detect]") from e

from .frames import ConfigFrame, DataFrame


@dataclass
class Score:
    """One frame's result: ``score`` is the windowed statistic, ``residual`` the four residuals."""

    score: float
    alarm: bool
    residual: np.ndarray | None = None


def _chi2_quantile(p: float, dof: int) -> float:
    """Wilson-Hilferty approximation of the chi-square quantile (good to about 1 % for dof >= 10)."""
    # inverse of the standard normal CDF by bisection on math.erf
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    z = (lo + hi) / 2
    return dof * (1 - 2 / (9 * dof) + z * math.sqrt(2 / (9 * dof))) ** 3


class _PMUFilterDetector:
    """Shared model, measurement and scoring; subclasses supply the filter step."""

    def __init__(self, config: ConfigFrame, pmu: int = 0, phasor: int = 0,
                 meas_std: tuple[float, float, float, float] = (0.01, 0.005, 0.01, 0.01),
                 process_std: tuple[float, float, float, float] = (1e-5, 1e-4, 0.02, 1e-4),
                 window: int = 10, threshold: float | None = None):
        """``meas_std``: standard deviations of angle (rad), frequency (Hz), ROCOF (Hz/s) and magnitude (relative).
        ``process_std``: per-frame standard deviations of the process noise on the same four states."""
        self.config, self.pmu, self.phasor, self.window = config, pmu, phasor, window
        rate = config.data_rate if config.data_rate > 0 else -1 / config.data_rate
        T = 1 / rate
        self.T, self.fnom = T, config.pmus[pmu].nominal_freq
        self.F = np.array([[1, 2 * math.pi * T, math.pi * T * T, 0],
                           [0, 1, T, 0],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]], dtype=float)
        self.H = np.eye(4)
        self.R = np.diag(np.square(meas_std).astype(float))
        self.Q = np.diag(np.square(process_std).astype(float))
        self.Rinv = np.linalg.inv(self.R)
        self.threshold = threshold if threshold is not None else self.default_threshold()
        self.reset()

    def default_threshold(self) -> float:
        """Windowed mean of a chi-square(4) statistic exceeded with probability 1 % on clean data."""
        return _chi2_quantile(0.99, 4 * self.window) / self.window

    def reset(self) -> None:
        self.x: np.ndarray | None = None
        self.P = np.diag([self.R[0, 0], self.R[1, 1], self.R[2, 2], self.R[3, 3]]) * 10
        self.v0: float | None = None
        self._recent: deque = deque(maxlen=self.window)

    def measure(self, frame: DataFrame) -> np.ndarray:
        d = frame.pmus[self.pmu]
        z = d.phasors[self.phasor]
        if self.v0 is None:
            self.v0 = abs(z) or 1.0
        return np.array([cmath.phase(z), d.freq - self.fnom, d.rocof, abs(z) / self.v0])

    def residual(self, z: np.ndarray) -> np.ndarray:
        r = z - self.H @ self.x
        r[0] = math.remainder(r[0], 2 * math.pi)  # angles wrap at +-pi
        return r

    def update(self, frame: DataFrame | None) -> Score:
        """Process one frame (None for a missing one: predict only) and return its score."""
        if frame is None:
            if self.x is not None:
                self.x, self.P = self.F @ self.x, self.F @ self.P @ self.F.T + self.Q
            return Score(self._mean(), False)
        z = self.measure(frame)
        if self.x is None:
            self._start(z)
            return Score(0.0, False)
        r, stat = self._step(z)
        self._recent.append(stat)
        s = self._mean()
        return Score(s, len(self._recent) == self.window and s > self.threshold, r)

    def _mean(self) -> float:
        return sum(self._recent) / len(self._recent) if self._recent else 0.0

    def run(self, frames) -> list[Score]:
        """Reset, then process frames in order (None entries are missing frames)."""
        self.reset()
        return [self.update(f) for f in frames]

    def calibrate(self, clean_runs, false_alarm: float = 0.01) -> float:
        """Set the threshold so that a fraction ``false_alarm`` of frames alarms on attack-free data.

        ``clean_runs`` is a list of frame sequences (or one sequence). The first ``window`` frames of each are
        left out, while the filter settles."""
        if clean_runs and isinstance(clean_runs[0], DataFrame):
            clean_runs = [clean_runs]
        scores = []
        for frames in clean_runs:
            scores += [s.score for s in self.run(frames)][self.window:]
        self.threshold = float(np.quantile(scores, 1 - false_alarm))
        self.reset()
        return self.threshold

    def _start(self, z: np.ndarray) -> None:
        self.x = z.copy()  # estimate for the first frame

    def _step(self, z: np.ndarray) -> tuple[np.ndarray, float]:
        raise NotImplementedError


class KalmanDetector(_PMUFilterDetector):
    """Kalman filter; each frame's statistic is the normalised innovation squared (chi-square, 4 dof, when clean)."""

    def _step(self, z):
        xp = self.F @ self.x
        Pp = self.F @ self.P @ self.F.T + self.Q
        self.x = xp
        r = self.residual(z)
        S = self.H @ Pp @ self.H.T + self.R
        Sinv = np.linalg.inv(S)
        K = Pp @ self.H.T @ Sinv
        self.x = xp + K @ r
        I_KH = np.eye(4) - K @ self.H
        self.P = I_KH @ Pp @ I_KH.T + K @ self.R @ K.T  # Joseph form
        return r, float(r @ Sinv @ r)


class HInfDetector(_PMUFilterDetector):
    """A-priori discrete H-infinity filter (D. Simon, Optimal State Estimation, 2006, section 11.3).

    It bounds the worst-case gain from process and measurement disturbances to the estimation error by
    ``gamma``, with no assumption on their statistics. ``gamma=None`` takes 1.2 times the smallest gamma for which
    the filter's Riccati recursion stays positive definite (`min_gamma`). Each frame's statistic is the
    residual energy ``r' R^-1 r``.
    """

    def __init__(self, *args, gamma: float | None = None, **kwargs):
        self._gamma = gamma
        super().__init__(*args, **kwargs)

    def reset(self) -> None:
        super().reset()
        if self._gamma is None:
            self._gamma = 1.2 * self.min_gamma()
        self.theta = 1 / self._gamma ** 2

    @property
    def gamma(self) -> float:
        return self._gamma

    def _riccati_ok(self, theta: float, steps: int = 400) -> bool:
        P = self.P.copy()
        HtRH = self.H.T @ self.Rinv @ self.H
        for _ in range(steps):
            M = np.eye(4) - theta * P + HtRH @ P
            # existence condition: P^-1 - theta I + H' R^-1 H > 0
            if np.min(np.linalg.eigvalsh(np.linalg.inv(P) - theta * np.eye(4) + HtRH)) <= 0:
                return False
            P = self.F @ P @ np.linalg.inv(M) @ self.F.T + self.Q
            P = (P + P.T) / 2
        # the estimator must also be stable: error dynamics F (I - K H) inside the unit circle
        K = P @ np.linalg.inv(np.eye(4) - theta * P + HtRH @ P) @ self.H.T @ self.Rinv
        return bool(np.max(np.abs(np.linalg.eigvals(self.F @ (np.eye(4) - K @ self.H)))) < 1)

    def min_gamma(self) -> float:
        """Smallest gamma (largest theta = 1/gamma^2) for which the H-infinity Riccati recursion stays valid."""
        lo, hi = 0.0, 1.0
        while self._riccati_ok(hi):  # find an infeasible theta
            hi *= 10
            if hi > 1e12:
                return 1e-6
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self._riccati_ok(mid) else (lo, mid)
        return 1 / math.sqrt(lo) if lo > 0 else math.inf

    def default_threshold(self) -> float:
        # r' R^-1 r is chi-square(4) only if the estimate were exact; calibrate() gives the real threshold
        return _chi2_quantile(0.99, 4 * self.window) / self.window

    def _start(self, z):
        self.x = self.F @ z  # this filter keeps the a priori estimate of the next frame
        self.P = self.F @ self.P @ self.F.T + self.Q

    def _step(self, z):
        r = self.residual(z)  # a priori residual
        M = np.eye(4) - self.theta * self.P + self.H.T @ self.Rinv @ self.H @ self.P
        Minv = np.linalg.inv(M)
        K = self.P @ Minv @ self.H.T @ self.Rinv
        self.x = self.F @ self.x + self.F @ K @ r
        self.P = self.F @ self.P @ Minv @ self.F.T + self.Q
        self.P = (self.P + self.P.T) / 2
        return r, float(r @ self.Rinv @ r)
