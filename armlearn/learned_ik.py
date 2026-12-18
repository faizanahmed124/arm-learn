"""Learn inverse kinematics: end-effector (x, y) -> joint angles (q1, q2)."""
from __future__ import annotations

import numpy as np

from .kinematics import Arm2Link, Q1_RANGE, Q2_RANGE
from .nn import MLP

_Q_MID = np.array([np.mean(Q1_RANGE), np.mean(Q2_RANGE)])
_Q_HALF = np.array([np.ptp(Q1_RANGE), np.ptp(Q2_RANGE)]) / 2


class LearnedIK:
    def __init__(self, arm: Arm2Link, hidden: int = 128, seed: int = 0):
        self.arm = arm
        self.net = MLP([2, hidden, hidden, 2], seed=seed)
        self.scale = arm.l1 + arm.l2  # xy normalised by max reach

    def train(self, n_samples: int = 30000, epochs: int = 60, seed: int = 0) -> list[float]:
        rng = np.random.default_rng(seed)
        q = self.arm.sample_configs(n_samples, rng)
        xy = self.arm.fk(q)
        losses = self.net.fit(xy / self.scale, (q - _Q_MID) / _Q_HALF, epochs=epochs, seed=seed)
        return losses

    def predict(self, xy: np.ndarray) -> np.ndarray:
        out = self.net.forward(np.atleast_2d(xy) / self.scale)
        q = out * _Q_HALF + _Q_MID
        return q if np.ndim(xy) > 1 else q[0]

    def error(self, xy: np.ndarray) -> np.ndarray:
        """Euclidean end-effector error when executing the raw network prediction."""
        return np.linalg.norm(self.arm.fk(self.predict(xy)) - xy, axis=-1)
