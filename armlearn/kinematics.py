"""Forward / inverse kinematics for a planar 2-link robot arm."""
from __future__ import annotations

import numpy as np

# Joint limits keep the elbow on one side, which makes the IK solution unique.
Q1_RANGE = (-np.pi / 2, np.pi)
Q2_RANGE = (0.1, np.pi - 0.1)


class Arm2Link:
    def __init__(self, l1: float = 1.0, l2: float = 0.8):
        self.l1, self.l2 = l1, l2

    def fk(self, q: np.ndarray) -> np.ndarray:
        """End-effector (x, y) for joint angles q = (..., 2)."""
        q = np.asarray(q, dtype=float)
        q1, q2 = q[..., 0], q[..., 1]
        x = self.l1 * np.cos(q1) + self.l2 * np.cos(q1 + q2)
        y = self.l1 * np.sin(q1) + self.l2 * np.sin(q1 + q2)
        return np.stack([x, y], axis=-1)

    def joints(self, q: np.ndarray) -> np.ndarray:
        """Positions of base, elbow, wrist for drawing: shape (3, 2)."""
        q1, q2 = q
        elbow = np.array([self.l1 * np.cos(q1), self.l1 * np.sin(q1)])
        return np.array([[0.0, 0.0], elbow, self.fk(q)])

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        q1, q2 = q
        s1, c1 = np.sin(q1), np.cos(q1)
        s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
        return np.array([[-self.l1 * s1 - self.l2 * s12, -self.l2 * s12],
                         [self.l1 * c1 + self.l2 * c12, self.l2 * c12]])

    def ik_analytic(self, p: np.ndarray) -> np.ndarray | None:
        """Closed-form IK (q2 > 0 branch). Returns None if unreachable."""
        x, y = p
        c2 = (x * x + y * y - self.l1 ** 2 - self.l2 ** 2) / (2 * self.l1 * self.l2)
        if abs(c2) > 1:
            return None
        q2 = np.arccos(c2)
        q1 = np.arctan2(y, x) - np.arctan2(self.l2 * np.sin(q2), self.l1 + self.l2 * np.cos(q2))
        if q1 < Q1_RANGE[0]:  # atan2 wraps to (-pi, pi]; map back into the joint range
            q1 += 2 * np.pi
        return np.array([q1, q2])

    def ik_numeric(self, p: np.ndarray, q0: np.ndarray, tol: float = 1e-4,
                   max_iter: int = 200, damping: float = 0.05) -> tuple[np.ndarray, int]:
        """Damped-least-squares IK from initial guess q0. Returns (q, iterations)."""
        q = np.array(q0, dtype=float)
        for i in range(max_iter):
            err = p - self.fk(q)
            if np.linalg.norm(err) < tol:
                return q, i
            J = self.jacobian(q)
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(2), err)
            q = q + dq
        return q, max_iter

    def sample_configs(self, n: int, rng: np.random.Generator) -> np.ndarray:
        q1 = rng.uniform(*Q1_RANGE, n)
        q2 = rng.uniform(*Q2_RANGE, n)
        return np.stack([q1, q2], axis=1)
