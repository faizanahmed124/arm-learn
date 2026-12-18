"""A small multilayer perceptron in pure NumPy (tanh hidden layers, Adam, MSE)."""
from __future__ import annotations

import numpy as np


class MLP:
    def __init__(self, sizes: list[int], seed: int = 0, lr: float = 2e-3):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(1.0 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.lr = lr
        self._m = [np.zeros_like(p) for p in self.W + self.b]
        self._v = [np.zeros_like(p) for p in self.W + self.b]
        self._t = 0

    def forward(self, x: np.ndarray, keep: bool = False):
        acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
            acts.append(x)
        return (x, acts) if keep else x

    def train_step(self, x: np.ndarray, y: np.ndarray) -> float:
        out, acts = self.forward(x, keep=True)
        delta = 2 * (out - y) / len(x)
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            gW.insert(0, acts[i].T @ delta)
            gb.insert(0, delta.sum(0))
            if i > 0:
                delta = (delta @ self.W[i].T) * (1 - acts[i] ** 2)
        self._adam(gW + gb)
        return float(np.mean((out - y) ** 2))

    def _adam(self, grads, b1=0.9, b2=0.999, eps=1e-8):
        self._t += 1
        for p, g, m, v in zip(self.W + self.b, grads, self._m, self._v):
            m *= b1; m += (1 - b1) * g
            v *= b2; v += (1 - b2) * g * g
            p -= self.lr * (m / (1 - b1 ** self._t)) / (np.sqrt(v / (1 - b2 ** self._t)) + eps)

    def fit(self, x, y, epochs: int = 60, batch: int = 256, seed: int = 0,
            lr_decay: float = 0.97) -> list[float]:
        rng = np.random.default_rng(seed)
        losses = []
        for _ in range(epochs):
            idx = rng.permutation(len(x))
            ep = [self.train_step(x[idx[i:i + batch]], y[idx[i:i + batch]])
                  for i in range(0, len(x), batch)]
            losses.append(float(np.mean(ep)))
            self.lr *= lr_decay
        return losses
