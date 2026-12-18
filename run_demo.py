"""Train the learned IK and produce the demo GIF + comparison figure."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from armlearn import Arm2Link, LearnedIK

OUT = Path(__file__).parent / "assets"


def heart(n: int = 160) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n)
    x = 0.03 * 16 * np.sin(t) ** 3
    y = 1.0 + 0.03 * (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    return np.stack([x, y], axis=1)


def evaluate(arm, ik, n=300, seed=7):
    targets = arm.fk(arm.sample_configs(n, np.random.default_rng(seed)))
    rest = np.array([0.0, 1.5])
    cold = [arm.ik_numeric(p, rest)[1] for p in targets]
    warm = [arm.ik_numeric(p, ik.predict(p))[1] for p in targets]
    raw_err = ik.error(targets)
    return raw_err, np.mean(cold), np.mean(warm)


def render_comparison(arm, ik, losses, path_out):
    raw_err, cold, warm = evaluate(arm, ik)
    gx, gy = np.meshgrid(np.linspace(-1.8, 1.8, 120), np.linspace(-0.2, 1.8, 90))
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    err = np.full(len(pts), np.nan)
    for i, p in enumerate(pts):  # only evaluate where the arm can actually reach
        q = arm.ik_analytic(p)
        if q is not None and 0.1 <= q[1] <= np.pi - 0.1 and -np.pi / 2 <= q[0] <= np.pi:
            err[i] = ik.error(p[None])[0]
    err = err.reshape(gx.shape)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    axs[0].semilogy(losses); axs[0].set_title("Training loss (MSE)")
    axs[0].set_xlabel("epoch"); axs[0].grid(alpha=.3)
    im = axs[1].imshow(err * 100, origin="lower", extent=(-1.8, 1.8, -0.2, 1.8), cmap="magma")
    axs[1].set_title(f"Raw network error in cm (mean {raw_err.mean() * 100:.1f} cm)")
    fig.colorbar(im, ax=axs[1], shrink=.8)
    axs[2].bar(["Cold start\n(rest pose)", "NN warm start"], [cold, warm], color=["#888", "#2a9d8f"])
    axs[2].set_title("Iterations for numeric IK to converge (lower = better)")
    for i, v in enumerate([cold, warm]):
        axs[2].text(i, v, f"{v:.1f}", ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(path_out, dpi=110); plt.close(fig)
    return raw_err, cold, warm


def render_gif(arm, ik, path_out):
    target = heart()
    q_ref = np.array([arm.ik_analytic(p) for p in target])
    q_nn = ik.predict(target)
    drawn = arm.fk(q_nn)

    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.set_xlim(-1.9, 1.9); ax.set_ylim(-0.4, 1.9); ax.set_aspect("equal"); ax.grid(alpha=.25)
    ax.plot(target[:, 0], target[:, 1], "--", color="gray", lw=1, label="target path")
    (trace,) = ax.plot([], [], color="crimson", lw=2, label="drawn using learned IK")
    (links,) = ax.plot([], [], "o-", color="#264653", lw=5, ms=8)
    ax.legend(loc="lower center", fontsize=8)
    title = ax.set_title("")

    def update(i):
        P = arm.joints(q_nn[i])
        links.set_data(P[:, 0], P[:, 1])
        trace.set_data(drawn[:i + 1, 0], drawn[:i + 1, 1])
        title.set_text(f"ArmLearn: neural-network IK   q=({np.degrees(q_nn[i][0]):.0f}°, "
                       f"{np.degrees(q_nn[i][1]):.0f}°)")
        return links, trace, title

    anim = FuncAnimation(fig, update, frames=len(target), blit=False)
    anim.save(path_out, writer=PillowWriter(fps=24), dpi=70)
    plt.close(fig)
    return float(np.linalg.norm(drawn - target, axis=1).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=30000)
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    arm = Arm2Link()
    ik = LearnedIK(arm)
    losses = ik.train(args.samples, args.epochs)
    print(f"Trained on {args.samples} samples, {args.epochs} epochs; final loss {losses[-1]:.2e}")

    raw_err, cold, warm = render_comparison(arm, ik, losses, OUT / "comparison.png")
    print(f"Raw network end-effector error: mean {raw_err.mean() * 100:.2f} cm, "
          f"max {raw_err.max() * 100:.2f} cm")
    print(f"Numeric IK iterations: cold start {cold:.1f}  vs  NN warm start {warm:.1f}")
    heart_err = render_gif(arm, ik, OUT / "heart.gif")
    print(f"Heart drawing: mean tracking error {heart_err * 100:.2f} cm")
    print(f"Saved assets to {OUT}")
