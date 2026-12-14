import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def savefig(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def draw_matches(img_a, img_b, p, q, good=None, title="", path=None, max_lines=300, seed=0):
    ha, wa = img_a.shape[:2]
    hb, wb = img_b.shape[:2]
    H = max(ha, hb)
    canvas = np.zeros((H, wa + wb) + img_a.shape[2:], np.float32)
    canvas[:ha, :wa] = img_a
    canvas[:hb, wa:] = img_b
    fig, ax = plt.subplots(figsize=(14, 14 * H / (wa + wb) + 0.6))
    ax.imshow(canvas, cmap="gray" if canvas.ndim == 2 else None, vmin=0, vmax=1)
    n = len(p)
    idx = np.arange(n)
    if n > max_lines:
        idx = np.random.default_rng(seed).choice(n, max_lines, replace=False)
    good = np.ones(n, bool) if good is None else np.asarray(good, bool)
    for i in idx:
        c = "lime" if good[i] else "red"
        ax.plot([p[i, 0], q[i, 0] + wa], [p[i, 1], q[i, 1]], "-", color=c, lw=0.6, alpha=0.8)
    ax.set_title(title or f"{n} matches, {good.sum()} good (green)")
    ax.axis("off")
    if path:
        savefig(fig, path)
    return fig


def bar_table(labels, series, ylabel, title, path, logy=False):
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.2), 4))
    k = len(series)
    w = 0.8 / max(k, 1)
    x = np.arange(len(labels))
    for j, (name, vals) in enumerate(series.items()):
        ax.bar(x + (j - (k - 1) / 2) * w, vals, w, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if logy:
        ax.set_yscale("log")
    if k > 1:
        ax.legend()
    ax.grid(axis="y", alpha=0.3)
    savefig(fig, path)


def factor_lines(rows, factors, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, ylabel in zip(axes, ("correct", "precision"), ("correct matches", "precision")):
        for det in ("harris", "sift"):
            vals = [r[key] for r in rows if r["detector"] == det and r["test"].startswith("downscaled")]
            ax.plot(factors, vals, "o-", label=det)
        for f in (2.0, 4.0):
            ax.axvline(f, color="gray", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xticks(factors)
        ax.set_xticklabels([f"{f:g}x" for f in factors])
        ax.minorticks_off()
        ax.set_xlabel("downscale factor (log scale)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_title("E1a extra: correct matches vs factor")
    axes[1].set_title("E1a extra: precision vs factor")
    savefig(fig, path)
