import argparse
import csv
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors, font_manager
from PIL import Image

BLUE, ORANGE, GREEN, PURPLE = "#2a6fdb", "#e07b39", "#3a9e5c", "#8e44ad"


def setup_font():
    for f in font_manager.findSystemFonts():
        if "texgyreheros" in os.path.basename(f).lower():
            font_manager.fontManager.addfont(f)
    names = {f.name for f in font_manager.fontManager.ttflist}
    if "TeX Gyre Heros" in names:
        plt.rcParams["font.family"] = "TeX Gyre Heros"
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
            "legend.frameon": False,
        }
    )


def rd(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def frame_files(folder):
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png")) and f.startswith("frame")
    )


def fig_frames(folder, out, n=8, cols=4, tw=480, th=270):
    files = frame_files(folder)
    pick = [files[round(k * (len(files) - 1) / max(n - 1, 1))] for k in range(min(n, len(files)))]
    rows = (len(pick) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * th), "white")
    for k, p in enumerate(pick):
        im = Image.open(p).convert("RGB").resize((tw, th), Image.LANCZOS)
        canvas.paste(im, ((k % cols) * tw, (k // cols) * th))
    canvas.save(out, quality=92)


def fig_e1a(R, out):
    rows = rd(f"{R}/E1a_extra_frames/stats.csv")
    fig, ax = plt.subplots(figsize=(3.0, 2.5))
    for det, c, lab in (("sift", "#1f77b4", "SIFT"), ("harris", "#999999", "Harris")):
        frames = sorted({r["frame"] for r in rows if r["detector"] == det})
        for k, fr in enumerate(frames):
            rr = sorted(
                [r for r in rows if r["detector"] == det and r["frame"] == fr], key=lambda r: float(r["factor"])
            )
            ax.plot(
                [float(r["factor"]) for r in rr],
                [int(r["correct"]) for r in rr],
                "-o",
                color=c,
                ms=3,
                lw=1.2,
                alpha=0.85,
                label=lab if k == 0 else None,
            )
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1, linscale=0.6)
    fs = sorted({float(r["factor"]) for r in rows})
    ax.set_xticks(fs)
    ax.set_xticklabels([f"{f:g}" for f in fs])
    ax.minorticks_off()
    ax.set_xlabel("downscale factor")
    ax.set_ylabel("correct match")
    ax.set_ylim(0, 600)
    ax.set_yticks([0, 1, 10, 100])
    ax.set_yticklabels(["0", "1", "10", "100"])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_e1b(R, out):
    rows = [r for r in rd(f"{R}/E1b/stats.csv") if r["stage"] == "add"]
    lab = [r["version"].replace("+ ", "+") for r in rows]
    tests = [
        ("down 1.5x", "1.5×", "#1f77b4", "-"),
        ("down 2.0x", "2×", "#1f77b4", "--"),
        ("down 3.0x", "3×", "#1f77b4", ":"),
        ("rot 15deg", "15°", "#d62728", "-"),
        ("rot 30deg", "30°", "#d62728", "--"),
        ("rot 90deg", "90°", "#d62728", ":"),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
    x = range(len(rows))
    for k, name, c, ls in tests:
        a.plot(x, [int(r[k + " correct"]) for r in rows], ls, color=c, marker="o", ms=3, label=name)
        b.plot(x, [float(r[k + " prec"]) for r in rows], ls, color=c, marker="o", ms=3)
    a.set_yscale("log")
    a.set_ylabel("correct match")
    b.set_ylabel("precision")
    for ax in (a, b):
        ax.set_xticks(list(x))
        ax.set_xticklabels(lab, rotation=55, ha="right", fontsize=7.5)
        ax.grid(alpha=0.3)
    a.legend(ncol=2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_e2(R, out):
    rows = rd(f"{R}/E2/stats.csv")
    th = ["0.6", "0.75", "0.9", "off"]

    def key(r):
        return "off" if r["ratio"] in ("off", "None") else f"{float(r['ratio']):g}"

    fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.1))
    for k, pair in enumerate(["0-1", "1-2", "2-3"]):
        d = {key(r): r for r in rows if r["pair"] == pair}
        ax[0].plot(
            range(4),
            [float(d[t]["inlier_ratio"]) for t in th],
            "o-",
            color=[BLUE, ORANGE, GREEN][k],
            ms=3.5,
            lw=1.3,
            label=pair.replace("-", "–"),
        )
        ax[1].plot(
            range(4),
            [float(d[t]["iters_needed_p99"]) for t in th],
            "o-",
            color=[BLUE, ORANGE, GREEN][k],
            ms=3.5,
            lw=1.3,
        )
    ax[1].axhline(1000, color="k", ls="--", lw=0.8)
    ax[1].text(0.05, 1250, "default N = 1000", fontsize=7.5)
    ax[1].set_yscale("log")
    for a, t in zip(ax, ["inlier ratio $w$", "required RANSAC iterations"]):
        a.set_xticks(range(4))
        a.set_xticklabels(th)
        a.set_xlabel("ratio threshold")
        a.set_title(t, fontsize=9)
        a.grid(alpha=0.25)
    ax[0].legend(fontsize=7.5, title="pair", title_fontsize=7.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


def fig_e3(R, set1, out, pair="1-2", y0=60, y1=600):
    pts = [r for r in rd(f"{R}/E3/checkpoint_errors.csv") if r["pair"] == pair]
    j = int(pair.split("-")[1])
    im = Image.open(frame_files(set1)[j]).convert("RGB")
    fig, ax = plt.subplots(figsize=(5.0, 5.0 * (y1 - y0) / im.width))
    ax.imshow(im.crop((0, y0, im.width, y1)))
    for r in pts:
        x, y = float(r["x'"]), float(r["y'"]) - y0
        ax.plot(x, y, "o", ms=11, mfc="none", mec="yellow", mew=2)
        ax.text(
            x + 16,
            y - 6,
            f"{r['point']}: {float(r['err_refit_norm']):.1f} / {float(r['err_4pt_raw']):.1f}",
            color="black",
            fontsize=11,
            weight="bold",
            va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="yellow", ec="none", alpha=0.85),
        )
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_e4(R, out):
    rows = rd(f"{R}/E4/summary.csv")
    Ns = [20, 100, 500]
    fig, ax = plt.subplots(figsize=(2.9, 2.3))
    taus = sorted({float(r["tau"]) for r in rows})
    for k, tau in enumerate(taus):
        d = {int(float(r["iters"])): r for r in rows if float(r["tau"]) == tau}
        m = [float(d[n]["cp_error_mean"]) for n in Ns]
        s = [float(d[n]["cp_error_std"]) for n in Ns]
        x = [i + (k - 1) * 0.08 for i in range(3)]

        # 로그 축에서 error bar가 0에 닿지 않도록 하한 설정
        ax.errorbar(
            x,
            m,
            yerr=[[min(si, 0.85 * mi) for mi, si in zip(m, s)], s],
            fmt="o-",
            color=[BLUE, ORANGE, GREEN][k],
            ms=3.5,
            lw=1.3,
            capsize=2,
            label=f"$\\tau$ = {tau:g} px",
        )
    ax.set_yscale("log")
    ax.set_xticks(range(3))
    ax.set_xticklabels(Ns)
    ax.set_xlabel("RANSAC iterations $N$")
    ax.set_ylabel("checkpoint error (px)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


def find_panels(dark, min_len=150):
    segs = {}
    for y in range(dark.shape[0]):
        row = np.concatenate([[0], dark[y].astype(np.int8), [0]])
        d = np.diff(row)
        for x0, x1 in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if x1 - x0 >= min_len:
                key = next((k for k in segs if abs(k[0] - x0) <= 3 and abs(k[1] - x1) <= 3), (x0, x1))
                segs.setdefault(key, []).append(y)
    boxes = []
    for (x0, x1), ys in segs.items():
        # 연속된 가로선을 묶어 위아래 테두리 연결
        groups = [[ys[0]]]
        for y in ys[1:]:
            (groups[-1].append(y) if y - groups[-1][-1] <= 3 else groups.append([y]))
        for top, bot in zip(groups[0::2], groups[1::2]):
            if bot[-1] - top[0] >= min_len:
                boxes.append((x0, top[0], x1, bot[-1] + 1))
    boxes.sort(key=lambda b: (b[1] // 20, b[0]))
    return boxes


def fig_e5(R, out):
    # 전체 프레임의 hole 비율은 CSV에서 읽고 확대 영역은 magenta 픽셀로 추정
    src = np.asarray(Image.open(f"{R}/E5/e5_far_frame_overview.png").convert("RGB")).astype(int)
    boxes = find_panels(src.max(2) < 80)
    assert len(boxes) == 12, f"패널을 12개 찾아야 하는데 {len(boxes)}개를 찾음"
    grid = [sorted(boxes[4 * r : 4 * r + 4], key=lambda b: b[0]) for r in range(3)]

    st = [r for r in rd(f"{R}/E5/stats.csv") if r["frame"] != "all"]
    far = max(st, key=lambda r: int(r["footprint_px"]))["frame"]
    keys = [("forward", "nearest"), ("forward", "bilinear"), ("inverse", "bilinear")]
    whole = {(r["direction"], r["interp"]): float(r["hole_pct"]) for r in st if r["frame"] == far}
    cols = ["whole frame (1/8)", "A", "B", "C"]
    fig, axes = plt.subplots(3, 4, figsize=(6.6, 4.3), gridspec_kw={"width_ratios": [1.45, 1, 1, 1]})
    for r in range(3):
        for c in range(4):
            x0, y0, x1, y1 = grid[r][c]
            p = src[y0 + 3 : y1 - 3, x0 + 3 : x1 - 3]
            ax = axes[r, c]
            ax.imshow(p.astype(np.uint8))
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                pct = whole[keys[r]]
            else:
                mag = (p[..., 0] > 200) & (p[..., 1] < 60) & (p[..., 2] > 200)
                inside = ~((p > 245).all(2))
                pct = 100 * mag.sum() / max(inside.sum(), 1)
            ax.text(
                0.03,
                0.04,
                f"hole {pct:.0f}%",
                transform=ax.transAxes,
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
            )
            if r == 0:
                ax.set_title(cols[c], fontsize=10, pad=3)
        axes[r, 0].set_ylabel(
            f"{keys[r][0]}\n{keys[r][1]}", fontsize=10, rotation=0, ha="right", va="center", labelpad=6
        )
    fig.subplots_adjust(0.13, 0.01, 0.995, 0.94, wspace=0.05, hspace=0.06)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_e6(R, out, box=(2030, 1870, 2450, 2240)):
    bands = [("0", "b = 0"), ("10", "b = 10"), ("50", "b = 50"), ("200", "b = 200"), ("full", "full")]
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.75))
    for ax, (b, lab) in zip(axes, bands):
        ax.imshow(Image.open(f"{R}/E6/pano_band_{b}.jpg").crop(box))
        ax.set_title(lab, pad=3, fontsize=11)
        ax.axis("off")
    fig.subplots_adjust(0.005, 0.01, 0.995, 0.86, wspace=0.04)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_e7(R, out, a=360, b=600):
    fig, ax = plt.subplots(figsize=(2.9, 2.3))
    for k, n in enumerate([5, 15, 30, 60]):
        rr = rd(f"{R}/E7/pairs_every{n}.csv")
        xs = [(int(r["pair"].split("-")[0]) + int(r["pair"].split("-")[1])) / 2 for r in rr]
        ax.plot(
            xs,
            [int(r["inliers"]) for r in rr],
            "-",
            color=[BLUE, ORANGE, GREEN, PURPLE][k],
            lw=1.2,
            label=f"every {n}",
        )
    ax.axvspan(a, b, color="0.85", alpha=0.6, lw=0)
    ax.text((a + b) / 2, ax.get_ylim()[1] * 0.97, "A→B", ha="center", va="top", fontsize=7.5)
    ax.set_xlabel("source frame")
    ax.set_ylabel("inliers per pair")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


def fig_e9(R, out):
    # 잔차 그림과 colorbar의 범위를 0~30 px로 통일
    im = Image.open(f"{R}/E9/residuals_01.png").convert("RGB")
    a = np.asarray(im).astype(int)
    nonw = a.sum(2) < 730

    def run(v):
        idx = np.where(v)[0]
        splits = np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)
        s = max(splits, key=len)
        return s[0], s[-1]

    x0, x1 = run(nonw[a.shape[0] // 2])
    y0, y1 = run(nonw[:, (x0 + x1) // 2])
    photo = im.crop((x0 + 1, y0 + 1, x1, y1))
    W = 3.6
    ph = W * photo.height / photo.width
    H = ph + 0.78
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0.78 / H, 1, ph / H])
    ax.imshow(photo)
    ax.axis("off")
    cax = fig.add_axes([0.06, 0.50 / H, 0.88, 0.11 / H])
    cb = fig.colorbar(cm.ScalarMappable(colors.Normalize(0, 30), "jet"), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 5, 10, 15, 20, 25, 30])
    cb.set_ticklabels(["0", "5", "10", "15", "20", "25", "30+"])
    cb.set_label("transfer error (px)", labelpad=1, fontsize=11)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--set1", default="data/set1_frames")
    ap.add_argument("--sweep1", default="data/set1_every5", help="Figure 1(a)용 Set 1 프레임 폴더")
    ap.add_argument("--sweep2", default="data/set2_every15", help="Figure 1(b)용 Set 2 프레임 폴더")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--only", default=None, help="생성할 그림을 쉼표로 구분 (frames, e1a, e1b, e2~e9)")
    a = ap.parse_args()
    setup_font()
    os.makedirs(a.out, exist_ok=True)
    results, out = a.results, a.out
    jobs = {
        "frames": lambda: (
            fig_frames(a.sweep1, f"{out}/set1_frames.jpg"),
            fig_frames(a.sweep2, f"{out}/set2_frames.jpg"),
        ),
        "e1a": lambda: fig_e1a(results, f"{out}/e1a_sweep.pdf"),
        "e1b": lambda: fig_e1b(results, f"{out}/e1b_cumulative.pdf"),
        "e2": lambda: fig_e2(results, f"{out}/e2_ratio.pdf"),
        "e3": lambda: fig_e3(results, a.set1, f"{out}/e3_checkpoints_pair12.png"),
        "e4": lambda: fig_e4(results, f"{out}/e4_cp_error.pdf"),
        "e5": lambda: fig_e5(results, f"{out}/e5_far_frame_overview.png"),
        "e6": lambda: fig_e6(results, f"{out}/e6_seam_zoom.png"),
        "e7": lambda: fig_e7(results, f"{out}/e7_inliers_sweep.pdf"),
        "e8": lambda: (
            shutil.copy(f"{results}/E8/pano_default_ref_1.jpg", f"{out}/e8_pano_default_ref_1.jpg"),
            shutil.copy(f"{results}/E8/pano_every15_ref_middle.jpg", f"{out}/e8_pano_every15_ref_middle.jpg"),
        ),
        "e9": lambda: (
            fig_e9(results, f"{out}/e9_residuals_01.png"),
            shutil.copy(f"{results}/E9/pano_set2.jpg", f"{out}/e9_pano_set2.jpg"),
        ),
    }
    names = a.only.split(",") if a.only else list(jobs)
    for n in names:
        try:
            jobs[n]()
            print("ok  ", n)
        except Exception as e:
            print("FAIL", n, "->", type(e).__name__, e)


if __name__ == "__main__":
    main()
