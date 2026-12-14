import argparse
import csv
import json
import os
import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from panorama.pipeline import load_frames, to_gray
from panorama.features import extract_features
from panorama.homography import apply_homography
from panorama.sift_detector import SiftOptions
from panorama.experiments import test_copies, score_copy


def match_errors(xa, xb, ma, T):
    # 오차는 축소본의 픽셀 단위
    if len(ma) == 0:
        return np.zeros(0)
    return np.linalg.norm(apply_homography(T, xa[ma[:, 0]]) - xb[ma[:, 1]], axis=1)


def main():
    ap = argparse.ArgumentParser(description="축소 배율별 Harris와 SIFT 매칭 비교")
    ap.add_argument("--frames", default="data/set1_frames")
    ap.add_argument("--ids", default="0,1,2,3", help="프레임 인덱스 (0부터 시작)")
    ap.add_argument("--factors", default="1.25,1.5,1.75,2,2.5,3,4")
    ap.add_argument("--ratio", type=float, default=0.75)
    ap.add_argument("--contrast", type=float, default=0.01)
    ap.add_argument("--out", default="results/E1a_extra_frames")
    a = ap.parse_args()

    ids = [int(v) for v in a.ids.split(",")]
    factors = [float(v) for v in a.factors.split(",")]
    opts = SiftOptions(contrast_threshold=a.contrast)
    imgs, files = load_frames(a.frames)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for fid in ids:
        g = to_gray(imgs[fid])
        for det in ("harris", "sift"):
            xa, da, _ = extract_features(g, det, opts)
            copies = test_copies((g * 255).astype(np.uint8), factors, ())
            for fct, (small, T) in zip(factors, copies.values()):
                xb, ma, ok = score_copy(xa, da, small, T, det, opts, a.ratio)
                err = match_errors(xa, xb, ma, T)

                rows.append(
                    {
                        "frame": os.path.basename(files[fid]),
                        "detector": det,
                        "factor": fct,
                        "kp_a": len(xa),
                        "kp_b": len(xb),
                        "matches": len(ma),
                        "correct": int(ok.sum()),
                        "precision": round(float(ok.mean()) if len(ok) else 0.0, 4),
                        "mean_err_correct": round(float(err[ok].mean()), 3) if ok.any() else "",
                        "within_5px": int((err <= 5).sum()),
                        "median_err_all": round(float(np.median(err)), 2) if len(err) else "",
                    }
                )
                print(rows[-1])

    with open(os.path.join(a.out, "stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(
            {"frames": a.frames, "ids": ids, "ratio": a.ratio, "sift": opts.to_dict(), "rows": rows}, f, indent=1
        )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, det in zip(axes, ("sift", "harris")):
        for fid in ids:
            name = os.path.basename(files[fid])
            vals = [r["correct"] for r in rows if r["frame"] == name and r["detector"] == det]
            ax.plot(factors, vals, "o-", label=name)
        for v in (2.0, 4.0):
            ax.axvline(v, color="gray", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xticks(factors)
        ax.set_xticklabels([f"{v:g}x" for v in factors])
        ax.minorticks_off()
        ax.set_xlabel("downscale factor (log scale)")
        ax.set_ylabel("correct matches")
        ax.set_title(f"E1a extra, {det}: correct matches per frame")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "e1a_extra_frames.png"), dpi=130)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
