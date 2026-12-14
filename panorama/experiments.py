import csv
import json
import os
import time
from dataclasses import replace

import cv2
import numpy as np

from .sift_detector import SiftOptions, IMPROVEMENTS
from .features import extract_features
from .matching import match_ratio
from .homography import ransac_homography, transfer_error, apply_homography, condition_number_A
from .chaining import chain_homographies, choose_reference
from .warping import compute_canvas, warp_frame, footprint, project
from .pipeline import (
    load_frames,
    read_rgb,
    to_gray,
    save_image,
    crop_to_mask,
    estimate_all_pairs,
    estimate_pair,
    match_pair,
    features_cached,
    stitch,
    src_frame_numbers,
    list_frames,
)
from . import viz
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    return o


def write_stats(out_dir, rows, extra=None, name="stats"):
    os.makedirs(out_dir, exist_ok=True)
    if rows:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(os.path.join(out_dir, f"{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(_jsonable({"settings": extra or {}, "rows": rows}), f, indent=1)
    print(f"  wrote {os.path.join(out_dir, name)}.csv/.json ({len(rows)} rows)")


def print_rows(rows, keys=None):
    if not rows:
        return
    keys = keys or list(rows[0].keys())
    print("  " + " | ".join(keys))
    for r in rows:
        print("  " + " | ".join(f"{r.get(k):.3f}" if isinstance(r.get(k), float) else str(r.get(k)) for k in keys))


def load_checkpoints(path):
    # 각 행의 좌표 순서 (x1, y1, x2, y2)
    if not path:
        return {}
    if not os.path.exists(path):
        print(f"Missing file: {path}")
        return {}
    with open(path) as f:
        d = json.load(f)
    out = {}
    for k, v in d.items():
        try:
            a, b = (int(t) for t in k.split("-"))
        except ValueError:
            continue
        arr = np.asarray(v, float).reshape(-1, 4)
        out[(a, b)] = (arr[:, :2], arr[:, 2:])
    return out


def checkpoint_error(H, cps, pair):
    if pair not in cps or H is None:
        return float("nan")
    p, q = cps[pair]
    return float(np.mean(transfer_error(H, p, q)))


def _prep(frames_dir, step=1):
    imgs, files = load_frames(frames_dir, step)
    grays = [to_gray(im) for im in imgs]
    return imgs, grays, files


def _gray_of(frames_dir, index):
    # E1b는 BGR에서 바로 흑백으로 변환하므로 to_gray와 픽셀 값이 다를 수 있다.
    files = list_frames(frames_dir)
    return cv2.cvtColor(cv2.imread(files[index]), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0, files[index]


def frame_features(files, grays, cfg, detector=None):
    return [features_cached(f, g, detector or cfg.detector, cfg.sift) for f, g in zip(files, grays)]


def test_copies(g8, factors=FACTORS, angles=ANGLES):
    tests = {}
    for f in factors:
        c, T = downscaled_copy(g8, f)
        tests[f"down {f}x"] = (c.astype(np.float32) / 255, T)
    for a in angles:
        c, T = rotated_copy(g8, a)
        tests[f"rot {a}deg"] = (c.astype(np.float32) / 255, T)
    return tests


def score_copy(xa, da, copy, T, detector, opts, ratio):
    xb, db, _ = extract_features(copy, detector, opts)
    ma, _ = match_ratio(da, db, ratio)
    return xb, ma, correct_matches(xa, xb, ma, T)


def _corners(h, w):
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)


def _label_points(ax, pts, texts):
    for (x, y), t in zip(pts, texts):
        ax.annotate(
            t,
            (x, y),
            xytext=(8, -8),
            textcoords="offset points",
            color="yellow",
            fontsize=9,
            weight="bold",
            bbox=dict(facecolor="black", alpha=0.5, pad=1, edgecolor="none"),
        )


def exp_e1a(args, cfg):
    extra = args.e1a_factors
    factors = tuple(float(v) for v in extra.split(",")) if extra else FACTORS
    out = os.path.join(args.out, "E1a_extra" if extra else "E1a")
    imgs, grays, files = _prep(args.frames)
    rows = []
    for det in ("harris", "sift"):
        feats = frame_features(files, grays, cfg, det)

        adjacent_pairs = 0 if extra else len(grays) - 1
        for i in range(adjacent_pairs):
            p, q, ma = match_pair(feats[i], feats[i + 1], cfg.ratio)
            H, inl, info = ransac_homography(p, q, cfg.ransac_iters, cfg.tau, True, True, seed=cfg.seed)
            rows.append(
                {
                    "detector": det,
                    "test": f"adjacent {i}-{i + 1}",
                    "kp_a": len(feats[i][0]),
                    "kp_b": len(feats[i + 1][0]),
                    "matches": len(ma),
                    "correct": int(inl.sum()),
                    "precision": float(inl.mean()) if len(inl) else 0.0,
                    "correct_def": f"RANSAC inlier, tau={cfg.tau}px",
                }
            )
            if i == 0:
                viz.draw_matches(
                    grays[i],
                    grays[i + 1],
                    p,
                    q,
                    inl,
                    f"{det}: adjacent 0-1, {len(ma)} matches, {int(inl.sum())} inliers",
                    os.path.join(out, f"matches_{det}_adjacent01.png"),
                )

        g = grays[args.test_frame]
        xa, da, _ = features_cached(files[args.test_frame], g, det, cfg.sift)
        copies = test_copies((g * 255).astype(np.uint8), factors, ())
        for fct, (small, T) in zip(factors, copies.values()):
            xb, ma, ok = score_copy(xa, da, small, T, det, cfg.sift, cfg.ratio)
            rows.append(
                {
                    "detector": det,
                    "test": f"downscaled {fct}x",
                    "kp_a": len(xa),
                    "kp_b": len(xb),
                    "matches": len(ma),
                    "correct": int(ok.sum()),
                    "precision": float(ok.mean()) if len(ok) else 0.0,
                    "correct_def": "test_pairs.correct_matches, tol=2px",
                }
            )
            if fct == 2.0 and not extra:
                viz.draw_matches(
                    g,
                    small,
                    xa[ma[:, 0]],
                    xb[ma[:, 1]],
                    ok,
                    f"{det}: frame vs 2x downscaled, {int(ok.sum())}/{len(ok)} correct",
                    os.path.join(out, f"matches_{det}_down2x.png"),
                )
    print_rows(rows, ["detector", "test", "kp_a", "kp_b", "matches", "correct", "precision"])
    write_stats(
        out,
        rows,
        {
            "frames": args.frames,
            "test_frame": files[args.test_frame],
            "ratio": cfg.ratio,
            "tau": cfg.tau,
            "sift": cfg.sift.to_dict(),
        },
    )

    if extra:
        viz.factor_lines(rows, factors, os.path.join(out, "e1a_extra_factors.png"))
        return
    tests = [r["test"] for r in rows if r["detector"] == "sift"]
    viz.bar_table(
        tests,
        {d: [r["correct"] for r in rows if r["detector"] == d] for d in ("harris", "sift")},
        "correct matches",
        "E1a: Harris vs SIFT detector (same descriptor)",
        os.path.join(out, "e1a_correct.png"),
    )
    viz.bar_table(
        tests,
        {d: [r["precision"] for r in rows if r["detector"] == d] for d in ("harris", "sift")},
        "precision",
        "E1a: precision",
        os.path.join(out, "e1a_precision.png"),
    )


def _e1b_eval(g, opts, ratio, tests):
    xa, da, _ = extract_features(g, "sift", opts)
    res = {}
    for name, (copy, T) in tests.items():
        _, ma, ok = score_copy(xa, da, copy, T, "sift", opts, ratio)
        res[name] = (int(ok.sum()), float(ok.mean()) if len(ok) else 0.0, len(ma))
    return res, len(xa)


def exp_e1b(args, cfg):
    out = os.path.join(args.out, "E1b")
    g, fname = _gray_of(args.frames, args.test_frame)
    tests = test_copies((g * 255).astype(np.uint8))
    order = args.e1b_order.split(",") if args.e1b_order else IMPROVEMENTS
    for o in order:
        if o not in IMPROVEMENTS:
            raise SystemExit(f"unknown improvement {o}; choose from {IMPROVEMENTS}")
    base = SiftOptions(**{**cfg.sift.to_dict(), **{k: False for k in IMPROVEMENTS}})
    rows = []

    def add_row(stage, label, opts):
        t = time.time()
        res, nkp = _e1b_eval(g, opts, cfg.ratio, tests)
        row = {"stage": stage, "version": label, "kp": nkp}
        for name, (c, prec, nm) in res.items():
            row[f"{name} correct"] = c
            row[f"{name} prec"] = prec
        row["total correct"] = sum(v[0] for v in res.values())
        row["mean prec"] = float(np.mean([v[1] for v in res.values()]))
        row["sec"] = round(time.time() - t, 1)
        rows.append(row)
        print(
            f"  {stage:8s} {label:28s} total correct {row['total correct']:5d}  mean prec {row['mean prec']:.3f}"
        )
        return row

    add_row("add", "Baseline", base)
    cur = base.to_dict()

    # cumulative
    for imp in order:
        cur[imp] = True
        add_row("add", f"+ {imp}", SiftOptions(**cur))
    final = dict(cur)

    # ablation
    for imp in order:
        d = dict(final)
        d[imp] = False
        add_row("remove", f"All - {imp}", SiftOptions(**d))

    # single
    for imp in order:
        d = base.to_dict()
        d[imp] = True
        add_row("single", f"+ {imp}", SiftOptions(**d))

    if "clip" in order and "rootsift" in order:
        d = base.to_dict()
        d["clip"] = d["rootsift"] = True
        add_row("single", "+ clip + rootsift", SiftOptions(**d))
    write_stats(
        out,
        rows,
        {
            "frame": fname,
            "ratio": cfg.ratio,
            "order": order,
            "base": base.to_dict(),
            "note": "correct = test_pairs.correct_matches (tol 2 px)",
        },
    )
    _e1b_plots(rows, list(tests), out)


def _e1b_plots(rows, names, out):
    add = [r for r in rows if r["stage"] == "add"]
    viz.bar_table(
        [r["version"] for r in add],
        {n: [r[f"{n} correct"] for r in add] for n in names},
        "correct matches",
        "E1b: adding improvements one at a time",
        os.path.join(out, "e1b_add_correct.png"),
    )
    viz.bar_table(
        [r["version"] for r in add],
        {n: [r[f"{n} prec"] for r in add] for n in names},
        "precision",
        "E1b: precision while adding",
        os.path.join(out, "e1b_add_precision.png"),
    )
    rem = [r for r in rows if r["stage"] == "remove"]
    viz.bar_table(
        ["All"] + [r["version"] for r in rem],
        {"total correct": [add[-1]["total correct"]] + [r["total correct"] for r in rem]},
        "correct matches (all 6 tests)",
        "E1b: removing each improvement from All",
        os.path.join(out, "e1b_ablation.png"),
    )
    one = [r for r in rows if r["stage"] == "single"]
    viz.bar_table(
        ["Baseline"] + [r["version"] for r in one],
        {"total correct": [add[0]["total correct"]] + [r["total correct"] for r in one]},
        "correct matches (all 6 tests)",
        "E1b: Baseline + one improvement at a time",
        os.path.join(out, "e1b_single.png"),
    )


def exp_e1b_replot(args, cfg):
    out = os.path.join(args.out, "E1b")
    with open(os.path.join(out, "stats.json")) as f:
        rows = json.load(f)["rows"]
    names = [k[: -len(" correct")] for k in rows[0] if k.endswith(" correct") and k != "total correct"]
    _e1b_plots(rows, names, out)


def exp_e2(args, cfg):
    out = os.path.join(args.out, "E2")
    imgs, grays, files = _prep(args.frames)
    feats = frame_features(files, grays, cfg)
    rows = []
    for ratio in (None, 0.6, 0.75, 0.9):
        c = replace(cfg, ratio=ratio, ransac_iters=args.e2_iters)
        for i in range(len(grays) - 1):
            H, info = estimate_pair(feats[i], feats[i + 1], c)
            hist = info.get("history", np.zeros(1))
            final = info.get("n_inliers_4pt", 0)
            rows.append(
                {
                    "ratio": "off" if ratio is None else ratio,
                    "pair": f"{i}-{i + 1}",
                    "matches": info["n_matches"],
                    "inliers": info["n_inliers"],
                    "inlier_ratio": info["inlier_ratio"],
                    "iters_needed_p99": info["iters_needed_theory"],
                    "iter_best_found": info.get("best_iter", -1) + 1,
                    "iter_reach_90pct": int(np.argmax(hist >= 0.9 * final)) + 1 if final > 0 else -1,
                }
            )
            if i == 0:
                viz.draw_matches(
                    imgs[i],
                    imgs[i + 1],
                    info["p"],
                    info["q"],
                    info["inliers"],
                    f"ratio {ratio}: {info['n_matches']} matches, {info['n_inliers']} inliers",
                    os.path.join(out, f"matches_ratio_{ratio}.png"),
                )
    print_rows(rows)

    summ = []
    for ratio in ("off", 0.6, 0.75, 0.9):
        rr = [r for r in rows if r["ratio"] == ratio]
        summ.append(
            {
                "ratio": ratio,
                "matches": float(np.mean([r["matches"] for r in rr])),
                "inliers": float(np.mean([r["inliers"] for r in rr])),
                "inlier_ratio": float(np.mean([r["inlier_ratio"] for r in rr])),
                "iters_needed_p99": float(np.mean([r["iters_needed_p99"] for r in rr])),
            }
        )
    write_stats(
        out,
        rows,
        {
            "frames": args.frames,
            "ransac_iters": args.e2_iters,
            "tau": cfg.tau,
            "iters_needed": "log(1-0.99)/log(1-w^4), w = inlier ratio",
        },
    )
    write_stats(out, summ, name="summary")
    labels = [str(s["ratio"]) for s in summ]
    viz.bar_table(
        labels,
        {"matches": [s["matches"] for s in summ], "inliers": [s["inliers"] for s in summ]},
        "count (mean over pairs)",
        "E2: ratio test",
        os.path.join(out, "e2_counts.png"),
    )
    viz.bar_table(
        labels,
        {"iterations needed (p=0.99)": [s["iters_needed_p99"] for s in summ]},
        "iterations",
        "E2: RANSAC iterations needed",
        os.path.join(out, "e2_iters.png"),
        logy=True,
    )


def exp_e3(args, cfg):
    out = os.path.join(args.out, "E3")
    cps = load_checkpoints(args.checkpoints)
    imgs, grays, files = _prep(args.frames)
    feats = frame_features(files, grays, cfg)
    rows = []
    for i in range(len(grays) - 1):
        p, q, _ = match_pair(feats[i], feats[i + 1], cfg.ratio)
        for norm in (False, True):
            for run in range(args.runs):
                H, inl, info = ransac_homography(
                    p, q, cfg.ransac_iters, cfg.tau, True, norm, seed=cfg.seed + run, solver=cfg.solver
                )
                for model in ("4pt", "refit"):
                    Hm = info["H_4pt"] if model == "4pt" else info["H_refit"]
                    rows.append(
                        {
                            "pair": f"{i}-{i + 1}",
                            "normalize": norm,
                            "model": model,
                            "run": run,
                            "cp_error": checkpoint_error(Hm, cps, (i, i + 1)),
                            "inliers": int((transfer_error(Hm, p, q) < cfg.tau).sum()),
                            "inlier_rmse": float(np.sqrt(np.mean(transfer_error(Hm, p[inl], q[inl]) ** 2))),
                            "cond_AtA_sample": condition_number_A(p[info["sample"]], q[info["sample"]], norm),
                            "cond_AtA_inliers": condition_number_A(p[inl], q[inl], norm),
                        }
                    )
    write_stats(
        out,
        rows,
        {
            "frames": args.frames,
            "checkpoints": args.checkpoints,
            "runs": args.runs,
            "iters": cfg.ransac_iters,
            "tau": cfg.tau,
            "solver": cfg.solver,
        },
    )
    summ = []
    for norm in (False, True):
        for model in ("4pt", "refit"):
            rr = [r for r in rows if r["normalize"] == norm and r["model"] == model]
            e = np.array([r["cp_error"] for r in rr])
            summ.append(
                {
                    "model": model,
                    "normalize": norm,
                    "cp_error_mean": float(np.nanmean(e)) if np.isfinite(e).any() else float("nan"),
                    "cp_error_std": float(np.nanstd(e)) if np.isfinite(e).any() else float("nan"),
                    "inliers_mean": float(np.mean([r["inliers"] for r in rr])),
                    "inlier_rmse_mean": float(np.mean([r["inlier_rmse"] for r in rr])),
                    "cond_AtA_inliers": float(np.median([r["cond_AtA_inliers"] for r in rr])),
                }
            )
    print_rows(summ)
    write_stats(out, summ, name="summary")
    labels = [f"{s['model']}, {'norm' if s['normalize'] else 'raw'}" for s in summ]
    viz.bar_table(
        labels,
        {
            "check-point error (px)": [s["cp_error_mean"] for s in summ],
            "inlier RMSE (px)": [s["inlier_rmse_mean"] for s in summ],
        },
        "pixels",
        f"E3: homography variants (mean of {args.runs} RANSAC runs)",
        os.path.join(out, "e3_errors.png"),
    )

    # 그림과 점별 오차는 고정 seed로 1회 측정
    cp_rows = []
    for i in range(len(grays) - 1):
        if (i, i + 1) not in cps:
            continue
        p, q, _ = match_pair(feats[i], feats[i + 1], cfg.ratio)
        cp, cq = cps[(i, i + 1)]
        proj = {}
        for norm, model in ((True, "refit"), (False, "4pt")):
            _, _, info = ransac_homography(
                p, q, cfg.ransac_iters, cfg.tau, True, norm, seed=cfg.seed, solver=cfg.solver
            )
            Hm = info["H_refit"] if model == "refit" else info["H_4pt"]
            proj[(model, norm)] = apply_homography(Hm, cp)
        e_ref = np.linalg.norm(proj[("refit", True)] - cq, axis=1)
        e_4pt = np.linalg.norm(proj[("4pt", False)] - cq, axis=1)
        for k in range(len(cp)):
            cp_rows.append(
                {
                    "pair": f"{i}-{i + 1}",
                    "point": k + 1,
                    "x": float(cp[k, 0]),
                    "y": float(cp[k, 1]),
                    "x'": float(cq[k, 0]),
                    "y'": float(cq[k, 1]),
                    "err_4pt_raw": float(e_4pt[k]),
                    "err_refit_norm": float(e_ref[k]),
                }
            )
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.imshow(imgs[i + 1])
        ax.plot(cq[:, 0], cq[:, 1], "o", mfc="none", mec="yellow", ms=12, label=f"marked in frame {i + 1}")
        ax.plot(
            proj[("refit", True)][:, 0],
            proj[("refit", True)][:, 1],
            "x",
            ms=10,
            mew=2,
            label=f"H(refit, norm) * frame-{i} point",
        )
        ax.plot(
            proj[("4pt", False)][:, 0],
            proj[("4pt", False)][:, 1],
            "+",
            ms=10,
            mew=2,
            label=f"H(4pt, raw) * frame-{i} point",
        )

        _label_points(ax, cq, [f"{k + 1}: {e_ref[k]:.1f} / {e_4pt[k]:.1f} px" for k in range(len(cq))])
        ax.set_title(f"E3 pair {i}-{i + 1}: check-point error per point (refit,norm / 4pt,raw)")
        ax.legend(loc="lower left", fontsize=8)
        ax.axis("off")
        viz.savefig(fig, os.path.join(out, f"e3_checkpoints_pair{i}{i + 1}.png"))
    if cp_rows:
        print_rows(cp_rows)
        write_stats(out, cp_rows, name="checkpoint_errors")


def exp_e4(args, cfg):
    out = os.path.join(args.out, "E4")
    cps = load_checkpoints(args.checkpoints)
    imgs, grays, files = _prep(args.frames)
    feats = frame_features(files, grays, cfg)
    rows = []
    iters_list = [int(v) for v in args.e4_iters.split(",")]
    taus = [float(v) for v in args.e4_taus.split(",")]
    for i in range(len(grays) - 1):
        p, q, _ = match_pair(feats[i], feats[i + 1], cfg.ratio)
        for n_it in iters_list:
            for tau in taus:
                for run in range(args.runs):
                    H, inl, info = ransac_homography(
                        p, q, n_it, tau, cfg.refit, cfg.normalize, seed=1000 * run + 7, solver=cfg.solver
                    )
                    rows.append(
                        {
                            "pair": f"{i}-{i + 1}",
                            "iters": n_it,
                            "tau": tau,
                            "run": run,
                            "inliers": info["n_inliers"],
                            "inliers_4pt": info.get("n_inliers_4pt", 0),
                            "inliers_at_3px": int((transfer_error(H, p, q) < 3.0).sum()) if H is not None else 0,
                            "cp_error": checkpoint_error(H, cps, (i, i + 1)),
                        }
                    )
    write_stats(
        out,
        rows,
        {
            "frames": args.frames,
            "refit": cfg.refit,
            "normalize": cfg.normalize,
            "runs": args.runs,
            "note": "inliers counted with each run's own tau; "
            "inliers_at_3px counts with a common 3 px so different taus can be compared",
        },
    )
    summ = []
    for n_it in iters_list:
        for tau in taus:
            rr = [r for r in rows if r["iters"] == n_it and r["tau"] == tau]
            pairs = sorted(set(r["pair"] for r in rr))

            # 프레임 쌍별로 분산을 구한 뒤 평균
            var_in = np.mean([np.var([r["inliers"] for r in rr if r["pair"] == pr]) for pr in pairs])
            ce = [np.std([r["cp_error"] for r in rr if r["pair"] == pr]) for pr in pairs]
            summ.append(
                {
                    "iters": n_it,
                    "tau": tau,
                    "inliers_mean": float(np.mean([r["inliers"] for r in rr])),
                    "inliers_var": float(var_in),
                    "inliers_at_3px_mean": float(np.mean([r["inliers_at_3px"] for r in rr])),
                    "cp_error_mean": float(np.nanmean([r["cp_error"] for r in rr])) if cps else float("nan"),
                    "cp_error_std": float(np.nanmean(ce)) if cps else float("nan"),
                }
            )
    print_rows(summ)
    write_stats(out, summ, name="summary")
    keys = [("inliers_mean", "mean inliers"), ("inliers_var", "variance of inliers over runs")]
    if cps:
        keys += [("cp_error_mean", "check-point error (px)"), ("cp_error_std", "std of check-point error")]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.5 * len(keys), 3.8))
    for ax, (k, t) in zip(np.atleast_1d(axes), keys):
        M = np.array(
            [[next(s[k] for s in summ if s["iters"] == n and s["tau"] == tt) for tt in taus] for n in iters_list]
        )
        ax.imshow(M, cmap="viridis")
        ax.set_xticks(range(len(taus)))
        ax.set_xticklabels([f"tau={t_}" for t_ in taus])
        ax.set_yticks(range(len(iters_list)))
        ax.set_yticklabels([f"{n} it" for n in iters_list])
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                ax.text(b, a, f"{M[a, b]:.1f}", ha="center", va="center", color="w", fontsize=9)
        ax.set_title(t)
    viz.savefig(fig, os.path.join(out, "e4_grid.png"))


def exp_e5(args, cfg):
    out = os.path.join(args.out, "E5")
    imgs, grays, files = _prep(args.frames)
    feats, pairs = estimate_all_pairs(grays, cfg, keys=files)
    ref = choose_reference(len(imgs), cfg.reference)
    Hs = chain_homographies([p[0] for p in pairs], ref)
    T, size, cinfo = compute_canvas(Hs, [im.shape[:2] for im in imgs], cfg.max_canvas)
    rows = []
    crops = {}

    near_crops = {}

    far = max(range(len(imgs)), key=lambda i: abs(i - ref))
    for direction in ("forward", "inverse"):
        for interp in ("nearest", "bilinear"):
            t = time.time()
            holes_tot, fp_tot = 0, 0
            for i in range(len(imgs)):
                Hc = T @ Hs[i]
                patch, mask, origin = warp_frame(imgs[i], Hc, size, direction, interp)
                fp = footprint(Hc, imgs[i].shape[:2], origin, mask.shape)
                holes = int((fp & ~mask).sum())
                holes_tot += holes
                fp_tot += int(fp.sum())
                rows.append(
                    {
                        "direction": direction,
                        "interp": interp,
                        "frame": i,
                        "holes": holes,
                        "footprint_px": int(fp.sum()),
                        "hole_pct": 100.0 * holes / max(fp.sum(), 1),
                    }
                )
                if i == far:
                    # 그림용 사본만 uint8로 저장
                    crops[(direction, interp)] = ((np.clip(patch, 0, 1) * 255).astype(np.uint8), mask, fp)
                if abs(i - ref) == 1:
                    near_crops.setdefault(i, {})[(direction, interp)] = (patch, mask, fp, holes / max(fp.sum(), 1))
            rows.append(
                {
                    "direction": direction,
                    "interp": interp,
                    "frame": "all",
                    "holes": holes_tot,
                    "footprint_px": fp_tot,
                    "hole_pct": 100.0 * holes_tot / max(fp_tot, 1),
                    "sec": round(time.time() - t, 1),
                }
            )
    print_rows([r for r in rows if r["frame"] == "all"])
    write_stats(
        out,
        rows,
        {
            "frames": args.frames,
            "reference": ref,
            "canvas": cinfo,
            "hole": "canvas pixel whose pre-image is inside the frame but got no value",
        },
    )
    patch0, _, fp0 = crops[("inverse", "bilinear")]
    ys, xs = np.nonzero(fp0)

    cy, cx = int(np.median(ys)), int(np.percentile(xs, 90))
    s = 120
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    for ax, key in zip(axes, crops):
        patch, mask, fp = crops[key]
        c = patch[max(0, cy - s) : cy + s, max(0, cx - s) : cx + s].astype(np.float32) / 255
        hole = (fp & ~mask)[max(0, cy - s) : cy + s, max(0, cx - s) : cx + s]
        c[hole] = [1, 0, 1]
        ax.imshow(np.clip(c, 0, 1), interpolation="nearest")
        ax.set_title(f"{key[0]} / {key[1]}\nholes (magenta): {int(hole.sum())}")
        ax.axis("off")
    viz.savefig(fig, os.path.join(out, "e5_crops_far_frame.png"))
    tot = [r for r in rows if r["frame"] == "all"]
    viz.bar_table(
        [f"{r['direction']}/{r['interp']}" for r in tot],
        {"holes": [r["holes"] for r in tot]},
        "hole pixels (all frames)",
        "E5: warping",
        os.path.join(out, "e5_holes.png"),
    )
    if near_crops:
        _e5_detail_figure(near_crops, os.path.join(out, "e5_crops_building.png"))
    _e5_far_overview(crops, os.path.join(out, "e5_far_frame_overview.png"))


def _e5_far_overview(crops, path, b=8, s=100, fracs=(0.03, 0.2, 0.6)):
    keys = [("forward", "nearest"), ("forward", "bilinear"), ("inverse", "bilinear")]
    fp = crops[("inverse", "bilinear")][2]
    ys, xs = np.nonzero(fp)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

    pos = []
    for f in fracs:
        x = int(x0 + (x1 - x0) * f)
        col = ys[xs == x]
        pos.append((int((col.min() + col.max()) // 2), x))
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(3, 4, width_ratios=[3.2, 1, 1, 1])
    for r, k in enumerate(keys):
        patch, mask, fpk = crops[k]
        hole = fpk & ~mask

        def painted(ya, yb, xa, xb):
            v = patch[ya:yb, xa:xb].astype(np.float32) / 255
            v[hole[ya:yb, xa:xb]] = [1, 0, 1]
            v[~fpk[ya:yb, xa:xb]] = [1, 1, 1]
            return v

        # 메모리 절약을 위해 행 단위로 처리
        W2 = (x1 - x0) // b * b
        H2 = (y1 - y0) // b * b
        step = b * 64
        ov = np.concatenate(
            [
                painted(y0 + a, y0 + min(a + step, H2), x0, x0 + W2).reshape(-1, b, W2 // b, b, 3).mean((1, 3))
                for a in range(0, H2, step)
            ]
        )
        ov = np.clip(ov, 0, 1)
        ax = fig.add_subplot(gs[r, 0])
        ax.imshow(ov)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            f"{k[0]} / {k[1]}: whole far frame (1/{b} size), holes {100 * hole.sum() / max(fpk.sum(), 1):.0f}%"
        )
        for j, (py, px) in enumerate(pos):
            ax.add_patch(
                Rectangle(
                    ((px - s - x0) / b, (py - s - y0) / b), 2 * s / b, 2 * s / b, fill=False, ec="cyan", lw=1.5
                )
            )
            ax.text(
                (px - x0) / b,
                (py - s - y0) / b - 4,
                "ABC"[j],
                color="cyan",
                ha="center",
                va="bottom",
                fontsize=11,
                weight="bold",
            )

            crop = np.clip(painted(py - s, py + s, px - s, px + s), 0, 1)
            hc, inside = hole[py - s : py + s, px - s : px + s], fpk[py - s : py + s, px - s : px + s]
            a = fig.add_subplot(gs[r, 1 + j])
            a.imshow(crop, interpolation="nearest")
            a.set_xticks([])
            a.set_yticks([])
            a.set_title(f"{'ABC'[j]}: holes {100 * hc.sum() / max(inside.sum(), 1):.0f}%", fontsize=10)
    fig.tight_layout()
    viz.savefig(fig, path)


def _e5_detail_figure(near_crops, path, s=150, z=24):
    fi = max(near_crops, key=lambda i: near_crops[i][("forward", "nearest")][3])
    cr = near_crops[fi]
    ref_patch, _, fp, _ = cr[("inverse", "bilinear")]
    _, fmask, _, _ = cr[("forward", "nearest")]
    g = ref_patch.mean(axis=2) if ref_patch.ndim == 3 else ref_patch
    gy, gx = np.gradient(g)
    edge = np.hypot(gx, gy)
    hole = fp & ~fmask

    def box_mean(a):
        ii = np.pad(a.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        n = 2 * s
        return (ii[n:, n:] - ii[:-n, n:] - ii[n:, :-n] + ii[:-n, :-n]) / (n * n)

    e_m, f_m, h_m = box_mean(edge), box_mean(fp), box_mean(hole)

    # hole 비율이 3~60%인 영역 중 평균 gradient 크기가 가장 큰 곳을 확대
    ok = (f_m > 0.999) & (h_m > 0.03) & (h_m < 0.6)
    score = np.where(ok, e_m, -1)
    y0, x0 = np.unravel_index(np.argmax(score), score.shape)
    if score[y0, x0] < 0:
        y0, x0 = np.unravel_index(np.argmax(np.where(f_m > 0.999, e_m, -1)), e_m.shape)
    order = [("forward", "nearest"), ("forward", "bilinear"), ("inverse", "nearest"), ("inverse", "bilinear")]
    zy, zx = s - z // 2, s - z // 2
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
    for j, key in enumerate(order):
        patch, mask, fpk, _ = cr[key]
        c = patch[y0 : y0 + 2 * s, x0 : x0 + 2 * s].copy()
        hc = (fpk & ~mask)[y0 : y0 + 2 * s, x0 : x0 + 2 * s]
        c[hc] = [1, 0, 1]
        c = np.clip(c, 0, 1)
        axes[0, j].imshow(c, interpolation="nearest")
        axes[0, j].add_patch(Rectangle((zx - 0.5, zy - 0.5), z, z, fill=False, ec="cyan", lw=1.5))
        axes[0, j].set_title(f"{key[0]} / {key[1]}\nholes (magenta): {100 * hc.mean():.1f}% of crop")
        axes[1, j].imshow(c[zy : zy + z, zx : zx + z], interpolation="nearest")
        axes[1, j].set_title(f"zoom of cyan box ({z}x{z} px)")
        for a in axes[:, j]:
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle(
        f"E5: frame {fi} (next to the reference), same {2 * s}x{2 * s} px canvas region for all four methods"
    )
    viz.savefig(fig, path)


def exp_e6(args, cfg):
    out = os.path.join(args.out, "E6")
    imgs, grays, files = _prep(args.frames)
    feats, pairs = estimate_all_pairs(grays, cfg, keys=files)
    rows = []
    panos = {}
    for band in (0, 10, 50, 200, "full"):
        c = replace(cfg, band=band)
        st = {}
        pano, mask, info = stitch(imgs, [p[0] for p in pairs], c, st)
        panos[band] = (pano, mask, st)
        save_image(os.path.join(out, f"pano_band_{band}.jpg"), crop_to_mask(pano, mask))
        rows.append(
            {
                "band": band,
                "seam_mean": float(np.mean(st["seam"])),
                "ghost_mean": float(np.mean(st["ghost"])),
                **{f"seam_{k}": v for k, v in enumerate(st["seam"])},
                **{f"ghost_{k}": v for k, v in enumerate(st["ghost"])},
            }
        )
    print_rows(rows, ["band", "seam_mean", "ghost_mean"])
    write_stats(
        out,
        rows,
        {
            "frames": args.frames,
            "seam": "mean over rows of max |I1-I2|*|d alpha/dx|",
            "ghost": "mean over overlap of 2 min(alpha,1-alpha)|I1-I2|",
            "blend order": "reference first, then outwards; index k = k-th blend",
        },
    )
    st0 = panos[0][2]
    x0, y0, x1, y1 = st0["overlap_bbox"][0]
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    s = 200
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
    for ax, band in zip(axes, panos):
        pano = panos[band][0]
        ax.imshow(np.clip(pano[max(0, cy - s) : cy + s, max(0, cx - s) : cx + s], 0, 1))
        ax.set_title(f"band {band}")
        ax.axis("off")
    viz.savefig(fig, os.path.join(out, "e6_seam_crops.png"))
    viz.bar_table(
        [str(r["band"]) for r in rows],
        {"seam": [r["seam_mean"] for r in rows], "ghost": [r["ghost_mean"] for r in rows]},
        "intensity (0-1)",
        "E6: blending band width",
        os.path.join(out, "e6_scores.png"),
    )


def exp_e7(args, cfg):
    out = os.path.join(args.out, "E7")
    files_all = list_frames(args.frames)
    src = src_frame_numbers(args.frames, files_all)
    if None in src:
        raise SystemExit("E7 needs summary.json from extract_frames.py --every 5 in the frames folder")
    base = src[1] - src[0]
    intervals = [int(v) for v in args.e7_intervals.split(",")]

    # 모든 간격에서 같은 구간을 비교하려면 A와 B가 각 간격의 공배수여야 한다.
    L = int(np.lcm.reduce(intervals))
    B = max(s for s in src if s % L == 0) if args.e7_end is None else args.e7_end
    A = B - args.e7_span
    print(f"  base interval {base}, accumulated error measured on the chain from src {A} to src {B}")
    idx_of = {s: k for k, s in enumerate(src)}

    # 누적 오차의 기준은 B에서 A로 직접 추정한 homography
    fileA, fileB = files_all[idx_of[A]], files_all[idx_of[B]]
    gA, gB = to_gray(read_rgb(fileA)), to_gray(read_rgb(fileB))
    fA, fB = frame_features([fileA, fileB], [gA, gB], cfg)
    H_direct, info_d = estimate_pair(fB, fA, replace(cfg, ransac_iters=5000))
    h, w = gA.shape
    gy, gx = np.mgrid[0:h:20, 0:w:20]
    grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    inA = apply_homography(H_direct, grid)
    keep = (inA[:, 0] >= 0) & (inA[:, 0] < w) & (inA[:, 1] >= 0) & (inA[:, 1] < h)
    grid = grid[keep]

    cps = load_checkpoints(args.e7_checkpoints)
    rows = []
    for N in intervals:
        sel = [k for k, s in enumerate(src) if s % N == 0]
        files = [files_all[k] for k in sel]
        ss = [src[k] for k in sel]
        grays = [to_gray(read_rgb(f)) for f in files]
        feats = frame_features(files, grays, cfg)
        inl, Hpair = [], []
        for i in range(len(files) - 1):
            H, info = estimate_pair(feats[i], feats[i + 1], cfg)
            inl.append(info["n_inliers"] if H is not None else 0)
            Hpair.append(H)

        # A에서 B로 chaining한 뒤 역행렬로 방향을 맞춘다.
        a, b = ss.index(A), ss.index(B)
        Hc = np.eye(3)
        for i in range(a, b):
            Hc = Hpair[i] @ Hc
        H_chain_BA = np.linalg.inv(Hc)
        H_chain_BA /= abs(H_chain_BA[2, 2])
        drift = np.linalg.norm(apply_homography(H_chain_BA, grid) - apply_homography(H_direct, grid), axis=1)
        row = {
            "interval": N,
            "frames": len(files),
            "pairs": len(files) - 1,
            "inliers_mean": float(np.mean(inl)),
            "inliers_min": int(np.min(inl)),
            "hops_A_to_B": b - a,
            "accum_err_vs_direct_mean": float(drift.mean()),
            "accum_err_vs_direct_max": float(drift.max()),
        }
        if (A, B) in cps:
            pA, pB = cps[(A, B)]
            row["accum_err_checkpoints"] = float(np.mean(np.linalg.norm(apply_homography(Hc, pA) - pB, axis=1)))
        rows.append(row)
        write_stats(
            out,
            [{"pair": f"{ss[i]}-{ss[i + 1]}", "inliers": inl[i]} for i in range(len(inl))],
            name=f"pairs_every{N}",
        )
    print_rows(rows)
    write_stats(
        out,
        rows,
        {
            "frames": args.frames,
            "A_src": A,
            "B_src": B,
            "direct_inliers": info_d["n_inliers"],
            "accum_err": "distance (px, in frame A) between grid points of frame B mapped by the "
            "chained H and by the direct one-hop H(B->A)",
        },
    )
    viz.bar_table(
        [str(r["interval"]) for r in rows],
        {"mean inliers per pair": [r["inliers_mean"] for r in rows]},
        "inliers",
        "E7: inliers per pair vs frame interval",
        os.path.join(out, "e7_inliers.png"),
    )
    viz.bar_table(
        [str(r["interval"]) for r in rows],
        {"accumulated error (px)": [r["accum_err_vs_direct_mean"] for r in rows]},
        "pixels",
        f"E7: chained vs direct H, src {A}->{B}",
        os.path.join(out, "e7_accum_error.png"),
    )


def _quad_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def exp_e8(args, cfg):
    out = os.path.join(args.out, "E8")
    rows, panos = [], []

    def run_set(set_name, frames_dir, step, refs):
        imgs, grays, files = _prep(frames_dir, step)
        feats, pairs = estimate_all_pairs(grays, cfg, keys=files)
        src = src_frame_numbers(frames_dir, files)
        for mode in refs:
            c = replace(cfg, reference=mode)
            pano, mask, info = stitch(imgs, [p[0] for p in pairs], c, {})
            tag = f"{set_name}_ref_{mode}"
            img = crop_to_mask(pano, mask)
            save_image(os.path.join(out, f"pano_{tag}.jpg"), img)
            panos.append(
                (
                    f"{set_name} ({len(imgs)} frames), ref = {mode} (index {info['reference']}, "
                    f"source frame {src[info['reference']]}), canvas {info['canvas_w']}x{info['canvas_h']}"
                    + (
                        f" [capped; uncapped {info['uncapped_w']:.0f}x{info['uncapped_h']:.0f}]"
                        if info["capped"]
                        else ""
                    ),
                    img,
                )
            )
            h, w = imgs[0].shape[:2]
            for end, i in (("first", 0), ("last", len(imgs) - 1)):
                q, ww = project(info["H_to_ref"][i], _corners(h, w))
                stretch = _quad_area(q) / (w * h) if np.all(ww > 0) else float("inf")
                rows.append(
                    {
                        "set": set_name,
                        "n_frames": len(imgs),
                        "reference": mode,
                        "ref_index": info["reference"],
                        "ref_src_frame": src[info["reference"]],
                        "end_frame": end,
                        "frame_index": i,
                        "area_stretch": stretch,
                        "behind_horizon": bool(np.any(ww <= 0)),
                        "canvas_w": info["canvas_w"],
                        "canvas_h": info["canvas_h"],
                        "uncapped_w": info["uncapped_w"],
                        "uncapped_h": info["uncapped_h"],
                        "capped": info["capped"],
                    }
                )

    refs = [r.strip() for r in args.e8_refs.split(",") if r.strip()]
    run_set("default", args.frames, args.step, refs)
    dense_step = args.e8_dense_step
    if dense_step and os.path.isdir(args.set1_every5):
        run_set(f"every{5 * dense_step}", args.set1_every5, dense_step, ["middle"])
    print_rows(rows)
    write_stats(
        out,
        rows,
        {
            "frames": args.frames,
            "step": args.step,
            "max_canvas": cfg.max_canvas,
            "refs": refs,
            "dense_step": dense_step,
            "area_stretch": "area of the warped frame / original area",
        },
    )

    fig, axes = plt.subplots(len(panos), 1, figsize=(12, 3.2 * len(panos)))
    for ax, (title, img) in zip(np.atleast_1d(axes), panos):
        k = max(1, int(np.ceil(max(img.shape[:2]) / 1600)))
        ax.imshow(np.clip(img[::k, ::k], 0, 1))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    viz.savefig(fig, os.path.join(out, "e8_compare.png"))


def exp_e9(args, cfg):
    out = os.path.join(args.out, "E9")
    cps = load_checkpoints(args.checkpoints)
    imgs, grays, files = _prep(args.frames, args.step)
    feats, pairs = estimate_all_pairs(grays, cfg, keys=files)
    rows = []
    for i, (H, info) in enumerate(pairs):
        p, q, inl = info["p"], info["q"], info["inliers"]
        err = transfer_error(H, p, q)
        rows.append(
            {
                "pair": f"{i}-{i + 1}",
                "matches": info["n_matches"],
                "inliers": info["n_inliers"],
                "inlier_ratio": info["inlier_ratio"],
                "inlier_rmse": info.get("inlier_rmse", float("nan")),
                "median_err_all_matches": float(np.median(err)),
                "cp_error": checkpoint_error(H, cps, (i, i + 1)),
            }
        )
        viz.draw_matches(
            imgs[i],
            imgs[i + 1],
            p,
            q,
            inl,
            f"Set 2 pair {i}-{i + 1}: {info['n_matches']} matches, {info['n_inliers']} inliers",
            os.path.join(out, f"matches_{i}{i + 1}.png"),
        )
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.imshow(imgs[i])
        sc = ax.scatter(p[:, 0], p[:, 1], c=np.minimum(err, 30), cmap="jet", s=12)
        plt.colorbar(sc, ax=ax, label="|H p - q| (px, clipped at 30)")
        ax.set_title(f"pair {i}-{i + 1}: transfer error of every match under the RANSAC homography")
        ax.axis("off")
        viz.savefig(fig, os.path.join(out, f"residuals_{i}{i + 1}.png"))

    cp_rows = []
    for i, (H, info) in enumerate(pairs):
        if (i, i + 1) not in cps:
            continue
        cp, cq = cps[(i, i + 1)]
        pr = apply_homography(H, cp)
        e = np.linalg.norm(pr - cq, axis=1)
        for k in range(len(cp)):
            cp_rows.append(
                {
                    "pair": f"{i}-{i + 1}",
                    "point": k + 1,
                    "x": float(cp[k, 0]),
                    "y": float(cp[k, 1]),
                    "x'": float(cq[k, 0]),
                    "y'": float(cq[k, 1]),
                    "Hx": float(pr[k, 0]),
                    "Hy": float(pr[k, 1]),
                    "err": float(e[k]),
                }
            )
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.imshow(imgs[i + 1])
        for k in range(len(cq)):
            ax.plot([cq[k, 0], pr[k, 0]], [cq[k, 1], pr[k, 1]], "-", color="red", lw=1.5)
        ax.plot(cq[:, 0], cq[:, 1], "o", mfc="none", mec="yellow", ms=12, mew=2, label=f"marked in frame {i + 1}")
        ax.plot(pr[:, 0], pr[:, 1], "x", color="red", ms=10, mew=2, label=f"H * frame-{i} point")
        _label_points(ax, cq, [f"{k + 1}: {e[k]:.1f} px" for k in range(len(cq))])
        ax.set_xlim(0, imgs[i + 1].shape[1])
        ax.set_ylim(imgs[i + 1].shape[0], 0)
        ax.set_title(f"E9 pair {i}-{i + 1}: check-point error per point (line = error)")
        ax.legend(loc="lower left", fontsize=8)
        ax.axis("off")
        viz.savefig(fig, os.path.join(out, f"e9_checkpoints_pair{i}{i + 1}.png"))
    if cp_rows:
        print_rows(cp_rows, ["pair", "point", "x", "y", "x'", "y'", "err"])
        write_stats(out, cp_rows, name="checkpoint_errors")
    stats = {}
    pano, mask, info = stitch(imgs, [p[0] for p in pairs], cfg, stats)
    save_image(os.path.join(out, "pano_set2.jpg"), crop_to_mask(pano, mask))
    print_rows(rows)
    write_stats(
        out,
        rows,
        {
            "frames": args.frames,
            "blend": stats,
            "canvas": {k: v for k, v in info.items() if k not in ("H_to_ref", "T_offset")},
        },
    )


def exp_crosscheck(args, cfg):
    # 같은 correspondence로 OpenCV와 비교
    out = os.path.join(args.out, "crosscheck")
    cps = load_checkpoints(args.checkpoints)
    imgs, grays, files = _prep(args.frames)
    feats, pairs = estimate_all_pairs(grays, cfg, keys=files)
    rows = []
    h, w = grays[0].shape
    corners = _corners(h, w)
    for i, (H, info) in enumerate(pairs):
        Hcv, m = cv2.findHomography(
            info["p"].astype(np.float32), info["q"].astype(np.float32), cv2.RANSAC, cfg.tau
        )
        d = np.linalg.norm(apply_homography(H, corners) - apply_homography(Hcv, corners), axis=1)
        patch, mask, origin = warp_frame(imgs[i], H, (w, h), "inverse", "bilinear")
        full = np.zeros_like(imgs[i])
        fm = np.zeros((h, w), bool)
        x0, y0 = origin
        full[y0 : y0 + patch.shape[0], x0 : x0 + patch.shape[1]] = patch
        fm[y0 : y0 + patch.shape[0], x0 : x0 + patch.shape[1]] = mask
        cvw = cv2.warpPerspective(imgs[i], H, (w, h), flags=cv2.INTER_LINEAR)
        inner = fm & (cv2.erode(fm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        rows.append(
            {
                "pair": f"{i}-{i + 1}",
                "inliers_ours": info["n_inliers"],
                "inliers_cv2": int(m.sum()),
                "corner_diff_px_mean": float(d.mean()),
                "corner_diff_px_max": float(d.max()),
                "cp_error_ours": checkpoint_error(H, cps, (i, i + 1)),
                "cp_error_cv2": checkpoint_error(Hcv, cps, (i, i + 1)),
                "warp_mean_abs_diff_vs_cv2": float(np.abs(full - cvw)[inner].mean()),
            }
        )
    print_rows(rows)
    write_stats(out, rows)


EXPERIMENTS = {
    "E1a": exp_e1a,
    "E1b": exp_e1b,
    "E2": exp_e2,
    "E3": exp_e3,
    "E4": exp_e4,
    "E5": exp_e5,
    "E6": exp_e6,
    "E7": exp_e7,
    "E8": exp_e8,
    "E9": exp_e9,
    "crosscheck": exp_crosscheck,
}

EXTRA_COMMANDS = {"E1b-replot": exp_e1b_replot}
