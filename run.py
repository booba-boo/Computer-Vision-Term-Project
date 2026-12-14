#!/usr/bin/env python3
"""파노라마 생성 및 실험 실행

python run.py
python run.py --improve all --out results_improved
python run.py --exp E2,E3
python run.py --exp all
python run.py --exp E1b-replot
"""

import argparse
import os
import time

from panorama.sift_detector import SiftOptions, IMPROVEMENTS
from panorama.pipeline import Config, run_panorama
from panorama.experiments import EXPERIMENTS, EXTRA_COMMANDS, write_stats, print_rows


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--exp",
        default=None,
        help="실험 ID를 쉼표로 구분. 전체는 all, 생략 시 파노라마 생성",
    )
    p.add_argument("--out", default="results")
    p.add_argument("--set1", default="data/set1_frames")
    p.add_argument("--set1-every5", default="data/set1_every5")
    p.add_argument("--set2", default="data/set2_every165", help="E9 프레임 폴더")
    p.add_argument("--checkpoints", default=None, help="checkpoint JSON 경로 (E9는 Set 2, 나머지는 Set 1)")
    p.add_argument("--frames", default=None, help="입력 프레임 폴더")
    p.add_argument("--step", type=int, default=1, help="프레임 선택 간격 (파노라마, E8, E9)")

    p.add_argument("--detector", default="sift", choices=["sift", "harris"])
    p.add_argument("--ratio", default="0.75", help="ratio test 임계값 (off로 비활성화)")
    p.add_argument("--iters", type=int, default=1000, help="RANSAC 반복 횟수")
    p.add_argument("--tau", type=float, default=3.0, help="RANSAC inlier 판정 거리 (픽셀)")
    p.add_argument("--no-refit", action="store_true", help="최종 homography로 4점 모델 사용")
    p.add_argument("--no-normalize", action="store_true", help="Hartley 정규화 없이 DLT")
    p.add_argument("--solver", default="eig", choices=["eig", "svd"])
    p.add_argument("--reference", default="middle")
    p.add_argument("--warp", default="inverse", choices=["inverse", "forward"])
    p.add_argument("--interp", default="bilinear", choices=["bilinear", "nearest"])
    p.add_argument("--band", default="50", help="blending 폭 (px 또는 full)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-canvas", type=int, default=10000)

    p.add_argument("--octaves", type=int, default=4)
    p.add_argument("--scales", type=int, default=3)
    p.add_argument("--contrast", type=float, default=0.01, help="DoG contrast threshold (밝기 0~1)")
    p.add_argument(
        "--improve", default="", help="SIFT 옵션을 쉼표로 구분. " + ", ".join(IMPROVEMENTS) + ", all"
    )

    p.add_argument(
        "--e1a-factors",
        default=None,
        help="E1a 축소 배율을 쉼표로 구분. 결과는 E1a_extra/에 저장",
    )
    p.add_argument("--test-frame", type=int, default=1, help="E1a/E1b 입력 프레임 인덱스 (0부터 시작)")
    p.add_argument("--e1b-order", default=None, help="E1b의 SIFT 옵션 적용 순서")
    p.add_argument("--e2-iters", type=int, default=2000)
    p.add_argument("--runs", type=int, default=10, help="E3/E4의 RANSAC 실행 횟수")
    p.add_argument("--e4-iters", default="20,100,500")
    p.add_argument("--e4-taus", default="1,3,10")
    p.add_argument("--e7-intervals", default="5,15,30,60")
    p.add_argument("--e7-span", type=int, default=240, help="E7 시작점 A와 끝점 B의 원본 프레임 번호 차이")
    p.add_argument("--e7-end", type=int, default=None, help="E7 끝점 B의 원본 프레임 번호")
    p.add_argument(
        "--e8-refs", default="first,1,2,last", help="E8 reference frame 목록 (first, middle, last 또는 인덱스)"
    )
    p.add_argument(
        "--e8-dense-step",
        type=int,
        default=3,
        help="E8 추가 실험의 set1_every5 선택 간격 (0이면 생략)",
    )
    p.add_argument(
        "--e7-checkpoints", default=None, help="E7 checkpoint JSON 경로 (키는 원본 프레임 번호 A-B)"
    )
    return p.parse_args()


def make_config(a):
    imp = IMPROVEMENTS if a.improve == "all" else [s for s in a.improve.split(",") if s]
    for s in imp:
        if s not in IMPROVEMENTS:
            raise SystemExit(f"unknown improvement {s}")
    sift = SiftOptions(
        n_octaves=a.octaves, scales_per_octave=a.scales, contrast_threshold=a.contrast, **{k: True for k in imp}
    )
    band = a.band if a.band == "full" else int(a.band)
    return Config(
        detector=a.detector,
        ratio=None if a.ratio == "off" else float(a.ratio),
        ransac_iters=a.iters,
        tau=a.tau,
        refit=not a.no_refit,
        normalize=not a.no_normalize,
        solver=a.solver,
        reference=a.reference,
        warp=a.warp,
        interp=a.interp,
        band=band,
        seed=a.seed,
        max_canvas=a.max_canvas,
        sift=sift,
    )


DEFAULT_FRAMES = {"E7": "set1_every5", "E9": "set2"}


def main():
    a = parse_args()
    cfg = make_config(a)
    if not a.exp:
        a.frames = a.frames or a.set1
        out = os.path.join(a.out, "panorama")
        t = time.time()
        r = run_panorama(a.frames, cfg, out, a.step)
        rows = []
        for i, (_, info) in enumerate(r["pairs"]):
            rows.append(
                {
                    "pair": f"{i}-{i + 1}",
                    "kp_a": len(r["feats"][i][0]),
                    "kp_b": len(r["feats"][i + 1][0]),
                    "matches": info["n_matches"],
                    "inliers": info["n_inliers"],
                    "inlier_ratio": info["inlier_ratio"],
                    "inlier_rmse": info.get("inlier_rmse"),
                }
            )
        print_rows(rows)
        info = {k: v for k, v in r["info"].items() if k not in ("H_to_ref", "T_offset")}
        write_stats(
            out,
            rows,
            {
                "config": cfg.to_dict(),
                "frames": a.frames,
                "canvas": info,
                "pair_H": [p[0] for p in r["pairs"]],
                "blend": r["blend_stats"],
                "seconds": round(time.time() - t, 1),
            },
        )
        print(f"  panorama -> {out}/panorama.jpg  ({time.time() - t:.0f} s)")
        return

    names = list(EXPERIMENTS) if a.exp == "all" else a.exp.split(",")
    user_frames, user_cp = a.frames, a.checkpoints
    commands = {**EXPERIMENTS, **EXTRA_COMMANDS}
    for name in names:
        if name not in commands:
            raise SystemExit(f"unknown experiment {name}")

        a.frames = user_frames or getattr(a, DEFAULT_FRAMES.get(name, "set1"))
        a.checkpoints = user_cp or ("data/checkpoints_set2.json" if name == "E9" else "data/checkpoints_set1.json")
        print(f"== {name}  frames={a.frames}")
        t = time.time()
        commands[name](a, cfg)
        print(f"   {name} done in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
