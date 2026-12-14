import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from panorama.sift_detector import SiftOptions, IMPROVEMENTS
from panorama.features import extract_features
from panorama.experiments import test_copies, score_copy


def main():
    g8 = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
    g = g8.astype(np.float32) / 255
    tests = test_copies(g8)

    versions = {
        "Baseline": {},
        "+ multi_orient": {"multi_orient": True},
        "All": {k: True for k in IMPROVEMENTS},
        "All - multi_orient": {**{k: True for k in IMPROVEMENTS}, "multi_orient": False},
    }
    print("version | correct (raw -> dedup) | mean prec (raw -> dedup)")
    for name, flags in versions.items():
        opts = SiftOptions(**flags)
        xa, da, _ = extract_features(g, "sift", opts)
        cr = cd = 0
        pr, pd = [], []
        for c, T in tests.values():
            xb, ma, ok = score_copy(xa, da, c, T, "sift", opts, 0.75)

            # 두 영상에서 반올림한 좌표가 모두 같으면 방향이 달라도 한 쌍으로 센다.
            key = np.round(np.hstack([xa[ma[:, 0]], xb[ma[:, 1]]])).astype(int)
            _, idx = np.unique(key, axis=0, return_index=True)
            cr += int(ok.sum())
            cd += int(ok[idx].sum())
            pr.append(ok.mean() if len(ok) else 0)
            pd.append(ok[idx].mean() if len(idx) else 0)
        print(
            f"{name} | {cr} -> {cd} ({100 * (cr - cd) / max(cr, 1):.1f}% 중복) | {np.mean(pr):.3f} -> {np.mean(pd):.3f}"
        )


if __name__ == "__main__":
    main()
