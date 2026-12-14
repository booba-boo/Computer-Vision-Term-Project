import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from panorama.experiments import _prep, frame_features, _quad_area
from panorama.pipeline import Config, match_pair
from panorama.homography import ransac_homography


def convex_hull(pts):

    # Andrew의 monotone chain으로 convex hull 계산
    pts = np.unique(pts, axis=0)
    if len(pts) < 3:
        return pts

    def half(points):
        out = []
        for p in points:
            while len(out) >= 2:
                (ax, ay), (bx, by) = out[-1] - out[-2], p - out[-2]
                if ax * by - ay * bx > 0:
                    break
                out.pop()
            out.append(p)
        return out

    lower, upper = half(pts), half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def main():
    frames = sys.argv[1] if len(sys.argv) > 1 else "data/set1_frames"
    cfg = Config()
    imgs, grays, files = _prep(frames)
    feats = frame_features(files, grays, cfg)
    h, w = grays[0].shape
    print("tau | edge share (left/right 20%) | hull area / image | inliers")
    for tau in (1.0, 3.0, 10.0):
        edge, hull, n = [], [], []
        for i in range(len(grays) - 1):
            p, q, _ = match_pair(feats[i], feats[i + 1], cfg.ratio)

            # E4와 동일한 seed 사용
            for run in range(10):
                H, inl, info = ransac_homography(
                    p, q, 500, tau, cfg.refit, cfg.normalize, seed=1000 * run + 7, solver=cfg.solver
                )
                pts = p[inl]
                x = pts[:, 0]
                edge.append(np.mean((x < 0.2 * w) | (x > 0.8 * w)))
                hull.append(_quad_area(convex_hull(pts)) / (w * h))
                n.append(len(pts))
        print(f"{tau:4.0f} | {np.mean(edge):.3f} | {np.mean(hull):.3f} | {np.mean(n):.1f}")


if __name__ == "__main__":
    main()
