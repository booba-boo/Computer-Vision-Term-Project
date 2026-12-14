import glob
import json
import os
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

from .sift_detector import SiftOptions
from .features import extract_features
from .matching import match_ratio
from .homography import ransac_homography
from .chaining import chain_homographies, choose_reference
from .warping import compute_canvas, warp_frame
from .blending import blend_into


@dataclass
class Config:
    detector: str = "sift"
    ratio: float = 0.75  # None이면 ratio test 생략
    ransac_iters: int = 1000
    tau: float = 3.0
    refit: bool = True
    normalize: bool = True
    solver: str = "eig"
    reference: str = "middle"
    warp: str = "inverse"
    interp: str = "bilinear"
    band: object = 50  # 픽셀 단위. full은 행별 전체 중첩 폭
    seed: int = 0
    max_canvas: int = 10000
    sift: SiftOptions = field(default_factory=SiftOptions)

    def to_dict(self):
        return asdict(self)


def list_frames(folder):
    files = sorted(glob.glob(os.path.join(folder, "frame_*.jpg")) + glob.glob(os.path.join(folder, "frame_*.png")))
    if not files:
        raise FileNotFoundError(f"no frame_*.jpg in {folder}")
    return files


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def load_frames(folder, step=1):
    files = list_frames(folder)[::step]
    return [read_rgb(f) for f in files], files


def src_frame_numbers(folder, files):
    try:
        with open(os.path.join(folder, "summary.json")) as f:
            saved = {s["file"]: s["src_frame"] for s in json.load(f)["saved"]}
        return [saved.get(os.path.basename(p)) for p in files]
    except Exception:
        return [None] * len(files)


def to_gray(rgb):
    return cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def save_image(path, rgb):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(np.clip(rgb * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


_FEAT_CACHE = {}


def features_cached(key, gray, detector, sift_opts):
    # detector와 SIFT 설정별로 캐시 분리
    k = (key, detector, tuple(sorted(sift_opts.to_dict().items())))
    if k not in _FEAT_CACHE:
        _FEAT_CACHE[k] = extract_features(gray, detector, sift_opts)
    return _FEAT_CACHE[k]


def match_pair(feat_a, feat_b, ratio):
    xa, da, _ = feat_a
    xb, db, _ = feat_b
    m, _ = match_ratio(da, db, ratio)
    return xa[m[:, 0]], xb[m[:, 1]], m


def estimate_pair(feat_a, feat_b, cfg):
    # H는 프레임 A에서 B로 가는 homography
    p, q, m = match_pair(feat_a, feat_b, cfg.ratio)
    H, inl, info = ransac_homography(
        p, q, cfg.ransac_iters, cfg.tau, cfg.refit, cfg.normalize, seed=cfg.seed, solver=cfg.solver
    )
    info.update(p=p, q=q, inliers=inl, matches=m)
    return H, info


def estimate_all_pairs(grays, cfg, keys=None):
    keys = keys or list(range(len(grays)))
    feats = [features_cached(k, g, cfg.detector, cfg.sift) for k, g in zip(keys, grays)]
    pairs = []
    for i in range(len(grays) - 1):
        H, info = estimate_pair(feats[i], feats[i + 1], cfg)
        if H is None:
            raise RuntimeError(f"pair {i}-{i + 1}: fewer than 4 matches, cannot estimate H")
        pairs.append((H, info))
    return feats, pairs


def stitch(imgs, pair_H, cfg, stats=None):
    ref = choose_reference(len(imgs), cfg.reference)
    Hs = chain_homographies(pair_H, ref)
    shapes = [im.shape[:2] for im in imgs]

    T, size, cinfo = compute_canvas(Hs, shapes, cfg.max_canvas)
    W, Hh = size
    canvas = np.zeros((Hh, W, 3), np.float32)
    cmask = np.zeros((Hh, W), bool)

    # 항상 겹치는 영역이 생기도록 reference frame부터 양쪽으로 확장
    order = [ref] + [i for k in range(1, len(imgs)) for i in (ref - k, ref + k) if 0 <= i < len(imgs)]
    for i in order:
        Hc = T @ Hs[i]
        patch, pmask, origin = warp_frame(imgs[i], Hc, size, cfg.warp, cfg.interp)
        blend_into(canvas, cmask, patch, pmask, origin, cfg.band, stats)
    info = {"reference": ref, "H_to_ref": Hs, "T_offset": T, **cinfo, "order": order}
    return canvas, cmask, info


def crop_to_mask(img, mask):
    ys, xs = np.nonzero(mask)
    return img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def run_panorama(frames_dir, cfg, out_dir, step=1):
    imgs, files = load_frames(frames_dir, step)
    grays = [to_gray(im) for im in imgs]
    feats, pairs = estimate_all_pairs(grays, cfg, keys=files)
    stats = {}
    pano, mask, info = stitch(imgs, [p[0] for p in pairs], cfg, stats)
    save_image(os.path.join(out_dir, "panorama.jpg"), crop_to_mask(pano, mask))
    return {
        "files": files,
        "feats": feats,
        "pairs": pairs,
        "pano": pano,
        "mask": mask,
        "info": info,
        "blend_stats": stats,
        "imgs": imgs,
        "grays": grays,
    }
