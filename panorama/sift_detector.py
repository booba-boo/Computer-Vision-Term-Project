from dataclasses import asdict, dataclass

import numpy as np

from .filters import gaussian_blur, max_filter2d, min_filter2d, upsample2x


@dataclass
class SiftOptions:
    n_octaves: int = 4
    scales_per_octave: int = 3
    sigma0: float = 1.6
    assumed_blur: float = 0.5
    contrast_threshold: float = 0.01  # 밝기 [0, 1] 기준
    max_points: int = 8000

    upsample: bool = False
    subpixel: bool = False
    edge_reject: bool = False
    scale_window: bool = False
    orient_gauss: bool = False
    orient_interp: bool = False
    multi_orient: bool = False
    desc_gauss: bool = False
    trilinear: bool = False
    clip: bool = False
    rootsift: bool = False
    edge_r: float = 10.0

    def to_dict(self):
        return asdict(self)


# E1b 옵션 적용 순서
IMPROVEMENTS = [
    "scale_window",
    "orient_gauss",
    "orient_interp",
    "multi_orient",
    "desc_gauss",
    "trilinear",
    "clip",
    "subpixel",
    "edge_reject",
    "upsample",
    "rootsift",
]


def build_gaussian_scale_space(gray, opts):
    # 위아래 DoG level까지 비교하려면 Gaussian 영상 s+3장이 필요하다.
    s = opts.scales_per_octave
    img = gray.astype(np.float32)
    blur = opts.assumed_blur
    if opts.upsample:
        img = upsample2x(img)
        blur *= 2.0

    base = gaussian_blur(img, np.sqrt(max(opts.sigma0**2 - blur**2, 0.01)))

    sig = [opts.sigma0 * 2.0 ** (i / s) for i in range(s + 3)]
    octaves = []
    for o in range(opts.n_octaves):
        levels = [base]
        for i in range(1, s + 3):
            inc = np.sqrt(sig[i] ** 2 - sig[i - 1] ** 2)
            levels.append(gaussian_blur(levels[-1], inc))
        octaves.append(np.stack(levels))

        # levels[s]를 절반으로 축소해 다음 octave의 첫 영상으로 사용
        base = levels[s][::2, ::2]
        if min(base.shape) < 16:
            break
    return octaves


def difference_of_gaussians(octaves):
    return [o[1:] - o[:-1] for o in octaves]


def _dog_derivatives(D, level, y, x):
    # 배열은 (level, y, x), gradient와 Hessian은 (x, y, level) 순서
    c = D[level, y, x]

    dx = (D[level, y, x + 1] - D[level, y, x - 1]) / 2
    dy = (D[level, y + 1, x] - D[level, y - 1, x]) / 2
    ds = (D[level + 1, y, x] - D[level - 1, y, x]) / 2

    dxx = D[level, y, x + 1] + D[level, y, x - 1] - 2 * c
    dyy = D[level, y + 1, x] + D[level, y - 1, x] - 2 * c
    dss = D[level + 1, y, x] + D[level - 1, y, x] - 2 * c

    dxy = (D[level, y + 1, x + 1] - D[level, y + 1, x - 1] - D[level, y - 1, x + 1] + D[level, y - 1, x - 1]) / 4
    dxs = (D[level + 1, y, x + 1] - D[level + 1, y, x - 1] - D[level - 1, y, x + 1] + D[level - 1, y, x - 1]) / 4
    dys = (D[level + 1, y + 1, x] - D[level + 1, y - 1, x] - D[level - 1, y + 1, x] + D[level - 1, y - 1, x]) / 4
    g = np.stack([dx, dy, ds], 1).astype(np.float64)
    H = np.stack(
        [np.stack([dxx, dxy, dxs], 1), np.stack([dxy, dyy, dys], 1), np.stack([dxs, dys, dss], 1)], 1
    ).astype(np.float64)
    return c.astype(np.float64), g, H


def _refine_subpixel(D, level, y, x, thr, n_iter=5):
    # DoG를 2차식으로 근사해 극점까지의 변위 계산
    L, H, W = D.shape
    level = level.astype(np.int64).copy()
    y = y.astype(np.int64).copy()
    x = x.astype(np.int64).copy()
    n = len(x)
    converged = np.zeros(n, bool)
    failed = np.zeros(n, bool)
    off = np.zeros((n, 3))
    contrast = np.zeros(n)
    for _ in range(n_iter):
        idx = np.nonzero(~converged & ~failed)[0]
        if len(idx) == 0:
            break
        c, g, Hm = _dog_derivatives(D, level[idx], y[idx], x[idx])

        ok = np.abs(np.linalg.det(Hm)) > 1e-12
        offset = np.zeros_like(g)
        offset[ok] = -np.linalg.solve(Hm[ok], g[ok][..., None])[..., 0]
        failed[idx[~ok]] = True

        done = ok & np.all(np.abs(offset) <= 0.5, axis=1)
        di = idx[done]
        converged[di] = True
        off[di] = offset[done]
        contrast[di] = c[done] + 0.5 * np.sum(g[done] * offset[done], axis=1)

        # 변위가 반 칸을 넘으면 가장 가까운 격자점에서 다시 추정
        mv = ok & ~done
        mi = idx[mv]
        x[mi] += np.rint(offset[mv, 0]).astype(np.int64)
        y[mi] += np.rint(offset[mv, 1]).astype(np.int64)
        level[mi] += np.rint(offset[mv, 2]).astype(np.int64)

        out = (
            (x[mi] < 1) | (x[mi] >= W - 1) | (y[mi] < 1) | (y[mi] >= H - 1) | (level[mi] < 1) | (level[mi] > L - 2)
        )
        failed[mi[out]] = True
    keep = converged & (np.abs(contrast) > thr)
    return keep, x + off[:, 0], y + off[:, 1], level, level + off[:, 2], np.abs(contrast)


def _edge_mask(D, level, y, x, r):
    # 공간 Hessian의 주곡률 비가 r 이상이면 edge response로 판단
    c = D[level, y, x]
    dxx = D[level, y, x + 1] + D[level, y, x - 1] - 2 * c
    dyy = D[level, y + 1, x] + D[level, y - 1, x] - 2 * c
    dxy = (D[level, y + 1, x + 1] - D[level, y + 1, x - 1] - D[level, y - 1, x + 1] + D[level, y - 1, x - 1]) / 4
    tr = dxx + dyy
    det = dxx * dyy - dxy * dxy
    return (det > 0) & (tr * tr * r < (r + 1) ** 2 * det)


def find_scale_space_extrema(dogs, opts, border=5):
    s = opts.scales_per_octave
    out = {k: [] for k in ("octave", "level", "level_f", "xo", "yo", "response")}
    for o, D in enumerate(dogs):
        for level in range(1, D.shape[0] - 1):
            stack = D[level - 1 : level + 2]

            # 인접한 세 level에서 최댓값과 최솟값을 구한 뒤 3x3 이웃 비교
            mx = max_filter2d(stack.max(axis=0), 1)
            mn = min_filter2d(stack.min(axis=0), 1)
            c = D[level]

            cand = ((c >= mx) | (c <= mn)) & (np.abs(c) > opts.contrast_threshold)

            cand[:border] = cand[-border:] = False
            cand[:, :border] = cand[:, -border:] = False
            ys, xs = np.nonzero(cand)
            if len(xs) == 0:
                continue
            ls = np.full(len(xs), level)
            resp = np.abs(c[ys, xs])
            xf, yf, lf = xs.astype(float), ys.astype(float), ls.astype(float)

            if opts.subpixel:
                keep, xf, yf, ls, lf, resp = _refine_subpixel(D, ls, ys, xs, opts.contrast_threshold)
                xs = np.clip(np.rint(xf).astype(int), 1, D.shape[2] - 2)
                ys = np.clip(np.rint(yf).astype(int), 1, D.shape[1] - 2)
                ls = np.clip(ls, 1, D.shape[0] - 2)
                xf, yf, lf, ls, resp, xs, ys = (a[keep] for a in (xf, yf, lf, ls, resp, xs, ys))

            if opts.edge_reject and len(xs):
                keep = _edge_mask(D, ls.astype(int), ys, xs, opts.edge_r)
                xf, yf, lf, ls, resp = (a[keep] for a in (xf, yf, lf, ls, resp))
            out["octave"].append(np.full(len(xf), o))
            out["level"].append(np.clip(np.rint(lf), 1, s).astype(int))
            out["level_f"].append(lf)
            out["xo"].append(xf)
            out["yo"].append(yf)
            out["response"].append(resp)
    kp = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}

    if opts.max_points and len(kp["xo"]) > opts.max_points:
        order = np.argsort(-kp["response"])[: opts.max_points]
        kp = {k: v[order] for k, v in kp.items()}
    kp["octave"] = kp["octave"].astype(int)
    kp["level"] = kp["level"].astype(int)

    # xo, yo는 octave 좌표, x, y는 원본 좌표
    up = 2.0 if opts.upsample else 1.0
    f = 2.0 ** kp["octave"] / up
    kp["x"] = kp["xo"] * f
    kp["y"] = kp["yo"] * f

    kp["sigma_oct"] = opts.sigma0 * 2.0 ** (kp["level_f"] / s)
    kp["sigma"] = kp["sigma_oct"] * f
    return kp


def detect_sift(gray, opts):
    octaves = build_gaussian_scale_space(gray, opts)
    dogs = difference_of_gaussians(octaves)
    kp = find_scale_space_extrema(dogs, opts)
    return kp, octaves
