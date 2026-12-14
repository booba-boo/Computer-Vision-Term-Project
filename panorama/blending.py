import numpy as np


def alpha_map(mask1, mask2, band):
    # alpha는 기존 캔버스의 가중치. 행별로 겹치는 구간의 중앙에서 blending
    ov = mask1 & mask2
    alpha = mask1.astype(np.float32)
    if not ov.any():
        return alpha, ov
    H, W = ov.shape
    xs = np.arange(W)[None, :].repeat(H, 0)

    # 겹치지 않는 부분의 중심으로 새 프레임이 붙는 방향을 정한다.
    only1 = mask1 & ~mask2
    only2 = mask2 & ~mask1
    c1 = xs[only1].mean() if only1.any() else xs[ov].mean()
    c2 = xs[only2].mean() if only2.any() else xs[ov].mean()
    sign = 1.0 if c2 >= c1 else -1.0

    rows = ov.any(axis=1)
    xmin = np.where(rows, np.argmax(ov, axis=1), 0)
    xmax = np.where(rows, W - 1 - np.argmax(ov[:, ::-1], axis=1), 0)
    m = (xmin + xmax) / 2.0

    # t가 양수인 쪽이 새 프레임
    t = sign * (xs - m[:, None])
    if band == "full":
        b = (xmax - xmin + 1).astype(np.float32)[:, None]
    else:
        b = float(band)
    if np.all(np.asarray(b) == 0):
        a = (t < 0).astype(np.float32)
    else:
        a = np.clip(0.5 - t / np.maximum(b, 1e-6), 0.0, 1.0).astype(np.float32)
    alpha = np.where(ov, a, alpha)
    return alpha, ov


def blend_into(canvas, cmask, patch, pmask, origin, band, stats=None):
    x0, y0 = origin
    ph, pw = pmask.shape

    region = canvas[y0 : y0 + ph, x0 : x0 + pw]
    rmask = cmask[y0 : y0 + ph, x0 : x0 + pw]
    alpha, ov = alpha_map(rmask, pmask, band)
    a = alpha[..., None]

    out = np.where(pmask[..., None], a * region + (1 - a) * patch, region)

    out = np.where((~rmask & pmask)[..., None], patch, out)
    if stats is not None and ov.any():
        diff = np.abs(region - patch).mean(axis=2)
        da = np.zeros_like(alpha)
        da[:, 1:] = np.abs(alpha[:, 1:] - alpha[:, :-1])

        # 겹친 영역 안에서만 밝기 차이와 alpha 변화량을 비교한다.
        both = ov.copy()
        both[:, 1:] &= ov[:, :-1]
        s = np.where(both, diff * da, 0.0)
        rows = ov.any(axis=1)
        stats.setdefault("seam", []).append(float(s.max(axis=1)[rows].mean()))
        stats.setdefault("ghost", []).append(float((2 * np.minimum(alpha, 1 - alpha) * diff)[ov].mean()))
        stats.setdefault("overlap_diff", []).append(float(diff[ov].mean()))
        stats.setdefault("overlap_px", []).append(int(ov.sum()))

        # E6에서 같은 영역을 자르기 위해 캔버스 좌표로 저장
        ys, xs = np.nonzero(ov)
        stats.setdefault("overlap_bbox", []).append(
            [int(x0 + xs.min()), int(y0 + ys.min()), int(x0 + xs.max()), int(y0 + ys.max())]
        )

    canvas[y0 : y0 + ph, x0 : x0 + pw] = out
    cmask[y0 : y0 + ph, x0 : x0 + pw] |= pmask
