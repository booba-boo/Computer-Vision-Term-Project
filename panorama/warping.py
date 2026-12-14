import numpy as np

from .filters import bilinear_sample, nearest_sample


def _edge_points(h, w, n=64):
    t = np.linspace(0, 1, n)
    xs = np.concatenate([t * (w - 1), np.full(n, w - 1.0), (1 - t) * (w - 1), np.zeros(n)])
    ys = np.concatenate([np.zeros(n), t * (h - 1), np.full(n, h - 1.0), (1 - t) * (h - 1)])
    return np.stack([xs, ys], 1)


def project(H, pts):
    # homogeneous coordinates에서 w가 양수인 점만 카메라 앞에 있다고 본다.
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    w = q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = q[:, :2] / w[:, None]
    return xy, w


def frame_outline(H, h, w):
    xy, ww = project(H, _edge_points(h, w))
    return xy, ww > 1e-9


def compute_canvas(Hs, shapes, max_side=10000):
    # 프레임이 지평선을 걸치면 투영 범위가 무한해질 수 있어 캔버스 크기를 제한한다.
    xs, ys, behind = [], [], []
    for i, (H, (h, w)) in enumerate(zip(Hs, shapes)):
        xy, ok = frame_outline(H, h, w)
        xs.append(xy[ok, 0])
        ys.append(xy[ok, 1])
        if not ok.all():
            behind.append(i)
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()

    full = (float(x1 - x0 + 1), float(y1 - y0 + 1))
    capped = bool(behind) or full[0] > max_side or full[1] > max_side
    if capped:
        h_r, w_r = shapes[0]
        cx, cy = w_r / 2, h_r / 2
        x0, x1 = max(x0, cx - max_side / 2), min(x1, cx + max_side / 2)
        y0, y1 = max(y0, cy - max_side / 2), min(y1, cy + max_side / 2)
    W = int(np.ceil(x1 - x0)) + 1
    Hh = int(np.ceil(y1 - y0)) + 1

    T = np.array([[1, 0, -np.floor(x0)], [0, 1, -np.floor(y0)], [0, 0, 1.0]])
    info = {
        "canvas_w": W,
        "canvas_h": Hh,
        "uncapped_w": full[0],
        "uncapped_h": full[1],
        "capped": capped,
        "frames_crossing_horizon": behind,
    }
    return T, (W, Hh), info


def _bbox_on_canvas(Hc, h, w, canvas_size):
    # 지평선을 걸치는 프레임은 테두리만으로 범위를 정할 수 없어 캔버스 전체를 검사한다.
    W, Hh = canvas_size
    xy, ok = frame_outline(Hc, h, w)
    if not ok.all():
        return 0, 0, W, Hh
    x0 = int(max(0, np.floor(xy[:, 0].min())))
    y0 = int(max(0, np.floor(xy[:, 1].min())))
    x1 = int(min(W, np.ceil(xy[:, 0].max()) + 1))
    y1 = int(min(Hh, np.ceil(xy[:, 1].max()) + 1))
    return x0, y0, max(x0, x1), max(y0, y1)


def inverse_warp(img, Hc, canvas_size, method="bilinear", chunk_rows=256):
    # Hc는 원본에서 캔버스로 가는 변환, 반환 위치는 패치 좌상단의 캔버스 좌표
    h, w = img.shape[:2]
    x0, y0, x1, y1 = _bbox_on_canvas(Hc, h, w, canvas_size)
    Hinv = np.linalg.inv(Hc)
    C = img.shape[2] if img.ndim == 3 else 1
    patch = np.zeros((y1 - y0, x1 - x0, C), np.float32)
    mask = np.zeros((y1 - y0, x1 - x0), bool)
    sample = bilinear_sample if method == "bilinear" else nearest_sample
    xs = np.arange(x0, x1, dtype=np.float64)

    for r0 in range(y0, y1, chunk_rows):
        r1 = min(y1, r0 + chunk_rows)
        gx, gy = np.meshgrid(xs, np.arange(r0, r1, dtype=np.float64))

        s = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], 1) @ Hinv.T

        front = s[:, 2] > 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            sx = np.where(front, s[:, 0] / s[:, 2], -1e9)
            sy = np.where(front, s[:, 1] / s[:, 2], -1e9)

        v, ok = sample(img, sx, sy)
        ok &= front
        patch[r0 - y0 : r1 - y0] = v.reshape(r1 - r0, x1 - x0, C)
        mask[r0 - y0 : r1 - y0] = ok.reshape(r1 - r0, x1 - x0)
    return patch, mask, (x0, y0)


def forward_warp(img, Hc, canvas_size, method="nearest"):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = _bbox_on_canvas(Hc, h, w, canvas_size)
    pw, ph = x1 - x0, y1 - y0
    C = img.shape[2] if img.ndim == 3 else 1

    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    xy, ww = project(Hc, pts)
    vals = img.reshape(-1, C).astype(np.float32)

    ok = ww > 1e-12
    xy, vals = xy[ok], vals[ok]

    # 같은 픽셀에 여러 값이 모일 때 가중 평균을 구하기 위해 가중치도 누적
    acc = np.zeros((ph * pw, C), np.float64)
    wsum = np.zeros(ph * pw, np.float64)

    def splat(ix, iy, wt):
        inside = (ix >= x0) & (ix < x1) & (iy >= y0) & (iy < y1) & (wt > 0)
        idx = (iy[inside] - y0) * pw + (ix[inside] - x0)
        wsum[:] += np.bincount(idx, weights=wt[inside], minlength=ph * pw)
        for c in range(C):
            acc[:, c] += np.bincount(idx, weights=wt[inside] * vals[inside, c], minlength=ph * pw)

    if method == "nearest":
        splat(np.rint(xy[:, 0]).astype(np.int64), np.rint(xy[:, 1]).astype(np.int64), np.ones(len(xy)))
    else:
        fx, fy = np.floor(xy[:, 0]), np.floor(xy[:, 1])
        ax, ay = xy[:, 0] - fx, xy[:, 1] - fy
        fx, fy = fx.astype(np.int64), fy.astype(np.int64)
        for dx, dy, wt in (
            (0, 0, (1 - ax) * (1 - ay)),
            (1, 0, ax * (1 - ay)),
            (0, 1, (1 - ax) * ay),
            (1, 1, ax * ay),
        ):
            splat(fx + dx, fy + dy, wt)

    mask = wsum > 1e-6
    patch = np.zeros((ph * pw, C), np.float32)
    patch[mask] = (acc[mask] / wsum[mask, None]).astype(np.float32)
    return patch.reshape(ph, pw, C), mask.reshape(ph, pw), (x0, y0)


def footprint(Hc, src_shape, origin, patch_shape, chunk_rows=256):
    # E5에서 역투영 좌표가 원본 안에 있지만 값이 채워지지 않은 픽셀을 hole로 집계
    h, w = src_shape
    x0, y0 = origin
    ph, pw = patch_shape
    Hinv = np.linalg.inv(Hc)
    out = np.zeros((ph, pw), bool)
    xs = np.arange(x0, x0 + pw, dtype=np.float64)
    for r0 in range(0, ph, chunk_rows):
        r1 = min(ph, r0 + chunk_rows)
        gx, gy = np.meshgrid(xs, np.arange(y0 + r0, y0 + r1, dtype=np.float64))
        s = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], 1) @ Hinv.T
        with np.errstate(divide="ignore", invalid="ignore"):
            sx, sy = s[:, 0] / s[:, 2], s[:, 1] / s[:, 2]
        inside = (s[:, 2] > 0) & (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
        out[r0:r1] = inside.reshape(r1 - r0, pw)
    return out


def warp_frame(img, Hc, canvas_size, direction="inverse", interp="bilinear"):
    if direction == "inverse":
        return inverse_warp(img, Hc, canvas_size, interp)
    return forward_warp(img, Hc, canvas_size, interp)
