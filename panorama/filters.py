import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def gaussian_kernel1d(sigma, truncate=4.0):
    r = max(1, int(np.ceil(truncate * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x**2) / (2.0 * sigma**2))
    return (k / k.sum()).astype(np.float32)


def correlate1d(img, kernel, axis):
    kernel = np.asarray(kernel, dtype=np.float32)
    r = len(kernel) // 2
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r, r)
    p = np.pad(img.astype(np.float32, copy=False), pad, mode="reflect")
    out = np.zeros(img.shape, dtype=np.float32)
    n = img.shape[axis]

    for i, w in enumerate(kernel):
        if w == 0:
            continue
        sl = [slice(None)] * img.ndim
        sl[axis] = slice(i, i + n)
        out += w * p[tuple(sl)]
    return out


def gaussian_blur(img, sigma):
    if sigma <= 0:
        return img.astype(np.float32, copy=True)
    k = gaussian_kernel1d(sigma)
    return correlate1d(correlate1d(img, k, 0), k, 1)


def sobel(img):
    # 밝기가 픽셀당 1씩 증가할 때 미분값이 1이 되도록 8로 나눈다.
    s = np.array([1, 2, 1], np.float32)
    d = np.array([-1, 0, 1], np.float32)
    ix = correlate1d(correlate1d(img, s, 0), d, 1) / 8.0
    iy = correlate1d(correlate1d(img, s, 1), d, 0) / 8.0
    return ix, iy


def central_gradients(img):
    gx = correlate1d(img, [-0.5, 0.0, 0.5], 1)
    gy = correlate1d(img, [-0.5, 0.0, 0.5], 0)
    return gx, gy


def max_filter2d(img, radius):
    k = 2 * radius + 1
    p = np.pad(img, radius, mode="constant", constant_values=-np.inf)
    m = sliding_window_view(p, k, axis=0).max(axis=-1)
    return sliding_window_view(m, k, axis=1).max(axis=-1)


def min_filter2d(img, radius):
    return -max_filter2d(-img, radius)


def bilinear_sample(img, x, y, fill=0.0):
    # 픽셀 중심은 정수 좌표다. 영상 밖의 점은 fill로 채우고 valid에서 제외한다.
    h, w = img.shape[:2]
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    xc = np.clip(x, 0, w - 1)
    yc = np.clip(y, 0, h - 1)

    # 마지막 행과 열에서는 보간에 쓸 두 픽셀을 한 칸 안쪽에서 잡는다.
    x0 = np.minimum(np.floor(xc).astype(np.int64), w - 2)
    y0 = np.minimum(np.floor(yc).astype(np.int64), h - 2)

    ax = (xc - x0).astype(np.float32)
    ay = (yc - y0).astype(np.float32)
    if img.ndim == 3:
        ax = ax[..., None]
        ay = ay[..., None]

    v = (
        (1 - ax) * (1 - ay) * img[y0, x0]
        + ax * (1 - ay) * img[y0, x0 + 1]
        + (1 - ax) * ay * img[y0 + 1, x0]
        + ax * ay * img[y0 + 1, x0 + 1]
    )
    if img.ndim == 3:
        v = np.where(valid[..., None], v, fill)
    else:
        v = np.where(valid, v, fill)
    return v.astype(np.float32), valid


def nearest_sample(img, x, y, fill=0.0):
    h, w = img.shape[:2]
    xi = np.rint(np.asarray(x)).astype(np.int64)
    yi = np.rint(np.asarray(y)).astype(np.int64)
    valid = (xi >= 0) & (xi <= w - 1) & (yi >= 0) & (yi <= h - 1)
    v = img[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)].astype(np.float32)
    if img.ndim == 3:
        v = np.where(valid[..., None], v, fill)
    else:
        v = np.where(valid, v, fill)
    return v, valid


def upsample2x(img):
    # 원본 픽셀 중심이 짝수 좌표에 오도록 크기를 2n - 1로 잡는다.
    h, w = img.shape[:2]
    ys, xs = np.mgrid[0 : 2 * h - 1, 0 : 2 * w - 1].astype(np.float64) / 2.0
    v, _ = bilinear_sample(img, xs, ys)
    return v
