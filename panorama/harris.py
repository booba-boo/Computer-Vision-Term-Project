import numpy as np

from .filters import gaussian_blur, sobel, max_filter2d


def harris_response(gray, sigma_d=1.0, sigma_i=2.0, alpha=0.05):
    # sigma_d는 미분 전 smoothing, sigma_i는 structure tensor의 가중 평균에 사용
    g = gaussian_blur(gray, sigma_d) if sigma_d > 0 else gray
    ix, iy = sobel(g)

    sxx = gaussian_blur(ix * ix, sigma_i)
    syy = gaussian_blur(iy * iy, sigma_i)
    sxy = gaussian_blur(ix * iy, sigma_i)

    det = sxx * syy - sxy * sxy
    tr = sxx + syy
    return det - alpha * tr * tr


def detect_harris(
    gray, sigma_d=1.0, sigma_i=2.0, alpha=0.05, rel_threshold=0.01, nms_radius=4, border=12, max_points=4000
):
    R = harris_response(gray, sigma_d, sigma_i, alpha)
    keep = (R > rel_threshold * R.max()) & (R >= max_filter2d(R, nms_radius))

    # descriptor 회전 시 필요한 여백
    keep[:border] = False
    keep[-border:] = False
    keep[:, :border] = False
    keep[:, -border:] = False

    ys, xs = np.nonzero(keep)
    resp = R[ys, xs]
    order = np.argsort(-resp)
    if max_points:
        order = order[:max_points]
    xy = np.stack([xs[order], ys[order]], axis=1).astype(np.float64)
    return xy, resp[order]
