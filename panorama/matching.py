import numpy as np


def nearest_two(desc_a, desc_b, chunk=2048):
    a = desc_a.astype(np.float32)
    b = desc_b.astype(np.float32)
    bb = np.sum(b * b, axis=1)
    idx = np.zeros((len(a), 2), np.int64)
    dist = np.zeros((len(a), 2), np.float32)

    for s in range(0, len(a), chunk):
        aa = a[s : s + chunk]
        d2 = np.sum(aa * aa, axis=1)[:, None] + bb[None] - 2.0 * aa @ b.T

        # 행렬곱의 반올림 오차로 거리 제곱이 음수가 될 수 있다.
        d2 = np.maximum(d2, 0)

        two = np.argpartition(d2, 1, axis=1)[:, :2]
        dd = np.take_along_axis(d2, two, axis=1)

        order = np.argsort(dd, axis=1)
        idx[s : s + chunk] = np.take_along_axis(two, order, axis=1)
        dist[s : s + chunk] = np.sqrt(np.take_along_axis(dd, order, axis=1))
    return idx, dist


def match_ratio(desc_a, desc_b, ratio=0.75):
    # 각 행은 두 영상의 keypoint 인덱스 쌍. ratio가 None이면 ratio test 생략
    if len(desc_a) == 0 or len(desc_b) < 2:
        return np.zeros((0, 2), int), np.zeros(0)
    idx, dist = nearest_two(desc_a, desc_b)
    r = dist[:, 0] / np.maximum(dist[:, 1], 1e-12)
    keep = np.ones(len(desc_a), bool) if ratio is None else (r < ratio)
    ia = np.nonzero(keep)[0]
    return np.stack([ia, idx[keep, 0]], axis=1), r[keep]
