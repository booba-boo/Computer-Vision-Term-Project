import numpy as np

from .filters import bilinear_sample, central_gradients

N_ORI = 36
TWO_PI = 2.0 * np.pi


def _grid(n=16):
    c = np.arange(n) - (n - 1) / 2.0
    v, u = np.meshgrid(c, c, indexing="ij")
    return u.ravel(), v.ravel()


def _spacing(sigma_oct, opts):
    # scale_window 사용 시 샘플 간격은 셀 폭의 1/4
    if opts.scale_window:
        return 0.75 * sigma_oct
    return np.ones_like(sigma_oct)


def dominant_orientations(gx, gy, xo, yo, sigma_oct, opts):
    # multi_orient 사용 시 한 keypoint에 여러 방향 허용
    K = len(xo)
    if K == 0:
        return np.zeros(0, int), np.zeros(0)

    u, v = _grid()
    sp = _spacing(sigma_oct, opts)[:, None]
    X = xo[:, None] + u[None] * sp
    Y = yo[:, None] + v[None] * sp

    sx, _ = bilinear_sample(gx, X, Y)
    sy, _ = bilinear_sample(gy, X, Y)
    mag = np.hypot(sx, sy)
    ang = np.mod(np.arctan2(sy, sx), TWO_PI)
    w = mag
    if opts.orient_gauss:
        # 표준편차를 octave 픽셀 단위에서 샘플 간격 단위로 변환
        s = 1.5 * sigma_oct[:, None] / sp
        w = w * np.exp(-(u[None] ** 2 + v[None] ** 2) / (2 * s**2))

    b = np.floor(ang / TWO_PI * N_ORI).astype(np.int64) % N_ORI
    hist = np.bincount(
        (np.arange(K)[:, None] * N_ORI + b).ravel(), weights=w.ravel(), minlength=K * N_ORI
    ).reshape(K, N_ORI)
    if opts.orient_interp:
        for _ in range(2):
            hist = (np.roll(hist, 1, 1) + hist + np.roll(hist, -1, 1)) / 3.0

    peak = hist.argmax(axis=1)
    if not opts.multi_orient:
        sel_k, sel_b = np.arange(K), peak
    else:
        left, right = np.roll(hist, 1, 1), np.roll(hist, -1, 1)
        is_peak = (hist > left) & (hist > right) & (hist >= 0.8 * hist.max(axis=1, keepdims=True))
        is_peak[np.arange(K), peak] = True
        sel_k, sel_b = np.nonzero(is_peak)

    centre = sel_b + 0.5
    if opts.orient_interp:
        # 최댓값과 양옆 값으로 포물선을 맞춰 방향 보정
        left_peak = hist[sel_k, (sel_b - 1) % N_ORI]
        peak_value = hist[sel_k, sel_b]
        right_peak = hist[sel_k, (sel_b + 1) % N_ORI]
        den = left_peak - 2 * peak_value + right_peak
        off = np.where(np.abs(den) > 1e-12, 0.5 * (left_peak - right_peak) / np.where(den == 0, 1, den), 0.0)
        centre = centre + np.clip(off, -0.5, 0.5)

    theta = np.mod(centre / N_ORI * TWO_PI, TWO_PI)
    return sel_k, theta


def describe(gx, gy, xo, yo, sigma_oct, theta, opts):
    K = len(xo)
    if K == 0:
        return np.zeros((0, 128), np.float32), np.zeros(0, bool)
    u, v = _grid()
    sp = _spacing(sigma_oct, opts)[:, None]
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]

    # 샘플 격자는 dominant orientation만큼 회전하고 gradient 각도에서는 그만큼 차감
    X = xo[:, None] + (c * u[None] - s * v[None]) * sp
    Y = yo[:, None] + (s * u[None] + c * v[None]) * sp
    sx, ok1 = bilinear_sample(gx, X, Y)
    sy, ok2 = bilinear_sample(gy, X, Y)

    # 회전한 창이 영상 밖으로 나가는 keypoint 제외
    valid = np.all(ok1 & ok2, axis=1)
    mag = np.hypot(sx, sy)

    ang = np.mod(np.arctan2(sy, sx) - theta[:, None], TWO_PI)
    w = mag
    if opts.desc_gauss:
        w = w * np.exp(-(u[None] ** 2 + v[None] ** 2) / (2 * 8.0**2))

    kidx = np.arange(K)[:, None]
    row = (np.arange(16)[:, None].repeat(16, 1)).ravel()[None]
    col = (np.arange(16)[None, :].repeat(16, 0)).ravel()[None]
    if not opts.trilinear:
        cell = (row // 4) * 4 + (col // 4)
        ob = np.floor(ang / TWO_PI * 8).astype(np.int64) % 8

        # 4x4 셀, 방향 8개
        idx = kidx * 128 + cell * 8 + ob
        desc = np.bincount(idx.ravel(), weights=w.ravel(), minlength=K * 128).reshape(K, 128)
    else:
        # 행, 열, 방향마다 인접한 두 칸에 가중치 분배
        rf = np.broadcast_to((row + 0.5) / 4.0 - 0.5, w.shape)
        cf = np.broadcast_to((col + 0.5) / 4.0 - 0.5, w.shape)
        of = ang / TWO_PI * 8 - 0.5
        r0, c0, o0 = np.floor(rf), np.floor(cf), np.floor(of)
        dr, dc, do = rf - r0, cf - c0, of - o0
        desc = np.zeros(K * 128)
        kk = np.broadcast_to(kidx, w.shape)

        for ir in (0, 1):
            rr = r0 + ir
            wr = dr if ir else 1 - dr
            for ic in (0, 1):
                cc = c0 + ic
                wc = dc if ic else 1 - dc

                inside = (rr >= 0) & (rr < 4) & (cc >= 0) & (cc < 4)
                for io in (0, 1):
                    # 공간 범위를 벗어난 값은 버리고 방향은 원형으로 연결
                    oo = (o0 + io).astype(np.int64) % 8
                    wo = do if io else 1 - do
                    idx = kk * 128 + ((rr * 4 + cc) * 8).astype(np.int64) + oo
                    ww = w * wr * wc * wo
                    desc += np.bincount(idx[inside], weights=ww[inside], minlength=K * 128)
        desc = desc.reshape(K, 128)

    desc = desc / np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-12)
    if opts.clip:
        desc = np.minimum(desc, 0.2)
        desc = desc / np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-12)
    if opts.rootsift:
        # RootSIFT는 L1 정규화 후 원소별 제곱근 적용
        desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-12))
    return desc.astype(np.float32), valid


def describe_keypoints(kp, octaves, opts):
    # 같은 octave와 level에 속한 keypoint끼리 gradient 공유
    xy_all, d_all, th_all, sg_all, oc_all = [], [], [], [], []
    up = 2.0 if opts.upsample else 1.0
    for o in np.unique(kp["octave"]):
        for level in np.unique(kp["level"][kp["octave"] == o]):
            m = (kp["octave"] == o) & (kp["level"] == level)

            img = octaves[o][level]
            gx, gy = central_gradients(img)
            xo, yo, so = kp["xo"][m], kp["yo"][m], kp["sigma_oct"][m]

            k_idx, theta = dominant_orientations(gx, gy, xo, yo, so, opts)
            desc, valid = describe(gx, gy, xo[k_idx], yo[k_idx], so[k_idx], theta, opts)

            f = 2.0**o / up
            xy = np.stack([xo[k_idx] * f, yo[k_idx] * f], 1)

            xy_all.append(xy[valid])
            d_all.append(desc[valid])
            th_all.append(theta[valid])
            sg_all.append((so[k_idx] * f)[valid])
            oc_all.append(np.full(valid.sum(), o))
    if not xy_all:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32), {}
    info = {"theta": np.concatenate(th_all), "sigma": np.concatenate(sg_all), "octave": np.concatenate(oc_all)}
    return np.concatenate(xy_all), np.concatenate(d_all), info
