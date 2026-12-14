import numpy as np


def to_homogeneous(p):
    return np.c_[p, np.ones(len(p))]


def apply_homography(H, p):
    q = to_homogeneous(np.asarray(p, np.float64)) @ H.T
    return q[:, :2] / q[:, 2:3]


def normalization_matrix(p):
    # Hartley 정규화 후 중심은 원점, 평균 거리는 sqrt(2)
    c = p.mean(axis=0)
    d = np.mean(np.linalg.norm(p - c, axis=1))
    s = np.sqrt(2) / max(d, 1e-12)

    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def build_A(p, q):
    x, y = p[:, 0], p[:, 1]
    xp, yp = q[:, 0], q[:, 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    r1 = np.stack([-x, -y, -o, z, z, z, x * xp, y * xp, xp], axis=1)
    r2 = np.stack([z, z, z, -x, -y, -o, x * yp, y * yp, yp], axis=1)
    return np.concatenate([r1, r2], axis=0)


def dlt(p, q, normalize=True, solver="eig"):
    # p와 q의 중심, 스케일은 각각 계산
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    if normalize:
        T1, T2 = normalization_matrix(p), normalization_matrix(q)
        pn, qn = apply_homography(T1, p), apply_homography(T2, q)
    else:
        pn, qn = p, q
    A = build_A(pn, qn)
    if solver == "svd":
        h = np.linalg.svd(A)[2][-1]
    else:
        _, V = np.linalg.eigh(A.T @ A)
        h = V[:, 0]
    H = h.reshape(3, 3)
    if normalize:
        H = np.linalg.inv(T2) @ H @ T1
    if abs(H[2, 2]) > 1e-15:
        H = H / H[2, 2]
    return H


def transfer_error(H, p, q):
    return np.linalg.norm(apply_homography(H, p) - q, axis=1)


def condition_number_A(p, q, normalize):
    if normalize:
        p = apply_homography(normalization_matrix(p), p)
        q = apply_homography(normalization_matrix(q), q)
    A = build_A(np.asarray(p, float), np.asarray(q, float))
    return float(np.linalg.cond(A.T @ A))


def _degenerate(s):
    # 세 점이 거의 일직선이면 제외
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        a, b, c = s[i], s[j], s[k]
        area = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        if area < 1.0:
            return True
    return False


def ransac_iterations_needed(inlier_ratio, sample_size=4, p=0.99):
    # p는 inlier로만 구성된 표본을 한 번 이상 뽑을 확률
    w = float(np.clip(inlier_ratio, 1e-9, 1 - 1e-12))
    return float(np.log(1 - p) / np.log(1 - w**sample_size))


def ransac_homography(
    p, q, n_iter=1000, tau=3.0, refit=True, normalize=True, seed=0, solver="eig", refit_rounds=3
):
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    n = len(p)
    info = {"n_matches": n}

    if n < 4:
        info.update(n_inliers=0, inlier_ratio=0.0, H_4pt=None, H_refit=None, best_iter=-1)
        return None, np.zeros(n, bool), info

    rng = np.random.default_rng(seed)
    best_count, best_H, best_mask, best_iter, best_sample = -1, None, None, -1, None

    # E2에서 최대 inlier 수에 처음 도달한 반복 번호를 비교
    history = np.zeros(n_iter, int)
    for it in range(n_iter):
        sample = rng.choice(n, 4, replace=False)

        if _degenerate(p[sample]) or _degenerate(q[sample]):
            history[it] = max(best_count, 0)
            continue

        H = dlt(p[sample], q[sample], normalize=normalize, solver=solver)
        if not np.all(np.isfinite(H)):
            history[it] = max(best_count, 0)
            continue

        with np.errstate(all="ignore"):
            err = transfer_error(H, p, q)
        mask = np.nan_to_num(err, nan=np.inf) < tau
        c = int(mask.sum())

        if c > best_count:
            best_count, best_H, best_mask, best_iter, best_sample = c, H, mask, it, sample
        history[it] = best_count
    info.update(
        H_4pt=best_H, sample=best_sample, best_iter=best_iter, history=history, n_inliers_4pt=int(best_count)
    )

    # E3 비교용으로 refit 여부와 관계없이 두 모델 모두 계산
    H_ref, mask_ref = best_H, best_mask
    if best_H is not None and best_count >= 4:
        for _ in range(refit_rounds):
            H_new = dlt(p[mask_ref], q[mask_ref], normalize=normalize, solver=solver)
            m_new = transfer_error(H_new, p, q) < tau
            if m_new.sum() < 4:
                break
            stable = np.array_equal(m_new, mask_ref)
            H_ref, mask_ref = H_new, m_new
            if stable:
                break
    info["H_refit"] = H_ref
    info["n_inliers_refit"] = int(mask_ref.sum()) if mask_ref is not None else 0

    H_out, mask_out = (H_ref, mask_ref) if refit else (best_H, best_mask)
    if mask_out is None:
        mask_out = np.zeros(n, bool)
    info["n_inliers"] = int(mask_out.sum())
    info["inlier_ratio"] = info["n_inliers"] / n

    if H_out is not None and mask_out.sum() > 0:
        info["inlier_rmse"] = float(np.sqrt(np.mean(transfer_error(H_out, p[mask_out], q[mask_out]) ** 2)))
    info["iters_needed_theory"] = ransac_iterations_needed(info["inlier_ratio"])
    return H_out, mask_out, info
