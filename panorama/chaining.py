import numpy as np


def choose_reference(n, mode="middle"):
    if isinstance(mode, int) or (isinstance(mode, str) and mode.isdigit()):
        return int(mode)
    if mode == "first":
        return 0
    if mode == "last":
        return n - 1
    if mode == "middle":
        # 짝수 장이면 가운데 두 장 중 앞쪽이 reference frame
        return (n - 1) // 2
    raise ValueError(mode)


def chain_homographies(pair_H, ref):
    # pair_H[i]는 i에서 i+1로, out[i]는 i에서 ref로 가는 homography
    n = len(pair_H) + 1
    out = [None] * n
    out[ref] = np.eye(3)

    for i in range(ref - 1, -1, -1):
        out[i] = out[i + 1] @ pair_H[i]

        # 워핑에서 w의 부호로 카메라 앞뒤를 구분하므로 양수로만 나눈다.
        out[i] /= abs(out[i][2, 2])

    for i in range(ref + 1, n):
        out[i] = out[i - 1] @ np.linalg.inv(pair_H[i - 1])
        out[i] /= abs(out[i][2, 2])
    return out
