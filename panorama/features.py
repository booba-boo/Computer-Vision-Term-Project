import numpy as np

from .filters import gaussian_blur
from .harris import detect_harris
from .sift_detector import SiftOptions, detect_sift
from .sift_descriptor import describe_keypoints


def sift_features(gray, opts):
    kp, octaves = detect_sift(gray, opts)
    xy, desc, info = describe_keypoints(kp, octaves, opts)
    info["n_detected"] = len(kp["x"])
    return xy, desc, info


def harris_features(gray, opts):
    # E1a는 detector만 바꾸고 SIFT descriptor 고정
    xy, _ = detect_harris(gray)

    blur = np.sqrt(max(opts.sigma0**2 - opts.assumed_blur**2, 0.01))
    g = gaussian_blur(gray.astype(np.float32), blur)

    kp = {
        "octave": np.zeros(len(xy), int),
        "level": np.zeros(len(xy), int),
        "xo": xy[:, 0].copy(),
        "yo": xy[:, 1].copy(),
        "sigma_oct": np.full(len(xy), opts.sigma0),
    }

    # Harris 좌표는 원본 해상도 기준
    o = SiftOptions(**{**opts.to_dict(), "upsample": False})
    xy2, desc, info = describe_keypoints(kp, [g[None]], o)
    info["n_detected"] = len(xy)
    return xy2, desc, info


def extract_features(gray, detector, opts):
    if detector == "sift":
        return sift_features(gray, opts)
    if detector == "harris":
        return harris_features(gray, opts)
    raise ValueError(detector)
