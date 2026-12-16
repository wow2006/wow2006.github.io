"""Post 02: the radial-tangential (Brown-Conrady) lens model, shared by the other scripts.

All functions work on NORMALIZED image coordinates (x, y) = (X/Z, Y/Z), never on pixels.
Coefficient order is OpenCV's: D = (k1, k2, p1, p2).
"""
import re
from pathlib import Path

import numpy as np


def load_sensor_yaml(path):
    """Read intrinsics, distortion and resolution from an EuRoC cam0/sensor.yaml.

    The file is plain YAML (no %YAML:1.0 header), and we only need three flat lists,
    so a regex is enough: no PyYAML needed.
    """
    text = Path(path).read_text()

    def floats(key):
        m = re.search(rf"^{key}:\s*\[([^\]]*)\]", text, re.MULTILINE)
        return [float(v) for v in m.group(1).split(",")]

    fu, fv, cu, cv = floats("intrinsics")
    K = np.array([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]])
    D = np.array(floats("distortion_coefficients"))     # k1, k2, p1, p2
    width, height = (int(v) for v in floats("resolution"))
    return K, D, (width, height)


# #region distort
def distort(x, y, D):
    """Forward model: ideal normalized (x, y) -> distorted normalized (x_d, y_d)."""
    k1, k2, p1, p2 = D
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    x_d = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    y_d = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return x_d, y_d
# #endregion distort


# #region undistort
def undistort(x_d, y_d, D, iterations=20):
    """Inverse model by fixed-point iteration. Returns the estimate after every iteration."""
    k1, k2, p1, p2 = D
    x, y = x_d, y_d                       # first guess: no distortion at all
    history = [(x, y)]
    for _ in range(iterations):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)    # tangential part, at the current guess
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x = (x_d - dx) / radial
        y = (y_d - dy) / radial
        history.append((x, y))
    return history
# #endregion undistort


def pixel_to_normalized(u, v, K):
    return (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]


def normalized_to_pixel(x, y, K):
    return K[0, 0] * x + K[0, 2], K[1, 1] * y + K[1, 2]
