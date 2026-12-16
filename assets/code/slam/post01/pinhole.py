"""Post 01: the pinhole camera model, shared by the other scripts.

Camera frame (OpenCV and ORB-SLAM2): x right, y down, z forward.
Normalized coordinates (x, y) = (X/Z, Y/Z); pixels (u, v) = (fx x + cx, fy y + cy).
Poses are T_cw = [R | t]: world -> camera, p_c = R p_w + t.
"""
import re
from pathlib import Path

import numpy as np


def load_sensor_yaml(path):
    """Read intrinsics, resolution and the body-frame pose T_BS from an EuRoC camX/sensor.yaml.

    The file is plain YAML (no %YAML:1.0 header), and we only need flat lists,
    so a regex is enough: no PyYAML needed.
    """
    text = Path(path).read_text()

    def floats(key):
        m = re.search(rf"^\s*{key}:\s*\[([^\]]*)\]", text, re.MULTILINE)
        return [float(v) for v in m.group(1).split(",")]

    fx, fy, cx, cy = floats("intrinsics")
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    width, height = (int(v) for v in floats("resolution"))
    T_BS = np.array(floats("data")).reshape(4, 4)     # the first "data:" list in the file is T_BS
    return K, (width, height), T_BS


# #region chain
def world_to_camera(p_w, R, t):
    """Extrinsics: p_c = R p_w + t, for an (N, 3) array of world points."""
    return p_w @ R.T + t


def camera_to_normalized(p_c):
    """Divide by depth: (X, Y, Z) -> (x, y) = (X/Z, Y/Z). The caller rejects Z <= 0 first."""
    return p_c[:, 0] / p_c[:, 2], p_c[:, 1] / p_c[:, 2]


def normalized_to_pixel(x, y, K):
    """Intrinsics: u = fx x + cx, v = fy y + cy (skew is 0)."""
    return K[0, 0] * x + K[0, 2], K[1, 1] * y + K[1, 2]
# #endregion chain


# #region project
def project(p_c, K, size):
    """Camera points (N, 3) -> pixels (N, 2) and a mask of the points we keep.

    A point is kept only if it is in front of the camera (Z > 0) AND lands inside the image.
    Rejected points get NaN pixels, so a plotted line breaks there instead of jumping.
    """
    width, height = size
    in_front = p_c[:, 2] > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = normalized_to_pixel(*camera_to_normalized(p_c), K)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    keep = in_front & inside
    uv = np.column_stack([u, v])
    uv[~keep] = np.nan
    return uv, keep
# #endregion project


# #region unproject
def unproject(u, v, depth, K):
    """Pixel (u, v) plus a KNOWN depth Z -> camera point (X, Y, Z). Without the depth, only the ray is known."""
    x = (u - K[0, 2]) / K[0, 0]      # pixel -> normalized: undo the scale and the shift
    y = (v - K[1, 2]) / K[1, 1]
    return np.array([x * depth, y * depth, depth])   # walk along the ray (x, y, 1) to depth Z
# #endregion unproject


def look_at(center, target, up=(0.0, 0.0, 1.0)):
    """T_cw = [R | t] of a camera at `center` (world) looking at `target`, for a z-up world.

    The rows of R are the camera axes written in world coordinates: x right, y down, z forward.
    """
    center, target, up = (np.asarray(a, dtype=float) for a in (center, target, up))
    z_c = target - center
    z_c /= np.linalg.norm(z_c)
    x_c = np.cross(z_c, up)          # right = forward x up
    x_c /= np.linalg.norm(x_c)
    y_c = np.cross(z_c, x_c)         # down = forward x right
    R = np.vstack([x_c, y_c, z_c])
    t = -R @ center                  # so that the camera center maps to (0, 0, 0)
    return R, t
