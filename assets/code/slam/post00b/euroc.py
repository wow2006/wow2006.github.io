"""Post 00b: small helpers shared by the other scripts.

Read EuRoC (ASL format) files, build 4x4 rigid transforms, associate timestamps,
align two trajectories (Umeyama), and write TUM files. NumPy only.
Poses are 4x4 matrices T_A_B: they map coordinates in frame B to frame A, p_A = T_A_B p_B.
"""
import re
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- reading EuRoC files

def read_cam_csv(path):
    """cam0/data.csv -> integer timestamps [ns] (column 0; column 1 is the file name)."""
    return np.loadtxt(path, delimiter=",", usecols=0, dtype=np.int64, comments="#", ndmin=1)


def read_groundtruth(path):
    """state_groundtruth_estimate0/data.csv -> (timestamps [ns], positions (N, 3), quaternions (N, 4) as w x y z)."""
    stamps = np.loadtxt(path, delimiter=",", usecols=0, dtype=np.int64, comments="#")
    values = np.loadtxt(path, delimiter=",", usecols=range(1, 8), comments="#")
    return stamps, values[:, 0:3], values[:, 3:7]


# #region read_t_bs
def read_t_bs(sensor_yaml):
    """The 16 numbers after 'T_BS:' ... 'data: [' in a sensor.yaml, as a 4x4 matrix (row-major)."""
    text = Path(sensor_yaml).read_text()
    block = text[text.index("T_BS:"):]
    numbers = re.search(r"data:\s*\[([^\]]*)\]", block).group(1)
    return np.array([float(v) for v in numbers.split(",")]).reshape(4, 4)
# #endregion read_t_bs


def read_yaml_list(sensor_yaml, key):
    """A flat list such as 'resolution: [752, 480]' from a sensor.yaml."""
    text = Path(sensor_yaml).read_text()
    m = re.search(rf"^{key}:\s*\[([^\]]*)\]", text, re.MULTILINE)
    return [float(v) for v in m.group(1).split(",")]


def read_yaml_value(sensor_yaml, key):
    m = re.search(rf"^{key}:\s*(\S+)", Path(sensor_yaml).read_text(), re.MULTILINE)
    return m.group(1)


# ---------------------------------------------------------------- rigid transforms

def quat_to_rot(w, x, y, z):
    """Unit quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(R):
    """3x3 rotation -> (w, x, y, z) with w >= 0 (via the largest diagonal term, numerically safe)."""
    m = np.array([
        [R[0, 0] + R[1, 1] + R[2, 2], R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        [R[2, 1] - R[1, 2], R[0, 0] - R[1, 1] - R[2, 2], R[0, 1] + R[1, 0], R[0, 2] + R[2, 0]],
        [R[0, 2] - R[2, 0], R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], R[1, 2] + R[2, 1]],
        [R[1, 0] - R[0, 1], R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1]],
    ]) / 3.0
    eigenvalues, eigenvectors = np.linalg.eigh(m)
    q = eigenvectors[:, np.argmax(eigenvalues)]
    return q if q[0] >= 0 else -q


def make_pose(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv_pose(T):
    """[R t; 0 1]^-1 = [R^T  -R^T t; 0 1]."""
    R, t = T[:3, :3], T[:3, 3]
    return make_pose(R.T, -R.T @ t)


def exp_so3(w):
    """Rotation vector (axis * angle) -> rotation matrix (Rodrigues)."""
    angle = np.linalg.norm(w)
    if angle < 1e-15:
        return np.eye(3)
    k = w / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


# ---------------------------------------------------------------- association and alignment

# #region associate
def associate(query_ns, reference_ns, max_dt_ns):
    """For every query timestamp, the index of the nearest reference timestamp (both sorted, integer ns).

    Returns (query indices, reference indices) of the pairs that are at most max_dt_ns apart.
    """
    k = np.searchsorted(reference_ns, query_ns)          # first reference >= query
    k = np.clip(k, 1, len(reference_ns) - 1)
    before, after = reference_ns[k - 1], reference_ns[k]
    nearest = np.where(query_ns - before <= after - query_ns, k - 1, k)
    ok = np.abs(reference_ns[nearest] - query_ns) <= max_dt_ns
    return np.flatnonzero(ok), nearest[ok]
# #endregion associate


# #region umeyama
def umeyama(source, target, with_scale=False):
    """Find s, R, t that minimise sum |target_i - (s R source_i + t)|^2 (Umeyama 1991).

    source, target: (N, 3) arrays of matched points. Without scale this is the SE(3) answer
    (Horn's problem); with scale it is the Sim(3) answer.
    """
    mu_s, mu_t = source.mean(axis=0), target.mean(axis=0)
    xs, xt = source - mu_s, target - mu_t                  # centre both point sets
    sigma = xt.T @ xs / len(source)                        # 3x3 cross-covariance
    U, d, Vt = np.linalg.svd(sigma)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:           # a reflection is not a rotation:
        S[2, 2] = -1.0                                     # flip the weakest axis
    R = U @ S @ Vt
    s = np.trace(np.diag(d) @ S) / np.mean(np.sum(xs ** 2, axis=1)) if with_scale else 1.0
    t = mu_t - s * R @ mu_s
    return s, R, t
# #endregion umeyama


def ate(estimate_xyz, reference_xyz, align="se3"):
    """Position errors [m] after alignment: align is None, 'se3' or 'sim3'. Returns (errors, s, R, t)."""
    if align is None:
        s, R, t = 1.0, np.eye(3), np.zeros(3)
    else:
        s, R, t = umeyama(estimate_xyz, reference_xyz, with_scale=(align == "sim3"))
    aligned = (s * (R @ estimate_xyz.T)).T + t
    return np.linalg.norm(aligned - reference_xyz, axis=1), s, R, t


def rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors))))


# ---------------------------------------------------------------- TUM output

# #region write_tum
def write_tum(path, stamps_ns, poses):
    """One line per pose: 'timestamp tx ty tz qx qy qz qw', timestamp in SECONDS.

    The ns -> s split is done in integers, so no digit is lost to float rounding.
    """
    with open(path, "w", encoding="utf-8") as f:
        for ns, T in zip(stamps_ns, poses):
            sec, frac = divmod(int(ns), 10**9)
            w, x, y, z = rot_to_quat(T[:3, :3])
            tx, ty, tz = T[:3, 3]
            f.write(f"{sec}.{frac:09d} {tx:.9f} {ty:.9f} {tz:.9f} {x:.9f} {y:.9f} {z:.9f} {w:.9f}\n")
# #endregion write_tum
