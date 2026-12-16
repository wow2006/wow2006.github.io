"""Post 01b: rotations, SO(3) and SE(3) in plain NumPy.

The helpers used by the other scripts of this post: the hat and vee maps, Rodrigues' formula
(exp), the log map, quaternions (w, x, y, z) and rigid poses T = [R t; 0 1]. No file is written here.
Conventions: a rotation R maps a vector in one frame to the same vector in another frame; the
camera frame is x right, y down, z forward (post 01).
"""
import numpy as np


# #region hat
def hat(w):
    """Skew-symmetric matrix of a 3-vector: hat(w) @ v == np.cross(w, v)."""
    x, y, z = w
    return np.array([[0.0, -z, y],
                     [z, 0.0, -x],
                     [-y, x, 0.0]])


def vee(W):
    """Inverse of hat: the 3-vector of a skew-symmetric 3x3 matrix."""
    return np.array([W[2, 1], W[0, 2], W[1, 0]])
# #endregion hat


# #region rodrigues
def exp_so3(w):
    """Rotation for the axis-angle vector w: the axis is w / |w|, the angle is |w| radians."""
    theta = np.linalg.norm(w)
    if theta < 1e-10:
        return np.eye(3) + hat(w)  # first order is exact to 1e-20 at this size
    K = hat(w / theta)              # unit axis as a skew matrix
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)
# #endregion rodrigues


# #region log
def log_so3(R):
    """Axis-angle vector w with exp_so3(w) == R, and |w| in [0, pi]."""
    s = vee(R - R.T)                                  # equals 2 sin(theta) * axis
    sin_t = np.linalg.norm(s) / 2.0
    cos_t = (np.trace(R) - 1.0) / 2.0
    theta = np.arctan2(sin_t, cos_t)                  # accurate for every angle
    if theta < 1e-8:
        return s / 2.0                                # tiny angle: w is about vee(R - R^T) / 2
    if theta < 2.5:
        return theta * s / np.linalg.norm(s)
    # Near pi the skew part is too small to give the axis. The symmetric part
    # (R + R^T) / 2 - cos(theta) I equals (1 - cos theta) a a^T, which is well conditioned there.
    S = 0.5 * (R + R.T) - cos_t * np.eye(3)
    i = int(np.argmax(np.diag(S)))
    axis = S[:, i] / np.linalg.norm(S[:, i])
    if np.dot(axis, s) < 0.0:                         # the sign comes from the skew part
        axis = -axis
    return theta * axis
# #endregion log


# #region quaternion
def quat_to_R(q):
    """Rotation matrix of a quaternion (w, x, y, z). The input is normalized first."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    """Quaternion (w, x, y, z) of R, with w >= 0 so that q and -q give one answer."""
    diag = np.diag(R)
    k = int(np.argmax(np.concatenate(([np.trace(R)], diag))))
    if k == 0:
        w = 0.5 * np.sqrt(1.0 + np.trace(R))
        q = np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w),
                      (R[1, 0] - R[0, 1]) / (4 * w)])
    elif k == 1:
        x = 0.5 * np.sqrt(1.0 + 2 * R[0, 0] - np.trace(R))
        q = np.array([(R[2, 1] - R[1, 2]) / (4 * x), x, (R[0, 1] + R[1, 0]) / (4 * x),
                      (R[0, 2] + R[2, 0]) / (4 * x)])
    elif k == 2:
        y = 0.5 * np.sqrt(1.0 + 2 * R[1, 1] - np.trace(R))
        q = np.array([(R[0, 2] - R[2, 0]) / (4 * y), (R[0, 1] + R[1, 0]) / (4 * y), y,
                      (R[1, 2] + R[2, 1]) / (4 * y)])
    else:
        z = 0.5 * np.sqrt(1.0 + 2 * R[2, 2] - np.trace(R))
        q = np.array([(R[1, 0] - R[0, 1]) / (4 * z), (R[0, 2] + R[2, 0]) / (4 * z),
                      (R[1, 2] + R[2, 1]) / (4 * z), z])
    return q if q[0] >= 0 else -q


def quat_from_axis_angle(w):
    """Quaternion (w, x, y, z) of the axis-angle vector w."""
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    half = theta / 2.0
    return np.concatenate(([np.cos(half)], np.sin(half) * np.asarray(w) / theta))


def axis_angle_from_quat(q):
    """Axis-angle vector of a quaternion (w, x, y, z), with the angle in [0, pi]."""
    q = np.asarray(q, dtype=float) / np.linalg.norm(q)
    if q[0] < 0:
        q = -q                                        # same rotation, angle in [0, pi]
    v_norm = np.linalg.norm(q[1:])
    if v_norm < 1e-12:
        return np.zeros(3)
    return 2.0 * np.arctan2(v_norm, q[0]) * q[1:] / v_norm
# #endregion quaternion


# #region se3
def make_T(R, t):
    """Rigid pose T = [R t; 0 1] as a 4x4 matrix."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inverse_T(T):
    """Inverse of [R t; 0 1] is [R^T, -R^T t; 0 1]. No general 4x4 inverse needed."""
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def exp_se3(xi):
    """Pose exp(xi^) for a 6-vector xi = (rho, w): rotation exp(w), translation V rho."""
    rho, w = xi[:3], xi[3:]
    theta = np.linalg.norm(w)
    W = hat(w)
    if theta < 1e-10:
        V = np.eye(3) + 0.5 * W
    else:
        V = (np.eye(3) + (1 - np.cos(theta)) / theta**2 * W
             + (theta - np.sin(theta)) / theta**3 * (W @ W))
    return make_T(exp_so3(w), V @ rho)
# #endregion se3
