"""Post 01e: the analytic Jacobians on SO(3) and SE(3), and the adjoint.

Shared by verify_jacobians.py and fd_step_plot.py. No file is written here.
Conventions as in post 01d: xi = (rho, w), translation first (like Sophus); the left update is
T <- exp(xi^) T, the right update T <- T exp(xi^). hat(p) is the skew matrix [p]x of post 01c.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "post01b"))
sys.path.insert(0, str(HERE.parent / "post01"))
from lie import exp_se3, exp_so3, hat, inverse_T, make_T  # noqa: E402,F401


# #region so3
def jac_rot_left(R, p):
    """d(R p)/dw for R <- exp(w^) R: exp(w^) q is about q + w x q = q - [q]x w, with q = R p."""
    return -hat(R @ p)


def jac_rot_right(R, p):
    """d(R p)/dw for R <- R exp(w^): R (p + w x p) = R p - R [p]x w."""
    return -R @ hat(p)
# #endregion so3


# #region se3
def jac_point_left(T, p):
    """d(T p)/dxi, 3x6, for T <- exp(xi^) T: the moved point is p' + rho + w x p'."""
    p2 = T[:3, :3] @ p + T[:3, 3]
    return np.hstack([np.eye(3), -hat(p2)])


def jac_point_right(T, p):
    """d(T p)/dxi, 3x6, for T <- T exp(xi^): the moved point is p' + R rho + R (w x p)."""
    R = T[:3, :3]
    return np.hstack([R, -R @ hat(p)])
# #endregion se3


# #region adjoint
def adjoint(T):
    """6x6 Ad_T for xi = (rho, w): T exp(xi^) = exp((Ad_T xi)^) T."""
    R, t = T[:3, :3], T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[:3, 3:] = hat(t) @ R
    Ad[3:, 3:] = R
    return Ad
# #endregion adjoint


def project(p_c, K):
    """Pinhole pixel (u, v) of a camera point (X, Y, Z). The caller checks Z > 0 first."""
    X, Y, Z = p_c
    return np.array([K[0, 0] * X / Z + K[0, 2], K[1, 1] * Y / Z + K[1, 2]])


# #region pixel
def jac_project(p_c, K):
    """d(u, v)/d(X, Y, Z), 2x3: the first two rows of post 06b's dh/dPc."""
    X, Y, Z = p_c
    fx, fy = K[0, 0], K[1, 1]
    return np.array([[fx / Z, 0.0, -fx * X / Z**2],
                     [0.0, fy / Z, -fy * Y / Z**2]])


def jac_residual_left(T_cw, p_w, K):
    """2x6 Jacobian of r = z - pi(T_cw p_w) for T_cw <- exp(xi^) T_cw (chain rule, minus from r)."""
    p_c = T_cw[:3, :3] @ p_w + T_cw[:3, 3]
    assert p_c[2] > 0, "point behind the camera"
    return -jac_project(p_c, K) @ jac_point_left(T_cw, p_w)
# #endregion pixel
