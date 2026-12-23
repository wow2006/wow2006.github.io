"""Post 01e: check every analytic Jacobian of the post with central finite differences.

The finite-difference step goes THROUGH the exponential map (R <- exp(eps e_i^) R, T <- exp(eps e_i^) T,
or on the right), never by adding eps to matrix entries. Also: the adjoint relation, the 2x6 reprojection
Jacobian for the point of post 01b, and a deliberate bug (left Jacobian, right-perturbation check).
Run:  python3 verify_jacobians.py
"""
import numpy as np

from jacobians import (adjoint, exp_se3, exp_so3, inverse_T, jac_point_left, jac_point_right,
                       jac_residual_left, jac_rot_left, jac_rot_right, make_T, project)
from pinhole import look_at

rng = np.random.default_rng(7)
EPS = 1e-6
TRIALS = 100
K = np.array([[458.654, 0.0, 367.215], [0.0, 457.296, 248.375], [0.0, 0.0, 1.0]])  # EuRoC cam0 (post 01a)


# #region numjac
def num_jac(f, x, perturb, n, eps=EPS):
    """Central differences: column i is (f(perturb(x, +eps e_i)) - f(perturb(x, -eps e_i))) / (2 eps)."""
    cols = []
    for i in range(n):
        d = np.zeros(n)
        d[i] = eps
        cols.append((f(perturb(x, d)) - f(perturb(x, -d))) / (2 * eps))
    return np.column_stack(cols)


left_R = lambda R, d: exp_so3(d) @ R        # R <- exp(d^) R
right_R = lambda R, d: R @ exp_so3(d)       # R <- R exp(d^)
left_T = lambda T, d: exp_se3(d) @ T        # T <- exp(d^) T
right_T = lambda T, d: T @ exp_se3(d)       # T <- T exp(d^)
# #endregion numjac


def rel_err(J, J_ref):
    """Largest entry of the difference, relative to the largest entry of the reference."""
    return np.abs(J - J_ref).max() / np.abs(J_ref).max()


def random_rotation():
    w = rng.normal(size=3)
    return exp_so3(np.pi * rng.uniform() * w / np.linalg.norm(w))


def random_pose():
    return make_T(random_rotation(), rng.uniform(-3, 3, size=3))


apply_T = lambda T, p: T[:3, :3] @ p + T[:3, 3]

np.set_printoptions(suppress=True, precision=3, linewidth=110)
print(f"central differences through exp, eps = {EPS:g}, {TRIALS} random poses and points")
err = {k: 0.0 for k in ("so3_left", "so3_right", "se3_left", "se3_right", "adj_jac", "adj_exp", "pix")}
for _ in range(TRIALS):
    R, T, p = random_rotation(), random_pose(), rng.uniform(-3, 3, size=3)
    f_R = lambda R_: R_ @ p
    f_T = lambda T_: apply_T(T_, p)
    err["so3_left"] = max(err["so3_left"], rel_err(jac_rot_left(R, p), num_jac(f_R, R, left_R, 3)))
    err["so3_right"] = max(err["so3_right"], rel_err(jac_rot_right(R, p), num_jac(f_R, R, right_R, 3)))
    err["se3_left"] = max(err["se3_left"], rel_err(jac_point_left(T, p), num_jac(f_T, T, left_T, 6)))
    err["se3_right"] = max(err["se3_right"], rel_err(jac_point_right(T, p), num_jac(f_T, T, right_T, 6)))
    # Adjoint: the analytic right Jacobian is the left one times Ad_T, and T exp(xi^) = exp((Ad xi)^) T.
    err["adj_jac"] = max(err["adj_jac"], rel_err(jac_point_left(T, p) @ adjoint(T), jac_point_right(T, p)))
    xi = np.concatenate([rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)])
    err["adj_exp"] = max(err["adj_exp"], np.abs(T @ exp_se3(xi) - exp_se3(adjoint(T) @ xi) @ T).max())
    # 2x6 reprojection Jacobian, for a point placed 1 to 10 m in front of the camera.
    p_w = apply_T(inverse_T(T), np.array([*rng.uniform(-2, 2, 2), rng.uniform(1, 10)]))
    z = project(apply_T(T, p_w), K)
    r = lambda T_: z - project(apply_T(T_, p_w), K)
    err["pix"] = max(err["pix"], rel_err(jac_residual_left(T, p_w, K), num_jac(r, T, left_T, 6)))
print(f"  SO(3) left   d(Rp)/dw  = -[Rp]x       max rel. error {err['so3_left']:.1e}")
print(f"  SO(3) right  d(Rp)/dw  = -R [p]x      max rel. error {err['so3_right']:.1e}")
print(f"  SE(3) left   d(Tp)/dxi = [I | -[p']x] max rel. error {err['se3_left']:.1e}")
print(f"  SE(3) right  d(Tp)/dxi = [R | -R[p]x] max rel. error {err['se3_right']:.1e}")
print(f"  adjoint      J_left Ad_T vs J_right   max rel. error {err['adj_jac']:.1e}")
print(f"  adjoint      T exp(xi^) vs exp((Ad xi)^) T, entries of xi in [-1, 1]: max |diff| {err['adj_exp']:.1e}")
print(f"  pixel 2x6    left, r = z - pi(T p)    max rel. error {err['pix']:.1e}")

# #region scene
R_cw, t_cw = look_at((0.0, 0.0, 1.2), (0.0, 5.0, 0.6))      # the camera of post 01b
T_cw = make_T(R_cw, t_cw)
p_w = np.array([-1.1, 2.5, 1.0])                             # box A, top front-left corner
p_c = apply_T(T_cw, p_w)
J = jac_residual_left(T_cw, p_w, K)
# #endregion scene
z = project(p_c, K)                                          # a perfect measurement: r = 0
r = lambda T_: z - project(apply_T(T_, p_w), K)
J_left_fd = num_jac(r, T_cw, left_T, 6)
J_right_fd = num_jac(r, T_cw, right_T, 6)
print("\nthe point of post 01b (box A, top front-left corner)")
print(f"  p_w = {p_w}, p_c = {p_c}, pixel = ({z[0]:.2f}, {z[1]:.2f})")
print("  J = dr/dxi, columns (rho_x, rho_y, rho_z, w_x, w_y, w_z):")
print(J)
print(f"  vs left finite differences:  max rel. error {rel_err(J, J_left_fd):.1e}")
print(f"BUG: the same left J vs RIGHT finite differences: max rel. error {rel_err(J, J_right_fd):.2f}")
print("  right finite differences:")
print(J_right_fd)
print(f"  left J times Ad_T vs right finite differences: max rel. error "
      f"{rel_err(J @ adjoint(T_cw), J_right_fd):.1e}")
