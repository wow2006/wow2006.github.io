"""Post 01b: check the rotation helpers against independent references.

Checks: Rodrigues vs a Taylor-series matrix exponential, exp(log(R)) = R (including rotations
near 180 degrees), quaternions, SE(3) inverse and composition order, the SE(3) exponential,
and, if given, the quaternion convention of the EuRoC ground truth file.
scipy is not installed in our venv, so the reference is a truncated Taylor series (40 terms),
not scipy.linalg.expm.
Run:  python3 verify_lie.py [<mav0>/state_groundtruth_estimate0/data.csv]
"""
import sys

import numpy as np

from lie import (axis_angle_from_quat, exp_se3, exp_so3, hat, inverse_T, log_so3, make_T,
                 quat_from_axis_angle, quat_to_R, R_to_quat)

rng = np.random.default_rng(0)
np.set_printoptions(suppress=True, precision=6)


def expm_taylor(M, terms=40):
    """Matrix exponential by its power series. Reference only: it is slow and simple."""
    result = np.eye(M.shape[0])
    term = np.eye(M.shape[0])
    for k in range(1, terms + 1):
        term = term @ M / k
        result = result + term
    return result


def random_rotation():
    """Uniform random rotation from the QR decomposition of a Gaussian matrix."""
    Q, Rr = np.linalg.qr(rng.standard_normal((3, 3)))
    Q = Q * np.sign(np.diag(Rr))           # fix the signs so Q is uniform on O(3)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def orth_error(R):
    return np.max(np.abs(R.T @ R - np.eye(3)))


print("1. Rodrigues vs Taylor-series expm (1000 random w, |w| in [0, pi])")
w_all = rng.standard_normal((1000, 3))
w_all = w_all / np.linalg.norm(w_all, axis=1, keepdims=True) * rng.uniform(0, np.pi, (1000, 1))
diffs = [np.max(np.abs(exp_so3(w) - expm_taylor(hat(w)))) for w in w_all]
print(f"   max |Rodrigues - expm| = {max(diffs):.2e}")

print("2. exp(log(R)) = R, 10000 random rotations")
err_log = [np.max(np.abs(exp_so3(log_so3(R)) - R)) for R in (random_rotation() for _ in range(10000))]
print(f"   max |exp(log(R)) - R| = {max(err_log):.2e}")
print("   near 180 degrees (angles pi - 1e-3, pi - 1e-6, pi):")
for delta in (1e-3, 1e-6, 0.0):
    axis = np.array([1.0, 2.0, 2.0]) / 3.0
    R = exp_so3((np.pi - delta) * axis)
    w = log_so3(R)
    print(f"   delta = {delta:7.0e}: |log| = {np.linalg.norm(w):.9f} (true {np.pi - delta:.9f}), "
          f"max |exp(log) - R| = {np.max(np.abs(exp_so3(w) - R)):.2e}")

print("3. quaternions (w, x, y, z)")
R_list = [random_rotation() for _ in range(10000)]
err_q = [np.max(np.abs(quat_to_R(R_to_quat(R)) - R)) for R in R_list]
norm_q = [abs(np.linalg.norm(R_to_quat(R)) - 1.0) for R in R_list]
print(f"   max |R(q(R)) - R| = {max(err_q):.2e}, max | |q| - 1 | = {max(norm_q):.2e}")
w = np.array([0.3, -0.5, 0.8])
q = quat_from_axis_angle(w)
print(f"   q(exp(w)) vs exp(w) from Rodrigues: max diff = {np.max(np.abs(quat_to_R(q) - exp_so3(w))):.2e}")
print(f"   axis-angle(q(w)) = {axis_angle_from_quat(q)}, input w = {w}")
print(f"   q and -q give the same R: max diff = {np.max(np.abs(quat_to_R(-q) - quat_to_R(q))):.2e}")

print("4. SE(3): inverse and composition")
R1 = exp_so3(np.array([0.0, 0.0, np.pi / 2]))     # 90 deg about z
R2 = exp_so3(np.array([np.pi / 2, 0.0, 0.0]))     # 90 deg about x
T1 = make_T(R1, np.array([1.0, 0.0, 0.0]))
T2 = make_T(R2, np.array([0.0, 1.0, 0.0]))
print("   T1 =\n", T1)
print("   T2 =\n", T2)
print("   T1 @ T2 =\n", T1 @ T2)
print("   T2 @ T1 =\n", T2 @ T1)
print(f"   max |T1 @ T2 - T2 @ T1| = {np.max(np.abs(T1 @ T2 - T2 @ T1)):.3f}  (order matters)")
origin = np.zeros(4)
origin[3] = 1.0
print(f"   T1 @ T2 applied to the origin: {(T1 @ T2 @ origin)[:3]}")
print(f"   T2 @ T1 applied to the origin: {(T2 @ T1 @ origin)[:3]}")
inv_err = [np.max(np.abs(inverse_T(T) @ T - np.eye(4))) for T in
           (make_T(random_rotation(), rng.standard_normal(3)) for _ in range(10000))]
print(f"   10000 random poses: max |inverse_T(T) @ T - I| = {max(inv_err):.2e}")

print("5. SE(3) exponential vs Taylor-series expm of the 4x4 xi^ (1000 random xi)")
xi_all = rng.standard_normal((1000, 6))
xi_diff = []
for xi in xi_all:
    big = np.zeros((4, 4))
    big[:3, :3] = hat(xi[3:])
    big[:3, 3] = xi[:3]
    xi_diff.append(np.max(np.abs(exp_se3(xi) - expm_taylor(big))))
print(f"   max |exp_se3(xi) - expm(xi^)| = {max(xi_diff):.2e}")

if len(sys.argv) > 1:
    print("6. EuRoC ground truth, first data row (header read from the file)")
    with open(sys.argv[1], encoding="utf-8") as f:
        header = f.readline().lstrip("#").strip().split(",")
        row = f.readline().strip().split(",")
    names = [h.strip() for h in header]
    qvals = np.array([float(row[names.index(n)]) for n in
                      ("q_RS_w []", "q_RS_x []", "q_RS_y []", "q_RS_z []")])
    print(f"   columns used: {names[4:8]}")
    print(f"   q = {qvals}, |q| = {np.linalg.norm(qvals):.6f}")
    R_gt = quat_to_R(qvals)
    print(f"   R from (w, x, y, z): max |R^T R - I| = {orth_error(R_gt):.2e}, det = {np.linalg.det(R_gt):.6f}")
