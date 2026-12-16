"""Post 01b: why we cannot average rotation matrices, and what to do instead.

(a) Average 200 rotations that lie within about 30 degrees of one base rotation, with a plain mean
    of the 3x3 matrices. The mean is not a rotation: it is orthogonal only approximately, and its
    determinant is not 1. A small additive change to one rotation breaks it the same way.
(b) Average the relative rotations in the Lie algebra: R_mean = R0 exp(mean(log(R0^T R_i))).
(c) For comparison, project the plain mean back onto SO(3) with an SVD.
Run:  python3 averaging_demo.py
"""
import numpy as np

from lie import exp_so3, log_so3

rng = np.random.default_rng(0)
np.set_printoptions(suppress=True, precision=6)


def orth_error(R):
    return np.max(np.abs(R.T @ R - np.eye(3)))


# #region average
R0 = exp_so3(np.array([0.4, -0.3, 0.9]))
Rs = [R0 @ exp_so3(rng.normal(scale=0.3, size=3)) for _ in range(200)]

M = np.mean(Rs, axis=0)                          # (a) the naive mean of matrices
print(f"(a) naive mean of 200 matrices: max |M^T M - I| = {orth_error(M):.4f}, det M = {np.linalg.det(M):.4f}")

R_noisy = R0 + 0.01 * rng.normal(size=(3, 3))    # one rotation plus a small additive change
print(f"    one rotation + 0.01 * noise: max |R^T R - I| = {orth_error(R_noisy):.4f}, "
      f"det = {np.linalg.det(R_noisy):.4f}")

w_rel = np.mean([log_so3(R0.T @ R) for R in Rs], axis=0)   # (b) mean in the Lie algebra
R_lie = R0 @ exp_so3(w_rel)
print(f"(b) mean in the Lie algebra:    max |R^T R - I| = {orth_error(R_lie):.2e}, "
      f"det = {np.linalg.det(R_lie):.6f}")
print(f"    mean relative angle |w| = {np.degrees(np.linalg.norm(w_rel)):.3f} deg")

U, _, Vt = np.linalg.svd(M)                      # (c) the plain mean, projected back by an SVD
R_svd = U @ Vt
print(f"(c) SVD projection of the naive mean: max |R^T R - I| = {orth_error(R_svd):.2e}, "
      f"det = {np.linalg.det(R_svd):.6f}")
print(f"    angle between (b) and (c) = {np.degrees(np.linalg.norm(log_so3(R_lie.T @ R_svd))):.4f} deg")
# #endregion average
