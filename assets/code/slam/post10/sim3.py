"""Post 10: the similarity transform of loop closing, in NumPy: Horn's closed-form method and the RANSAC loop of
ORB-SLAM2's `Sim3Solver` (stage "compute the Sim3" of `LoopClosing::ComputeSim3`).

A Sim3 is a rotation R, a translation t and a scale s: it maps a point of the camera-2 frame to the camera-1 frame as
    X1 = s * R @ X2 + t.
With `fix_scale=True` s is 1 and it is an ordinary rigid motion (this is what ORB-SLAM2 does with a stereo camera).
"""
import math

import numpy as np


# #region horn
def quat_to_rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def horn_sim3(X1, X2, fix_scale):
    """Horn 1987, closed form, as in Sim3Solver::ComputeSim3. X1, X2: (N, 3) matching points, N >= 3.
    Returns s, R, t with  X1 ~ s R X2 + t."""
    c1, c2 = X1.mean(0), X2.mean(0)
    A, B = X2 - c2, X1 - c1                          # centred sets: rotate A onto B
    M = A.T @ B                                      # M[i, j] = sum_k A[k, i] * B[k, j]
    N = np.array([
        [M[0, 0] + M[1, 1] + M[2, 2], M[1, 2] - M[2, 1], M[2, 0] - M[0, 2], M[0, 1] - M[1, 0]],
        [M[1, 2] - M[2, 1], M[0, 0] - M[1, 1] - M[2, 2], M[0, 1] + M[1, 0], M[2, 0] + M[0, 2]],
        [M[2, 0] - M[0, 2], M[0, 1] + M[1, 0], -M[0, 0] + M[1, 1] - M[2, 2], M[1, 2] + M[2, 1]],
        [M[0, 1] - M[1, 0], M[2, 0] + M[0, 2], M[1, 2] + M[2, 1], -M[0, 0] - M[1, 1] + M[2, 2]]])
    w, v = np.linalg.eigh(N)                         # symmetric 4x4: eigenvalues in ascending order
    R = quat_to_rot(v[:, -1] / np.linalg.norm(v[:, -1]))        # the quaternion of the largest eigenvalue
    RA = A @ R.T
    s = 1.0 if fix_scale else float((B * RA).sum() / (RA * RA).sum())
    t = c1 - s * R @ c2
    return s, R, t
# #endregion horn


def sim_matrix(s, R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s * R, t
    return T


def sim_inverse(s, R, t):
    """The inverse of X1 = s R X2 + t is X2 = (1/s) R^T X1 - (1/s) R^T t."""
    return 1.0 / s, R.T, -(R.T @ t) / s


def project(X, K):
    z = X[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.c_[K[0, 0] * X[:, 0] / z + K[0, 2], K[1, 1] * X[:, 1] / z + K[1, 2]], z


# #region ransac
def ransac_iterations(n, probability=0.99, min_inliers=20, max_iterations=300):
    """Sim3Solver::SetRansacParameters: log(1 - p) / log(1 - eps^3) with eps = min_inliers / n, at most max_iterations."""
    if min_inliers == n:
        return 1
    eps = min_inliers / n
    needed = math.ceil(math.log(1 - probability) / math.log(1 - eps ** 3)) if eps < 1 else 1
    return max(1, min(needed, max_iterations))


class Sim3Ransac:
    """The RANSAC of Sim3Solver. Correspondence i: the point X1[i] of keyframe 1 (in its camera frame) and X2[i] of
    keyframe 2, and where each was seen: uv1[i], uv2[i] (pixels), with the pyramid-level variances sigma2_1/2.
    A hypothesis from 3 correspondences is an inlier-set of those whose two reprojection errors (X2 into image 1 and
    X1 into image 2) are below 9.21 sigma^2 (chi-square, 2 degrees of freedom, 99 %)."""

    def __init__(self, X1, X2, uv1, uv2, sigma2_1, sigma2_2, K, fix_scale, rng, probability=0.99, min_inliers=20,
                 max_iterations=300):
        self.X1, self.X2, self.uv1, self.uv2, self.K, self.fix_scale, self.rng = X1, X2, uv1, uv2, K, fix_scale, rng
        self.max1, self.max2 = 9.210 * np.asarray(sigma2_1), 9.210 * np.asarray(sigma2_2)
        self.n, self.min_inliers = len(X1), min_inliers
        self.max_iterations = ransac_iterations(self.n, probability, min_inliers, max_iterations) if self.n else 0
        self.done, self.best_inliers, self.best = 0, 0, None

    def inliers(self, s, R, t):
        s21, R21, t21 = sim_inverse(s, R, t)
        p1, z1 = project(self.X2 @ (s * R).T + t, self.K)             # X2 seen by camera 1
        p2, z2 = project(self.X1 @ (s21 * R21).T + t21, self.K)       # X1 seen by camera 2
        e1 = ((p1 - self.uv1) ** 2).sum(1)
        e2 = ((p2 - self.uv2) ** 2).sum(1)
        return (e1 < self.max1) & (e2 < self.max2) & (z1 > 0) & (z2 > 0)

    def iterate(self, n_iterations):
        """Up to `n_iterations` more hypotheses. Returns (result, no_more): result is (s, R, t, inlier mask) as soon as a
        hypothesis has MORE than min_inliers inliers; no_more is True when the iteration budget is used up."""
        if self.n < self.min_inliers:
            return None, True
        for _ in range(n_iterations):
            if self.done >= self.max_iterations:
                break
            self.done += 1
            pick = self.rng.choice(self.n, 3, replace=False)
            s, R, t = horn_sim3(self.X1[pick], self.X2[pick], self.fix_scale)
            mask = self.inliers(s, R, t)
            count = int(mask.sum())
            if count >= self.best_inliers:                               # >=, as in the original
                self.best_inliers, self.best = count, (s, R, t, mask)
                if count > self.min_inliers:
                    return self.best, False
        return None, self.done >= self.max_iterations
# #endregion ransac


# #region refine
def _exp_so3(w):
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)
    k = w / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * (K @ K)


def sim3_residuals(state, X1, X2, uv1, uv2, K):
    """Reprojection errors of both directions: X2 mapped into image 1 and X1 mapped into image 2 (N x 4, pixels)."""
    s, R, t = state
    s21, R21, t21 = sim_inverse(s, R, t)
    p1, _ = project(X2 @ (s * R).T + t, K)
    p2, _ = project(X1 @ (s21 * R21).T + t21, K)
    return np.c_[p1 - uv1, p2 - uv2]


def refine_sim3(X1, X2, uv1, uv2, sigma2_1, sigma2_2, K, state, fix_scale, th2=10.0):
    """Optimizer::OptimizeSim3 without g2o: 6 (or 7) parameters, the two reprojection errors of every match, a Huber kernel
    of delta = sqrt(th2) on each, 5 iterations; matches with an error above th2 (in either image) are removed; fewer than
    10 left = failure (0 inliers); then 10 more iterations (5 if none was removed) and the final count of inliers."""
    delta = math.sqrt(th2)
    if not state[0] > 0:                                                  # a degenerate sample (free scale) can give a scale of 0
        return state, np.zeros(len(X1), bool), 0
    w1, w2 = 1.0 / np.asarray(sigma2_1), 1.0 / np.asarray(sigma2_2)       # information of an observation: 1 / sigma^2
    keep = np.ones(len(X1), bool)

    def chi2(st):
        r = sim3_residuals(st, X1, X2, uv1, uv2, K)
        return (r[:, :2] ** 2).sum(1) * w1, (r[:, 2:] ** 2).sum(1) * w2, r

    def cost_and_weighted(st):
        c1, c2, r = chi2(st)
        rho = lambda c: np.where(c <= th2, c, 2 * delta * np.sqrt(c) - th2)        # Huber on the 2-vector
        return float(np.where(keep, rho(c1) + rho(c2), 0).sum()), r

    def step(st, lam):
        c1, c2, r = chi2(st)
        e1, e2 = np.sqrt(c1), np.sqrt(c2)
        hub = lambda e: np.where(e <= delta, 1.0, delta / np.maximum(e, 1e-12))   # IRLS weight of the Huber kernel
        W = np.r_[np.repeat(hub(e1) * w1 * keep, 2), np.repeat(hub(e2) * w2 * keep, 2)]
        n = 6 if fix_scale else 7
        J = np.zeros((4 * len(X1), n))
        flat = lambda rr: np.r_[rr[:, :2].ravel(), rr[:, 2:].ravel()]
        base = flat(r)
        for k in range(n):
            d = np.zeros(n)
            d[k] = 1e-6
            J[:, k] = (flat(sim3_residuals(apply(st, d), X1, X2, uv1, uv2, K)) - base) / 1e-6
        H = J.T @ (W[:, None] * J)
        g = J.T @ (W * base)
        return -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)

    def apply(st, d):
        s, R, t = st
        Rd = _exp_so3(d[:3])
        return (s * (1.0 if fix_scale else math.exp(max(-1.0, min(1.0, d[6])))), Rd @ R, Rd @ t + d[3:6])

    def optimize(st, iterations):
        lam = 1e-3
        cost, _ = cost_and_weighted(st)
        for _ in range(iterations):
            for _try in range(6):
                cand = apply(st, step(st, lam))
                c2_, _ = cost_and_weighted(cand)
                if c2_ <= cost:
                    st, cost, lam = cand, c2_, lam / 3
                    break
                lam *= 5
        return st

    state = optimize(state, 5)
    c1, c2, _ = chi2(state)
    bad = (c1 > th2) | (c2 > th2)
    keep &= ~bad
    if keep.sum() < 10:
        return state, np.zeros(len(X1), bool), 0
    state = optimize(state, 10 if bad.any() else 5)
    c1, c2, _ = chi2(state)
    inliers = keep & (c1 <= th2) & (c2 <= th2)
    return state, inliers, int(inliers.sum())
# #endregion refine
