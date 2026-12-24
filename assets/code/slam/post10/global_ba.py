"""Post 10: global bundle adjustment (`Optimizer::GlobalBundleAdjustemnt`): ALL keyframes and ALL points, plain least squares
(the original passes bRobust = false), 10 iterations, keyframe 0 fixed.

The local BA of post 08 keeps a dense keyframe-by-point block (fine for 90 keyframes, 8,000 points). A whole map has a few
hundred keyframes and thousands of points, so the blocks here are scipy.sparse matrices; the Schur complement is the same.
"""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
for post in ("post08", "post06", "post04", "post05", "post00b", "post01b"):
    sys.path.insert(0, str(HERE.parent / post))
import mapping_common as mc
from lie import exp_se3


def _normal_equations(T, fixed, X, ki, ji, uv, ur, w):
    n_pts, n_kf = len(X), len(T)
    free = np.flatnonzero(~fixed)
    slot = np.full(n_kf, -1)
    slot[free] = np.arange(len(free))
    R, t = T[ki, :3, :3], T[ki, :3, 3]
    r, pc, ok = mc.residuals(R, t, X[ji], uv, ur)
    stereo = ~np.isnan(ur)
    wt = w * ok
    Jp, Jx = mc.jacobians(R, pc, stereo)
    Hll, gl = np.zeros((n_pts, 3, 3)), np.zeros((n_pts, 3))
    np.add.at(Hll, ji, wt[:, None, None] * Jx.transpose(0, 2, 1) @ Jx)
    np.add.at(gl, ji, wt[:, None] * np.einsum("nij,ni->nj", Jx, r))
    f = slot[ki]
    sel = np.flatnonzero(f >= 0)
    Hpp, gp = np.zeros((len(free), 6, 6)), np.zeros((len(free), 6))
    np.add.at(Hpp, f[sel], wt[sel, None, None] * Jp[sel].transpose(0, 2, 1) @ Jp[sel])
    np.add.at(gp, f[sel], wt[sel, None] * np.einsum("nij,ni->nj", Jp[sel], r[sel]))
    block = wt[sel, None, None] * Jp[sel].transpose(0, 2, 1) @ Jx[sel]               # (m, 6, 3): d(pose) x d(point)
    rows = (6 * f[sel])[:, None, None] + np.arange(6)[None, :, None] + np.zeros((1, 1, 3), int)
    cols = (3 * ji[sel])[:, None, None] + np.arange(3)[None, None, :] + np.zeros((1, 6, 1), int)
    Hpl = sp.csr_matrix((block.ravel(), (rows.ravel(), cols.ravel())), shape=(6 * len(free), 3 * n_pts))
    chi2 = w * (r * r).sum(1)
    return Hpp, Hll, Hpl, gp, gl, chi2, ok, free


# #region gba
def global_ba(T, fixed, X, ki, ji, uv, ur, w, iters=10):
    """Levenberg-Marquardt with the Schur complement on sparse blocks. T: (K, 4, 4) world -> camera; fixed: (K,) bool;
    X: (P, 3); ki, ji, uv, ur, w: the observations as in mapping_common.local_ba. Returns the poses, the points and the
    reprojection RMSE [px] before and after."""
    T, X = T.copy(), X.copy()

    def cost(Tx, Xx):
        r, _, ok = mc.residuals(Tx[ki, :3, :3], Tx[ki, :3, 3], Xx[ji], uv, ur)
        return float((w * (r * r).sum(1) * ok).sum()), np.sqrt((r[:, :2] ** 2).sum(1)[ok].mean())

    c0, rmse0 = cost(T, X)
    lam, c = 1e-4, c0
    for _ in range(iters):
        Hpp, Hll, Hpl, gp, gl, _, _, free = _normal_equations(T, fixed, X, ki, ji, uv, ur, w)
        for _try in range(8):
            Hll_d = Hll + lam * np.einsum("nii->ni", Hll)[:, :, None] * np.eye(3) + 1e-9 * np.eye(3)
            inv = np.linalg.inv(Hll_d)
            Hinv = sp.block_diag(list(inv), format="csr")
            Hpp_d = Hpp + lam * np.einsum("fii->fi", Hpp)[:, :, None] * np.eye(6)
            S = sp.block_diag(list(Hpp_d), format="csr") - Hpl @ Hinv @ Hpl.T        # the reduced system: keyframes only
            b = -(gp.reshape(-1) - Hpl @ (Hinv @ gl.reshape(-1)))
            dp = np.linalg.solve(S.toarray() + 1e-9 * np.eye(S.shape[0]), b).reshape(-1, 6)
            dl = -(Hinv @ (gl.reshape(-1) + Hpl.T @ dp.reshape(-1))).reshape(-1, 3)   # back-substitute the points
            T2 = T.copy()
            for s, k in enumerate(free):
                T2[k] = exp_se3(dp[s]) @ T[k]
            c2, _ = cost(T2, X + dl)
            if c2 < c:
                done = c - c2 < 1e-7 * c
                T, X, c, lam = T2, X + dl, c2, max(lam / 3, 1e-9)
                break
            lam *= 4
        else:
            break
        if done:
            break
    return T, X, rmse0, cost(T, X)[1]
# #endregion gba
