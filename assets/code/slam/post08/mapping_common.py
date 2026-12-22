"""Post 08: what local mapping does with two or more keyframes, in Python.

  1. search_for_triangulation: match keypoints that have NO map point yet, with the epipolar constraint
  2. triangulate: linear (DLT) triangulation and the original's acceptance checks
  3. local_ba: bundle adjustment of a few keyframes and their points, with the Schur complement

The same camera model, residuals and Jacobian as post 06; only the unknowns grow from one pose to many poses and points.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for post in ("post06", "post04", "post05", "post00b", "post01b"):
    sys.path.insert(0, str(HERE.parent / post))
import track_common as tc
from lie import exp_se3

FX, FY, CX, CY, BF = tc.FX, tc.FY, tc.CX, tc.CY, tc.BF
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])
SCALES = tc.SCALES
TH_LOW = 50                                  # Hamming limit of SearchForTriangulation


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


# #region triangulation_search
def fundamental(T_21):
    """F such that x2' F x1 = 0 for pixels x1 of camera 1 and x2 of camera 2; T_21 maps camera 1 -> camera 2."""
    E = skew(T_21[:3, 3]) @ T_21[:3, :3]
    Ki = np.linalg.inv(K)
    return Ki.T @ E @ Ki


def search_for_triangulation(f1, f2, T_21, free1, free2):
    """Match the keypoints `free1` of frame 1 (no map point yet) to the keypoints `free2` of frame 2, by Hamming distance
    (<= 50) and distance to the epipolar line (squared < 3.84 * sigma^2 of the level). Returns (i1, i2) pairs.
    The original compares only descriptors that fall into the same vocabulary node; we compare all of them."""
    F = fundamental(T_21)
    x1 = np.hstack([f1.kps[free1, :2], np.ones((len(free1), 1))])
    lines = x1 @ F.T                                                    # epipolar line a x + b y + c = 0 in image 2
    pairs, taken = [], set()
    x2 = f2.kps[free2, :2]
    sigma2 = SCALES[f2.kps[free2, 2].astype(int)] ** 2
    for n, i1 in enumerate(free1):
        a, b, c = lines[n]
        dsqr = (a * x2[:, 0] + b * x2[:, 1] + c) ** 2 / (a * a + b * b)
        ok = dsqr < 3.84 * sigma2
        cand = np.flatnonzero(ok)
        if len(cand) == 0:
            continue
        dist = np.unpackbits(f2.desc[free2[cand]] ^ f1.desc[i1], axis=1).sum(axis=1)
        j = int(np.argmin(dist))
        if dist[j] <= TH_LOW and free2[cand[j]] not in taken:
            pairs.append((i1, free2[cand[j]]))
            taken.add(free2[cand[j]])
    pairs = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    if len(pairs):                                                      # orientation histogram, keep the top 3 bins
        rot = (f1.kps[pairs[:, 0], 3] - f2.kps[pairs[:, 1], 3]) % 360.0
        bins = np.rint(rot * 30 / 360).astype(int) % 30
        top3 = np.argsort(-np.bincount(bins, minlength=30), kind="stable")[:3]
        pairs = pairs[np.isin(bins, top3)]
    return pairs
# #endregion triangulation_search


# #region triangulate
def triangulate_dlt(x1, x2, T1, T2):
    """Linear triangulation of one point from its normalized image coordinates in two views.
    T1, T2: 3 x 4 (or 4 x 4) world -> camera matrices. Returns the world point."""
    A = np.stack([x1[0] * T1[2] - T1[0], x1[1] * T1[2] - T1[1], x2[0] * T2[2] - T2[0], x2[1] * T2[2] - T2[1]])
    X = np.linalg.svd(A)[2][-1]
    return X[:3] / X[3]


def reprojection_ok(R, t, X, kp, u_right):
    """The reprojection check of CreateNewMapPoints: chi-square limit 5.991 (mono) or 7.8 (stereo) times sigma^2."""
    p = R @ X + t
    u, v = FX * p[0] / p[2] + CX, FY * p[1] / p[2] + CY
    err = (u - kp[0]) ** 2 + (v - kp[1]) ** 2
    if np.isnan(u_right):
        return err <= 5.991 * SCALES[int(kp[2])] ** 2
    return err + (u - BF / p[2] - u_right) ** 2 <= 7.8 * SCALES[int(kp[2])] ** 2


def triangulate_pair(f1, f2, T1, T2, pairs):
    """The point-creation step of CreateNewMapPoints for matched pairs (T1, T2: world -> camera, 4 x 4).
    A pair is triangulated from the two views if their rays are further apart than the left and right camera of
    a stereo point would be (and by at least ~1.15 degrees when neither keypoint has a stereo depth); otherwise a stereo
    depth, if there is one, gives the point. Returns the world points, their pair indices, how each was made
    ('dlt' or 'stereo'), and the count of rejections per reason."""
    R1, t1, R2, t2 = T1[:3, :3], T1[:3, 3], T2[:3, :3], T2[:3, 3]
    O1, O2 = -R1.T @ t1, -R2.T @ t2
    baseline = BF / FX
    pts, keep, how = [], [], []
    why = {"no parallax": 0, "behind a camera": 0, "reprojection": 0, "scale": 0}
    for n, (i1, i2) in enumerate(pairs):
        k1, k2 = f1.kps[i1], f2.kps[i2]
        s1, s2 = not np.isnan(f1.u_right[i1]), not np.isnan(f2.u_right[i2])
        xn1 = np.array([(k1[0] - CX) / FX, (k1[1] - CY) / FY, 1.0])
        xn2 = np.array([(k2[0] - CX) / FX, (k2[1] - CY) / FY, 1.0])
        ray1, ray2 = R1.T @ xn1, R2.T @ xn2
        cos_rays = ray1 @ ray2 / (np.linalg.norm(ray1) * np.linalg.norm(ray2))
        cos_st1 = np.cos(2 * np.arctan2(baseline / 2, f1.depth[i1])) if s1 else cos_rays + 1
        cos_st2 = np.cos(2 * np.arctan2(baseline / 2, f2.depth[i2])) if (s2 and not s1) else cos_rays + 1
        cos_st = min(cos_st1, cos_st2)
        if 0 < cos_rays < cos_st and (s1 or s2 or cos_rays < 0.9998):
            X, kind = triangulate_dlt(xn1, xn2, T1[:3], T2[:3]), "dlt"
        elif s1 and cos_st1 < cos_st2:
            z = f1.depth[i1]
            X, kind = R1.T @ (np.array([xn1[0] * z, xn1[1] * z, z]) - t1), "stereo"
        elif s2 and cos_st2 < cos_st1:
            z = f2.depth[i2]
            X, kind = R2.T @ (np.array([xn2[0] * z, xn2[1] * z, z]) - t2), "stereo"
        else:
            why["no parallax"] += 1
            continue
        z1, z2 = (R1 @ X + t1)[2], (R2 @ X + t2)[2]
        if z1 <= 0 or z2 <= 0:
            why["behind a camera"] += 1
            continue
        if not (reprojection_ok(R1, t1, X, k1, f1.u_right[i1]) and reprojection_ok(R2, t2, X, k2, f2.u_right[i2])):
            why["reprojection"] += 1
            continue
        d1, d2 = np.linalg.norm(X - O1), np.linalg.norm(X - O2)          # distance ratio must match the scale ratio
        ratio_octave = SCALES[int(k1[2])] / SCALES[int(k2[2])]
        factor = 1.5 * tc.orb.SCALE_FACTOR
        if d2 / d1 * factor < ratio_octave or d2 / d1 > ratio_octave * factor:
            why["scale"] += 1
            continue
        pts.append(X)
        keep.append(n)
        how.append(kind)
    return np.array(pts).reshape(-1, 3), np.array(keep, dtype=int), np.array(how), why
# #endregion triangulate


# #region local_ba
def local_ba(poses, fixed, points, obs, huber_delta=np.sqrt(7.815)):
    """Local bundle adjustment with the Schur complement, in the two stages of ORB-SLAM2: 5 iterations with the Huber
    kernel, then every observation whose chi-square error is too large is removed, then 10 more iterations without it.

    poses:  list of world -> camera 4 x 4 matrices (copied, then refined)
    fixed:  list of bool, True = this keyframe keeps its pose
    points: (N, 3) world points
    obs:    list of (keyframe index, point index, u, v, u_right or NaN, inverse variance)
    Returns the refined poses and points, the number of removed observations, and the reprojection RMSE [px]
    of the observations that were kept, before (from the start values) and after.
    """
    poses = [T.copy() for T in poses]
    points = points.copy()
    free = [k for k in range(len(poses)) if not fixed[k]]
    col = {k: 6 * n for n, k in enumerate(free)}                          # first column of each free pose
    nP, nX = 6 * len(free), len(points)

    def chi2(o):
        k, j, u, v, ur, w = o
        r, _, dof = tc.linearize(poses[k], points[j], (u, v), ur)
        return w * r @ r, dof

    def rmse(kept, P=None, X=None):
        P, X = poses if P is None else P, points if X is None else X
        e = [tc.linearize(P[o[0]], X[o[1]], (o[2], o[3]), o[4])[0][:2] for o in kept]
        return float(np.sqrt(np.mean([r @ r for r in e]) / 2))            # RMS per coordinate [px]

    def iterate(use, robust):
        nonlocal poses, points
        Hpp, Hll = np.zeros((nP, nP)), np.zeros((nX, 3, 3))
        Hpl = np.zeros((nP, 3 * nX))
        gp, gl = np.zeros(nP), np.zeros((nX, 3))
        for k, j, u, v, ur, w in use:
            T = poses[k]
            pc = T[:3, :3] @ points[j] + T[:3, 3]
            if pc[2] <= 0:
                continue
            r, Jp, dof = tc.linearize(T, points[j], (u, v), ur)
            Jx = -(_dh(pc, dof) @ T[:3, :3])                              # d residual / d world point
            if dof == 2:
                Jx[2] = 0.0
            e = np.sqrt(w * r @ r)
            wt = w * (1.0 if (not robust or e <= huber_delta) else huber_delta / e)
            Hll[j] += wt * Jx.T @ Jx
            gl[j] += wt * Jx.T @ r
            if k in col:
                c = col[k]
                Hpp[c:c + 6, c:c + 6] += wt * Jp.T @ Jp
                gp[c:c + 6] += wt * Jp.T @ r
                Hpl[c:c + 6, 3 * j:3 * j + 3] += wt * Jp.T @ Jx
        # Schur complement: eliminate the points (each 3 x 3 block is inverted on its own).
        Hll_inv = np.linalg.inv(Hll + 1e-9 * np.eye(3))
        Hpl3 = Hpl.reshape(nP, nX, 3)
        Hpl_Hll = np.einsum("pnk,nkl->pnl", Hpl3, Hll_inv)
        S = Hpp - np.einsum("pnk,qnk->pq", Hpl_Hll, Hpl3)                  # the reduced system: poses only
        dp = np.linalg.solve(S + 1e-9 * np.eye(nP), -(gp - np.einsum("pnk,nk->p", Hpl_Hll, gl)))
        dl = -np.einsum("nij,nj->ni", Hll_inv, gl + (Hpl.T @ dp).reshape(nX, 3))   # back-substitute the points
        for k in free:
            poses[k] = exp_se3(dp[col[k]:col[k] + 6]) @ poses[k]
        points = points + dl

    kept = list(obs)
    start_poses, start_points = [T.copy() for T in poses], points.copy()
    for _ in range(5):
        iterate(kept, robust=True)
    kept = [o for o in kept if chi2(o)[0] <= (7.815 if not np.isnan(o[4]) else 5.991) and (poses[o[0]][:3, :3] @ points[o[1]] + poses[o[0]][:3, 3])[2] > 0]
    for _ in range(10):
        iterate(kept, robust=False)
    return poses, points, len(obs) - len(kept), rmse(kept, start_poses, start_points), rmse(kept)
# #endregion local_ba


def _dh(pc, dof):
    x, y, z = pc
    iz = 1.0 / z
    return np.array([[FX * iz, 0, -FX * x * iz * iz],
                     [0, FY * iz, -FY * y * iz * iz],
                     [FX * iz, 0, -FX * x * iz * iz + BF * iz * iz]])
# #endregion local_ba
