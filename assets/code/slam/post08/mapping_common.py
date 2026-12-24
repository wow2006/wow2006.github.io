"""Post 08: the numerical parts of local mapping, vectorised with numpy.

  * `hamming`, projection helpers and the reprojection residual with its Jacobians (same camera model as post 06)
  * `optimize_pose`: motion-only bundle adjustment of one pose (post 06, without the per-observation Python loops)
  * `search_for_triangulation`, `triangulate_dlt`, `triangulate_pair`: new map points from two keyframes
  * `local_ba`: bundle adjustment of several keyframes and their points with the Schur complement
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
BASELINE = BF / FX                                      # 0.11 m
TH_DEPTH = 35 * BASELINE                                # "close" points: 3.853 m (post 03b)
SCALE_FACTOR = tc.orb.SCALE_FACTOR
SCALES = tc.SCALES                                      # 1.2^level
SIGMA2 = SCALES ** 2
N_LEVELS = len(SCALES)
IMG_W, IMG_H = 752, 480
TH_LOW, TH_HIGH = 50, 100                               # Hamming limits of the original
CHI2_MONO, CHI2_STEREO = tc.CHI2_MONO, tc.CHI2_STEREO   # 5.991, 7.815 (95 %, 2 and 3 degrees of freedom)

POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming(a, b):
    """Hamming distance between descriptors a (32,) or (n, 32) and b (n, 32) (broadcast)."""
    return POPCOUNT[a ^ b].sum(axis=-1, dtype=np.int32)


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def camera_center(T):
    return -T[:3, :3].T @ T[:3, 3]


# ---------------------------------------------------------------------------------------------------------------------
# Reprojection residual and Jacobians for many observations at once (the same formulas as `linearize` of post 06)
# ---------------------------------------------------------------------------------------------------------------------
def residuals(R, t, X, uv, ur):
    """Residual r = measurement - prediction (u, v and, for a stereo keypoint, u_right), one row per observation.
    R (n, 3, 3), t (n, 3): world -> camera of each observation's keyframe; X (n, 3): its point. Returns r (n, 3), the
    camera-frame points pc (n, 3) and a mask of the observations whose point is in front of the camera."""
    pc = np.einsum("nij,nj->ni", R, X) + t
    ok = pc[:, 2] > 1e-6
    iz = 1.0 / np.where(ok, pc[:, 2], 1.0)
    u, v = FX * pc[:, 0] * iz + CX, FY * pc[:, 1] * iz + CY
    stereo = ~np.isnan(ur)
    r = np.stack([uv[:, 0] - u, uv[:, 1] - v, np.where(stereo, ur - (u - BF * iz), 0.0)], axis=1)
    return np.where(ok[:, None], r, 0.0), pc, ok


def jacobians(R, pc, stereo):
    """d r / d (pose perturbation, left, 6 numbers as in post 01d) and d r / d (world point), per observation."""
    n = len(pc)
    x, y, z = pc[:, 0], pc[:, 1], np.maximum(pc[:, 2], 1e-6)
    iz = 1.0 / z
    dh = np.zeros((n, 3, 3))
    dh[:, 0, 0], dh[:, 0, 2] = FX * iz, -FX * x * iz * iz
    dh[:, 1, 1], dh[:, 1, 2] = FY * iz, -FY * y * iz * iz
    dh[:, 2, 0], dh[:, 2, 2] = FX * iz, -FX * x * iz * iz + BF * iz * iz
    dh[~stereo, 2, :] = 0.0                                   # a mono keypoint has no u_right residual
    dpc = np.zeros((n, 3, 6))
    dpc[:, 0, 0] = dpc[:, 1, 1] = dpc[:, 2, 2] = 1.0
    dpc[:, 0, 4], dpc[:, 0, 5] = z, -y                        # [I | -[pc]x]
    dpc[:, 1, 3], dpc[:, 1, 5] = -z, x
    dpc[:, 2, 3], dpc[:, 2, 4] = y, -x
    return -dh @ dpc, -dh @ R


def huber_weight(chi2, stereo):
    """IRLS weight of the Huber kernel with the thresholds of the original (sqrt of the chi-square limits)."""
    delta = np.where(stereo, np.sqrt(CHI2_STEREO), np.sqrt(CHI2_MONO))
    e = np.sqrt(chi2)
    return np.where(e <= delta, 1.0, delta / np.maximum(e, 1e-12))


def huber_cost(chi2, stereo):
    delta = np.where(stereo, np.sqrt(CHI2_STEREO), np.sqrt(CHI2_MONO))
    e = np.sqrt(chi2)
    return np.where(e <= delta, chi2, 2 * delta * e - delta ** 2)


# ---------------------------------------------------------------------------------------------------------------------
# Motion-only bundle adjustment (post 06): one pose, the points are fixed
# ---------------------------------------------------------------------------------------------------------------------
def optimize_pose(T0, X, uv, ur, inv_sigma2, rounds=4, iters=10, huber_rounds=3):
    """Same algorithm as `track_common.optimize_pose`: `rounds` rounds of Gauss-Newton, Huber in the first
    `huber_rounds`, then every observation is classified again with its chi-square limit. Returns the pose and
    the inlier mask."""
    n = len(X)
    stereo = ~np.isnan(ur)
    limit = np.where(stereo, CHI2_STEREO, CHI2_MONO)
    active = np.ones(n, bool)
    T = T0.copy()
    for rnd in range(rounds):
        for _ in range(iters):
            R, t = np.broadcast_to(T[:3, :3], (n, 3, 3)), np.broadcast_to(T[:3, 3], (n, 3))
            r, pc, ok = residuals(R, t, X, uv, ur)
            use = active & ok
            w = inv_sigma2 * use
            if rnd < huber_rounds:
                w = w * huber_weight(inv_sigma2 * (r * r).sum(1), stereo)
            Jp, _ = jacobians(R, pc, stereo)
            H = np.einsum("n,nia,nib->ab", w, Jp, Jp)
            g = np.einsum("n,nia,ni->a", w, Jp, r)
            try:
                step = np.linalg.solve(H, -g)
            except np.linalg.LinAlgError:
                break
            T = exp_se3(step) @ T
            if np.linalg.norm(step) < 1e-10:
                break
        R, t = np.broadcast_to(T[:3, :3], (n, 3, 3)), np.broadcast_to(T[:3, 3], (n, 3))
        r, pc, ok = residuals(R, t, X, uv, ur)
        active = ok & (inv_sigma2 * (r * r).sum(1) <= limit)
    return T, active


# ---------------------------------------------------------------------------------------------------------------------
# New map points: epipolar search and triangulation (CreateNewMapPoints)
# ---------------------------------------------------------------------------------------------------------------------
# #region triangulation_search
def fundamental(T_21):
    """F such that x2' F x1 = 0 for pixels x1 of camera 1 and x2 of camera 2; T_21 maps camera 1 -> camera 2."""
    E = skew(T_21[:3, 3]) @ T_21[:3, :3]
    Ki = np.linalg.inv(K)
    return Ki.T @ E @ Ki


def search_for_triangulation(f1, f2, T1, T2, free1, free2, orientation=False):
    """Match the keypoints `free1` of frame 1 to the keypoints `free2` of frame 2 (both without a map point yet).
    A pair needs: distance to the epipolar line of x1 below sqrt(3.84) sigma of the level of x2, Hamming distance
    <= 50, and (if neither keypoint has a stereo depth) a keypoint not near the epipole. Every keypoint of frame 1
    takes its closest descriptor. The original calls this search with the orientation check OFF (`ORBmatcher
    matcher(0.6, false)` in LocalMapping.cc); with orientation=True the pairs are filtered like in post 06a (the
    three fullest bins of the angle differences, the second and third only with 10 % of the first), as our C++ does.
    T1, T2: world -> camera. Returns an (n, 2) array of indices."""
    T_21 = T2 @ np.linalg.inv(T1)
    F = fundamental(T_21)
    x1 = np.hstack([f1.kps[free1, :2], np.ones((len(free1), 1))])
    x2 = f2.kps[free2, :2]
    lines = x1 @ F.T                                                    # epipolar line a x + b y + c = 0 in image 2
    num = lines[:, :2] @ x2.T + lines[:, 2:3]
    dsq = num ** 2 / np.maximum((lines[:, :2] ** 2).sum(1), 1e-12)[:, None]
    ok = dsq < 3.84 * SIGMA2[f2.kps[free2, 2].astype(int)][None, :]
    stereo1, stereo2 = ~np.isnan(f1.u_right[free1]), ~np.isnan(f2.u_right[free2])
    c2 = T2[:3, :3] @ camera_center(T1) + T2[:3, 3]                     # epipole: the camera 1 centre seen in image 2
    if c2[2] > 0:
        ex, ey = FX * c2[0] / c2[2] + CX, FY * c2[1] / c2[2] + CY
        near = (ex - x2[:, 0]) ** 2 + (ey - x2[:, 1]) ** 2 < 100 * SCALES[f2.kps[free2, 2].astype(int)]
        ok &= ~(~stereo1[:, None] & ~stereo2[None, :] & near[None, :])
    ii, jj = np.nonzero(ok)
    d = hamming(f1.desc[free1[ii]], f2.desc[free2[jj]])
    keep = d <= TH_LOW
    ii, jj, d = ii[keep], jj[keep], d[keep]
    if len(ii) == 0:
        return np.zeros((0, 2), dtype=int)
    order = np.lexsort((d, ii))                                         # per keypoint of frame 1: smallest distance first
    ii, jj = ii[order], jj[order]
    first = np.r_[True, ii[1:] != ii[:-1]]
    pairs = np.stack([free1[ii[first]], free2[jj[first]]], axis=1)
    if orientation and len(pairs):
        rot = (f1.kps[pairs[:, 0], 3] - f2.kps[pairs[:, 1], 3]) % 360.0
        bins = np.rint(rot * 30 / 360).astype(int) % 30
        count = np.bincount(bins, minlength=30)
        top = np.argsort(-count, kind="stable")[:3]
        top = [b for rank, b in enumerate(top) if rank == 0 or count[b] >= 0.1 * count[top[0]]]
        pairs = pairs[np.isin(bins, top)]
    return pairs
# #endregion triangulation_search


# #region triangulate
def triangulate_dlt(x1, x2, T1, T2):
    """Linear triangulation of one point from its normalized image coordinates in two views.
    T1, T2: 3 x 4 (or 4 x 4) world -> camera matrices. Returns the world point."""
    A = np.stack([x1[0] * T1[2] - T1[0], x1[1] * T1[2] - T1[1], x2[0] * T2[2] - T2[0], x2[1] * T2[2] - T2[1]])
    X = np.linalg.svd(A)[2][-1]
    return X[:3] / X[3] if X[3] != 0 else None


def reprojection_ok(R, t, X, kp, u_right):
    """The reprojection check of CreateNewMapPoints: limit 5.991 (mono) or 7.8 (stereo) times sigma^2 of the level."""
    p = R @ X + t
    u, v = FX * p[0] / p[2] + CX, FY * p[1] / p[2] + CY
    err = (u - kp[0]) ** 2 + (v - kp[1]) ** 2
    if np.isnan(u_right):
        return err <= 5.991 * SIGMA2[int(kp[2])]
    return err + (u - BF / p[2] - u_right) ** 2 <= 7.8 * SIGMA2[int(kp[2])]


def triangulate_pair(f1, f2, T1, T2, pairs):
    """The point-creation step of CreateNewMapPoints for matched pairs (T1, T2: world -> camera, 4 x 4).
    The two rays give the point if their angle is larger than what the stereo depth of a stereo keypoint gives
    (and larger than 1.15 degrees if neither keypoint has a stereo depth); otherwise a stereo depth, if there is
    one, gives the point. Then: positive depth in both views, reprojection error, scale consistency.
    Returns the world points, the indices into `pairs` that were kept, how each point was made ('dlt' or 'stereo'),
    the parallax angle of every pair [deg], and the count of rejections per reason."""
    R1, t1, R2, t2 = T1[:3, :3], T1[:3, 3], T2[:3, :3], T2[:3, 3]
    O1, O2 = camera_center(T1), camera_center(T2)
    pts, keep, how = [], [], []
    why = {"no parallax": 0, "behind a camera": 0, "reprojection": 0, "scale": 0}
    angles = []
    for n, (i1, i2) in enumerate(pairs):
        k1, k2 = f1.kps[i1], f2.kps[i2]
        s1, s2 = not np.isnan(f1.u_right[i1]), not np.isnan(f2.u_right[i2])
        xn1 = np.array([(k1[0] - CX) / FX, (k1[1] - CY) / FY, 1.0])
        xn2 = np.array([(k2[0] - CX) / FX, (k2[1] - CY) / FY, 1.0])
        ray1, ray2 = R1.T @ xn1, R2.T @ xn2
        cos_rays = ray1 @ ray2 / (np.linalg.norm(ray1) * np.linalg.norm(ray2))
        angles.append(np.degrees(np.arccos(np.clip(cos_rays, -1, 1))))
        cos_st1 = np.cos(2 * np.arctan2(BASELINE / 2, f1.depth[i1])) if s1 else cos_rays + 1
        cos_st2 = np.cos(2 * np.arctan2(BASELINE / 2, f2.depth[i2])) if (s2 and not s1) else cos_rays + 1
        cos_st = min(cos_st1, cos_st2)
        if 0 < cos_rays < cos_st and (s1 or s2 or cos_rays < 0.9998):
            X, kind = triangulate_dlt(xn1, xn2, T1[:3], T2[:3]), "dlt"
            if X is None:
                continue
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
        d1, d2 = np.linalg.norm(X - O1), np.linalg.norm(X - O2)          # the distance ratio must match the scale ratio
        ratio_octave = SCALES[int(k1[2])] / SCALES[int(k2[2])]
        factor = 1.5 * SCALE_FACTOR
        if d2 / d1 * factor < ratio_octave or d2 / d1 > ratio_octave * factor:
            why["scale"] += 1
            continue
        pts.append(X)
        keep.append(n)
        how.append(kind)
    return np.array(pts).reshape(-1, 3), np.array(keep, dtype=int), np.array(how), np.array(angles), why
# #endregion triangulate


# ---------------------------------------------------------------------------------------------------------------------
# Local bundle adjustment
# ---------------------------------------------------------------------------------------------------------------------
# #region normal_equations
def normal_equations(T, fixed, X, ki, ji, uv, ur, w, robust):
    """Build the blocks of the normal equations H dx = -g of a bundle adjustment.

    The unknowns are one 6-number update per free keyframe and one 3-number update per point. The matrix has four kinds
    of blocks: Hpp (keyframe-keyframe, 6 x 6 per keyframe, small), Hll (point-point, 3 x 3 per point and nothing between
    two points: they never share an observation), Hpl (keyframe-point, only where the keyframe sees the point).
    ki, ji: keyframe and point index of every observation; w: inverse variance of its keypoint level.
    Returns the blocks, the gradient parts and the chi-square of every observation."""
    n_pts, n_kf = len(X), len(T)
    free = np.flatnonzero(~fixed)
    slot = np.full(n_kf, -1)
    slot[free] = np.arange(len(free))
    R, t = T[ki, :3, :3], T[ki, :3, 3]
    r, pc, ok = residuals(R, t, X[ji], uv, ur)
    stereo = ~np.isnan(ur)
    chi2 = w * (r * r).sum(1)
    wt = w * ok * (huber_weight(chi2, stereo) if robust else 1.0)
    Jp, Jx = jacobians(R, pc, stereo)
    Hll, gl = np.zeros((n_pts, 3, 3)), np.zeros((n_pts, 3))
    np.add.at(Hll, ji, wt[:, None, None] * Jx.transpose(0, 2, 1) @ Jx)
    np.add.at(gl, ji, wt[:, None] * np.einsum("nij,ni->nj", Jx, r))
    f = slot[ki]
    sel = np.flatnonzero(f >= 0)
    Hpp, gp = np.zeros((len(free), 6, 6)), np.zeros((len(free), 6))
    Hpl = np.zeros((len(free), n_pts, 6, 3))
    np.add.at(Hpp, f[sel], wt[sel, None, None] * Jp[sel].transpose(0, 2, 1) @ Jp[sel])
    np.add.at(gp, f[sel], wt[sel, None] * np.einsum("nij,ni->nj", Jp[sel], r[sel]))
    np.add.at(Hpl, (f[sel], ji[sel]), wt[sel, None, None] * Jp[sel].transpose(0, 2, 1) @ Jx[sel])
    return Hpp, Hll, Hpl, gp, gl, chi2, ok, free
# #endregion normal_equations


# #region schur
def solve_schur(Hpp, Hll, Hpl, gp, gl, lam):
    """Solve the damped normal equations by the Schur complement: eliminate the points first (each 3 x 3 block on
    its own), solve the small system of the keyframes, then back-substitute the points."""
    n_free = len(Hpp)
    Hll_d = Hll + lam * np.einsum("nii->ni", Hll)[:, :, None] * np.eye(3) + 1e-9 * np.eye(3)
    Hll_inv = np.linalg.inv(Hll_d)                                          # n_pts small inversions
    Hpp_d = Hpp + lam * np.einsum("fii->fi", Hpp)[:, :, None] * np.eye(6)
    Y = np.einsum("fnac,ncd->fnad", Hpl, Hll_inv, optimize=True)            # Hpl Hll^-1
    S = np.zeros((n_free, 6, n_free, 6))
    for f in range(n_free):
        S[f, :, f, :] = Hpp_d[f]
    S -= np.einsum("fnad,gnbd->fagb", Y, Hpl, optimize=True)                # the reduced system: keyframes only
    b = -(gp - np.einsum("fnad,nd->fa", Y, gl, optimize=True))
    dp = np.linalg.solve(S.reshape(6 * n_free, 6 * n_free) + 1e-9 * np.eye(6 * n_free), b.reshape(-1)).reshape(n_free, 6)
    dl = -np.einsum("nij,nj->ni", Hll_inv, gl + np.einsum("fnac,fa->nc", Hpl, dp))   # back-substitute the points
    return dp, dl, S
# #endregion schur


def _cost(T, X, ki, ji, uv, ur, w, use, robust):
    r, _, ok = residuals(T[ki, :3, :3], T[ki, :3, 3], X[ji], uv, ur)
    chi2 = w * (r * r).sum(1)
    c = huber_cost(chi2, ~np.isnan(ur)) if robust else chi2
    return float((c * use * ok).sum()), chi2, ok


def _levenberg_marquardt(T, fixed, X, ki, ji, uv, ur, w, use, robust, iters, points_free=True):
    """Levenberg-Marquardt on the observations `use`: damping lam grows after a rejected step and shrinks after an
    accepted one."""
    T, X = T.copy(), X.copy()
    lam = 1e-4
    cost = _cost(T, X, ki, ji, uv, ur, w, use, robust)[0]
    for _ in range(iters):
        Hpp, Hll, Hpl, gp, gl, _, _, free = normal_equations(T, fixed, X, ki[use], ji[use], uv[use], ur[use], w[use], robust)
        for _try in range(8):
            dp, dl, _ = solve_schur(Hpp, Hll, Hpl, gp, gl, lam)
            T2, X2 = T.copy(), (X + dl if points_free else X)
            for s, k in enumerate(free):
                T2[k] = exp_se3(dp[s]) @ T[k]
            c2 = _cost(T2, X2, ki, ji, uv, ur, w, use, robust)[0]
            if c2 < cost:
                done = cost - c2 < 1e-7 * cost
                T, X, cost, lam = T2, X2, c2, max(lam / 3, 1e-9)
                break
            lam *= 4
        else:
            break
        if done:
            break
    return T, X


# #region local_ba
def local_ba(T, fixed, X, ki, ji, uv, ur, w, iters=(5, 10), points_free=True):
    """Local bundle adjustment in the two stages of ORB-SLAM2's `LocalBundleAdjustment`: 5 iterations with the Huber
    kernel on all observations; then every observation whose chi-square error is too large (or whose point is behind
    the camera) is dropped, the kernel is removed, and 10 more iterations run on the rest.

    T: (K, 4, 4) world -> camera poses; fixed: (K,) bool, True = the keyframe keeps its pose; X: (P, 3) points;
    ki, ji, uv, ur, w: keyframe, point, pixel, right-image u (NaN = mono) and inverse variance of each observation.
    Returns the refined poses and points, a mask of the observations to remove, and the reprojection RMSE [px]
    of the kept observations before and after. With points_free=False the points stay where they are (poses only)."""
    use = np.ones(len(ki), bool)
    limit = np.where(np.isnan(ur), CHI2_MONO, CHI2_STEREO)
    T1, X1 = _levenberg_marquardt(T, fixed, X, ki, ji, uv, ur, w, use, True, iters[0], points_free)
    _, chi2, ok = _cost(T1, X1, ki, ji, uv, ur, w, use, True)
    use = ok & (chi2 <= limit)                                             # the edges set to "level 1" in g2o
    T2, X2 = _levenberg_marquardt(T1, fixed, X1, ki, ji, uv, ur, w, use, False, iters[1], points_free)
    _, chi2, ok = _cost(T2, X2, ki, ji, uv, ur, w, use, False)
    outlier = ~use | ~ok | (chi2 > limit)
    good = ~outlier

    def rmse(Tx, Xx):
        r, _, _ = residuals(Tx[ki[good], :3, :3], Tx[ki[good], :3, 3], Xx[ji[good]], uv[good], ur[good])
        return float(np.sqrt((r[:, :2] ** 2).mean())) if good.any() else float("nan")

    return T2, X2, outlier, rmse(T, X), rmse(T2, X2)
# #endregion local_ba
