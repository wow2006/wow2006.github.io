"""Post 06: frame-to-frame tracking, a Python version of our C++ tracker's pose estimation.

Per frame: take the 3D points of the last frame (from its stereo depth), project them with a predicted pose,
match them in a small window, and refine the pose with motion-only bundle adjustment (Gauss-Newton + Huber +
chi-square outlier rounds). Uses the extractor (post 04), the stereo matcher (post 05), and the helpers of posts
00b and 01b.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for post in ("post04", "post05", "post00b", "post01b"):
    sys.path.insert(0, str(HERE.parent / post))
import orb_common as orb
import stereo_common as sc
from lie import exp_se3, inverse_T

# Rectified left camera of EuRoC.yaml (LEFT.P), and bf.
FX = FY = 435.2046959714599
CX, CY = 367.4517211914062, 252.2008514404297
BF = sc.BF
SCALES = np.array([orb.SCALE_FACTOR ** k for k in range(orb.N_LEVELS)])
CHI2_STEREO, CHI2_MONO = 7.815, 5.991


# #region frame
class Frame:
    """Features of one rectified stereo frame, and the stereo depth of its left keypoints."""

    def __init__(self, img_l, img_r):
        left, right = orb.extract(img_l), orb.extract(img_r)
        self.kps, self.desc = left[1], left[2]                       # (x, y, octave, angle, response) per keypoint
        self.u_right, self.depth, _, _ = sc.compute_stereo_matches(left, right)   # NaN where there is none

    def points_camera(self):
        """3D points (camera coordinates) of the keypoints with a depth, and their keypoint indices."""
        idx = np.flatnonzero(~np.isnan(self.depth))
        z = self.depth[idx]
        x = (self.kps[idx, 0] - CX) * z / FX
        y = (self.kps[idx, 1] - CY) * z / FY
        return idx, np.stack([x, y, z], axis=1)
# #endregion frame


# #region project
def search_by_projection(points, src_idx, src, dst, T, radius=7.0, max_dist=100, orientation_check=True):
    """Project the 3D points (frame src, camera coordinates) with pose T (src -> dst camera) and match each one,
    by Hamming distance, to a keypoint of frame dst inside a window of radius `radius * 1.2^level` pixels.
    Returns an array of (point index, dst keypoint index, distance)."""
    pc = points @ T[:3, :3].T + T[:3, 3]
    matches = []
    for i, (p, k) in enumerate(zip(pc, src_idx)):
        if p[2] <= 0:
            continue
        u, v = FX * p[0] / p[2] + CX, FY * p[1] / p[2] + CY
        level = int(src.kps[k, 2])
        r = radius * SCALES[level]
        ok = (np.abs(dst.kps[:, 0] - u) < r) & (np.abs(dst.kps[:, 1] - v) < r) & (np.abs(dst.kps[:, 2] - level) <= 1)
        # A keypoint with a stereo match must agree with the projection in the right image too.
        has_r = ~np.isnan(dst.u_right)
        ok &= ~has_r | (np.abs(dst.u_right - (u - BF / p[2])) < r)
        cand = np.flatnonzero(ok)
        if len(cand) == 0:
            continue
        dist = np.unpackbits(dst.desc[cand] ^ src.desc[k], axis=1).sum(axis=1)
        best = int(np.argmin(dist))
        if dist[best] <= max_dist:
            matches.append((i, cand[best], dist[best]))
    matches = np.array(matches, dtype=np.int64).reshape(-1, 3)
    # One-to-one: a keypoint claimed twice keeps the closer descriptor.
    keep = {}
    for m in matches:
        if m[1] not in keep or m[2] < keep[m[1]][2]:
            keep[m[1]] = m
    matches = np.array(sorted(keep.values(), key=lambda m: m[0]), dtype=np.int64).reshape(-1, 3)
    if orientation_check and len(matches):
        rot = (src.kps[src_idx[matches[:, 0]], 3] - dst.kps[matches[:, 1], 3]) % 360.0
        bins = np.rint(rot * 30 / 360).astype(int) % 30
        top3 = np.argsort(-np.bincount(bins, minlength=30), kind="stable")[:3]
        matches = matches[np.isin(bins, top3)]
    return matches
# #endregion project


# #region optimize
def linearize(T, p_world, uv, u_right):
    """Residual r = measurement - prediction and its Jacobian for the perturbation T' = exp(delta) T."""
    pc = T[:3, :3] @ p_world + T[:3, 3]
    x, y, z = pc
    iz = 1.0 / z
    u, v = FX * x * iz + CX, FY * y * iz + CY
    stereo = not np.isnan(u_right)
    dh = np.array([[FX * iz, 0, -FX * x * iz * iz],
                   [0, FY * iz, -FY * y * iz * iz],
                   [FX * iz, 0, -FX * x * iz * iz + BF * iz * iz]])
    dpc = np.hstack([np.eye(3), np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])])    # [ I | -[Pc]x ]
    r = np.array([uv[0] - u, uv[1] - v, (u_right - (u - BF * iz)) if stereo else 0.0])
    J = -dh @ dpc
    if not stereo:
        J[2] = 0.0
    return r, J, (3 if stereo else 2)


def optimize_pose(T0, points, uvs, u_rights, inv_sigma2, rounds=4, iters=10, huber_rounds=3, robust=True):
    """Motion-only BA. Returns the refined pose and one inlier flag per observation."""
    n = len(points)
    active = np.ones(n, bool)
    T = T0.copy()
    for rnd in range(rounds if robust else 1):
        for _ in range(iters):
            H, g = np.zeros((6, 6)), np.zeros(6)
            for i in np.flatnonzero(active):
                if (T[:3, :3] @ points[i] + T[:3, 3])[2] <= 0:
                    continue
                r, J, dof = linearize(T, points[i], uvs[i], u_rights[i])
                w = inv_sigma2[i]
                if robust and rnd < huber_rounds:
                    delta = np.sqrt(CHI2_STEREO if dof == 3 else CHI2_MONO)
                    e = np.sqrt(w * r @ r)
                    w *= 1.0 if e <= delta else delta / e
                H += w * J.T @ J
                g += w * J.T @ r
            try:
                step = np.linalg.solve(H, -g)
            except np.linalg.LinAlgError:
                break
            T = exp_se3(step) @ T                                           # left perturbation
            if np.linalg.norm(step) < 1e-10:
                break
        if robust:                                                           # classify ALL observations again
            for i in range(n):
                if (T[:3, :3] @ points[i] + T[:3, 3])[2] <= 0:
                    active[i] = False
                    continue
                r, _, dof = linearize(T, points[i], uvs[i], u_rights[i])
                active[i] = inv_sigma2[i] * r @ r <= (CHI2_STEREO if dof == 3 else CHI2_MONO)
    return T, active
# #endregion optimize


# #region track
def track_step(prev, cur, T_init, robust=True, radius=7.0):
    """Pose T (prev camera -> cur camera) of the current frame, starting from T_init. Returns (T, matches, inliers)."""
    idx, pts = prev.points_camera()
    m = search_by_projection(pts, idx, prev, cur, T_init, radius)
    if len(m) < 20:                                                          # too few: search again, twice as wide
        m = search_by_projection(pts, idx, prev, cur, T_init, 2 * radius)
    if len(m) < 3:
        return T_init, len(m), 0
    dst = cur.kps[m[:, 1]]
    uvs = dst[:, :2]
    u_rights = cur.u_right[m[:, 1]]
    inv_sigma2 = 1.0 / SCALES[dst[:, 2].astype(int)] ** 2
    T, inlier = optimize_pose(T_init, pts[m[:, 0]], uvs, u_rights, inv_sigma2, robust=robust)
    return T, len(m), int(inlier.sum()) if robust else len(m)
# #endregion track
