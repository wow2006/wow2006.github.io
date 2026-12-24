"""Post 09: relocalization, a Python port of ORB-SLAM2's `Tracking::Relocalization` and what it calls.

  * `detect_candidates`   KeyFrameDatabase::DetectRelocalizationCandidates (words in common, score, covisible groups)
  * `search_by_bow`       ORBmatcher::SearchByBoW (keyframe against frame, only keypoints that have a map point)
  * `epnp`, `pnp_ransac`  PnPsolver: EPnP from 4 points, and the original's RANSAC loop (its own parameters)
  * `search_by_projection_kf`  ORBmatcher::SearchByProjection(Frame, KeyFrame, sAlreadyFound, th, ORBdist)
  * `relocalize`          the whole function, with the 10 / 50 inlier logic

It works on the `Map` of post 08 (keyframes with `mp`, `conn`, features; map points with `X`, `desc`, `max_d`, `min_d`).
OpenCV is NOT used here: the minimal solver, the RANSAC and the pose refinement are our own. `check_epnp.py` compares
`epnp` with OpenCV's EPnP, which is the only use of OpenCV in this folder.
"""
import sys
import time
from math import ceil, log
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for post in ("post08", "post07", "post06", "post04", "post05", "post00b", "post01b"):
    sys.path.insert(0, str(HERE.parent / post))
import bow
import mapping_common as mc

FX, FY, CX, CY = mc.FX, mc.FY, mc.CX, mc.CY
SIGMA2 = mc.SIGMA2
HIST_LEN = 30


# ---------------------------------------------------------------------------------------------------------------------
# 1. Candidates from the keyframe database
# ---------------------------------------------------------------------------------------------------------------------
# #region candidates
def detect_candidates(m, inverted, kf_bow, query, min_common=0.8, group_size=10, keep=0.75):
    """DetectRelocalizationCandidates. `inverted`: word -> keyframe ids; `kf_bow`: keyframe id -> BowVector.
    1. keyframes sharing at least one word with the query, counted;
    2. only those with MORE than 0.8 x (the largest count) shared words are scored (L1 score);
    3. each scored keyframe adds the scores of its 10 best covisible neighbours: an accumulated score, and the best
       member of the group;
    4. every group above 0.75 x (the best accumulated score) gives its best member as a candidate.
    The order of the result is the original's: the order in which the keyframes were first met going through the
    words of the query. Returns the candidates and a dict of counts."""
    shared = {}
    for w in query.ids:
        for k in inverted.get(int(w), ()):
            shared[k] = shared.get(k, 0) + 1
    info = {"sharing": len(shared), "scored": 0, "groups": 0, "shared": shared}
    if not shared:
        return [], info
    min_shared = int(min_common * max(shared.values()))
    score = {k: bow.score(query, kf_bow[k]) for k, n in shared.items() if n > min_shared}
    info["scored"] = len(score)
    info["score"] = score
    groups = []
    for k, s in score.items():
        best_id, best_s, acc = k, s, s
        for nb in m.best_covisible(m.kfs[k], group_size):
            if nb.id in score:                                   # see the note: the original also adds unscored ones
                acc += score[nb.id]
                if score[nb.id] > best_s:
                    best_id, best_s = nb.id, score[nb.id]
        groups.append((acc, best_id))
    info["groups"] = len(groups)
    if not groups:
        return [], info
    limit = keep * max(acc for acc, _ in groups)
    out = []
    for acc, best_id in groups:
        if acc > limit and best_id not in out:
            out.append(best_id)
    info["best_acc"] = max(acc for acc, _ in groups)
    info["groups_acc"] = groups
    return out, info
# #endregion candidates


# ---------------------------------------------------------------------------------------------------------------------
# 2. Matches keyframe -> frame through the vocabulary nodes
# ---------------------------------------------------------------------------------------------------------------------
def three_maxima(hist):
    """ComputeThreeMaxima: indices of the three fullest bins; the 2nd and 3rd only if they hold >= 10 % of the fullest."""
    sizes = [len(h) for h in hist]
    i1 = i2 = i3 = -1
    m1 = m2 = m3 = 0
    for i, s in enumerate(sizes):
        if s > m1:
            m3, m2, m1, i3, i2, i1 = m2, m1, s, i2, i1, i
        elif s > m2:
            m3, m2, i3, i2 = m2, s, i2, i
        elif s > m3:
            m3, i3 = s, i
    if m2 < 0.1 * m1:
        i2 = i3 = -1
    elif m3 < 0.1 * m1:
        i3 = -1
    return {i1, i2, i3} - {-1}


# #region search_by_bow
def search_by_bow(kf, kf_direct, feat, f_direct, ratio=0.75, th_low=50, check_orientation=True):
    """ORBmatcher::SearchByBoW(KeyFrame, Frame). Walk the nodes both direct indexes have; for every keypoint of the
    keyframe that has a map point, take the closest and the second closest descriptor of the frame under the same node
    (a frame keypoint that is taken is skipped); accept at <= 50 bits and best < ratio x second. Then the orientation
    histogram (as in post 06a). Returns a list of (keyframe keypoint, frame keypoint)."""
    taken = np.full(len(feat.kps), -1)                           # frame keypoint -> keyframe keypoint
    hist = [[] for _ in range(HIST_LEN)]
    for node in sorted(set(kf_direct) & set(f_direct)):
        ik = np.array([i for i in kf_direct[node] if kf.mp[i] >= 0], dtype=int)
        if len(ik) == 0:
            continue
        jf = np.array(f_direct[node], dtype=int)
        dist = bow.hamming_matrix(kf.f.desc[ik], feat.desc[jf])
        for r, i in enumerate(ik):
            free = taken[jf] < 0
            if not free.any():
                break
            d = np.where(free, dist[r], 256)
            order = np.argsort(d, kind="stable")
            d1 = d[order[0]]
            d2 = d[order[1]] if len(order) > 1 else 256
            if d1 <= th_low and d1 < ratio * d2:
                j = jf[order[0]]
                taken[j] = i
                rot = (kf.f.kps[i, 3] - feat.kps[j, 3]) % 360.0
                hist[int(np.floor(rot / 30.0 + 0.5))].append(j)    # the original's bin: round(rot / 30), 13 bins in use
    if check_orientation:
        keep_bins = three_maxima(hist)
        for b, js in enumerate(hist):
            if b not in keep_bins:
                for j in js:
                    taken[j] = -1
    return [(int(taken[j]), int(j)) for j in np.flatnonzero(taken >= 0)]
# #endregion search_by_bow


# ---------------------------------------------------------------------------------------------------------------------
# 3. EPnP and the original's RANSAC
# ---------------------------------------------------------------------------------------------------------------------
# #region epnp
def _pairs():
    return [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def epnp(pw, uv, fx=FX, fy=FY, cx=CX, cy=CY):
    """EPnP (Lepetit, Moreno-Noguer, Fua), as in PnPsolver.cc, for n >= 4 points `pw` (n, 3) and their pixels `uv` (n, 2).
    Idea: write every point as a weighted sum of 4 control points (the centre of the points and 3 axes of their spread).
    The weights (alphas) do not change with the pose. The unknowns are then the 4 control points in the camera frame
    (12 numbers), and every pixel gives two linear equations in them: M x = 0. x lies in the null space of M (up to 4
    dimensions, with betas as weights). The betas come from the fact that the distances between the control points are
    known. Last, the pose is the rigid motion that takes the points to their camera-frame positions.
    Returns R, t (world -> camera) and the mean reprojection error [px]; None if the points are degenerate."""
    n = len(pw)
    c0 = pw.mean(axis=0)
    ev, vec = np.linalg.eigh((pw - c0).T @ (pw - c0))
    ev, vec = ev[::-1], vec[:, ::-1]
    cw = np.vstack([c0] + [c0 + np.sqrt(max(ev[i], 0.0) / n) * vec[:, i] for i in range(3)])
    cc = (cw[1:] - c0).T
    if abs(np.linalg.det(cc)) < 1e-12:
        return None
    a = np.linalg.solve(cc, (pw - c0).T).T                       # alphas 1..3
    alphas = np.c_[1.0 - a.sum(axis=1), a]                       # (n, 4)
    M = np.zeros((2 * n, 12))
    for j in range(4):
        M[0::2, 3 * j] = alphas[:, j] * fx
        M[0::2, 3 * j + 2] = alphas[:, j] * (cx - uv[:, 0])
        M[1::2, 3 * j + 1] = alphas[:, j] * fy
        M[1::2, 3 * j + 2] = alphas[:, j] * (cy - uv[:, 1])
    _, V = np.linalg.eigh(M.T @ M)                               # eigenvalues ascending: V[:, :4] is the (near) null space
    v = [V[:, i] for i in range(4)]
    # L betas = rho: the distance between two control points is the same in the world and in the camera frame
    L = np.zeros((6, 10))
    rho = np.zeros(6)
    for r, (p, q) in enumerate(_pairs()):
        dv = [v[i][3 * p:3 * p + 3] - v[i][3 * q:3 * q + 3] for i in range(4)]
        L[r] = [dv[0] @ dv[0], 2 * dv[0] @ dv[1], dv[1] @ dv[1], 2 * dv[0] @ dv[2], 2 * dv[1] @ dv[2], dv[2] @ dv[2],
                2 * dv[0] @ dv[3], 2 * dv[1] @ dv[3], 2 * dv[2] @ dv[3], dv[3] @ dv[3]]
        rho[r] = ((cw[p] - cw[q]) ** 2).sum()

    def betas_1():
        b = np.linalg.lstsq(L[:, [0, 1, 3, 6]], rho, rcond=None)[0]
        s = -1.0 if b[0] < 0 else 1.0
        b0 = np.sqrt(s * b[0])
        return np.array([b0, s * b[1] / b0, s * b[2] / b0, s * b[3] / b0])

    def betas_2():
        b = np.linalg.lstsq(L[:, [0, 1, 2]], rho, rcond=None)[0]
        s = -1.0 if b[0] < 0 else 1.0
        b0 = np.sqrt(s * b[0])
        b1 = np.sqrt(s * b[2]) if s * b[2] > 0 else 0.0
        return np.array([-b0 if b[1] < 0 else b0, b1, 0.0, 0.0])

    def betas_3():
        b = np.linalg.lstsq(L[:, [0, 1, 2, 3, 4]], rho, rcond=None)[0]
        s = -1.0 if b[0] < 0 else 1.0
        b0 = np.sqrt(s * b[0])
        b1 = np.sqrt(s * b[2]) if s * b[2] > 0 else 0.0
        b0 = -b0 if b[1] < 0 else b0
        return np.array([b0, b1, b[3] / b0, 0.0])

    def gauss_newton(beta):
        for _ in range(5):
            A = np.array([[2 * L[r, 0] * beta[0] + L[r, 1] * beta[1] + L[r, 3] * beta[2] + L[r, 6] * beta[3],
                           L[r, 1] * beta[0] + 2 * L[r, 2] * beta[1] + L[r, 4] * beta[2] + L[r, 7] * beta[3],
                           L[r, 3] * beta[0] + L[r, 4] * beta[1] + 2 * L[r, 5] * beta[2] + L[r, 8] * beta[3],
                           L[r, 6] * beta[0] + L[r, 7] * beta[1] + L[r, 8] * beta[2] + 2 * L[r, 9] * beta[3]] for r in range(6)])
            quad = np.array([beta[0] ** 2, beta[0] * beta[1], beta[1] ** 2, beta[0] * beta[2], beta[1] * beta[2],
                             beta[2] ** 2, beta[0] * beta[3], beta[1] * beta[3], beta[2] * beta[3], beta[3] ** 2])
            beta = beta + np.linalg.lstsq(A, rho - L @ quad, rcond=None)[0]
        return beta

    best = None
    with np.errstate(all="ignore"):
        for make in (betas_1, betas_2, betas_3):                 # three ways to start; the best reprojection error wins
            beta = gauss_newton(make())
            if not np.all(np.isfinite(beta)):
                continue
            cam_ctrl = sum(beta[i] * v[i].reshape(4, 3) for i in range(4))
            pc = alphas @ cam_ctrl
            if pc[0, 2] < 0:                                     # the scale of the solution has a sign: put the points in front
                pc = -pc
            R, t = _rigid(pw, pc)
            err = _reproj_error(R, t, pw, uv, fx, fy, cx, cy)
            if np.isfinite(err) and (best is None or err < best[2]):
                best = (R, t, err)
    return best


def _rigid(pw, pc):
    """The rotation and translation that take the points pw (world) to pc (camera): Kabsch / Horn with an SVD."""
    mw, mc_ = pw.mean(axis=0), pc.mean(axis=0)
    U, _, Vt = np.linalg.svd((pc - mc_).T @ (pw - mw))
    R = U @ Vt
    if np.linalg.det(R) < 0:                                     # a reflection: flip the last row, as PnPsolver.cc does
        R[2] = -R[2]
    return R, mc_ - R @ mw


def _reproj_error(R, t, pw, uv, fx, fy, cx, cy):
    pc = pw @ R.T + t
    u, v = fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy
    return float(np.hypot(uv[:, 0] - u, uv[:, 1] - v).mean())
# #endregion epnp


def reproj_error2(R, t, pw, uv, fx=FX, fy=FY, cx=CX, cy=CY):
    """Squared pixel error of every point."""
    pc = pw @ R.T + t
    with np.errstate(all="ignore"):
        u, v = fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy
        e = (uv[:, 0] - u) ** 2 + (uv[:, 1] - v) ** 2
    return np.where(pc[:, 2] > 1e-6, e, np.inf)


# #region ransac
def ransac_iterations(n, probability=0.99, min_inliers=10, epsilon=0.5, min_set=4, max_iterations=300):
    """The number of iterations PnPsolver::SetRansacParameters computes, and the number of inliers a pose needs.
    The inlier fraction is taken as at least `epsilon`; the formula uses epsilon ** 3 (the minimal set is 4 points, so
    the 'right' power would be 4): N = log(1 - p) / log(1 - eps ** 3)."""
    need = max(int(n * epsilon), min_inliers, min_set)
    if epsilon < need / n:
        epsilon = need / n
    its = 1 if need == n else ceil(log(1 - probability) / log(1 - epsilon ** 3))
    return max(1, min(its, max_iterations)), need


def pnp_ransac(pw, uv, sigma2, rng, probability=0.99, min_inliers=10, max_iterations=300, min_set=4, epsilon=0.5, th2=5.991):
    """The RANSAC loop of PnPsolver::iterate for one candidate. Draw 4 points, EPnP, count the points whose squared
    reprojection error is under sigma2 * 5.991 (sigma2 = the pyramid level's variance). The FIRST pose with at least
    `need` inliers is refined with EPnP on all its inliers; if the refined pose keeps more than `need`, the loop stops
    there (it does not look for the best of all iterations). If no pose does it, the best unrefined one is returned
    after the last iteration. Returns (R, t, inlier mask, iterations done) or (None, None, None, iterations)."""
    n = len(pw)
    its, need = ransac_iterations(n, probability, min_inliers, epsilon, min_set, max_iterations)
    if n < need:
        return None, None, None, 0
    limit = sigma2 * th2
    best = None
    for it in range(1, its + 1):
        pick = rng.choice(n, min_set, replace=False)
        sol = epnp(pw[pick], uv[pick])
        if sol is None:
            continue
        inl = reproj_error2(sol[0], sol[1], pw, uv) < limit
        if inl.sum() >= need:
            if best is None or inl.sum() > best[2].sum():
                best = (sol[0], sol[1], inl)
            refined = epnp(pw[inl], uv[inl])
            if refined is not None:
                inl2 = reproj_error2(refined[0], refined[1], pw, uv) < limit
                if inl2.sum() > need:
                    return refined[0], refined[1], inl2, it
    if best is not None:
        return best[0], best[1], best[2], its
    return None, None, None, its
# #endregion ransac


# ---------------------------------------------------------------------------------------------------------------------
# 4. Search by projection of a keyframe's points, in a given window
# ---------------------------------------------------------------------------------------------------------------------
# #region projection
def search_by_projection_kf(feat, T, kf, m, found, frame_mp, th, orb_dist):
    """ORBmatcher::SearchByProjection(Frame, KeyFrame, sAlreadyFound, th, ORBdist): project the keyframe's map points
    that are not in `found` with the pose T, look at the keypoints in a window of th x 1.2^level pixels (the point's
    predicted level and the two next to it) that are still free, take the closest descriptor, accept it at <= orb_dist
    bits (no ratio test), then the orientation histogram. Adds the matches to `frame_mp` (frame keypoint -> point id)
    and returns how many were added."""
    hist = [[] for _ in range(HIST_LEN)]
    centre = mc.camera_center(T)
    added = []
    for i in np.flatnonzero(kf.mp >= 0):
        pid = int(kf.mp[i])
        if pid in found or pid not in m.mps:
            continue
        p = m.mps[pid]
        pc = T[:3, :3] @ p.X + T[:3, 3]
        if pc[2] <= 1e-6:
            continue
        u, v = FX * pc[0] / pc[2] + CX, FY * pc[1] / pc[2] + CY
        if not (0 <= u < mc.IMG_W and 0 <= v < mc.IMG_H):
            continue
        dist = np.linalg.norm(p.X - centre)
        if dist < 0.8 * p.min_d or dist > 1.2 * p.max_d:         # the point is not seen from this far (pyramid range)
            continue
        level = int(np.clip(np.ceil(np.log(p.max_d / dist) / np.log(mc.SCALE_FACTOR)), 0, mc.N_LEVELS - 1))
        r = th * mc.SCALES[level]
        cand = np.array(feat.tree.query_ball_point([u, v], r, p=np.inf), dtype=int)
        if len(cand) == 0:
            continue
        cand = cand[(feat.kps[cand, 2] >= level - 1) & (feat.kps[cand, 2] <= level + 1) & (frame_mp[cand] < 0)]
        if len(cand) == 0:
            continue
        d = mc.hamming(p.desc, feat.desc[cand])
        j = int(np.argmin(d))
        if d[j] <= orb_dist:
            frame_mp[cand[j]] = pid                              # taken: later points cannot use this keypoint
            rot = (kf.f.kps[i, 3] - feat.kps[cand[j], 3]) % 360.0
            hist[int(np.floor(rot / 30.0 + 0.5))].append(int(cand[j]))
            added.append(int(cand[j]))
    keep_bins = three_maxima(hist)
    for b, js in enumerate(hist):
        if b not in keep_bins:
            for j in js:
                frame_mp[j] = -1
                added.remove(j)
    return len(added)
# #endregion projection


# ---------------------------------------------------------------------------------------------------------------------
# 5. The whole function
# ---------------------------------------------------------------------------------------------------------------------
def pose_opt(m, feat, T0, frame_mp):
    """PoseOptimization of the frame with the points in `frame_mp` (frame keypoint -> point id, -1 = none): the stereo
    observations use u_right (post 06b). Returns the pose and the keypoints of the inliers."""
    kp = np.flatnonzero(frame_mp >= 0)
    X = np.array([m.mps[frame_mp[k]].X for k in kp])
    uv, ur = feat.kps[kp, :2], feat.u_right[kp]
    T, inl = mc.optimize_pose(T0, X, uv, ur, 1.0 / SIGMA2[feat.kps[kp, 2].astype(int)])
    return T, kp, inl


# #region database
class KeyFrameDB:
    """The keyframe database of the map: the bag of words and the direct index of every keyframe (computed once, when the
    keyframe is first seen) and the inverted file (word -> keyframes), rebuilt on `sync` so culled keyframes are gone."""

    def __init__(self, vocab):
        self.vocab, self.bow, self.direct, self.inverted = vocab, {}, {}, {}

    def sync(self, m):
        for k, kf in m.kfs.items():
            if k not in self.bow:
                self.bow[k], self.direct[k] = bow.bow_vector(self.vocab, kf.f.desc, 4)
        self.inverted = {}
        for k in m.kfs:
            for w in self.bow[k].ids:
                self.inverted.setdefault(int(w), []).append(k)
# #endregion database


# #region relocalize
def relocalize(m, db, feat, rng, min_bow_matches=15, final_inliers=50):
    """Tracking::Relocalization for the frame `feat` against the map `m` (keyframe database `db`). Returns a dict:
    ok, T (world -> camera of the frame), kf (the keyframe that gave the pose), n_good, frame_mp, the candidates, and
    for every candidate what happened to it (`per`: BoW matches, RANSAC, inliers after each step), with the times."""
    t0 = time.time()
    q_bow, q_direct = bow.bow_vector(db.vocab, feat.desc, 4)
    cands, info = detect_candidates(m, db.inverted, db.bow, q_bow)
    out = {"ok": False, "cands": cands, "per": {k: {} for k in cands}, **info, "q_direct": q_direct, "t_candidates": time.time() - t0}
    t1 = time.time()
    matches = {}
    for k in cands:                                              # 1. SearchByBoW with every candidate (>= 15 matches to go on)
        mt = search_by_bow(m.kfs[k], db.direct[k], feat, q_direct, ratio=0.75)
        out["per"][k]["bow_matches"] = len(mt)
        if len(mt) >= min_bow_matches:
            matches[k] = mt
    out["t_bow_match"] = time.time() - t1
    t2 = time.time()
    for k, mt in matches.items():                                # 2. RANSAC and the rest, candidate after candidate
        kf, per = m.kfs[k], out["per"][k]
        fk = np.array([j for _, j in mt])
        pw = np.array([m.mps[kf.mp[i]].X for i, _ in mt])
        R, t, inl, its = pnp_ransac(pw, feat.kps[fk, :2], SIGMA2[feat.kps[fk, 2].astype(int)], rng)
        per.update(ransac_iterations=its, ransac_ok=R is not None)
        if R is None:
            continue
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        frame_mp = np.full(len(feat.kps), -1)
        for (i, j), ok in zip(mt, inl):
            if ok:
                frame_mp[j] = kf.mp[i]
        found = {int(p) for p in frame_mp[frame_mp >= 0]}        # (also the ones the optimization will throw out)
        per["pnp_inliers"] = len(found)
        T, kp, good = pose_opt(m, feat, T, frame_mp)
        n_good = int(good.sum())
        per["n_good_1"] = n_good
        if n_good < 10:                                          # too few: next candidate
            continue
        frame_mp[kp[~good]] = -1
        if n_good < final_inliers:                               # few inliers: search more points in a coarse window
            added = search_by_projection_kf(feat, T, kf, m, found, frame_mp, 10, 100)
            per["added_1"] = added
            if added + n_good >= final_inliers:
                T, kp, good = pose_opt(m, feat, T, frame_mp)
                n_good = int(good.sum())
                per["n_good_2"] = n_good
                if 30 < n_good < final_inliers:                  # many, but not enough: a narrower window
                    found = {int(p) for p in frame_mp[frame_mp >= 0]}
                    added = search_by_projection_kf(feat, T, kf, m, found, frame_mp, 3, 64)
                    per["added_2"] = added
                    if n_good + added >= final_inliers:
                        T, kp, good = pose_opt(m, feat, T, frame_mp)
                        n_good = int(good.sum())
                        frame_mp[kp[~good]] = -1
                        per["n_good_3"] = n_good
        per["n_good"] = n_good
        if n_good >= final_inliers:
            out.update(ok=True, T=T, kf=k, n_good=n_good, frame_mp=frame_mp.copy())
            break
    out["t_pnp"] = time.time() - t2
    out["t_total"] = time.time() - t0
    return out
# #endregion relocalize
