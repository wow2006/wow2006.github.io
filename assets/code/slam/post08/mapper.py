"""Post 08: a small local mapper in Python, to see what the stages of ORB-SLAM2's LocalMapping do on real EuRoC frames.

It follows `LocalMapping.cc` and `Optimizer::LocalBundleAdjustment` of the original, stage by stage, with these
simplifications (all of them listed in the post):
  * one thread: the tracker and the mapper take turns, and the mapper is always idle when a keyframe is wanted;
  * no bag of words: matching compares all descriptors (the original compares only the descriptors under the same
    vocabulary node, post 07d), and there is no loop closing and no relocalization;
  * the tracker is a short version of Tracking.cc: constant-velocity guess, match the points of the last frame,
    match the local map, motion-only BA, then the keyframe rule; no orientation check in the matching.
"""
import time
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

import mapping_common as mc
from mapping_common import SCALES, SIGMA2, TH_DEPTH, hamming, camera_center


class Features:
    """Cached features of one frame (post 07) plus a k-d tree for 'which keypoints are inside this window'."""

    def __init__(self, kps, desc, u_right, depth):
        self.kps, self.desc, self.u_right, self.depth = kps, desc, u_right, depth
        self.tree = cKDTree(kps[:, :2])
        self.stereo = ~np.isnan(u_right)
        self.close = self.stereo & (depth < TH_DEPTH)

    def unproject(self, i):
        """Camera-frame 3D point of keypoint i from its stereo depth."""
        z = self.depth[i]
        return np.array([(self.kps[i, 0] - mc.CX) * z / mc.FX, (self.kps[i, 1] - mc.CY) * z / mc.FY, z])


class MapPoint:
    def __init__(self, pid, X, ref_kf):
        self.id, self.X, self.ref_kf = pid, X, ref_kf
        self.first_kf = ref_kf.id                      # id of the keyframe that created it (mnFirstKFid)
        self.obs = {}                                  # keyframe id -> keypoint index
        self.n_obs = 0                                 # weighted: a stereo observation counts 2, as in the original
        self.visible, self.found = 1, 1
        self.bad = False
        self.desc, self.normal, self.max_d, self.min_d = None, None, 1.0, 1.0


class KeyFrame:
    def __init__(self, kid, stamp, feat, T):
        self.id, self.stamp, self.f, self.T = kid, stamp, feat, T
        self.mp = np.full(len(feat.kps), -1)           # map point id of every keypoint, -1 = none
        self.conn = {}                                 # covisibility: other keyframe id -> number of shared points
        self.bad = False

    @property
    def center(self):
        return camera_center(self.T)


class Map:
    def __init__(self):
        self.kfs, self.mps = {}, {}
        self.recent = []                               # the points created recently (checked by the point culling)
        self._kf_id = self._mp_id = 0

    # --- points ---------------------------------------------------------------------------------------------------
    def new_point(self, X, kf, idx):
        mp = MapPoint(self._mp_id, X, kf)
        self._mp_id += 1
        self.mps[mp.id] = mp
        self.add_observation(mp, kf, idx)
        self.update_descriptor(mp)
        self.update_normal(mp)
        return mp

    def add_observation(self, mp, kf, idx):
        if kf.id in mp.obs:
            return
        mp.obs[kf.id] = idx
        mp.n_obs += 2 if kf.f.stereo[idx] else 1
        kf.mp[idx] = mp.id

    def erase_observation(self, mp, kf):
        """MapPoint::EraseObservation: a point with a weighted count of 2 or less is thrown away."""
        if kf.id not in mp.obs:
            return
        idx = mp.obs.pop(kf.id)
        if kf.mp[idx] == mp.id:
            kf.mp[idx] = -1
        mp.n_obs -= 2 if kf.f.stereo[idx] else 1
        if mp.ref_kf is kf and mp.obs:
            mp.ref_kf = self.kfs[next(iter(mp.obs))]
        if mp.n_obs <= 2:
            self.set_bad(mp)

    def set_bad(self, mp):
        mp.bad = True
        for kid, idx in list(mp.obs.items()):
            if self.kfs[kid].mp[idx] == mp.id:
                self.kfs[kid].mp[idx] = -1
        mp.obs.clear()
        self.mps.pop(mp.id, None)

    def replace(self, old, new):
        """MapPoint::Replace: `old` disappears, its observations move to `new` (or are dropped if `new` is there already)."""
        if old.id == new.id:
            return
        for kid, idx in list(old.obs.items()):
            kf = self.kfs[kid]
            if kid not in new.obs:
                kf.mp[idx] = new.id
                new.obs[kid] = idx
                new.n_obs += 2 if kf.f.stereo[idx] else 1
            else:
                kf.mp[idx] = -1
        new.found += old.found
        new.visible += old.visible
        old.bad = True
        old.obs.clear()
        self.mps.pop(old.id, None)
        self.update_descriptor(new)

    def update_descriptor(self, mp):
        """ComputeDistinctiveDescriptors: the observed descriptor with the least median distance to the others."""
        d = np.array([self.kfs[k].f.desc[i] for k, i in mp.obs.items() if not self.kfs[k].bad])
        if len(d) == 0:
            return
        dist = np.array([hamming(d[i], d) for i in range(len(d))])
        best = int(np.argmin(np.sort(dist, axis=1)[:, int(0.5 * (len(d) - 1))]))
        mp.desc = d[best]

    def update_normal(self, mp):
        """UpdateNormalAndDepth: mean viewing direction and the range of distances where the point is trusted."""
        if not mp.obs:
            return
        vs = [mp.X - self.kfs[k].center for k in mp.obs]
        mp.normal = np.mean([v / np.linalg.norm(v) for v in vs], axis=0)
        ref = mp.ref_kf
        level = int(ref.f.kps[mp.obs[ref.id], 2])
        mp.max_d = np.linalg.norm(mp.X - ref.center) * SCALES[level]
        mp.min_d = mp.max_d / SCALES[-1]

    # --- keyframes and covisibility -------------------------------------------------------------------------------
    def add_keyframe(self, stamp, feat, T):
        kf = KeyFrame(self._kf_id, stamp, feat, T)
        self._kf_id += 1
        self.kfs[kf.id] = kf
        return kf

    def update_connections(self, kf):
        """KeyFrame::UpdateConnections: link to every keyframe that shares at least 15 points (or to the best one)."""
        count = Counter()
        for pid in kf.mp[kf.mp >= 0]:
            for kid in self.mps[pid].obs:
                if kid != kf.id:
                    count[kid] += 1
        if not count:
            return
        best_id, best_n = count.most_common(1)[0]
        kf.conn = {k: n for k, n in count.items() if n >= 15} or {best_id: best_n}
        for k, n in kf.conn.items():
            self.kfs[k].conn[kf.id] = n

    def best_covisible(self, kf, n):
        return [self.kfs[k] for k, _ in sorted(kf.conn.items(), key=lambda kv: -kv[1]) if not self.kfs[k].bad][:n]

    def tracked_points(self, kf, min_obs):
        return sum(1 for pid in kf.mp[kf.mp >= 0] if self.mps[pid].n_obs >= min_obs)

    def set_bad_keyframe(self, kf):
        """KeyFrame::SetBadFlag (without the spanning tree, which post 10 needs)."""
        for k in list(kf.conn):
            self.kfs[k].conn.pop(kf.id, None)
        for pid in list(kf.mp[kf.mp >= 0]):
            if pid in self.mps:
                self.erase_observation(self.mps[pid], kf)
        kf.bad, kf.conn = True, {}
        self.kfs.pop(kf.id)


# ---------------------------------------------------------------------------------------------------------------------
# Local mapping stages (LocalMapping.cc)
# ---------------------------------------------------------------------------------------------------------------------
# #region cull_points
def cull_recent_points(m, kf):
    """MapPointCulling: a recently created point is thrown away if it was found in fewer than 25 % of the frames that
    could see it, or if two keyframes later it is still seen by 3 or fewer weighted observations (stereo counts 2).
    After three keyframes it is trusted and leaves the list."""
    removed = Counter()
    keep = []
    for pid in m.recent:
        mp = m.mps.get(pid)
        if mp is None or mp.bad:
            continue
        age = kf.id - mp.first_kf
        if mp.found / mp.visible < 0.25:
            m.set_bad(mp)
            removed["found ratio < 0.25"] += 1
        elif age >= 2 and mp.n_obs <= 3:
            m.set_bad(mp)
            removed["seen by <= 3 (weighted) after 2 keyframes"] += 1
        elif age >= 3:
            continue                                     # survived: no longer recent
        else:
            keep.append(pid)
    m.recent = keep
    return removed
# #endregion cull_points


# #region create_points
def create_new_points(m, kf, n_neighbors=10, orientation=False):
    """CreateNewMapPoints: match the keypoints of `kf` that have no map point with those of each of its best covisible
    keyframes (epipolar search), triangulate the pairs and keep the points that pass the checks."""
    stats = Counter()
    for kf2 in m.best_covisible(kf, n_neighbors):
        if np.linalg.norm(kf2.center - kf.center) < mc.BASELINE:        # stereo: closer than one baseline, no parallax
            stats["neighbor skipped (baseline < 0.11 m)"] += 1
            continue
        free1, free2 = np.flatnonzero(kf.mp < 0), np.flatnonzero(kf2.mp < 0)
        pairs = mc.search_for_triangulation(kf.f, kf2.f, kf.T, kf2.T, free1, free2, orientation)
        stats["epipolar pairs"] += len(pairs)
        pts, keep, how, ang, why = mc.triangulate_pair(kf.f, kf2.f, kf.T, kf2.T, pairs)
        for k, v in why.items():
            stats["rejected: " + k] += v
        for n, X, kind in zip(keep, pts, how):
            i1, i2 = pairs[n]
            if kf.mp[i1] >= 0 or kf2.mp[i2] >= 0:                      # the original overwrites; we skip
                stats["rejected: keypoint already taken"] += 1
                continue
            mp = m.new_point(X, kf, i1)
            m.add_observation(mp, kf2, i2)
            m.update_descriptor(mp)
            m.update_normal(mp)
            m.recent.append(mp.id)
            stats["created from " + ("two rays" if kind == "dlt" else "stereo depth")] += 1
    stats["created"] = stats["created from two rays"] + stats["created from stereo depth"]
    return stats
# #endregion create_points


def project_points(T, mps, strict=True):
    """Where do the points land in a camera with pose T (world -> camera), and is the view ok for Fuse and for the local
    map search (in the image, a distance inside the range of the point, an angle under 60 degrees)? With strict=False only
    "in front and inside the image" counts. Returns u, v, u_right, predicted level, cos of the view angle, ok."""
    X = np.array([p.X for p in mps])
    pc = X @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    iz = 1.0 / np.where(z > 1e-6, z, 1.0)
    u, v = mc.FX * pc[:, 0] * iz + mc.CX, mc.FY * pc[:, 1] * iz + mc.CY
    PO = X - camera_center(T)
    dist = np.linalg.norm(PO, axis=1)
    normal = np.array([p.normal for p in mps])
    max_d, min_d = np.array([p.max_d for p in mps]), np.array([p.min_d for p in mps])
    cos = (PO * normal).sum(1) / np.maximum(dist, 1e-9)
    ok = (z > 1e-6) & (u >= 0) & (u < mc.IMG_W) & (v >= 0) & (v < mc.IMG_H)
    if strict:
        ok &= (dist >= 0.8 * min_d) & (dist <= 1.2 * max_d) & (cos >= 0.5)
    level = np.clip(np.ceil(np.log(max_d / np.maximum(dist, 1e-9)) / np.log(mc.SCALE_FACTOR)), 0, mc.N_LEVELS - 1).astype(int)
    return u, v, u - mc.BF * iz, level, cos, ok


def fuse(m, kf, mps, th=3.0):
    """ORBmatcher::Fuse: project the points `mps` into `kf`; a point near a keypoint with a similar descriptor either
    becomes that keypoint's observation or, if the keypoint has a point already, is merged with it (the point with the
    fewer observations goes). Returns the number of fused points."""
    mps = [p for p in mps if not p.bad and kf.id not in p.obs]
    if not mps:
        return 0
    u, v, ur, level, _, ok = project_points(kf.T, mps)
    n_fused = 0
    f = kf.f
    for i in np.flatnonzero(ok):
        mp = mps[i]
        if mp.bad:
            continue
        r = th * SCALES[level[i]]
        cand = [c for c in f.tree.query_ball_point([u[i], v[i]], r, p=np.inf)
                if level[i] - 1 <= f.kps[c, 2] <= level[i]]
        best, best_d = -1, 256
        for c in cand:
            sig = SIGMA2[int(f.kps[c, 2])]
            e = (u[i] - f.kps[c, 0]) ** 2 + (v[i] - f.kps[c, 1]) ** 2
            if f.stereo[c]:
                if (e + (ur[i] - f.u_right[c]) ** 2) / sig > 7.8:
                    continue
            elif e / sig > 5.99:
                continue
            d = int(hamming(mp.desc, f.desc[c]))
            if d < best_d:
                best, best_d = c, d
        if best_d <= mc.TH_LOW:
            other = kf.mp[best]
            if other >= 0:
                mp_other = m.mps[other]
                if mp_other.n_obs > mp.n_obs:
                    m.replace(mp, mp_other)
                else:
                    m.replace(mp_other, mp)
            else:
                m.add_observation(mp, kf, best)
            n_fused += 1
    return n_fused


# #region search_in_neighbors
def search_in_neighbors(m, kf):
    """SearchInNeighbors: look for duplicates. Targets = the 10 best covisible keyframes and, for each, its 5 best neighbours.
    The points of `kf` are projected into the targets, and the points of the targets into `kf`."""
    targets, seen = [], {kf.id}
    for k1 in m.best_covisible(kf, 10):
        if k1.id in seen:
            continue
        targets.append(k1)
        seen.add(k1.id)
        for k2 in m.best_covisible(k1, 5):
            if k2.id not in seen:
                targets.append(k2)
                seen.add(k2.id)
    before = len(m.mps)
    mine = [m.mps[p] for p in kf.mp[kf.mp >= 0]]
    n_fused = sum(fuse(m, t, mine) for t in targets)
    cand, ids = [], set()
    for t in targets:
        for pid in t.mp[t.mp >= 0]:
            if pid in m.mps and pid not in ids:
                ids.add(pid)
                cand.append(m.mps[pid])
    n_fused += fuse(m, kf, cand)
    for pid in kf.mp[kf.mp >= 0]:
        mp = m.mps[pid]
        m.update_descriptor(mp)
        m.update_normal(mp)
    m.update_connections(kf)
    return {"fused": n_fused, "duplicates removed": before - len(m.mps), "targets": len(targets)}
# #endregion search_in_neighbors


# #region ba_problem
def build_ba_problem(m, kf):
    """The problem of Optimizer::LocalBundleAdjustment. Local keyframes: `kf` and every keyframe covisible with it. Local
    points: everything they see. Fixed keyframes: the ones that see a local point but are not local (and keyframe 0).
    Returns the arrays that `mapping_common.local_ba` takes, and what is needed to put the answer back."""
    local = [kf] + [m.kfs[k] for k in kf.conn if not m.kfs[k].bad]
    local_ids = {k.id for k in local}
    pts = {}
    for k in local:
        for pid in k.mp[k.mp >= 0]:
            pts.setdefault(int(pid), len(pts))
    kfs = list(local)
    for pid in pts:
        for kid in m.mps[pid].obs:
            if kid not in local_ids:
                local_ids.add(kid)
                kfs.append(m.kfs[kid])
    kf_index = {k.id: i for i, k in enumerate(kfs)}
    fixed = np.array([k.id == 0 or i >= len(local) for i, k in enumerate(kfs)])
    T = np.array([k.T for k in kfs])
    X = np.array([m.mps[p].X for p in pts])
    ki, ji, uv, ur, w, back = [], [], [], [], [], []
    for pid, j in pts.items():
        for kid, idx in m.mps[pid].obs.items():
            f = m.kfs[kid].f
            ki.append(kf_index[kid]); ji.append(j); uv.append(f.kps[idx, :2]); ur.append(f.u_right[idx])
            w.append(1.0 / SIGMA2[int(f.kps[idx, 2])]); back.append((kid, pid))
    ki, ji, uv, ur, w = map(np.array, (ki, ji, uv, ur, w))
    return {"kfs": kfs, "n_local": len(local), "pts": pts, "fixed": fixed, "T": T, "X": X,
            "obs": (ki, ji, uv, ur, w), "back": back}
# #endregion ba_problem


def local_bundle_adjustment(m, kf, points_free=True):
    """Optimizer::LocalBundleAdjustment: build the problem, solve it, write poses and points back and remove the
    observations that are outliers. `m.probe`, if set, is called with the problem before the answer is applied."""
    pb = build_ba_problem(m, kf)
    ki, ji, uv, ur, w = pb["obs"]
    T2, X2, outlier, rmse0, rmse1 = mc.local_ba(pb["T"], pb["fixed"], pb["X"], ki, ji, uv, ur, w, points_free=points_free)
    if getattr(m, "probe", None):
        m.probe(m, kf, pb, (T2, X2, outlier))
    for o in np.flatnonzero(outlier):                           # drop the bad observations
        kid, pid = pb["back"][o]
        if pid in m.mps and kid in m.kfs:
            m.erase_observation(m.mps[pid], m.kfs[kid])
    for i, k in enumerate(pb["kfs"]):
        if not pb["fixed"][i]:
            k.T = T2[i]
    for pid, j in pb["pts"].items():
        if pid in m.mps:
            m.mps[pid].X = X2[j]
            m.update_normal(m.mps[pid])
    return {"local keyframes": pb["n_local"], "fixed keyframes": len(pb["kfs"]) - pb["n_local"], "points": len(pb["pts"]),
            "observations": len(ki), "outliers": int(outlier.sum()), "rmse before": rmse0, "rmse after": rmse1}


# #region cull_keyframes
def cull_keyframes(m, kf):
    """KeyFrameCulling: a covisible keyframe is thrown away if more than 90 % of the close points it sees are seen by at
    least 3 other keyframes at the same or a finer scale (the code also lets one coarser level count: <= level + 1)."""
    removed, ratios = [], []
    for k in [m.kfs[i] for i in list(kf.conn) if i in m.kfs]:
        if k.id == 0 or k.bad:
            continue
        n_mps, n_redundant = 0, 0
        for i in np.flatnonzero(k.mp >= 0):
            mp = m.mps[k.mp[i]]
            if not k.f.close[i]:
                continue
            n_mps += 1
            if mp.n_obs > 3:
                level = k.f.kps[i, 2]
                n_other = sum(1 for kid, idx in mp.obs.items() if kid != k.id and m.kfs[kid].f.kps[idx, 2] <= level + 1)
                if n_other >= 3:
                    n_redundant += 1
        ratios.append(n_redundant / n_mps if n_mps else 0.0)
        if n_redundant > 0.9 * n_mps:
            m.set_bad_keyframe(k)
            removed.append(k.id)
    return removed, ratios
# #endregion cull_keyframes


def process_new_keyframe(m, kf, new_points):
    """ProcessNewKeyFrame: the points the keyframe tracked get it as a new observation; the points tracking created
    from stereo depth are 'recent'; then the covisibility links are made."""
    for i in np.flatnonzero(kf.mp >= 0):
        mp = m.mps[kf.mp[i]]
        if kf.id in mp.obs:
            continue
        m.add_observation(mp, kf, i)
        m.update_normal(mp)
        m.update_descriptor(mp)
    for p in new_points:
        m.recent.append(p.id)
    m.update_connections(kf)


def local_mapping(m, kf, new_points, flags, log):
    """One call of LocalMapping::Run for one keyframe, with the stages that `flags` switches on."""
    t0 = time.time()
    process_new_keyframe(m, kf, new_points)
    if flags.get("cull"):
        log["culled points"] = cull_recent_points(m, kf)
    if flags.get("triangulate"):
        log["triangulation"] = create_new_points(m, kf, orientation=bool(flags.get("orientation")))
    if flags.get("fuse"):
        log["fusion"] = search_in_neighbors(m, kf)
    if flags.get("ba") and len(m.kfs) > 2:
        log["ba"] = local_bundle_adjustment(m, kf, flags.get("ba") != "poses")
    if flags.get("cull_kf"):
        log["culled keyframes"], log["redundant share"] = cull_keyframes(m, kf)
    log["time"] = time.time() - t0
