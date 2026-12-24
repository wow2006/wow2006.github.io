"""Post 08: a short tracker that feeds the mapper of mapper.py (a compressed Tracking.cc).

Per frame: constant-velocity guess, match the map points of the last frame (window 7 px), motion-only BA; then the
local map (the keyframes that see the matched points and their best neighbours), match it by projection with the
original's windows and ratio test, motion-only BA again; then the keyframe rule of post 06b. A new keyframe gets its
stereo points and goes to `local_mapping`.
"""
from collections import Counter

import numpy as np

import mapping_common as mc
import mapper as mp_
from mapper import Features, Map, project_points, local_mapping
from mapping_common import SCALES, SIGMA2, hamming


def match_points(feat, T, mps, strict, ratio, taken, radius_px=None):
    """ORBmatcher::SearchByProjection: project the points, look for keypoints in a window of the points' predicted level
    (and the level below), take the closest descriptor (<= 100) and, if `ratio`, require it to beat the second best by
    that ratio when both are at the same level. Returns (indices into mps, keypoint indices, ok mask of the projection)."""
    if not mps:
        return [], [], np.zeros(0, bool)
    u, v, ur, level, cos, ok = project_points(T, mps, strict)
    r = (radius_px if radius_px else np.where(cos > 0.998, 2.5, 4.0)) * SCALES[level]
    r = np.broadcast_to(r, len(mps))
    taken = taken.copy()
    pi, ki = [], []
    for i in np.flatnonzero(ok):
        cand = np.array(feat.tree.query_ball_point([u[i], v[i]], r[i], p=np.inf), dtype=int)
        if len(cand) == 0:
            continue
        keep = ~taken[cand] & (feat.kps[cand, 2] >= level[i] - 1) & (feat.kps[cand, 2] <= level[i])
        keep &= ~feat.stereo[cand] | (np.abs(ur[i] - feat.u_right[cand]) <= r[i])
        cand = cand[keep]
        if len(cand) == 0:
            continue
        d = hamming(mps[i].desc, feat.desc[cand])
        order = np.argsort(d, kind="stable")
        best = order[0]
        if d[best] > mc.TH_HIGH:
            continue
        if ratio and len(cand) > 1 and feat.kps[cand[best], 2] == feat.kps[cand[order[1]], 2] and d[best] > ratio * d[order[1]]:
            continue
        taken[cand[best]] = True
        pi.append(i)
        ki.append(cand[best])
    return pi, ki, ok


class Tracker:
    def __init__(self, flags):
        self.m, self.flags = Map(), flags
        self.vel, self.last_T, self.prev_ids = np.eye(4), None, []
        self.frames = []                 # per frame: stamp, online pose, matches, inliers, is keyframe
        self.kf_log = []                 # per keyframe: what the stages did
        self.lost = 0

    def initialize(self, stamp, feat):
        """StereoInitialization: the first frame is keyframe 0 and every keypoint with a depth becomes a map point."""
        m = self.m
        kf = m.add_keyframe(stamp, feat, np.eye(4))
        new = [m.new_point(feat.unproject(i), kf, i) for i in np.flatnonzero(feat.stereo)]
        log = {"stamp": stamp, "new stereo points": len(new)}
        local_mapping(m, kf, new, self.flags, log)
        log["keyframes in map"], log["points in map"] = len(m.kfs), len(m.mps)
        self.kf_log.append(log)
        self.last_T, self.prev_ids = kf.T, [int(p) for p in kf.mp[kf.mp >= 0]]
        self.frames.append((stamp, kf.T, len(new), len(new), True))

    # #region track
    def track(self, stamp, feat):
        m = self.m
        T_pred = self.vel @ self.last_T
        # 1. the points of the last frame, wide window (post 06)
        last = [m.mps[i] for i in self.prev_ids if i in m.mps]
        no_kp = np.zeros(len(feat.kps), bool)
        for factor in (7.0, 14.0):
            pi, ki, _ = match_points(feat, T_pred, last, False, None, no_kp, radius_px=factor)
            if len(pi) >= 20:
                break
        T1, inl1 = T_pred, np.ones(len(pi), bool)
        if len(pi) >= 3:
            T1, inl1 = self.optimize(T_pred, [last[i] for i in pi], ki)
        matched = {last[i].id: k for (i, k), ok in zip(zip(pi, ki), inl1) if ok}
        # 2. the local map: keyframes that see the matched points, their best neighbours, all their points
        votes = Counter(kid for pid in matched for kid in m.mps[pid].obs)
        if not votes:
            self.lost += 1
            self.frames.append((stamp, T_pred, 0, 0, False))
            self.last_T = T_pred
            return None
        ref = m.kfs[max(votes, key=lambda k: (votes[k], -k))]
        local = {k: m.kfs[k] for k in votes}
        for k in list(local):
            for nb in m.best_covisible(local[k], 10):
                if nb.id not in local:
                    local[nb.id] = nb
                    break
            if len(local) >= 80:
                break
        ids = {int(p) for k in local.values() for p in k.mp[k.mp >= 0]}
        mps = [m.mps[i] for i in sorted(ids) if i not in matched]
        taken = np.zeros(len(feat.kps), bool)
        taken[list(matched.values())] = True
        pi, ki, ok = match_points(feat, T1, mps, True, 0.8, taken)
        for p, o in zip(mps, ok):                                    # visible: in the view of the camera
            p.visible += int(o)
        for pid in matched:
            m.mps[pid].visible += 1
        all_ids = list(matched) + [mps[i].id for i in pi]
        all_kp = list(matched.values()) + list(ki)
        T2, inl = self.optimize(T1, [m.mps[i] for i in all_ids], all_kp)
        n_inl = int(inl.sum())
        for pid, ok_ in zip(all_ids, inl):
            m.mps[pid].found += int(ok_)
        if n_inl < 30:                                               # the original calls this tracking lost
            self.lost += 1
        # 3. does this frame become a keyframe?
        in_ids = [(pid, k) for (pid, k), ok_ in zip(zip(all_ids, all_kp), inl) if ok_]
        is_kf = self.need_keyframe(feat, ref, n_inl, {k for _, k in in_ids})
        self.vel = T2 @ np.linalg.inv(self.last_T)
        self.frames.append((stamp, T2, len(all_ids), n_inl, is_kf))
        self.last_T, self.prev_ids = T2, [pid for pid, _ in in_ids]
        if is_kf:
            self.create_keyframe(stamp, feat, T2, in_ids)
        return T2

    def optimize(self, T, mps, kps):
        feat_kps = self._feat.kps
        X = np.array([p.X for p in mps])
        uv, ur = feat_kps[kps, :2], self._feat.u_right[kps]
        inv_sigma2 = 1.0 / SIGMA2[feat_kps[kps, 2].astype(int)]
        return mc.optimize_pose(T, X, uv, ur, inv_sigma2)
    # #endregion track

    # #region keyframe_rule
    def need_keyframe(self, feat, ref, n_inl, tracked_kp):
        """Tracking::NeedNewKeyFrame for stereo, with the mapper idle (single thread): condition 2 of the original."""
        n_kfs = len(self.m.kfs)
        n_ref = self.m.tracked_points(ref, 2 if n_kfs <= 2 else 3)
        close = np.flatnonzero(feat.close)
        tracked_close = sum(1 for i in close if i in tracked_kp)
        need_close = tracked_close < 100 and len(close) - tracked_close > 70
        th_ref = 0.4 if n_kfs < 2 else 0.75
        return bool((n_inl < n_ref * th_ref or need_close) and n_inl > 15)
    # #endregion keyframe_rule

    def create_keyframe(self, stamp, feat, T, matches):
        """Tracking::CreateNewKeyFrame: the new keyframe takes the tracked points, and every keypoint without one gets a new
        point from its stereo depth: all the close ones, and the nearest far ones until there are more than 100 points."""
        m = self.m
        kf = m.add_keyframe(stamp, feat, T)
        for pid, k in matches:
            kf.mp[k] = pid
        new, n_points = [], 0
        order = np.argsort(np.where(feat.stereo, feat.depth, np.inf))
        for i in order:
            if not feat.stereo[i]:
                break
            if kf.mp[i] < 0:
                X = np.linalg.inv(T) @ np.r_[feat.unproject(i), 1.0]
                new.append(m.new_point(X[:3], kf, i))
            n_points += 1
            if feat.depth[i] > mc.TH_DEPTH and n_points > 100:
                break
        log = {"stamp": stamp, "new stereo points": len(new), "tracked points": len(matches)}
        local_mapping(m, kf, new, self.flags, log)
        log["keyframes in map"], log["points in map"] = len(m.kfs), len(m.mps)
        self.kf_log.append(log)
        self.last_T = kf.T                                       # the keyframe may have moved in local BA
        self.prev_ids = [int(p) for p in kf.mp[kf.mp >= 0]]
        self.frames[-1] = self.frames[-1][:4] + (True,)

    def step(self, stamp, feat):
        self._feat = feat
        if self.last_T is None:
            self.initialize(stamp, feat)
        else:
            self.track(stamp, feat)
