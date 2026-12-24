"""Post 10: loop closing in Python, a port of ORB-SLAM2's `LoopClosing.cc` (stereo: scale fixed to 1) on the map of post 08.

  * `detect_loop_candidates`  KeyFrameDatabase::DetectLoopCandidates (words in common, score >= minScore, covisible groups)
  * `Consistency`             the 3-consecutive-keyframes test of LoopClosing::DetectLoop
  * `search_by_bow_kf`, `search_by_sim3`, `search_by_projection_pose`, `fuse_pose`   the ORBmatcher functions it uses
  * `LoopCloser`              DetectLoop, ComputeSim3, CorrectLoop (poses, points, fusion, essential graph, global BA)

Simplifications (all of them are in the post): one thread (the global BA runs to its end before tracking goes on and its
result is applied directly, there is no merge of keyframes created meanwhile), SciPy-free own optimizers instead of g2o
(`sim3.refine_sim3`, `essential_graph.optimize_pose_graph`, `global_ba.global_ba`), the scale is fixed (stereo).
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for post in ("post09", "post08", "post07", "post00b", "post01b"):
    sys.path.insert(0, str(HERE.parent / post))
import bow
import mapping_common as mc
from reloc_common import HIST_LEN, three_maxima
from essential_graph import inv_se3, optimize_pose_graph
from global_ba import global_ba
from sim3 import Sim3Ransac, refine_sim3

SCALES = mc.SCALES
MIN_LOOP_GAP = 10                 # keyframes between two loops (and at the start)
CONSISTENCY = 3                   # consecutive keyframes that must agree
MIN_BOW_MATCHES = 20              # matches a candidate needs before a Sim3 is tried
MIN_INLIERS = 20                  # RANSAC and OptimizeSim3
MIN_TOTAL_MATCHES = 40            # after projecting the neighbourhood of the loop keyframe
MIN_EDGE_WEIGHT = 100             # covisibility edges of the essential graph


def predict_level(p, dist):
    return int(np.clip(np.ceil(np.log(p.max_d / max(dist, 1e-9)) / np.log(mc.SCALE_FACTOR)), 0, mc.N_LEVELS - 1))


# ---------------------------------------------------------------------------------------------------------------------
# 1. Candidates
# ---------------------------------------------------------------------------------------------------------------------
# #region candidates
def detect_loop_candidates(m, inverted, kf, min_score, min_common=0.8, group_size=10, keep=0.75):
    """KeyFrameDatabase::DetectLoopCandidates.
    1. every keyframe that shares a word with `kf` and is NOT connected to it (`weights`: no point in common at all) is
       counted;
    2. only the ones with MORE than 0.8 x (the largest count) words in common are scored, and only the scores >= min_score
       (the lowest score of `kf` against its own covisible neighbours) stay;
    3. each of those adds the scores of its 10 best covisible neighbours that were scored too (a group), and the group
       is represented by its best member;
    4. every group above 0.75 x (the best group score, at least min_score) gives its representative as a candidate.
    Returns the candidates and a dict of counts for the post."""
    connected = set(kf.weights)
    shared = {}
    for w in kf.bow.ids:
        for k in inverted.get(int(w), ()):
            if k in m.kfs and k not in connected:
                shared[k] = shared.get(k, 0) + 1
    info = {"sharing": len(shared), "scored": 0, "above_min": 0, "groups": 0, "min_score": min_score}
    if not shared:
        return [], info
    limit = int(min_common * max(shared.values()))
    score = {k: bow.score(kf.bow, m.kfs[k].bow) for k, n in shared.items() if n > limit}
    above = {k: s for k, s in score.items() if s >= min_score}
    info.update(scored=len(score), above_min=len(above))
    if not above:
        return [], info
    groups, best_acc = [], min_score
    for k, s in above.items():
        acc, best_id, best_s = s, k, s
        for nb in m.best_covisible(m.kfs[k], group_size):
            if nb.id in score:
                acc += score[nb.id]
                if score[nb.id] > best_s:
                    best_id, best_s = nb.id, score[nb.id]
        groups.append((acc, best_id))
        best_acc = max(best_acc, acc)
    info["groups"] = len(groups)
    out = []
    for acc, best_id in groups:
        if acc > keep * best_acc and best_id not in out:
            out.append(best_id)
    info["best_score"] = max(above.values())
    return out, info
# #endregion candidates


# #region consistency
class Consistency:
    """LoopClosing::DetectLoop, the consistency part. Every candidate stands for a group: itself and the keyframes that share
    a point with it. A group is consistent with a group of the previous query if the two have a keyframe in common; the count
    of a chain goes up by one each query, and a candidate is accepted when its count reaches 3. No candidate at all resets
    everything."""

    def __init__(self, threshold=CONSISTENCY):
        self.threshold, self.groups = threshold, []          # [(set of keyframe ids, count)]

    def update(self, m, candidates):
        if not candidates:
            self.groups = []
            return []
        new_groups, used, accepted = [], [False] * len(self.groups), []
        for cid in candidates:
            group = set(m.kfs[cid].weights) | {cid}
            enough = consistent_for_some = False
            for g, (previous, count) in enumerate(self.groups):
                if group & previous:
                    consistent_for_some = True
                    if not used[g]:
                        new_groups.append((group, count + 1))
                        used[g] = True
                    if count + 1 >= self.threshold and not enough:
                        accepted.append(cid)
                        enough = True
            if not consistent_for_some:
                new_groups.append((group, 0))
        self.groups = new_groups
        return accepted
# #endregion consistency


# ---------------------------------------------------------------------------------------------------------------------
# 2. Matching between two keyframes
# ---------------------------------------------------------------------------------------------------------------------
# #region search_by_bow_kf
def search_by_bow_kf(kf1, kf2, ratio=0.75, th_low=50):
    """ORBmatcher::SearchByBoW(KeyFrame, KeyFrame): for every node the two direct indexes have, every keypoint of kf1 that has
    a map point looks for the closest and the second closest descriptor of kf2 under the same node (keypoints of kf2 with a
    point that are not taken yet); closest < 50 bits and < ratio x second; then the orientation histogram. Returns
    {keypoint of kf1: keypoint of kf2}."""
    taken2 = np.zeros(len(kf2.f.kps), bool)
    out, hist = {}, [[] for _ in range(HIST_LEN)]
    for node in sorted(set(kf1.direct) & set(kf2.direct)):
        i1s = np.array([i for i in kf1.direct[node] if kf1.mp[i] >= 0], dtype=int)
        j2s = np.array([j for j in kf2.direct[node] if kf2.mp[j] >= 0], dtype=int)
        if len(i1s) == 0 or len(j2s) == 0:
            continue
        dist = bow.hamming_matrix(kf1.f.desc[i1s], kf2.f.desc[j2s])
        for r, i in enumerate(i1s):
            free = ~taken2[j2s]
            if not free.any():
                break
            d = np.where(free, dist[r], 256)
            order = np.argsort(d, kind="stable")
            d1, d2 = d[order[0]], (d[order[1]] if len(order) > 1 else 256)
            if d1 < th_low and d1 < ratio * d2:
                j = int(j2s[order[0]])
                out[int(i)] = j
                taken2[j] = True
                rot = (kf1.f.kps[i, 3] - kf2.f.kps[j, 3]) % 360.0
                hist[int(np.floor(rot / 30.0 + 0.5))].append(int(i))
    keep_bins = three_maxima(hist)
    for b, ids in enumerate(hist):
        if b not in keep_bins:
            for i in ids:
                taken2[out[i]] = False
                del out[i]
    return out
# #endregion search_by_bow_kf


def _window(kf, u, v, r, level, lo=1):
    cand = np.array(kf.f.tree.query_ball_point([u, v], r, p=np.inf), dtype=int)
    if len(cand) == 0:
        return cand
    return cand[(kf.f.kps[cand, 2] >= level - lo) & (kf.f.kps[cand, 2] <= level)]


# #region search_by_sim3
def search_by_sim3(m, kf1, kf2, matches12, R12, t12, th=7.5, th_high=100):
    """ORBmatcher::SearchBySim3 (scale 1): with the transform of kf2 into kf1 (X1 = R12 X2 + t12), project every point of kf1
    that has no match into kf2 and every point of kf2 into kf1, in a window of th x 1.2^level pixels, take the closest
    descriptor of the predicted level (and the one below), at most 100 bits. A pair counts only if both directions agree.
    `matches12`: {keypoint of kf1: point id in kf2}; the new pairs are added to it. Returns how many."""
    R21, t21 = R12.T, -R12.T @ t12
    done1 = set(matches12)
    done2 = {m.mps[pid].obs[kf2.id] for pid in matches12.values() if pid in m.mps and kf2.id in m.mps[pid].obs}

    def one_way(a, b, R, t, skip):
        found = {}
        for i in np.flatnonzero(a.mp >= 0):
            if int(i) in skip:
                continue
            p = m.mps[a.mp[i]]
            pc = R @ (a.T[:3, :3] @ p.X + a.T[:3, 3]) + t                # the point in the camera of the other keyframe
            if pc[2] < 0:
                continue
            u, v = mc.FX * pc[0] / pc[2] + mc.CX, mc.FY * pc[1] / pc[2] + mc.CY
            dist = np.linalg.norm(pc)
            if not (0 <= u < mc.IMG_W and 0 <= v < mc.IMG_H) or dist < 0.8 * p.min_d or dist > 1.2 * p.max_d:
                continue
            level = predict_level(p, dist)
            cand = _window(b, u, v, th * SCALES[level], level)
            if len(cand) == 0:
                continue
            d = mc.hamming(p.desc, b.f.desc[cand])
            j = int(np.argmin(d))
            if d[j] <= th_high:
                found[int(i)] = int(cand[j])
        return found

    m12 = one_way(kf1, kf2, R21, t21, done1)                          # points of kf1 seen from kf2
    m21 = one_way(kf2, kf1, R12, t12, done2)                          # points of kf2 seen from kf1
    n = 0
    for i1, i2 in m12.items():
        if m21.get(i2) == i1 and kf2.mp[i2] >= 0:
            matches12[i1] = int(kf2.mp[i2])
            n += 1
    return n
# #endregion search_by_sim3


# #region projection
def search_by_projection_pose(m, kf, Tcw, points, matched, th=10, th_low=50):
    """ORBmatcher::SearchByProjection(KeyFrame, Scw, points, matched, th): project the points that `kf` does not have yet
    with the pose Tcw (the camera is in front, in the image, the distance is inside the range of the point, the view angle is
    under 60 degrees), look in a window of th x 1.2^level pixels, take the closest free descriptor, at most 50 bits.
    `matched`: {keypoint of kf: point id}, extended. Returns how many were added."""
    centre = mc.camera_center(Tcw)
    already = set(matched.values())
    n = 0
    for pid in points:
        if pid in already or pid not in m.mps:
            continue
        p = m.mps[pid]
        pc = Tcw[:3, :3] @ p.X + Tcw[:3, 3]
        if pc[2] < 0:
            continue
        u, v = mc.FX * pc[0] / pc[2] + mc.CX, mc.FY * pc[1] / pc[2] + mc.CY
        po = p.X - centre
        dist = np.linalg.norm(po)
        if not (0 <= u < mc.IMG_W and 0 <= v < mc.IMG_H) or dist < 0.8 * p.min_d or dist > 1.2 * p.max_d:
            continue
        if po @ p.normal < 0.5 * dist:
            continue
        level = predict_level(p, dist)
        cand = _window(kf, u, v, th * SCALES[level], level)
        cand = np.array([c for c in cand if int(c) not in matched], dtype=int)
        if len(cand) == 0:
            continue
        d = mc.hamming(p.desc, kf.f.desc[cand])
        j = int(np.argmin(d))
        if d[j] <= th_low:
            matched[int(cand[j])] = pid
            n += 1
    return n
# #endregion projection


# #region fuse
def fuse_pose(m, kf, Tcw, points, th=4, th_low=50):
    """ORBmatcher::Fuse(KeyFrame, Scw, points, th, replace): like the projection search, but for the points that `kf` does not
    see; if the best keypoint already has a point, that point is the one to replace by the loop point; if not, the loop point
    gets the keypoint as a new observation. Returns [(point of kf to replace, loop point)] and the number of new observations."""
    centre = mc.camera_center(Tcw)
    seen = {int(p) for p in kf.mp[kf.mp >= 0]}
    replace, added = [], 0
    for pid in points:
        if pid in seen or pid not in m.mps:
            continue
        p = m.mps[pid]
        pc = Tcw[:3, :3] @ p.X + Tcw[:3, 3]
        if pc[2] < 0:
            continue
        u, v = mc.FX * pc[0] / pc[2] + mc.CX, mc.FY * pc[1] / pc[2] + mc.CY
        po = p.X - centre
        dist = np.linalg.norm(po)
        if not (0 <= u < mc.IMG_W and 0 <= v < mc.IMG_H) or dist < 0.8 * p.min_d or dist > 1.2 * p.max_d:
            continue
        if po @ p.normal < 0.5 * dist:
            continue
        level = predict_level(p, dist)
        cand = _window(kf, u, v, th * SCALES[level], level)
        if len(cand) == 0:
            continue
        d = mc.hamming(p.desc, kf.f.desc[cand])
        j = int(np.argmin(d))
        if d[j] <= th_low:
            other = kf.mp[cand[j]]
            if other >= 0:
                replace.append((int(other), pid))
            else:
                m.add_observation(p, kf, int(cand[j]))
                added += 1
    return replace, added
# #endregion fuse


# ---------------------------------------------------------------------------------------------------------------------
# 3. The whole thing
# ---------------------------------------------------------------------------------------------------------------------
class LoopCloser:
    """LoopClosing, one keyframe at a time. `process(kf)` is called for every new keyframe after local mapping and returns a
    dict that says what happened (the numbers of the post come from these dicts)."""

    def __init__(self, m, vocab, seed=0, global_ba_iterations=10, use_global_ba=True):
        self.m, self.vocab, self.rng = m, vocab, np.random.default_rng(seed)
        self.inverted = {}
        self.consistency = Consistency()
        self.last_loop = 0
        self.use_gba, self.gba_iterations = use_global_ba, global_ba_iterations
        self.loops = []

    def add(self, kf):
        """The bag of words of the keyframe (once) and its place in the inverted file. The original adds the current keyframe to
        the database AFTER it asked for loop candidates, so that it cannot find itself."""
        if not hasattr(kf, "bow"):
            kf.bow, kf.direct = bow.bow_vector(self.vocab, kf.f.desc, 4)
        if not getattr(kf, "in_db", False):
            kf.in_db = True
            for w in kf.bow.ids:
                self.inverted.setdefault(int(w), []).append(kf.id)

    # #region detect
    def process(self, kf):
        m = self.m
        kf.bow, kf.direct = bow.bow_vector(self.vocab, kf.f.desc, 4)
        ev = {"kf": kf.id, "stamp": kf.stamp, "ran": False, "candidates": [], "consistent": [], "attempts": [], "loop": False}
        if kf.id < self.last_loop + MIN_LOOP_GAP or kf.id == 0:
            self.add(kf)
            return ev
        ev["ran"] = True
        scores = [bow.score(kf.bow, nb.bow) for nb in m.best_covisible(kf, 1000) if hasattr(nb, "bow")]
        min_score = min(scores) if scores else 1.0           # the lowest score against a covisible neighbour (starts at 1)
        cands, info = detect_loop_candidates(m, self.inverted, kf, min_score)
        if not cands:
            self.add(kf)
        ev.update(candidates=cands, **{"db_" + k: v for k, v in info.items()})
        ev["consistent"] = self.consistency.update(m, cands)
        self.add(kf)
        if not ev["consistent"]:
            return ev
        found = self.compute_sim3(kf, ev["consistent"], ev)
        if found is None:
            return ev
        ev["loop"] = True
        self.correct_loop(kf, found, ev)
        self.last_loop = kf.id
        return ev
    # #endregion detect

    # #region compute_sim3
    def compute_sim3(self, kf, cands, ev):
        """LoopClosing::ComputeSim3: BoW matches for each consistent candidate (at least 20), a RANSAC for each, in turns of
        5 iterations, until one of them gives a pose that SearchBySim3 + OptimizeSim3 keep with at least 20 inliers; then the
        neighbourhood of that loop keyframe is projected into the current keyframe and at least 40 matches are needed."""
        m = self.m
        attempts = []
        for cid in cands:
            kf2 = m.kfs[cid]
            att = {"cand": cid, "bow_matches": 0, "ransac_its": 0, "ransac_inliers": 0, "refined_inliers": 0, "status": ""}
            ev["attempts"].append(att)
            pairs = search_by_bow_kf(kf, kf2)
            att["bow_matches"] = len(pairs)
            if len(pairs) < MIN_BOW_MATCHES:
                att["status"] = "fewer than 20 BoW matches"
                continue
            i1 = np.array(sorted(pairs))
            i2 = np.array([pairs[i] for i in i1])
            X1 = np.array([kf.T[:3, :3] @ m.mps[kf.mp[i]].X + kf.T[:3, 3] for i in i1])
            X2 = np.array([kf2.T[:3, :3] @ m.mps[kf2.mp[j]].X + kf2.T[:3, 3] for j in i2])
            solver = Sim3Ransac(X1, X2, kf.f.kps[i1, :2], kf2.f.kps[i2, :2], mc.SIGMA2[kf.f.kps[i1, 2].astype(int)],
                                mc.SIGMA2[kf2.f.kps[i2, 2].astype(int)], mc.K, True, self.rng)
            attempts.append((att, kf2, i1, i2, solver, X1, X2))
        active = list(attempts)
        while active:
            for entry in list(active):
                att, kf2, i1, i2, solver, X1, X2 = entry
                result, no_more = solver.iterate(5)
                att["ransac_its"] = solver.done
                if no_more:
                    active.remove(entry)
                    att["status"] = att["status"] or "RANSAC: budget used up"
                if result is None:
                    continue
                s, R, t, mask = result
                att["ransac_inliers"] = int(mask.sum())
                att["T12_ransac"] = (R, t)
                matches12 = {int(i): int(kf2.mp[j]) for i, j, ok in zip(i1, i2, mask) if ok}
                att["guided"] = search_by_sim3(m, kf, kf2, matches12, R, t)
                (s2, R2, t2), n_in = self._optimize_sim3(kf, kf2, matches12, (s, R, t))
                att["refined_inliers"] = n_in
                att["T12"] = (R2, t2)
                if n_in >= MIN_INLIERS:
                    return self._confirm(kf, kf2, matches12, R2, t2, att, ev)
                att["status"] = f"refined to {n_in} inliers (< 20)"
        return None

    def _optimize_sim3(self, kf, kf2, matches12, state):
        m = self.m
        i1 = np.array(sorted(matches12))
        pid2 = np.array([matches12[i] for i in i1])
        i2 = np.array([m.mps[p].obs[kf2.id] for p in pid2])
        X1 = np.array([kf.T[:3, :3] @ m.mps[kf.mp[i]].X + kf.T[:3, 3] for i in i1])
        X2 = np.array([kf2.T[:3, :3] @ m.mps[p].X + kf2.T[:3, 3] for p in pid2])
        st, inl, n = refine_sim3(X1, X2, kf.f.kps[i1, :2], kf2.f.kps[i2, :2], mc.SIGMA2[kf.f.kps[i1, 2].astype(int)],
                                 mc.SIGMA2[kf2.f.kps[i2, 2].astype(int)], mc.K, state, True)
        for i, ok in zip(i1, inl):
            if not ok:
                del matches12[int(i)]
        return st, n

    def _confirm(self, kf, kf2, matches12, R12, t12, att, ev):
        """The loop keyframe and its covisible neighbours give the loop points; project them with the corrected pose of the
        current keyframe (Scw = T12 Tw2); the loop is accepted with at least 40 matches in all."""
        m = self.m
        T12 = np.eye(4)
        T12[:3, :3], T12[:3, 3] = R12, t12
        Scw = T12 @ kf2.T                    # X_cur = T12 X_loop = T12 T_loop,w X_w: where the loop puts the current keyframe
        loop_kfs = [kf2] + m.best_covisible(kf2, 1000)
        loop_points, seen = [], set()
        for k in loop_kfs:
            for pid in k.mp[k.mp >= 0]:
                if int(pid) not in seen and int(pid) in m.mps:
                    seen.add(int(pid))
                    loop_points.append(int(pid))
        matched = {i: pid for i, pid in matches12.items()}
        search_by_projection_pose(m, kf, Scw, loop_points, matched, th=10)
        att["total_matches"] = len(matched)
        if len(matched) < MIN_TOTAL_MATCHES:
            att["status"] = f"{len(matched)} matches after projection (< 40)"
            return None
        att["status"] = "accepted"
        return {"loop_kf": kf2, "Scw": Scw, "matched": matched, "loop_points": loop_points, "sim3_inliers": att["refined_inliers"]}
    # #endregion compute_sim3

    # #region correct_loop
    def correct_loop(self, kf, found, ev):
        """LoopClosing::CorrectLoop with a fixed scale."""
        m = self.m
        t0 = time.time()
        loop_kf, Scw = found["loop_kf"], found["Scw"]
        ev["snap"] = {"before": self.centres()}
        # 1. the corrected pose of the current keyframe is Scw; every covisible neighbour keeps its pose RELATIVE to it
        connected = [kf] + [m.kfs[k] for k in kf.conn if k in m.kfs]
        T_wc_cur = inv_se3(kf.T)
        corrected = {k.id: (Scw if k is kf else (k.T @ T_wc_cur) @ Scw) for k in connected}
        before = {k.id: k.T.copy() for k in connected}
        ev["correction_m"] = float(np.linalg.norm(mc.camera_center(Scw) - mc.camera_center(kf.T)))
        # 2. points seen by these keyframes: out of the old camera, back through the corrected one (each point once)
        moved = 0
        for k in connected:
            C, old = corrected[k.id], before[k.id]
            for pid in k.mp[k.mp >= 0]:
                p = m.mps[pid]
                if getattr(p, "corrected_by", -1) == kf.id:
                    continue
                Xc = old[:3, :3] @ p.X + old[:3, 3]
                p.X = C[:3, :3].T @ (Xc - C[:3, 3])
                p.corrected_by, p.corrected_ref = kf.id, k.id
                moved += 1
            k.T = C
        for k in connected:
            for pid in k.mp[k.mp >= 0]:
                m.update_normal(m.mps[pid])
            m.update_connections(k)
        ev["points_moved"] = moved
        # 3. loop fusion: the points matched through the Sim3 replace the current keyframe's points (or are added)
        n_fused = 0
        for i, pid in found["matched"].items():
            loop_mp = m.mps.get(pid)
            if loop_mp is None:
                continue
            cur = kf.mp[i]
            if cur >= 0 and cur in m.mps:
                m.replace(m.mps[cur], loop_mp)
                n_fused += 1
            elif cur < 0:
                m.add_observation(loop_mp, kf, i)
                m.update_descriptor(loop_mp)
        # ... and the whole loop neighbourhood is projected into every corrected keyframe (SearchAndFuse)
        for k in connected:
            replace, added = fuse_pose(m, k, corrected[k.id], found["loop_points"], th=4)
            for old_pid, new_pid in replace:
                if old_pid in m.mps and new_pid in m.mps and old_pid != new_pid:
                    m.replace(m.mps[old_pid], m.mps[new_pid])
                    n_fused += 1
        ev["points_fused"] = n_fused
        # 4. new covisibility links: the ones that did not exist before and join the two sides of the loop
        loop_connections = {}
        ids = {k.id for k in connected}
        for k in connected:
            previous = set(k.conn)
            m.update_connections(k)
            loop_connections[k.id] = {j for j in k.weights if j in m.kfs} - previous - ids
        ev["new_links"] = sum(len(v) for v in loop_connections.values())
        # 5. the essential graph
        ev["snap"]["after_sim3"] = self.centres()
        ev["graph"] = self.optimize_essential_graph(loop_kf, kf, before, corrected, loop_connections)
        ev["snap"]["after_graph"] = self.centres()
        ev["time_correct_s"] = time.time() - t0
        loop_kf.loop_edges.add(kf.id)
        kf.loop_edges.add(loop_kf.id)
        self.loops.append((kf.id, loop_kf.id))
        # 6. the global bundle adjustment (here: to its end, before tracking goes on)
        if self.use_gba:
            t1 = time.time()
            ev["gba"] = self.run_global_ba()
            ev["gba"]["time_s"] = time.time() - t1
            ev["snap"]["after_gba"] = self.centres()
    # #endregion correct_loop

    def centres(self):
        return {k: mc.camera_center(kf.T) for k, kf in self.m.kfs.items()}

    # #region essential
    def optimize_essential_graph(self, loop_kf, cur, before, corrected, loop_connections):
        """Optimizer::OptimizeEssentialGraph. Vertices: all keyframes, started from their corrected pose if they have one;
        the loop keyframe is fixed. Edges (the measurement is the relative pose BEFORE the correction, so the shape of the map
        is kept): spanning tree, earlier loop edges, covisibility links of 100 points or more, and the new links of the loop
        (these use the corrected poses: they say what the loop corrected). Then every point follows its reference keyframe."""
        m = self.m
        pose = {k: kf.T.copy() for k, kf in m.kfs.items()}            # the corrected poses where there are any
        old = {k: before.get(k, pose[k]) for k in pose}
        edges, inserted = [], set()
        for i, js in loop_connections.items():
            for j in js:
                if (i != cur.id or j != loop_kf.id) and m.kfs[i].weights.get(j, 0) < MIN_EDGE_WEIGHT:
                    continue
                edges.append((i, j, pose[j] @ inv_se3(pose[i])))
                inserted.add((min(i, j), max(i, j)))
        for kf in m.kfs.values():
            i = kf.id
            if kf.parent is not None:
                edges.append((i, kf.parent.id, old[kf.parent.id] @ inv_se3(old[i])))
            for l in kf.loop_edges:
                if l < i and l in m.kfs:
                    edges.append((i, l, old[l] @ inv_se3(old[i])))
            for kn in m.covisibles_by_weight(kf, MIN_EDGE_WEIGHT):
                if kn is not kf.parent and kn.id not in kf.children and kn.id not in kf.loop_edges and kn.id < i:
                    if (min(i, kn.id), max(i, kn.id)) not in inserted:
                        edges.append((i, kn.id, old[kn.id] @ inv_se3(old[i])))
        start = {k: v.copy() for k, v in pose.items()}
        T, c0, c1, n_acc = optimize_pose_graph(start, edges, fixed=loop_kf.id, iterations=20)
        for p in m.mps.values():
            ref = p.corrected_ref if getattr(p, "corrected_by", -1) == cur.id else p.ref_kf.id
            if ref not in T:
                continue
            S, C = start[ref], T[ref]
            p.X = C[:3, :3].T @ (S[:3, :3] @ p.X + S[:3, 3] - C[:3, 3])
            m.update_normal(p)
        for k, Tk in T.items():
            m.kfs[k].T = Tk
        return {"edges": len(edges), "cost0": c0, "cost1": c1, "iterations": n_acc}
    # #endregion essential

    # #region gba
    def run_global_ba(self):
        """Optimizer::GlobalBundleAdjustemnt (all keyframes, all points, 10 iterations, no robust kernel) and the update of the map
        with its result (the original does this in a thread and merges what was added meanwhile; here nothing is added)."""
        m = self.m
        kfs = sorted(m.kfs.values(), key=lambda k: k.id)
        index = {k.id: n for n, k in enumerate(kfs)}
        pts = [p for p in m.mps.values() if any(k in index for k in p.obs)]
        ki, ji, uv, ur, w = [], [], [], [], []
        for j, p in enumerate(pts):
            for kid, idx in p.obs.items():
                if kid in index:
                    f = m.kfs[kid].f
                    ki.append(index[kid]); ji.append(j); uv.append(f.kps[idx, :2]); ur.append(f.u_right[idx])
                    w.append(1.0 / mc.SIGMA2[int(f.kps[idx, 2])])
        T = np.array([k.T for k in kfs])
        fixed = np.array([k.id == 0 for k in kfs])
        T2, X2, r0, r1 = global_ba(T, fixed, np.array([p.X for p in pts]), np.array(ki), np.array(ji), np.array(uv),
                                   np.array(ur), np.array(w), self.gba_iterations)
        for k, Tk in zip(kfs, T2):
            k.T = Tk
        for p, X in zip(pts, X2):
            p.X = X
            m.update_normal(p)
        return {"keyframes": len(kfs), "points": len(pts), "observations": len(ki), "rmse_before": r0, "rmse_after": r1}
    # #endregion gba
