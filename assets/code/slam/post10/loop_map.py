"""Post 10: the map of post 08 with what loop closing needs and the Python mapper left out: the full covisibility weights, the
spanning tree, the loop edges and the bag of words of every keyframe.

  * `weights`   KeyFrame::mConnectedKeyFrameWeights: EVERY keyframe that shares at least one point, with the count.
                `conn` (post 08) is the ordered list the original calls "covisible": the ones with 15 shared points or more.
                `GetConnectedKeyFrames()` (candidate exclusion, the candidate's group) is `weights`, not `conn`.
  * `parent`    the spanning tree: the best covisible keyframe at the time of the first UpdateConnections; `SetBadFlag`
                hands the children of a removed keyframe to another keyframe (tree repair, as in KeyFrame::SetBadFlag).
  * `loop_edges` keyframes that got a loop edge are never culled (AddLoopEdge sets mbNotErase).
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for post in ("post08", "post07", "post00b", "post01b"):
    sys.path.insert(0, str(HERE.parent / post))
from mapper import Map


class LoopMap(Map):
    def add_keyframe(self, stamp, feat, T):
        kf = super().add_keyframe(stamp, feat, T)
        kf.weights, kf.parent, kf.children, kf.loop_edges, kf.first_connection = {}, None, set(), set(), True
        return kf

    # --- covisibility ----------------------------------------------------------------------------------------------
    # #region connections
    def update_connections(self, kf):
        """KeyFrame::UpdateConnections: count the points shared with every other keyframe; keep the whole count in `weights`,
        the links with 15 points or more (or the best one) in `conn`, tell the other side; the first time, the strongest
        neighbour becomes the parent in the spanning tree."""
        count = Counter()
        for pid in kf.mp[kf.mp >= 0]:
            for kid in self.mps[pid].obs:
                if kid != kf.id and kid in self.kfs:
                    count[kid] += 1
        if not count:
            return
        best_id = max(count, key=lambda k: (count[k], -k))
        kf.weights = dict(count)
        kf.conn = {k: n for k, n in count.items() if n >= 15} or {best_id: count[best_id]}
        for k, n in kf.conn.items():
            self.kfs[k].conn[kf.id] = n
            self.kfs[k].weights[kf.id] = n
        if kf.first_connection and kf.id != 0:
            kf.parent = self.kfs[max(kf.conn, key=lambda k: (kf.conn[k], -k))]
            kf.parent.children.add(kf.id)
            kf.first_connection = False
    # #endregion connections

    def best_covisible(self, kf, n):
        return [self.kfs[k] for k, _ in sorted(kf.conn.items(), key=lambda kv: -kv[1]) if k in self.kfs][:n]

    def covisibles_by_weight(self, kf, w):
        return [self.kfs[k] for k, n in sorted(kf.conn.items(), key=lambda kv: -kv[1]) if n >= w and k in self.kfs]

    # --- removing a keyframe ---------------------------------------------------------------------------------------
    # #region set_bad
    def set_bad_keyframe(self, kf):
        """KeyFrame::SetBadFlag with the spanning-tree repair: the children of `kf` look, one by one, for the strongest
        covisible link to a keyframe that is already in the tree (the parent of `kf` to begin with); a child with no such
        link goes to the parent of `kf`. A keyframe with a loop edge is not removed."""
        if kf.loop_edges or kf.id == 0:
            return
        parent = kf.parent
        candidates, children = {parent.id}, {c for c in kf.children if c in self.kfs}
        while children:
            best, best_w = None, -1
            for cid in children:
                child = self.kfs[cid]
                for nb in child.conn:
                    if nb in candidates and child.weights.get(nb, child.conn[nb]) > best_w:
                        best, best_w = (cid, nb), child.weights.get(nb, child.conn[nb])
            if best is None:
                break
            self._reparent(self.kfs[best[0]], self.kfs[best[1]])
            candidates.add(best[0])
            children.discard(best[0])
        for cid in children:
            self._reparent(self.kfs[cid], parent)
        parent.children.discard(kf.id)
        for other in self.kfs.values():                          # no stale link to a removed keyframe (see the post)
            other.conn.pop(kf.id, None)
            other.weights.pop(kf.id, None)
        super().set_bad_keyframe(kf)

    def _reparent(self, child, parent):
        if child.parent is not None:
            child.parent.children.discard(child.id)
        child.parent = parent
        parent.children.add(child.id)
    # #endregion set_bad

    def tree_is_connected(self):
        """Every live keyframe reaches keyframe 0 through its parents."""
        for kf in self.kfs.values():
            seen = set()
            while kf.parent is not None and kf.id not in seen:
                seen.add(kf.id)
                kf = kf.parent
            if kf.id != 0:
                return False
        return True
