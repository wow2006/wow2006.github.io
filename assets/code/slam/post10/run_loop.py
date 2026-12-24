"""Post 10: the tracker and mapper of post 08 with loop closing, run on a cached EuRoC sequence and compared with the ground truth.

Run:  python3 run_loop.py <cache> <sequence>/mav0 <EuRoC.yaml> <ORBvoc.txt> <ORBvoc.npz> <first> <count> <loop|noloop|nogba> <seed> <out.pkl>
      cache: the feature cache of post 07 (cache_features.py); loop = with loop closing, noloop = the same run without it
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for post in ("post09", "post08", "post07", "post00b", "post01b"):
    sys.path.insert(0, str(HERE.parent / post))
import bow
import euroc
import mapping_common as mc
from cache_features import load_frame
from loop_closing import LoopCloser
from loop_map import LoopMap
from mapper import Features
from run_mapper import MODES
from seq_gt import GroundTruth
from tracker import Tracker


# #region tracker
class LoopTracker(Tracker):
    """The tracker of post 08 on a map with a spanning tree; every new keyframe goes to the loop closer after local mapping.
    When a loop is closed the tracker takes the corrected pose and points of that keyframe as its last frame (the velocity
    is relative and stays valid)."""

    def __init__(self, flags, vocab, use_loop=True, seed=0, use_global_ba=True):
        super().__init__(flags)
        self.m = LoopMap()
        self.closer = LoopCloser(self.m, vocab, seed, use_global_ba=use_global_ba) if use_loop else None
        self.events, self.kf_stamp = [], {}

    def initialize(self, stamp, feat):
        super().initialize(stamp, feat)
        self.kf_stamp[0] = stamp
        if self.closer:
            self.closer.add(self.m.kfs[0])

    def create_keyframe(self, stamp, feat, T, matches):
        super().create_keyframe(stamp, feat, T, matches)
        kf = self.m.kfs[self.m._kf_id - 1]
        self.kf_stamp[kf.id] = stamp
        if self.closer:
            ev = self.closer.process(kf)
            self.events.append(ev)
            if ev["loop"]:
                self.last_T = kf.T
                self.prev_ids = [int(p) for p in kf.mp[kf.mp >= 0]]
# #endregion tracker


def main():
    cache, mav0, settings, voc_txt, voc_npz = (Path(a) for a in sys.argv[1:6])
    first, count, mode, seed, out = int(sys.argv[6]), int(sys.argv[7]), sys.argv[8], int(sys.argv[9]), Path(sys.argv[10])
    stamps = np.load(cache / "stamps.npy")[first:first + count]
    gt = GroundTruth(mav0, settings)
    gt0 = gt.pose(int(stamps[0]))
    vocab = bow.load_orbvoc(voc_txt, voc_npz)
    tr = LoopTracker(MODES["full"], vocab, use_loop=(mode != "noloop"), seed=seed, use_global_ba=(mode != "nogba"))
    t0 = time.time()
    n_loops = 0
    for i, s in enumerate(stamps):
        tr.step(int(s), Features(*load_frame(cache, int(s))))
        if tr.closer and len(tr.closer.loops) > n_loops:
            n_loops = len(tr.closer.loops)
            ev = [e for e in tr.events if e["loop"]][-1]
            print(f"frame {i}: LOOP kf {ev['kf']} -> {tr.closer.loops[-1][1]}  sim3 inliers {ev['attempts'][-1].get('refined_inliers')}  "
                  f"moved {ev.get('correction_m', 0):.3f} m  graph {ev['graph']}  gba {ev.get('gba')}", flush=True)
        if i % 100 == 0:
            print(f"{mode}: frame {i}/{len(stamps)}  keyframes {len(tr.m.kfs)}  points {len(tr.m.mps)}  lost {tr.lost}  {time.time() - t0:.0f} s", flush=True)

    def true_center(stamp):
        return (np.linalg.inv(gt0) @ gt.pose(int(stamp)))[:3, 3]

    kfs = sorted(tr.m.kfs.values(), key=lambda k: k.id)
    kf_est = np.array([k.center for k in kfs])
    kf_ref = np.array([true_center(k.stamp) for k in kfs])
    online = np.array([mc.camera_center(f[1]) for f in tr.frames])
    online_ref = np.array([true_center(f[0]) for f in tr.frames])
    e_kf = euroc.ate(kf_est, kf_ref, "se3")[0]
    e_on = euroc.ate(online, online_ref, "se3")[0]
    result = {
        "mode": mode, "first": first, "frames": len(stamps), "wall_s": time.time() - t0, "lost_frames": tr.lost,
        "keyframes_final": len(kfs), "points_final": len(tr.m.mps), "keyframes_created": len(tr.kf_log),
        "ate_keyframes_mm": 1000 * euroc.rmse(e_kf), "ate_online_mm": 1000 * euroc.rmse(e_on),
        "kf_ids": [k.id for k in kfs], "kf_est": kf_est, "kf_ref": kf_ref, "kf_err": e_kf, "online": online, "online_ref": online_ref,
        "events": tr.events, "loops": tr.closer.loops if tr.closer else [], "kf_stamp": tr.kf_stamp,
        "tree_connected": tr.m.tree_is_connected(),
        "truth_centres": {k: true_center(s) for k, s in tr.kf_stamp.items()},
    }
    pickle.dump(result, open(out, "wb"))
    print(f"{mode}: ATE keyframes {result['ate_keyframes_mm']:.1f} mm, online {result['ate_online_mm']:.1f} mm; "
          f"{len(kfs)} keyframes, {len(tr.m.mps)} points, lost {tr.lost}, loops {result['loops']}, tree connected {result['tree_connected']}, "
          f"{result['wall_s']:.0f} s")


if __name__ == "__main__":
    main()
