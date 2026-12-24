"""Post 08: run the small local mapper on a stretch of V1_01_easy and compare it with ground truth.

Run:  python3 run_mapper.py <cache> <sequence>/mav0 <EuRoC.yaml> <first frame> <n frames> <mode> <output_dir>
      cache: the feature cache of post 07 (V1_01_easy, every 2nd frame = 10 frames per second)
      mode:  one of MODES below (the stages of local mapping that are switched on)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "post07"))
import mapping_common as mc
import euroc
from cache_features import load_frame
from mapper import Features
from seq_gt import GroundTruth
from tracker import Tracker

# #region modes
MODES = {
    "tracking": {},                                                      # keyframes and stereo points only
    "ba": {"ba": True},
    "ba-poses-only": {"ba": "poses"},                                    # local BA with the points held fixed
    "cull": {"cull": True},
    "triangulate": {"triangulate": True},
    "full": {"cull": True, "triangulate": True, "fuse": True, "ba": True, "cull_kf": True},
    "full-no-ba": {"cull": True, "triangulate": True, "fuse": True, "cull_kf": True},
    "full-orientation": {"cull": True, "triangulate": True, "fuse": True, "ba": True, "cull_kf": True, "orientation": True},
    "full-no-cull": {"triangulate": True, "fuse": True, "ba": True, "cull_kf": True},
}
# #endregion modes


def ate_rmse(est_xyz, ref_xyz):
    errors = euroc.ate(est_xyz, ref_xyz, "se3")[0]
    return euroc.rmse(errors), errors


def main():
    cache, mav0, settings = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    first, count, mode, out = int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], Path(sys.argv[7])
    out.mkdir(parents=True, exist_ok=True)
    stamps = np.load(cache / "stamps.npy")[first:first + count]
    gt = GroundTruth(mav0, settings)
    gt0 = gt.pose(int(stamps[0]))                                         # estimate world = camera of frame `first`

    tr = Tracker(MODES[mode])
    t0 = time.time()
    for i, s in enumerate(stamps):
        tr.step(int(s), Features(*load_frame(cache, int(s))))
        if i % 50 == 0:
            print(f"{mode}: frame {i}/{len(stamps)}  keyframes {len(tr.m.kfs)}  points {len(tr.m.mps)}  {time.time() - t0:.0f} s", flush=True)
    wall = time.time() - t0

    # --- ground truth: camera centres in the same world (the camera of the first frame) --------------------------------
    def true_center(stamp):
        return (np.linalg.inv(gt0) @ gt.pose(stamp))[:3, 3]

    est = np.array([mc.camera_center(T) for _, T, *_ in tr.frames])
    ref = np.array([true_center(s) for s, *_ in tr.frames])
    rmse_online, err_online = ate_rmse(est, ref)
    kfs = sorted(tr.m.kfs.values(), key=lambda k: k.id)
    kf_est = np.array([k.center for k in kfs])
    kf_ref = np.array([true_center(k.stamp) for k in kfs])
    rmse_kf, err_kf = ate_rmse(kf_est, kf_ref)
    path = float(np.linalg.norm(np.diff(ref, axis=0), axis=1).sum())

    result = {
        "mode": mode, "first": first, "frames": len(stamps), "wall_s": wall, "path_m": path,
        "ate_online_mm": 1000 * rmse_online, "ate_keyframes_mm": 1000 * rmse_kf,
        "keyframes_final": len(kfs), "points_final": len(tr.m.mps), "lost_frames": tr.lost,
        "keyframes_created": len(tr.kf_log),
        "inliers_median": float(np.median([f[3] for f in tr.frames[1:]])),
        "kf_log": tr.kf_log,
    }
    (out / f"{mode}_{first}.json").write_text(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    np.savez(out / f"{mode}_{first}.npz", est=est, ref=ref, err_online=err_online, kf_est=kf_est, kf_ref=kf_ref, err_kf=err_kf,
             stamps=np.array([f[0] for f in tr.frames]), is_kf=np.array([f[4] for f in tr.frames]),
             points=np.array([p.X for p in tr.m.mps.values()]))
    print(json.dumps({k: v for k, v in result.items() if k != "kf_log"}, indent=1))


if __name__ == "__main__":
    main()
