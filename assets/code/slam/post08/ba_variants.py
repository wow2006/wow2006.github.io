"""Post 08: what does local bundle adjustment buy, against ground truth? And why are the points optimized too?

We run the whole mapper (all stages) on a stretch of V1_01_easy. Every time local BA is called, we solve the same problem
three ways and measure how far the camera centres of the free keyframes are from the ground truth:

  start       the poses the tracker gave (what the map has before BA)
  poses only  the same BA with the points held fixed (this is what motion-only BA does, for several keyframes at once)
  joint       poses and points together (ORB-SLAM2's local BA)

Run:  python3 ba_variants.py <cache> <sequence>/mav0 <EuRoC.yaml> <first frame> <n frames> <output_dir> [save keyframe id]
The problem of the last keyframe <= `save keyframe id` is saved to <output_dir>/ba_problem.npz for figures.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "post07"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "post00b"))

import mapping_common as mc
from cache_features import load_frame
from mapper import Features
from run_mapper import MODES
from seq_gt import GroundTruth
from tracker import Tracker
import euroc

cache, mav0, settings = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
first, count, out = int(sys.argv[4]), int(sys.argv[5]), Path(sys.argv[6])
save_id = int(sys.argv[7]) if len(sys.argv) > 7 else 40
out.mkdir(parents=True, exist_ok=True)
stamps = np.load(cache / "stamps.npy")[first:first + count]
gt = GroundTruth(mav0, settings)
gt0 = gt.pose(int(stamps[0]))
rows, saved = [], {}


# #region relative_error
def free_keyframe_error(T, fixed, stamp_list):
    """Error [mm] of the camera centres of the FREE keyframes of a local problem. The estimate is first aligned (Horn, SE(3))
    to the ground truth with the FIXED keyframes only, which do not change in any variant, so the three variants are
    measured against the same yardstick. (The camera of the first frame is the world, so the ground truth is expressed
    in that frame too.)"""
    est = np.array([-(t[:3, :3].T @ t[:3, 3]) for t in T])
    true = np.array([(np.linalg.inv(gt0) @ gt.pose(s))[:3, 3] for s in stamp_list])
    s, R, t = euroc.umeyama(est[fixed], true[fixed])
    err = np.linalg.norm(est[~fixed] @ R.T + t - true[~fixed], axis=1)
    return 1000 * float(np.sqrt(np.mean(err ** 2)))
# #endregion relative_error


def probe(m, kf, pb, joint):
    ki, ji, uv, ur, w = pb["obs"]
    stamp_list, ids = [k.stamp for k in pb["kfs"]], np.array([k.id for k in pb["kfs"]])
    T_joint, X_joint, out_joint = joint
    T_po, X_po, out_po, r0, r_po = mc.local_ba(pb["T"], pb["fixed"], pb["X"], ki, ji, uv, ur, w, points_free=False)
    _, _, _, _, r_joint = mc.local_ba(pb["T"], pb["fixed"], pb["X"], ki, ji, uv, ur, w)
    row = {"kf": kf.id, "keyframes": len(pb["kfs"]), "points": len(pb["pts"]), "observations": len(ki),
           "reproj start": r0, "reproj poses only": r_po, "reproj joint": r_joint,
           "start": free_keyframe_error(pb["T"], pb["fixed"], stamp_list), "poses only": free_keyframe_error(T_po, pb["fixed"], stamp_list),
           "joint": free_keyframe_error(T_joint, pb["fixed"], stamp_list)}
    centre = lambda T: np.array([-(t[:3, :3].T @ t[:3, 3]) for t in T])
    free = ~pb["fixed"]
    row["pose shift joint"] = 1000 * float(np.median(np.linalg.norm(centre(T_joint)[free] - centre(pb["T"])[free], axis=1)))
    row["pose shift poses only"] = 1000 * float(np.median(np.linalg.norm(centre(T_po)[free] - centre(pb["T"])[free], axis=1)))
    row["point shift joint"] = 1000 * float(np.median(np.linalg.norm(X_joint - pb["X"], axis=1)))
    row["points moved more than 1 cm"] = float(np.mean(np.linalg.norm(X_joint - pb["X"], axis=1) > 0.01))
    rows.append(row)
    if kf.id <= save_id:
        saved.update(T=pb["T"], fixed=pb["fixed"], X=pb["X"], ki=ki, ji=ji, uv=uv, ur=ur, w=w, n_local=pb["n_local"])


tr = Tracker(MODES["full"])
tr.m.probe = probe
for s in stamps:
    tr.step(int(s), Features(*load_frame(cache, int(s))))

(out / "ba_variants.json").write_text(json.dumps(rows, default=float), encoding="utf-8")
np.savez(out / "ba_problem.npz", **saved)
print(f"{len(rows)} local BA calls (keyframes in the problem: median {np.median([r['keyframes'] for r in rows]):.0f}, "
      f"points {np.median([r['points'] for r in rows]):.0f}, observations {np.median([r['observations'] for r in rows]):.0f})")
for key in ("start", "poses only", "joint"):
    t = np.array([row[key] for row in rows])
    p = np.array([row["reproj " + key] for row in rows])
    print(f"{key:>10}: error of the free keyframes, median {np.median(t):.1f} mm (mean {t.mean():.1f}); reprojection RMSE median {np.median(p):.2f} px")
for key in ("pose shift poses only", "pose shift joint", "point shift joint", "points moved more than 1 cm"):
    v = np.array([row[key] for row in rows])
    print(f"{key}: median over the calls {np.median(v):.2f}, 95th percentile {np.percentile(v, 95):.2f}")
better = np.mean([row["joint"] < row["poses only"] for row in rows])
better0 = np.mean([row["joint"] < row["start"] for row in rows])
print(f"joint BA has a smaller translation error than poses-only BA in {100 * better:.0f} % of the calls, than the start in {100 * better0:.0f} %")
