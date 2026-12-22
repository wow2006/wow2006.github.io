"""Post 06: track N consecutive EuRoC frames and compare every step with ground truth.

Run:  python3 track_demo.py <sequence>/mav0 <first timestamp> <EuRoC.yaml> [N] [output_dir]
"""
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import track_common as tc
import orb_common as orb
import euroc
from lie import inverse_T

MAV0, FIRST, SETTINGS = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 60
OUT = Path(sys.argv[5] if len(sys.argv) > 5 else ".")

stamps = euroc.read_cam_csv(MAV0 / "cam0" / "data.csv")
first = int(np.flatnonzero(stamps == FIRST)[0])
stamps = stamps[first:first + N + 1]
gt_t, gt_p, gt_q = euroc.read_groundtruth(MAV0 / "state_groundtruth_estimate0" / "data.csv")
T_BS = euroc.read_t_bs(MAV0 / "cam0" / "sensor.yaml")
import cv2
fs = cv2.FileStorage(str(SETTINGS), cv2.FILE_STORAGE_READ)
R_rect = fs.getNode("LEFT.R").mat()
fs.release()
Rr = np.eye(4)
Rr[:3, :3] = R_rect


# #region gt
def gt_pose(stamp):
    """Camera pose in the world frame (4 x 4), in the RECTIFIED left camera frame, from the ground truth."""
    k = int(euroc.associate(np.array([stamp]), gt_t, 3_000_000)[1][0])       # the ground-truth sample at that time
    T_WB = euroc.make_pose(euroc.quat_to_rot(*gt_q[k]), gt_p[k])
    T_W_cam0 = T_WB @ T_BS                          # post 00b: the camera pose needs T_BS
    return T_W_cam0 @ np.linalg.inv(Rr)             # rectified camera frame = raw cam0 frame rotated by LEFT.R
# #endregion gt


def step_error(T_est, k):
    """Translation [mm] and rotation [deg] error of the estimated step (frame k -> k+1) against ground truth."""
    T_true = np.linalg.inv(gt_pose(stamps[k + 1])) @ gt_pose(stamps[k])
    E = np.linalg.inv(T_true) @ T_est
    angle = np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1)))
    return 1000 * np.linalg.norm(E[:3, 3]), angle, 1000 * np.linalg.norm(T_true[:3, 3])


t0 = time.time()
frames = [tc.Frame(orb.load_rectified(MAV0, str(s), SETTINGS, "LEFT"), orb.load_rectified(MAV0, str(s), SETTINGS, "RIGHT"))
          for s in stamps]
print(f"{len(frames)} frames, features and stereo depth: {time.time() - t0:.0f} s")
print(f"left keypoints with a depth per frame: median {np.median([np.sum(~np.isnan(f.depth)) for f in frames]):.0f}")

# #region variants
# Step 0 has no velocity yet: every variant starts it from the last pose with a 4 times wider window (28 px).
bootstrap = tc.track_step(frames[0], frames[1], np.eye(4), robust=True, radius=4 * 7.0)
variants = {
    "A  motion model + robust BA": dict(model=True, robust=True),
    "B  no motion model (28 px window)": dict(model=False, robust=True),
    "C  motion model, no outlier rejection": dict(model=True, robust=False),
}
results = {}
for name, opt in variants.items():
    T, n_match, n_in = bootstrap
    V = T                                              # velocity: the last step, applied again as the next guess
    est, rows = [T], [(*step_error(T, 0), n_match, n_in)]
    for k in range(1, N):
        if opt["model"]:
            T, n_match, n_in = tc.track_step(frames[k], frames[k + 1], V, robust=opt["robust"])
        else:
            T, n_match, n_in = tc.track_step(frames[k], frames[k + 1], np.eye(4), robust=True, radius=4 * 7.0)
        V = T
        est.append(T)
        rows.append((*step_error(T, k), n_match, n_in))
    results[name] = (est, np.array(rows))
# #endregion variants

print("\nper-step error against ground truth (translation mm / rotation deg), "
      f"true step length: median {np.median(results[next(iter(results))][1][:, 2]):.0f} mm")
for name, (est, r) in results.items():
    print(f"  {name:40s} translation median {np.median(r[:, 0]):5.1f} mm, 95th pct {np.percentile(r[:, 0], 95):6.1f} mm; "
          f"rotation median {np.median(r[:, 1]):.3f} deg, 95th pct {np.percentile(r[:, 1], 95):.3f} deg")
A = results["A  motion model + robust BA"][1]
print(f"\nvariant A: matches per frame median {np.median(A[:, 3]):.0f}, inliers median {np.median(A[:, 4]):.0f} "
      f"({100 * np.median(A[:, 4] / A[:, 3]):.0f} % of the matches)")

# Trajectory: chain the steps and compare the camera positions with the ground truth (SE3 alignment, as in post 00b).
for name in ("A  motion model + robust BA", "C  motion model, no outlier rejection"):
    pose = np.eye(4)
    xyz = [pose[:3, 3].copy()]
    for T in results[name][0]:
        pose = pose @ np.linalg.inv(T)               # camera k+1 -> world(camera 0)
        xyz.append(pose[:3, 3].copy())
    ref = np.array([gt_pose(s)[:3, 3] for s in stamps])
    err = euroc.ate(np.array(xyz), ref, "se3")[0]
    print(f"{name:40s} chained over {N} steps, ATE rmse {1000 * euroc.rmse(err):.1f} mm "
          f"(path length {1000 * np.sum(np.linalg.norm(np.diff(ref, axis=0), axis=1)):.0f} mm)")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for name, (_, r) in results.items():
    ax[0].plot(r[:, 0], label=name)
    ax[1].plot(r[:, 1], label=name)
ax[0].set_ylabel("translation error [mm]"); ax[1].set_ylabel("rotation error [deg]")
for a in ax:
    a.set_xlabel("step")
ax[0].set_yscale("log"); ax[1].set_yscale("log")
ax[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "step_errors.png", dpi=130)
