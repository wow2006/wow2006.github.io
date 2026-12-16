"""Post 00b: relative pose error (RPE) of the same fake estimate as ate_demo.py.

RPE compares motions over a fixed window (here 20 frames = 1 s), not positions, so it needs no
alignment and measures drift per window.
Run:  python3 rpe_demo.py <sequence folder>
"""
import sys

import numpy as np

from ate_demo import ground_truth_at_frames, load, make_estimate, positions, to_body
from euroc import exp_so3, inv_pose, make_pose, rmse

DELTA = 20                      # frames per window: 20 frames at 20 Hz = 1 s


# #region rpe
def rpe(estimate, reference, delta=DELTA):
    """Translation part of (Q_i^-1 Q_j)^-1 (P_i^-1 P_j) for the pairs (0, delta), (delta, 2 delta), ..."""
    ids = np.arange(0, len(estimate), delta)
    errors = []
    for i, j in zip(ids[:-1], ids[1:]):
        est_motion = inv_pose(estimate[i]) @ estimate[j]       # how far the estimate moved in the window
        ref_motion = inv_pose(reference[i]) @ reference[j]     # how far the truth moved in the window
        errors.append(np.linalg.norm((inv_pose(ref_motion) @ est_motion)[:3, 3]))
    return np.array(errors)
# #endregion rpe


def main():
    cam_ns, gt_ns, gt_xyz, gt_q, T_BS = load(sys.argv[1])
    _, _, G = ground_truth_at_frames(cam_ns, gt_ns, gt_xyz, gt_q)
    perfect, noisy = make_estimate(G, T_BS)

    window = np.linalg.norm(positions(G)[DELTA::DELTA] - positions(G)[:-DELTA:DELTA], axis=1)
    print(f"{len(window)} windows of {DELTA} frames; start to end of a window: {window.mean():.3f} m on average")
    for label, E in (("perfect", perfect), ("drifting", noisy)):
        right = rpe(to_body(E, T_BS), G)
        wrong = rpe(E, G)                                     # camera motion compared with body motion
        print(f"{label:8s} estimate: RPE RMSE {rmse(right):.4f} m per {DELTA} frames"
              f" ({100 * rmse(right) / window.mean():.2f} % of the distance) | T_BS forgotten: {rmse(wrong):.4f} m")

    # No alignment needed: move the whole estimate by any rigid transform, the RPE stays the same.
    shift = make_pose(exp_so3(np.array([0.3, -1.2, 2.0])), np.array([5.0, -3.0, 1.0]))
    moved = [shift @ b for b in to_body(noisy, T_BS)]
    diff = np.abs(rpe(moved, G) - rpe(to_body(noisy, T_BS), G)).max()
    print(f"RPE change after moving the whole estimate by a rigid transform: {diff:.1e} m")


if __name__ == "__main__":
    main()
