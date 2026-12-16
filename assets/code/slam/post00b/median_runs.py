"""Post 00b: why we report the median of 5 runs.

Five "runs" of the same fake estimate that differ only in their random noise (a stand-in for the
run-to-run differences of a multi-threaded SLAM system). Same data, five different ATEs.
Run:  python3 median_runs.py <sequence folder>
"""
import sys

import numpy as np

from ate_demo import ground_truth_at_frames, load, make_estimate, positions, to_body
from euroc import ate, rmse

cam_ns, gt_ns, gt_xyz, gt_q, T_BS = load(sys.argv[1])
_, _, G = ground_truth_at_frames(cam_ns, gt_ns, gt_xyz, gt_q)

# #region runs
results = []
for run, seed in enumerate((1, 2, 3, 4, 5), start=1):
    _, noisy = make_estimate(G, T_BS, seed=seed)
    errors, *_ = ate(positions(to_body(noisy, T_BS)), positions(G), align="se3")
    results.append(rmse(errors))
    print(f"run {run} (seed {seed}): ATE RMSE {results[-1]:.4f} m")
results = np.array(results)
print(f"median {np.median(results):.4f} m, mean {results.mean():.4f} m, "
      f"min {results.min():.4f} m, max {results.max():.4f} m, max / min = {results.max() / results.min():.2f}")
# #endregion runs
