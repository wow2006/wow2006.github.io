"""Post 10: the frame-to-frame tracker of post 06 chained over a whole sequence. It drifts; that is the problem loop
closing solves.

Run:  python3 vo_chain.py <test_cache> <test sequence>/mav0 <EuRoC.yaml> <chain.npz>
      (test_cache: V1_01_easy, every 2nd frame = 10 frames per second)
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for post in ("post07", "post08", "post06", "post00b"):
    sys.path.insert(0, str(HERE.parent / post))
import track_common as tc
import euroc
from cache_features import load_frame
from seq_gt import GroundTruth


class CachedFrame(tc.Frame):
    """A frame whose features come from the cache instead of from the images."""

    def __init__(self, cache, stamp):
        self.kps, self.desc, self.u_right, self.depth = load_frame(cache, stamp)


# #region chain
def run_chain(cache, stamps):
    """Track every frame against the previous one. Returns world -> camera poses (the world is the first camera),
    the number of inliers per frame, and the frames where the tracker gave up (too few inliers)."""
    prev = CachedFrame(cache, int(stamps[0]))
    poses, rel = [np.eye(4)], np.eye(4)
    inliers, failed = [0], []
    for i in range(1, len(stamps)):
        cur = CachedFrame(cache, int(stamps[i]))
        # The very first step has no velocity yet: start from the identity and search a window 4 times wider (as in post 06).
        T, n_match, n_in = tc.track_step(prev, cur, rel, radius=28.0 if i == 1 else 7.0)
        if n_in < 15:                                           # lost: keep the motion model and flag it
            failed.append(i)
            T = rel
        rel = T                                                 # constant velocity for the next frame
        poses.append(T @ poses[-1])
        inliers.append(n_in)
        prev = cur
    return poses, np.array(inliers), failed
# #endregion chain


if __name__ == "__main__":
    cache, mav0, settings, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    gt = GroundTruth(mav0, settings)
    stamps = np.load(cache / "stamps.npy")
    stamps = stamps[euroc.associate(stamps, gt.t, 3_000_000)[0]]
    t0 = time.time()
    poses, inliers, failed = run_chain(cache, stamps)
    print(f"{len(stamps)} frames, {time.time() - t0:.0f} s; inliers median {np.median(inliers[1:]):.0f}, "
          f"min {inliers[1:].min()}; frames that failed: {failed}")
    np.savez(out, stamps=stamps, poses=np.array(poses), inliers=inliers)
    # camera centres in the first camera's frame, against the ground truth in the same frame
    est = np.array([-(T[:3, :3].T @ T[:3, 3]) for T in poses])
    true = np.array([np.linalg.inv(gt.relative(int(s), int(stamps[0])))[:3, 3] for s in stamps])
    ate_se3 = euroc.ate(est, true)[0]
    print(f"ATE RMSE of the chain (SE(3)-aligned): {ate_se3:.3f} m; track length {np.linalg.norm(np.diff(true, axis=0), axis=1).sum():.1f} m")
