"""Posts 07 to 10: extract ORB features and stereo depth of many frames once, and keep them on disk.

Extraction in Python takes about 2 seconds a frame, and the next four posts reuse the same features, so we
compute them once, in parallel.

Run:  python3 cache_features.py <sequence>/mav0 <EuRoC.yaml> <cache_dir> [step] [workers]
      step = take every step-th frame (default 2: 10 frames per second)
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for post in ("post04", "post05", "post00b"):
    sys.path.insert(0, str(HERE.parent / post))
import orb_common as orb
import stereo_common as sc
import euroc


def process(args):
    mav0, settings, cache, stamp = args
    out = Path(cache) / f"{stamp}.npz"
    if out.exists():
        return stamp
    left = orb.extract(orb.load_rectified(mav0, str(stamp), settings, "LEFT"))
    right = orb.extract(orb.load_rectified(mav0, str(stamp), settings, "RIGHT"))
    u_right, depth, _, _ = sc.compute_stereo_matches(left, right)
    tmp = out.with_name(f"{stamp}.tmp.npz")                     # write, then rename: a reader never sees half a file
    np.savez_compressed(tmp, kps=left[1].astype(np.float32), desc=left[2], u_right=u_right.astype(np.float32),
                        depth=depth.astype(np.float32))
    tmp.replace(out)
    return stamp


# #region load
def load_frame(cache, stamp):
    """Cached features of one frame: keypoints (x, y, octave, angle, response), descriptors, u_right, depth."""
    z = np.load(Path(cache) / f"{stamp}.npz")
    return z["kps"].astype(np.float64), z["desc"], z["u_right"].astype(np.float64), z["depth"].astype(np.float64)
# #endregion load


if __name__ == "__main__":
    mav0, settings, cache = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 10
    cache.mkdir(parents=True, exist_ok=True)
    stamps = euroc.read_cam_csv(mav0 / "cam0" / "data.csv")[::step]
    with Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(process, [(mav0, settings, cache, int(s)) for s in stamps], chunksize=4)):
            if i % 100 == 0:
                print(f"{i} / {len(stamps)}", flush=True)
    np.save(cache / "stamps.npy", stamps)
    print("done", len(stamps), "frames")
