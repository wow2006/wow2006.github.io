"""Post 09: relocalize frames of V1_01_easy against the keyframes of the past, and check the pose with ground truth.

Run:  python3 reloc_demo.py <test_cache> <test sequence>/mav0 <EuRoC.yaml> <vocab.pkl> [output_dir]
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
for post in ("post07", "post00b"):
    sys.path.insert(0, str(HERE.parent / post))
import bow
import euroc
import reloc_common as rc
from cache_features import load_frame
from seq_gt import GroundTruth, pose_error

TEST, MAV0, SETTINGS, VOCAB = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
OUT = Path(sys.argv[5] if len(sys.argv) > 5 else ".")
vocab = pickle.load(open(VOCAB, "rb"))
gt = GroundTruth(MAV0, SETTINGS)
stamps = np.load(TEST / "stamps.npy")
stamps = stamps[euroc.associate(stamps, gt.t, 3_000_000)[0]]                  # frames that have a ground truth
frames = [load_frame(TEST, int(s)) for s in stamps]
db = np.array([bow.bow_vector(vocab, f[1]) for f in frames])
n = len(frames)
pos = np.array([gt.pose(int(s))[:3, 3] for s in stamps])

# #region lost
GAP = 100                  # the tracker was lost at frame q; the map holds the frames up to q - GAP (10 s earlier)
TOP_K = 5
results = []
t0 = time.time()
for q in range(300, n, 5):                                                   # every 5th frame is a "lost" frame
    past = np.arange(0, q - GAP)                                             # keyframes of the map
    s = bow.scores(db[past], db[q])
    candidates = past[np.argsort(-s)[:TOP_K]]                                # the 5 best BoW scores
    truth_near = past[np.linalg.norm(pos[past] - pos[q], axis=1) < 0.5]      # keyframes that really are close
    found, tries = None, 0
    for c in candidates:
        tries += 1
        r = rc.relocalize_against(frames[q], frames[c])
        if r is not None:
            found = (c, *r)
            break
    if found is None:
        results.append((q, len(truth_near) > 0, False, np.nan, np.nan, tries, 0, 0))
        continue
    c, T, n_match, n_in = found
    # T maps candidate camera -> query camera; the ground truth gives the same thing.
    err_t, err_r = pose_error(T, gt.relative(int(stamps[q]), int(stamps[c])))
    results.append((q, len(truth_near) > 0, True, err_t, err_r, tries, n_match, n_in))
# #endregion lost
r = np.array(results, dtype=float)
has_map = r[:, 1] == 1
found = r[:, 2] == 1
good = found & (r[:, 3] < 0.10) & (r[:, 4] < 5.0)
print(f"{len(r)} lost frames tried, {time.time() - t0:.0f} s ({1000 * (time.time() - t0) / len(r):.0f} ms each, Python)")
print(f"  frames with a keyframe of the map within 0.5 m: {has_map.sum()}")
print(f"  relocalized (a candidate gave >= 30 PnP inliers): {found.sum()} of {len(r)}")
print(f"    of those, pose within 10 cm and 5 degrees of ground truth: {good.sum()} ({100 * good.sum() / max(found.sum(), 1):.0f} %)")
print(f"    wrong poses (a confident failure): {(found & ~good).sum()}")
print(f"  among the {has_map.sum()} frames with a keyframe nearby: relocalized {(found & has_map).sum()}, "
      f"correct {(good & has_map).sum()} ({100 * (good & has_map).sum() / has_map.sum():.0f} %)")
print(f"  frames with NO keyframe nearby: relocalized {(found & ~has_map).sum()} of {(~has_map).sum()}")
if good.any():
    print(f"  error of the correct ones: translation median {1000 * np.median(r[good, 3]):.0f} mm, "
          f"rotation median {np.median(r[good, 4]):.2f} deg; inliers median {np.median(r[good, 7]):.0f}, "
          f"candidates tried median {np.median(r[good, 5]):.0f}")
