"""Post 07: train a vocabulary on other sequences, then recognise places in V1_01_easy with the BoW score.

Run:  python3 place_recognition.py <test_cache> <test sequence>/mav0 <output_dir> <vocab_out.pkl> <train_cache> [<train_cache> ...]
      [--levels 4]
      (caches made by cache_features.py: test = V1_01_easy every 2nd frame, train = other sequences, every 10th frame)
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import bow
from cache_features import load_frame
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "post00b"))
import euroc

ap = argparse.ArgumentParser()
ap.add_argument("test_cache"), ap.add_argument("mav0"), ap.add_argument("out"), ap.add_argument("vocab_out")
ap.add_argument("train_caches", nargs="+")
ap.add_argument("--levels", type=int, default=4)
args = ap.parse_args()
TEST, MAV0, OUT, VOCAB_OUT = Path(args.test_cache), Path(args.mav0), Path(args.out), Path(args.vocab_out)

# --- train -------------------------------------------------------------------------------------------------------
train = []
for cache in args.train_caches:
    train += [load_frame(cache, int(p.stem))[1] for p in sorted(Path(cache).glob("*.npz"))]
t0 = time.time()
vocab = bow.Vocabulary(k=10, levels=args.levels).train(np.concatenate(train))
bow.set_idf(vocab, [vocab.words(d) for d in train])
print(f"vocabulary: {len(train)} training images, {sum(len(d) for d in train)} descriptors -> {vocab.n_words} words "
      f"(k = 10, {args.levels} levels), {time.time() - t0:.0f} s")
pickle.dump(vocab, open(VOCAB_OUT, "wb"))

# --- ground truth: where is the camera? ----------------------------------------------------------------------------
gt_t, gt_p, gt_q = euroc.read_groundtruth(MAV0 / "state_groundtruth_estimate0" / "data.csv")
T_BS = euroc.read_t_bs(MAV0 / "cam0" / "sensor.yaml")
stamps = np.load(TEST / "stamps.npy")
has_gt, k = euroc.associate(stamps, gt_t, 3_000_000)
print(f"{len(stamps) - len(has_gt)} of {len(stamps)} frames have no ground truth (the start of the sequence); we drop them")
stamps = stamps[has_gt]
pos = gt_p[k]
axis = np.array([(euroc.quat_to_rot(*gt_q[i]) @ T_BS[:3, :3])[:, 2] for i in k])      # the optical axis in the world

# --- bag-of-words vectors of the test sequence ---------------------------------------------------------------------
descs = [load_frame(TEST, int(s))[1] for s in stamps]
db = np.array([bow.bow_vector(vocab, d) for d in descs])
n = len(stamps)
print(f"test sequence: {n} frames, {np.mean([len(d) for d in descs]):.0f} descriptors per frame")
print(f"words used per image: median {np.median((db > 0).sum(axis=1)):.0f} of {vocab.n_words}")


# #region truth
def same_place(i, window=100, max_dist=0.5, max_angle=40.0):
    """Frames j that see (about) the same place as frame i: far in time (> window frames), close in position,
    similar viewing direction. This is our ground truth for a revisit."""
    j = np.arange(n)
    far = np.abs(j - i) > window
    close = np.linalg.norm(pos - pos[i], axis=1) < max_dist
    angle = np.degrees(np.arccos(np.clip(axis @ axis[i], -1, 1))) < max_angle
    return far & close & angle
# #endregion truth


# #region evaluate
best, best_score, has_truth, correct = np.zeros(n, int), np.zeros(n), np.zeros(n, bool), np.zeros(n, bool)
score_matrix = np.zeros((n, n), dtype=np.float32)
for i in range(n):
    s = bow.scores(db, db[i])
    score_matrix[i] = s
    far = np.abs(np.arange(n) - i) > 100                         # ignore the frames of the last 10 seconds
    truth = same_place(i)
    cand = np.where(far, s, -1.0)
    best[i], best_score[i] = int(cand.argmax()), cand.max()
    has_truth[i] = truth.any()
    correct[i] = truth[best[i]]
# #endregion evaluate

print(f"\nself score {bow.score(db[0], db[0]):.3f}; next frame (0.1 s later) median {np.median([bow.score(db[i], db[i + 1]) for i in range(n - 1)]):.3f}; "
      f"frame 1 s later median {np.median([bow.score(db[i], db[i + 10]) for i in range(n - 10)]):.3f}")
rng = np.random.default_rng(0)
pairs = rng.integers(0, n, (3000, 2))
far_pairs = [(a, b) for a, b in pairs if abs(a - b) > 100 and not same_place(a)[b]]
print(f"two frames of different places: median {np.median([bow.score(db[a], db[b]) for a, b in far_pairs]):.3f}")
print(f"\nqueries with a true revisit somewhere in the sequence: {has_truth.sum()} of {n}")
print(f"  the best BoW match (ignoring the last 10 s) is a true revisit for {correct[has_truth].sum()} of them "
      f"({100 * correct[has_truth].mean():.0f} %)")
print(f"  for queries WITHOUT a revisit, the best match has median score {np.median(best_score[~has_truth]):.3f}; "
      f"with a revisit (correct): {np.median(best_score[has_truth & correct]):.3f}")

# Precision and recall when we accept the best match only above a score threshold.
order = np.argsort(-best_score)
tp = np.cumsum(correct[order])
precision, recall = tp / np.arange(1, n + 1), tp / has_truth.sum()
ok = np.flatnonzero(precision >= 0.9)
if len(ok):
    i = ok[-1]
    print(f"  accepting scores >= {best_score[order][i]:.3f}: precision {precision[i]:.2f}, recall {recall[i]:.2f}")
for p in (0.5, 0.7, 0.9, 0.95):
    ok = np.flatnonzero(precision >= p)
    if len(ok):
        print(f"  precision >= {p:.2f}: best recall {recall[ok[-1]]:.2f} (threshold {best_score[order][ok[-1]]:.3f})")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
ax[0].imshow(score_matrix, cmap="viridis", vmin=0, vmax=np.percentile(score_matrix, 99.5), origin="upper")
ax[0].set_title("BoW score between every two frames", fontsize=10)
truth = np.array([same_place(i) for i in range(n)])
ax[1].imshow(truth | np.eye(n, dtype=bool), cmap="gray_r", origin="upper")
ax[1].set_title("ground truth: same place (black)", fontsize=10)
for a in ax[:2]:
    a.set_xlabel("frame"); a.set_ylabel("frame")
ax[2].plot(recall, precision, color="#1f77b4")
ax[2].set_xlabel("recall"); ax[2].set_ylabel("precision"); ax[2].set_ylim(0, 1.02); ax[2].set_xlim(0, 1)
ax[2].set_title("accept the best match above a score threshold", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "place_recognition.png", dpi=120)
