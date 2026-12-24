"""Post 07: recognise places in V1_01_easy with the bag-of-words score, for several vocabularies.

Run:  python3 place_recognition.py <test_cache> <test sequence>/mav0 <EuRoC.yaml> <output_dir> <name=vocabulary.npz> ...
      (test cache made by cache_features.py: V1_01_easy every 2nd frame; vocabularies from train_vocabulary.py or
      load_orbvoc; the first vocabulary is the one that gets the figures)
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import bow
import place_common as pc

test_cache, mav0, settings, out = sys.argv[1:5]
vocabs = {}
for spec in sys.argv[5:]:
    name, path = spec.split("=")
    vocabs[name] = bow.load_vocabulary(path)
seq = pc.TestSequence(test_cache, mav0, settings)
OUT = Path(out)
n = seq.n
print(f"test sequence: {n} frames with a ground-truth pose ({seq.n_dropped} dropped), "
      f"{np.mean([len(d) for d in seq.descs]):.0f} descriptors per frame")


def pair_scores(bows, pairs):
    return np.array([bow.score(bows[a], bows[b]) for a, b in pairs])


rng = np.random.default_rng(0)
idx = np.arange(n)
categories = {
    "next frame (0.1 s)": [(i, i + 1) for i in range(n - 1)],
    "1 s later": [(i, i + 10) for i in range(n - 10)],
    "5 s later": [(i, i + 50) for i in range(n - 50)],
}
revisit = [(a, b) for a, b in np.argwhere(seq.same) if b - a >= pc.MIN_AGE]
categories["same place, 10 s or more apart"] = revisit
rand = rng.integers(0, n, (20000, 2))
categories["different place"] = [(a, b) for a, b in rand if abs(a - b) >= pc.MIN_AGE and seq.dist[a, b] > 1.5][:3000]
categories["same position, looking elsewhere"] = [(a, b) for a, b in np.argwhere((seq.dist < pc.MAX_DIST) & (seq.angle > 90))
                                                   if b - a >= pc.MIN_AGE]
print("pairs per category:", {k: len(v) for k, v in categories.items()})

results = {}
for name, vocab in vocabs.items():
    print(f"\n=== {name}: {vocab.n_words} words ===")
    r = pc.evaluate(seq, vocab)
    bows, best_score, correct, top3 = r["bows"], r["score"], r["correct"], r["top3"]
    revisit, no_revisit = r["revisit"], r["no_revisit"]
    print(f"different words per frame: median {np.median([len(b.ids) for b in bows]):.0f} "
          f"of {np.mean([len(d) for d in seq.descs]):.0f} descriptors")
    print("score of a pair of frames: median (5th to 95th percentile)")
    for cat, pairs in categories.items():
        pairs = pairs if len(pairs) < 4000 else [pairs[i] for i in rng.choice(len(pairs), 4000, replace=False)]
        s = pair_scores(bows, pairs)
        print(f"  {cat:36s} {np.median(s):.3f}  ({np.percentile(s, 5):.3f} to {np.percentile(s, 95):.3f})  [{len(pairs)} pairs]")
    q = revisit
    print(f"queries: {revisit.sum()} with a revisit, {no_revisit.sum()} without, {n - revisit.sum() - no_revisit.sum()} in between (left out)")
    print(f"  revisits: the best candidate is near the query for {correct[q].sum()} of {q.sum()} ({100 * correct[q].mean():.0f} %); "
          f"one of the best 3 is: {100 * top3[q].mean():.0f} %")
    print(f"  best score, revisit and right: median {np.median(best_score[q & correct]):.3f}; "
          f"revisit and wrong: {np.median(best_score[q & ~correct]):.3f}; "
          f"no revisit: median {np.median(best_score[no_revisit]):.3f}, 95th percentile {np.percentile(best_score[no_revisit], 95):.3f}")
    # accept the best candidate when its score is above a threshold: precision and recall
    used = revisit | no_revisit
    order = np.argsort(-best_score)
    order = order[used[order]]
    tp = np.cumsum((correct & revisit)[order])
    precision, recall = tp / np.arange(1, len(order) + 1), tp / q.sum()
    for p in (0.9, 0.95, 1.0):
        sel = np.flatnonzero(precision >= p)
        sel = sel[recall[sel] > 0] if len(sel) else sel
        if len(sel):
            print(f"  precision >= {p:.2f}: best recall {recall[sel[-1]]:.2f} (threshold {best_score[order][sel[-1]]:.3f})")
        else:
            print(f"  precision >= {p:.2f}: no threshold")
    st = r["stats"][r["stats"][:, 2] >= 120]                       # the queries that see a database of 120+ images
    print(f"  inverted file, queries against 120+ images ({len(st)} queries): {np.median(st[:, 0]):.0f} images share a word, "
          f"{np.median(st[:, 1]):.0f} share enough and are scored (median); "
          f"{len(r['db'].inverted)} words in the file, median list length {np.median([len(v) for v in r['db'].inverted.values()]):.0f}")
    results[name] = (r, precision, recall)

# #region matrix
def score_matrix(bows, n_words):
    """The score between every two frames, with the sparse vectors made dense one query at a time on its own words."""
    from scipy.sparse import csc_matrix
    rows = np.concatenate([np.full(len(b.ids), i) for i, b in enumerate(bows)])
    W = csc_matrix((np.concatenate([b.weights for b in bows]), (rows, np.concatenate([b.ids for b in bows]))),
                   shape=(len(bows), n_words))
    M = np.zeros((len(bows), len(bows)), dtype=np.float32)
    for i, b in enumerate(bows):
        M[i] = np.minimum(W[:, b.ids].toarray(), b.weights).sum(axis=1)       # min(a, b) summed over the words of i
    return M
# #endregion matrix


name = "all L4" if "all L4" in vocabs else next(iter(vocabs))
M = score_matrix(results[name][0]["bows"], vocabs[name].n_words)
i, j = 700, 300
print(f"\ncheck of the matrix: M[{i}, {j}] = {M[i, j]:.4f}, bow.score = {bow.score(results[name][0]['bows'][i], results[name][0]['bows'][j]):.4f}; "
      f"largest asymmetry {np.abs(M - M.T).max():.1e}")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
im = ax[0].imshow(M, cmap="viridis", vmin=0, vmax=np.percentile(M, 99.5), origin="upper")
ax[0].set_title(f"BoW score between every two frames ({name})", fontsize=10)
ax[1].imshow(seq.same | np.eye(n, dtype=bool), cmap="gray_r", origin="upper")
ax[1].set_title("ground truth: same place (black)", fontsize=10)
for a in ax[:2]:
    a.set_xlabel("frame (10 per second)"); a.set_ylabel("frame")
colors = {"other room L4": "#7f7f7f", "all L3": "#2ca02c", "all L4": "#1f77b4", "all L5": "#9467bd", "ORBvoc": "#ff7f0e"}
for vname, (_, precision, recall) in results.items():
    if vname in colors:
        ax[2].plot(recall, precision, color=colors[vname], label=vname)
ax[2].set_xlabel("recall"); ax[2].set_ylabel("precision"); ax[2].set_ylim(0, 1.02); ax[2].set_xlim(0, 1)
ax[2].legend(fontsize=8, loc="lower left")
ax[2].set_title("accept the best candidate above a score threshold", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "place_recognition.png", dpi=120)
