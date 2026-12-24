"""Post 07: what the score measures. Two frames of one place and two frames of different places, as histograms of words.

Run:  python3 score_figure.py <test_cache> <test sequence>/mav0 <EuRoC.yaml> <vocabulary.npz> <output_dir>
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "post04"))
import orb_common as orb
import bow
import place_common as pc

test_cache, mav0, settings, vocab_path, out = sys.argv[1:6]
vocab = bow.load_vocabulary(vocab_path)
seq = pc.TestSequence(test_cache, mav0, settings)
bows = pc.bow_vectors(vocab, seq)
BLUE, ORANGE, GREY = "#1f77b4", "#ff7f0e", "#7f7f7f"

# The frames: a revisit pair (10 s or more apart, within 0.3 m and 15 degrees) with the median score of those pairs,
# and a frame in another place (over 2 m away) with the median score against the query.
pairs = np.array([(a, b) for a, b in np.argwhere((seq.dist < 0.3) & (seq.angle < 15)) if a - b >= pc.MIN_AGE])
scores = np.array([bow.score(bows[a], bows[b]) for a, b in pairs])
a, b = pairs[np.argsort(scores)[len(scores) // 2]]
far = np.flatnonzero((seq.dist[a] > 2.0) & (np.abs(np.arange(seq.n) - a) > pc.MIN_AGE))
c = far[np.argsort([bow.score(bows[a], bows[j]) for j in far])[len(far) // 2]]
print(f"frames: query {a}, same place {b} ({(a - b) / pc.FPS:.0f} s earlier, {seq.dist[a, b]:.2f} m, {seq.angle[a, b]:.0f} deg apart), "
      f"different place {c} ({seq.dist[a, c]:.1f} m away, {seq.angle[a, c]:.0f} deg)")
print(f"stamps: {seq.stamps[a]} {seq.stamps[b]} {seq.stamps[c]}")

# #region overlap
def dense(v):
    return np.bincount(v.ids, weights=v.weights, minlength=vocab.n_words)


def overlap_plot(ax, i, j, title):
    wi, wj = dense(bows[i]), dense(bows[j])
    x = np.arange(vocab.n_words)
    ax.bar(x, wi, width=1.0, color=BLUE, alpha=0.55, label="frame A")
    ax.bar(x, wj, width=1.0, color=ORANGE, alpha=0.55, label="frame B")
    ax.bar(x, np.minimum(wi, wj), width=1.0, color="black", label="overlap: min of the two")
    ax.set_title(f"{title}: score = {bow.score(bows[i], bows[j]):.3f} (sum of the overlap)", fontsize=10)
    ax.set_xlabel("word"); ax.set_ylabel("weight")
    ax.legend(fontsize=8)
# #endregion overlap


fig = plt.figure(figsize=(13, 7))
grid = fig.add_gridspec(2, 6, height_ratios=[1, 0.9])
for k, (idx, name) in enumerate(((a, "frame A (query)"), (b, "frame B, the same place"), (c, "frame C, another place"))):
    ax = fig.add_subplot(grid[0, 2 * k:2 * k + 2])
    ax.imshow(orb.load_rectified(mav0, str(seq.stamps[idx]), settings, "LEFT"), cmap="gray")
    ax.set_title(name, fontsize=10); ax.axis("off")
overlap_plot(fig.add_subplot(grid[1, :3]), a, b, "A against B (same place)")
overlap_plot(fig.add_subplot(grid[1, 3:]), a, c, "A against C (another place)")
fig.tight_layout()
fig.savefig(Path(out) / "score_overlap.png", dpi=120)
