"""Post 07: the cases where the best bag-of-words candidate is wrong, and one where it is right.

Run:  python3 failure_cases.py <test_cache> <test sequence>/mav0 <EuRoC.yaml> <vocabulary.npz> <output_dir>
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
r = pc.evaluate(seq, vocab)
score, best = r["score"], r["best"]
n_desc = np.array([len(d) for d in seq.descs])

# #region cases
THRESHOLD = 0.024                                  # the score above which ORBvoc reaches a precision of 0.9 (place_recognition.py)
rows_idx = np.arange(seq.n)
dist_best = np.where(best >= 0, seq.dist[rows_idx, np.maximum(best, 0)], 0.0)
accepted = score >= THRESHOLD
not_near = accepted & ~r["correct"]                # accepted, but the candidate is more than 1 m or 60 degrees from the query
far = accepted & (dist_best > 2.0)                 # ... and really somewhere else: more than 2 m away
print(f"score >= {THRESHOLD}: {accepted.sum()} queries accepted; the candidate is near the query for {(accepted & r['correct']).sum()}, "
      f"not near for {not_near.sum()} (1 to 2 m: {(not_near & (dist_best <= 2.0)).sum()}, over 2 m: {far.sum()})")
c_far = int(np.flatnonzero(far)[np.argmax(score[far])])                                # the most confident wrong place
c_grey = int(np.flatnonzero(not_near)[np.argmax(score[not_near])])                    # the most confident near miss
good = np.flatnonzero(r["revisit"] & r["correct"])
c_good = int(good[np.argsort(score[good])[len(good) // 2]])                           # a typical success
# #endregion cases

rows = [("right place (median score of the right answers)", c_good), ("near miss (highest score of the not-near ones)", c_grey),
        ("wrong place (highest score of those over 2 m away)", c_far)]
fig, axes = plt.subplots(3, 2, figsize=(9, 8.4))
for row, (title, q) in enumerate(rows):
    j = int(best[q])
    d, ang = seq.dist[q, j], seq.angle[q, j]
    near_any = np.flatnonzero(seq.near[q, :q - pc.MIN_AGE + 1])
    print(f"{title}: query {q} (stamp {seq.stamps[q]}), best candidate {j} (stamp {seq.stamps[j]}), score {score[q]:.3f}, "
          f"{(q - j) / pc.FPS:.0f} s older, {d:.2f} m and {ang:.0f} deg from the query; near frames in the database: {len(near_any)}; "
          f"descriptors {n_desc[q]} / {n_desc[j]}")
    for col, idx in enumerate((q, j)):
        ax = axes[row, col]
        ax.imshow(orb.load_rectified(mav0, str(seq.stamps[idx]), settings, "LEFT"), cmap="gray")
        ax.axis("off")
        ax.set_title(("query" if col == 0 else "best candidate") + f", frame {idx}", fontsize=9)
    axes[row, 0].text(0.0, 1.14, f"{title}: score {score[q]:.3f}, {d:.1f} m and {ang:.0f} degrees apart", transform=axes[row, 0].transAxes,
                      fontsize=10, weight="bold")
fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93, wspace=0.03, hspace=0.32)
fig.savefig(Path(out) / "failure_cases.png", dpi=110)
