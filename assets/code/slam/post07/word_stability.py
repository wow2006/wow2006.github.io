"""Post 07: is the same physical point put in the same word in two views? A word is a cell of descriptor space, and a
point that is seen twice has two slightly different descriptors: sometimes they fall on two sides of a cell border.

For pairs of frames 0.1 s and 1 s apart we take the matches that survive the ratio test and lie on the ground-truth
epipolar line (direct_index.py), and ask at which depth of the tree the two descriptors are still in the same node.

Run:  python3 word_stability.py <test_cache> <test sequence>/mav0 <EuRoC.yaml> <name=vocabulary.npz> ...
"""
import sys

import cv2
import numpy as np

import bow
import place_common as pc
from direct_index import brute_force, epipolar_error, TOLERANCE

test_cache, mav0, settings = sys.argv[1:4]
seq = pc.TestSequence(test_cache, mav0, settings)
fs = cv2.FileStorage(str(settings), cv2.FILE_STORAGE_READ)
K = fs.getNode("LEFT.P").mat()[:3, :3]
fs.release()
rng = np.random.default_rng(0)
for spec in sys.argv[4:]:
    name, path = spec.split("=")
    vocab = bow.load_vocabulary(path)
    print(f"\n=== {name}: k = {vocab.k}, {vocab.levels} levels ===")
    for gap in (1, 10):
        same = np.zeros(vocab.levels + 1)                      # [depth]: matches still in the same node at that depth
        total = 0
        for i in rng.choice(seq.n - gap, 100, replace=False):
            matches, _ = brute_force(seq.descs[i], seq.descs[i + gap])
            a, b, _ = (np.array(x) for x in zip(*matches))
            good = epipolar_error(seq.kps[i][a], seq.kps[i + gap][b], seq.T[i], seq.T[i + gap], K) < TOLERANCE
            a, b = a[good], b[good]
            _, trail_a = vocab.descend(seq.descs[i][a])
            _, trail_b = vocab.descend(seq.descs[i + gap][b])
            for d in range(min(len(trail_a), len(trail_b))):
                same[d + 1] += (trail_a[d] == trail_b[d]).sum()
            total += len(a)
        print(f"  {gap / 10:.1f} s apart, {total} good matches: still in the same node at depth "
              + ", ".join(f"{d}: {100 * same[d] / total:.0f} %" for d in range(1, vocab.levels + 1)))
