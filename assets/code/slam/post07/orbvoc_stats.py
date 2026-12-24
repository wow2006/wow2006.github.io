"""Post 07: what is inside ORB-SLAM2's pretrained vocabulary ORBvoc.txt (read with bow.load_orbvoc).

Run:  python3 orbvoc_stats.py <ORBvoc.txt> [cache.npz]
"""
import sys
import time

import numpy as np

import bow

t0 = time.time()
voc = bow.load_orbvoc(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
k, L, scoring, weighting = voc.header
print(f"header: k = {k}, L = {L}, scoring = {scoring} (0 = L1 norm), weighting = {weighting} (0 = tf-idf); "
      f"loaded in {time.time() - t0:.0f} s")
n_nodes, n_words = len(voc.centers) - 1, voc.n_words
depth = np.zeros(len(voc.centers), dtype=int)
for n in range(1, len(voc.centers)):                           # parents come before their children in the file
    depth[n] = depth[voc.parent[n]] + 1
leaf = voc.word >= 0
print(f"{n_nodes} nodes (without the root), {n_words} words (leaves); k^L = {k ** L}")
print("leaves per depth:", {int(d): int((leaf & (depth == d)).sum()) for d in np.unique(depth[leaf])})
print(f"children per inner node: min {np.min((voc.child[~leaf] >= 0).sum(axis=1))}, max {np.max((voc.child >= 0).sum(axis=1))}")
w = voc.weight[leaf]
print(f"idf weight of a word: min {w.min():.2f}, median {np.median(w):.2f}, max {w.max():.2f}; "
      f"words with weight 0: {(w == 0).sum()}; weight of inner nodes: {np.abs(voc.weight[~leaf]).max():.2f}")
print(f"memory of the descriptors of all nodes: {voc.centers.nbytes / 1e6:.0f} MB; a lookup compares with "
      f"{k} x {L} = {k * L} centres instead of {n_words}")
