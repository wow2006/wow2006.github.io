"""Post 07: train a small vocabulary tree on the ORB descriptors of other EuRoC sequences.

Run:  python3 train_vocabulary.py <vocab_out.npz> <train_cache> [<train_cache> ...] [--k 10] [--levels 4]
      (caches made by cache_features.py, every 10th frame of the training sequences)
"""
import argparse
import time
from pathlib import Path

import numpy as np

import bow
from cache_features import load_frame

ap = argparse.ArgumentParser()
ap.add_argument("vocab_out"), ap.add_argument("train_caches", nargs="+")
ap.add_argument("--k", type=int, default=10), ap.add_argument("--levels", type=int, default=4)
args = ap.parse_args()

# #region train
images = []                                                    # the descriptors of every training image
for cache in args.train_caches:
    images += [load_frame(cache, int(p.stem))[1] for p in sorted(Path(cache).glob("[0-9]*[0-9].npz"))]
descs = np.concatenate(images)
print(f"training set: {len(images)} images, {len(descs)} descriptors ({len(descs) / len(images):.0f} per image)")

t0 = time.time()
vocab = bow.Vocabulary(args.k, args.levels).train(descs, log=print)
leaves = [vocab.descend(d)[0] for d in images]                 # the word of every descriptor of every image
bow.set_idf(vocab, leaves)
# #endregion train
leaf = vocab.word >= 0
all_leaves = np.concatenate(leaves)
per_word = np.bincount(vocab.word[all_leaves], minlength=vocab.n_words)
print(f"vocabulary: k = {args.k}, {args.levels} levels -> {vocab.n_words} words ({args.k ** args.levels} possible), "
      f"{len(vocab.centers) - 1} nodes, trained in {time.time() - t0:.0f} s")
print(f"descriptors per word: median {np.median(per_word):.0f}, max {per_word.max()}, words never used: {(per_word == 0).sum()}")
w = vocab.weight[leaf]
print(f"idf weight of a word: min {w.min():.2f}, median {np.median(w):.2f}, max {w.max():.2f}; words with weight 0: {(w == 0).sum()}")
words_per_image = [len(np.unique(l)) for l in leaves]
print(f"different words per training image: median {np.median(words_per_image):.0f}")
bow.save_vocabulary(vocab, args.vocab_out)
