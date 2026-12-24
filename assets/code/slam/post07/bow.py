"""Post 07: a bag of binary words from scratch, the idea of DBoW2 (which ORB-SLAM2 uses).

A vocabulary tree: k children per node, L levels, so up to k^L leaves = words. Descriptors are 32-byte binary strings,
the distance is the Hamming distance, and the centre of a cluster is the bitwise majority of its members.
An image is a sparse histogram of words (a BowVector: sorted word ids and their weights).
Everything is NumPy; `load_orbvoc` reads ORB-SLAM2's pretrained ORBvoc.txt into the same class.
"""
import time
from collections import namedtuple
from pathlib import Path

import numpy as np


def hamming_matrix(a, b):
    """Hamming distances between every row of a (N x 32 bytes) and every row of b (K x 32 bytes): N x K.
    A row is viewed as four 64-bit words: XOR, then count the ones (popcount)."""
    a64 = np.ascontiguousarray(a).view(np.uint64)
    b64 = np.ascontiguousarray(b).view(np.uint64)
    return np.bitwise_count(a64[:, None, :] ^ b64[None, :, :]).sum(axis=2, dtype=np.int32)


def nearest(descs, centers, chunk=20000):
    """Index of the closest centre (Hamming) of every descriptor; the first one wins a tie, as in DBoW2."""
    out = np.empty(len(descs), dtype=np.int64)
    for s in range(0, len(descs), chunk):
        out[s:s + chunk] = hamming_matrix(descs[s:s + chunk], centers).argmin(axis=1)
    return out


# #region cluster
def majority(descs):
    """The cluster centre of binary descriptors: bit i is 1 if at least half of the members have it."""
    bits = np.unpackbits(descs, axis=1)
    return np.packbits(bits.sum(axis=0) >= (len(descs) + 1) // 2)


def kmajority(descs, k, rng, iters=10):
    """k-means for binary strings: k-means++ start, assign by Hamming distance, centre = bitwise majority."""
    if len(descs) <= k:                                           # one cluster per descriptor
        return descs.copy(), np.arange(len(descs))
    centers = [descs[rng.integers(len(descs))]]
    dist = hamming_matrix(descs, np.array(centers))[:, 0].astype(np.float64)
    for _ in range(k - 1):                                        # k-means++: far descriptors are more likely (p ~ D)
        if dist.sum() == 0:
            break
        centers.append(descs[rng.choice(len(descs), p=dist / dist.sum())])
        dist = np.minimum(dist, hamming_matrix(descs, np.array(centers[-1:]))[:, 0])
    centers = np.array(centers)
    assign = np.full(len(descs), -1)
    for _ in range(iters):
        new = nearest(descs, centers)
        if np.array_equal(new, assign):                           # nothing moved: converged
            break
        assign = new
        for c in range(len(centers)):
            members = descs[assign == c]
            if len(members):
                centers[c] = majority(members)
    return centers, assign
# #endregion cluster


BowVector = namedtuple("BowVector", "ids weights")                # sorted word ids, their weights (L1 norm 1)


def hamming_matrix_rows(descs, centers):
    """Hamming distance of descriptor i (M x 32) to its own K centres (M x K x 32): M x K."""
    d64 = np.ascontiguousarray(descs).view(np.uint64)             # M x 4
    c64 = np.ascontiguousarray(centers).view(np.uint64)           # M x K x 4
    return np.bitwise_count(d64[:, None, :] ^ c64).sum(axis=2, dtype=np.int32)


class Vocabulary:
    """Node 0 is the root. `child[n]` lists the children of n (-1 = none), `word[n]` is the word id of a leaf (-1 for
    an inner node), `weight[n]` the idf weight of a leaf."""

    def __init__(self, k=10, levels=4):
        self.k, self.levels = k, levels
        self.header = (k, levels, 0, 0)                           # as in ORBvoc.txt: k, L, scoring 0 = L1, weighting 0 = tf-idf

    # #region train
    def train(self, descs, seed=0, log=None):
        """Build the tree by clustering descriptors recursively: k clusters, then k clusters inside each."""
        rng = np.random.default_rng(seed)
        centers, parent = [np.zeros(32, np.uint8)], [-1]
        stack = [(0, descs, 1)]                                   # (node, its descriptors, level of its children)
        while stack:
            node, members, level = stack.pop()
            cs, assign = kmajority(members, self.k, rng)
            for c in range(len(cs)):
                child = len(centers)
                centers.append(cs[c])
                parent.append(node)
                group = members[assign == c]
                if level < self.levels and len(group) > 1:
                    stack.append((child, group, level + 1))
            if log and level <= 2:
                log(f"  level {level}: {len(members)} descriptors into {len(cs)} clusters")
        self._finish(np.array(centers), np.array(parent))
        return self
    # #endregion train

    def _finish(self, centers, parent, weight=None):
        n = len(centers)
        order = np.argsort(parent[1:], kind="stable") + 1         # nodes grouped by parent
        first = np.concatenate([[0], np.cumsum(np.bincount(parent[1:], minlength=n))[:-1]])
        self.child = np.full((n, self.k), -1, dtype=np.int64)
        self.child[parent[order], np.arange(len(order)) - first[parent[order]]] = order
        self.centers, self.parent = centers, parent
        leaf = (self.child[:, 0] < 0)
        leaf[0] = False
        self.word = np.full(n, -1, dtype=np.int64)
        self.word[leaf] = np.arange(leaf.sum())
        self.weight = np.zeros(n) if weight is None else weight

    @property
    def n_words(self):
        return int((self.word >= 0).sum())

    # #region descend
    def descend(self, descs):
        """Descend the tree: at every level, go to the child whose centre is closest in Hamming distance.
        Returns the leaf of every descriptor, and the node it was in after each level (a list, the last one is the leaf)."""
        node = np.zeros(len(descs), dtype=np.int64)
        trail = []                                                # the node of every descriptor after each level
        while True:
            idx = np.flatnonzero(self.child[node, 0] >= 0)        # descriptors that have not reached a leaf
            if len(idx) == 0:
                break
            c = self.child[node[idx]]                             # their children, M x k
            d = hamming_matrix_rows(descs[idx], self.centers[np.maximum(c, 0)])
            d[c < 0] = 1 << 20
            node[idx] = c[np.arange(len(idx)), d.argmin(axis=1)]
            trail.append(node.copy())
        return node, trail

    @staticmethod
    def ancestor(trail, levels_up):
        """The node `levels_up` levels above the leaves (0 = the leaf itself; further than the tree is deep = level 1)."""
        return trail[max(len(trail) - 1 - levels_up, 0)]
    # #endregion descend


# #region weights
def set_idf(vocab, leaves_per_image):
    """idf of a word = ln(N / N_w), N_w = number of training images that contain it: rare words weigh more."""
    n = len(leaves_per_image)
    count = np.zeros(len(vocab.centers))
    for leaves in leaves_per_image:
        count[np.unique(leaves)] += 1
    leaf = vocab.word >= 0
    vocab.weight = np.zeros(len(count))
    vocab.weight[leaf] = np.where(count[leaf] > 0, np.log(n / np.maximum(count[leaf], 1)), 0.0)


def bow_vector(vocab, descs, levels_up=0):
    """DBoW2's transform: every descriptor adds the idf of its word (so a word seen 3 times weighs 3 x idf), words with
    weight 0 are dropped, and the weights are divided by their sum (L1 norm 1).
    Also returns the direct index: node `levels_up` above the leaves -> indices of the descriptors below it."""
    leaf, trail = vocab.descend(descs)
    up = vocab.ancestor(trail, levels_up)
    w = vocab.weight[leaf]
    keep = w > 0
    ids, inv = np.unique(vocab.word[leaf[keep]], return_inverse=True)
    weights = np.bincount(inv, weights=w[keep], minlength=len(ids))
    direct = {}
    for i in np.flatnonzero(keep):
        direct.setdefault(int(up[i]), []).append(int(i))
    return BowVector(ids, weights / weights.sum()), direct
# #endregion weights


# #region score
def score(a, b):
    """DBoW2's L1 score, 1 - 0.5 * |a - b|_1, for two vectors of L1 norm 1. 1 = same histogram, 0 = no word in common.
    Only the words that are in both vectors matter: they add min(a_w, b_w), the overlap of the two histograms."""
    _, ia, ib = np.intersect1d(a.ids, b.ids, assume_unique=True, return_indices=True)
    wa, wb = a.weights[ia], b.weights[ib]
    return 0.5 * float((wa + wb - np.abs(wa - wb)).sum())


def score_dense(wa, wb):
    """The same score from two dense vectors (the definition); used to check `score`."""
    return 1.0 - 0.5 * float(np.abs(wa - wb).sum())
# #endregion score


# #region database
class Database:
    """The inverted file of ORB-SLAM2's KeyFrameDatabase: for every word, the list of images that contain it."""

    def __init__(self):
        self.inverted = {}                                        # word id -> list of image ids
        self.bows = {}                                            # image id -> its BowVector

    def add(self, image_id, bow):
        self.bows[image_id] = bow
        for w in bow.ids:
            self.inverted.setdefault(int(w), []).append(image_id)

    def query(self, bow, min_common=0.8, stats=None):
        """Images that share words with `bow`, best first: (score, image id, shared words).
        Only images with more than min_common x (the largest shared-word count) shared words are scored."""
        ids = [i for w in bow.ids for i in self.inverted.get(int(w), ())]
        if not ids:
            return []
        images, shared = np.unique(ids, return_counts=True)
        keep = shared > int(min_common * shared.max())
        if stats is not None:
            stats.append((len(images), int(keep.sum()), len(self.bows)))   # sharing a word, scored, in the database
        out = [(score(bow, self.bows[i]), int(i), int(n)) for i, n in zip(images[keep], shared[keep])]
        return sorted(out, reverse=True)
# #endregion database


# #region orbvoc
def save_vocabulary(vocab, path):
    np.savez(path, header=np.array(vocab.header), centers=vocab.centers, parent=vocab.parent, weight=vocab.weight)


def load_vocabulary(path):
    z = np.load(path)
    v = Vocabulary(int(z["header"][0]), int(z["header"][1]))
    v.header = tuple(int(x) for x in z["header"])
    v._finish(z["centers"], z["parent"], z["weight"])
    return v


def load_orbvoc(path, cache=None):
    """ORB-SLAM2's ORBvoc.txt: a header 'k L scoring weighting', then one line per node: parent id, is-leaf flag,
    32 descriptor bytes, weight. Node ids are the line numbers (1-based); the root is 0."""
    if cache and Path(cache).exists():
        return load_vocabulary(cache)
    with open(path) as f:
        header = tuple(int(x) for x in f.readline().split())
        rows = np.fromstring(f.read(), sep=" ").reshape(-1, 35)
    v = Vocabulary(header[0], header[1])
    v.header = header
    centers = np.vstack([np.zeros((1, 32), np.uint8), rows[:, 2:34].astype(np.uint8)])
    parent = np.concatenate([[-1], rows[:, 0].astype(np.int64)])
    weight = np.concatenate([[0.0], rows[:, 34]])
    v._finish(centers, parent, weight)
    assert (v.word >= 0).sum() == (rows[:, 1] == 1).sum(), "the leaf flags of the file and the leaves of the tree differ"
    if cache:
        save_vocabulary(v, cache)
    return v
# #endregion orbvoc
