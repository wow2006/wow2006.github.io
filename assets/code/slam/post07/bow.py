"""Post 07: a bag-of-binary-words vocabulary tree, from scratch (the idea of DBoW2, which ORB-SLAM2 uses).

A vocabulary tree: k children per node, L levels, so k^L leaves = words. Descriptors are 32-byte binary strings, the
distance is the Hamming distance, and a cluster centre is the bitwise majority of its members.
"""
import numpy as np

POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_matrix(a, b):
    """Hamming distances between every row of a (N x 32 bytes) and every row of b (K x 32 bytes): N x K."""
    return POPCOUNT[a[:, None, :] ^ b[None, :, :]].sum(axis=2, dtype=np.int32)


# #region cluster
def majority(descs):
    """The cluster centre of binary descriptors: bit i is 1 if more than half of the members have it."""
    bits = np.unpackbits(descs, axis=1)
    return np.packbits(bits.mean(axis=0) > 0.5)


def kmajority(descs, k, rng, iters=10):
    """k-means for binary strings: k-means++ start, assign by Hamming distance, centre = bitwise majority."""
    if len(descs) <= k:
        return descs.copy(), np.arange(len(descs))
    centers = [descs[rng.integers(len(descs))]]
    for _ in range(k - 1):                                       # k-means++: far descriptors are more likely
        d = hamming_matrix(descs, np.array(centers)).min(axis=1).astype(np.float64) ** 2
        centers.append(descs[rng.choice(len(descs), p=d / d.sum())] if d.sum() > 0 else descs[rng.integers(len(descs))])
    centers = np.array(centers)
    assign = np.full(len(descs), -1)
    for _ in range(iters):
        new = hamming_matrix(descs, centers).argmin(axis=1)
        if np.array_equal(new, assign):
            break
        assign = new
        for c in range(k):
            members = descs[assign == c]
            if len(members):
                centers[c] = majority(members)
    return centers, assign
# #endregion cluster


# #region tree
class Vocabulary:
    def __init__(self, k=10, levels=3):
        self.k, self.levels = k, levels
        self.centers = []          # centre of every node (32 bytes)
        self.children = []         # child node ids of every node ([] for a leaf)
        self.word_of = {}          # leaf node id -> word id
        self.idf = None

    def train(self, descs, seed=0):
        """Build the tree by clustering descriptors recursively: k clusters, then k clusters inside each."""
        rng = np.random.default_rng(seed)
        self.centers, self.children = [np.zeros(32, np.uint8)], [[]]       # node 0 is the root
        stack = [(0, descs, 1)]
        while stack:
            node, members, level = stack.pop()
            if level > self.levels or len(members) < self.k:
                continue
            centers, assign = kmajority(members, self.k, rng)
            for c in range(len(centers)):
                child = len(self.centers)
                self.centers.append(centers[c])
                self.children.append([])
                self.children[node].append(child)
                stack.append((child, members[assign == c], level + 1))
        leaves = [n for n, ch in enumerate(self.children) if not ch and n != 0]
        self.word_of = {n: w for w, n in enumerate(leaves)}
        self.centers = np.array(self.centers)
        return self

    @property
    def n_words(self):
        return len(self.word_of)

    def words(self, descs):
        """Descend the tree: at every level, go to the child whose centre is closest in Hamming distance."""
        node = np.zeros(len(descs), dtype=np.int64)
        while True:
            moved = False
            for n in np.unique(node):
                ch = self.children[n]
                if ch:
                    sel = node == n
                    node[sel] = np.array(ch)[hamming_matrix(descs[sel], self.centers[ch]).argmin(axis=1)]
                    moved = True
            if not moved:
                return np.array([self.word_of[n] for n in node])
# #endregion tree


# #region weights
def set_idf(vocab, words_per_image):
    """idf of a word = ln(N / N_w), N_w = number of training images that contain it: rare words weigh more."""
    n = len(words_per_image)
    count = np.zeros(vocab.n_words)
    for w in words_per_image:
        count[np.unique(w)] += 1
    vocab.idf = np.log(n / np.maximum(count, 1))


def bow_vector(vocab, descs):
    """tf-idf weights of the words of one image, divided by their sum (L1 norm 1). A dense vector of n_words."""
    v = np.bincount(vocab.words(descs), minlength=vocab.n_words) * vocab.idf
    return v / v.sum() if v.sum() > 0 else v
# #endregion weights


# #region score
def score(v1, v2):
    """DBoW2's L1 score: 1 - 0.5 * |v1 - v2|_1, for two vectors of L1 norm 1. 1 = identical, 0 = no word in common."""
    return 1.0 - 0.5 * np.abs(v1 - v2).sum()


def scores(db, v):
    """The score of v against every row of a database matrix (frames x words)."""
    return 1.0 - 0.5 * np.abs(db - v).sum(axis=1)
# #endregion score
