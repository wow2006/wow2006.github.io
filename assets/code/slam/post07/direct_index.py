"""Post 07: the direct index and SearchByBoW. Match two frames only inside the same vocabulary node.

Run:  python3 direct_index.py <test_cache> <test sequence>/mav0 <EuRoC.yaml> <output_dir> <name=vocabulary.npz> ...
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import bow
import place_common as pc

TOLERANCE = 5.0                                                # px from the epipolar line: the ground truth is not exact
MAX_DIST, RATIO = 50, 0.75                                     # ORB-SLAM2: TH_LOW, and the ratio of relocalization and loop closing


def best_two(D):
    """Best and second-best distance of every row of D (rows x candidates), and the column of the best."""
    if D.shape[1] == 1:
        return D[:, 0], np.full(len(D), 256), np.zeros(len(D), int)
    part = np.partition(D, 1, axis=1)
    return part[:, 0], part[:, 1], D.argmin(axis=1)


# #region search
def accept(a_idx, b_idx, best, second, arg):
    """Distance limit and ratio test, then one-to-one (a keypoint of B kept by the closest keypoint of A)."""
    ok = (best <= MAX_DIST) & (best < RATIO * second)
    pairs = sorted(zip(b_idx[arg[ok]], best[ok], a_idx[ok]))        # sorted by keypoint of B, then distance
    out, last = [], -1
    for b, d, a in pairs:
        if b != last:
            out.append((a, b, d))
            last = b
    return out


def brute_force(da, db):
    """Compare every descriptor of A with every descriptor of B."""
    best, second, arg = best_two(bow.hamming_matrix(da, db))
    return accept(np.arange(len(da)), np.arange(len(db)), best, second, arg), len(da) * len(db)


def search_by_bow(da, fa, db, fb):
    """SearchByBoW: only the descriptors under the same node (direct index fa, fb: node -> descriptor indices)."""
    matches, comparisons = [], 0
    for node, ia in fa.items():
        ib = fb.get(node)
        if ib is None:
            continue
        ia, ib = np.array(ia), np.array(ib)
        best, second, arg = best_two(bow.hamming_matrix(da[ia], db[ib]))
        matches += accept(ia, ib, best, second, arg)
        comparisons += len(ia) * len(ib)
    return matches, comparisons
# #endregion search


# #region epipolar
def epipolar_error(kp_a, kp_b, T_a, T_b, K):
    """Distance [px] of keypoint b to the epipolar line of keypoint a, from the ground-truth poses of the two frames
    (T = camera to world). A right match must lie on its line."""
    T = np.linalg.inv(T_b) @ T_a                                  # camera a -> camera b
    R, t = T[:3, :3], T[:3, 3]
    E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
    F = np.linalg.inv(K).T @ E @ np.linalg.inv(K)
    xa = np.c_[kp_a[:, :2], np.ones(len(kp_a))]
    xb = np.c_[kp_b[:, :2], np.ones(len(kp_b))]
    line = xa @ F.T                                               # epipolar line in image b of every point of a
    return np.abs((line * xb).sum(axis=1)) / np.hypot(line[:, 0], line[:, 1])
# #endregion epipolar


if __name__ == "__main__":
    test_cache, mav0, settings, out = sys.argv[1:5]
    vocabs = {spec.split("=")[0]: bow.load_vocabulary(spec.split("=")[1]) for spec in sys.argv[5:]}
    seq = pc.TestSequence(test_cache, mav0, settings)
    fs = cv2.FileStorage(str(settings), cv2.FILE_STORAGE_READ)
    K = fs.getNode("LEFT.P").mat()[:3, :3]
    fs.release()
    rng = np.random.default_rng(0)
    revisit = np.argwhere(seq.same & (np.arange(seq.n)[None] <= np.arange(seq.n)[:, None] - pc.MIN_AGE))
    revisit = revisit[seq.dist[revisit[:, 0], revisit[:, 1]] > 0.05]
    pair_sets = {"1 s apart": [(i, i + 10) for i in rng.choice(seq.n - 10, 200, replace=False)],
                 "revisit": [tuple(p) for p in revisit[rng.choice(len(revisit), 200, replace=False)]]}
    print(f"{len(revisit)} ordered revisit pairs (same place, 10 s or more apart); 200 of each kind are used")

    def good_pairs(ka, kb, Ta, Tb, matches):
        """The matches (a, b) that lie within TOLERANCE of their epipolar line."""
        if not matches:
            return set()
        a, b, _ = (np.array(x) for x in zip(*matches))
        ok = epipolar_error(ka[a], kb[b], Ta, Tb, K) < TOLERANCE
        return set(zip(a[ok].tolist(), b[ok].tolist()))

    curves = {}
    for vname, vocab in vocabs.items():
        print(f"\n=== {vname}: {vocab.n_words} words, k = {vocab.k}, {vocab.levels} levels ===")
        cache = {}
        def bows(i, up):
            if (i, up) not in cache:
                cache[(i, up)] = bow.bow_vector(vocab, seq.descs[i], up)[1]
            return cache[(i, up)]
        for kind, pairs in pair_sets.items():
            bf = [brute_force(seq.descs[a], seq.descs[b]) for a, b in pairs]
            bf_good = [good_pairs(seq.kps[a], seq.kps[b], seq.T[a], seq.T[b], m[0]) for (a, b), m in zip(pairs, bf)]
            n_bf, n_bf_ok = np.array([len(m[0]) for m in bf]), np.array([len(g) for g in bf_good])
            print(f"  {kind}: brute force, {len(seq.descs[0]) ** 2} comparisons, matches median {np.median(n_bf):.0f}, "
                  f"on the epipolar line median {np.median(n_bf_ok):.0f} ({100 * n_bf_ok.sum() / n_bf.sum():.0f} %); "
                  f"pairs with 15 or more on the line: {100 * (n_bf_ok >= 15).mean():.0f} %")
            for up in range(vocab.levels):
                rows = []
                for (a, b), (m_bf, c_bf), g_bf in zip(pairs, bf, bf_good):
                    m, c = search_by_bow(seq.descs[a], bows(a, up), seq.descs[b], bows(b, up))
                    g = good_pairs(seq.kps[a], seq.kps[b], seq.T[a], seq.T[b], m)
                    rows.append((c / c_bf, len(m), len(g), len(g & g_bf), len(g_bf)))
                r = np.array(rows)
                nodes = len({int(v) for v in vocab.ancestor(vocab.descend(seq.descs[pairs[0][0]])[1], up)})
                print(f"    levels up {up}: comparisons {100 * np.median(r[:, 0]):5.1f} % of brute force, matches median {np.median(r[:, 1]):4.0f}, "
                      f"on the line {np.median(r[:, 2]):4.0f} ({100 * r[:, 2].sum() / max(r[:, 1].sum(), 1):.0f} %), "
                      f"finds {100 * r[:, 3].sum() / max(r[:, 4].sum(), 1):.0f} % of the brute-force matches on the line "
                      f"15 or more on the line in {100 * (r[:, 2] >= 15).mean():.0f} % of the pairs [frame uses {nodes} nodes]")
                curves.setdefault(vname, {}).setdefault(kind, []).append(
                    (up, 100 * np.median(r[:, 0]), 100 * r[:, 3].sum() / max(r[:, 4].sum(), 1)))

    # --- figure: the cost and the recall of the direct index against the level, and the matches of one pair -------
    name = "ORBvoc" if "ORBvoc" in vocabs else next(iter(vocabs))
    vocab = vocabs[name]
    up = vocab.levels - 2                                          # ORB-SLAM2: 4 levels up of 6
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "post04"))
    import orb_common as orb
    found = []                                                     # the pair we draw: the median number of matches on the line
    for a, b in pair_sets["1 s apart"]:
        m, c = search_by_bow(seq.descs[a], bow.bow_vector(vocab, seq.descs[a], up)[1], seq.descs[b], bow.bow_vector(vocab, seq.descs[b], up)[1])
        found.append(len(good_pairs(seq.kps[a], seq.kps[b], seq.T[a], seq.T[b], m)))
    a, b = pair_sets["1 s apart"][int(np.argmin(np.abs(np.array(found) - np.median(found))))]
    m, c = search_by_bow(seq.descs[a], bow.bow_vector(vocab, seq.descs[a], up)[1], seq.descs[b], bow.bow_vector(vocab, seq.descs[b], up)[1])
    ia, ib, _ = (np.array(x) for x in zip(*m))
    ok = epipolar_error(seq.kps[a][ia], seq.kps[b][ib], seq.T[a], seq.T[b], K) < TOLERANCE
    print(f"figure pair: frames {a} and {b} (stamps {seq.stamps[a]}, {seq.stamps[b]}): {len(m)} matches in {c} comparisons "
          f"({100 * c / len(seq.descs[a]) ** 2:.1f} %), {ok.sum()} on the epipolar line")
    fig = plt.figure(figsize=(13, 4.6))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1.5, 1.5])
    ax = fig.add_subplot(grid[0])
    for kind, color in (("1 s apart", "#1f77b4"), ("revisit", "#ff7f0e")):
        ups, comp, found = zip(*curves[name][kind])
        ax.plot(ups, found, "o-", color=color, label=f"{kind}: matches found")
    ax.set_xlabel("levels up from the words (0 = the word itself)"); ax.set_ylabel("% of the good brute-force matches found")
    ax.set_ylim(0, 100)
    ax2 = ax.twinx()
    ax2.plot(ups, comp, "s--", color="#7f7f7f", label="comparisons")
    ax2.set_yscale("log"); ax2.set_ylabel("comparisons, % of brute force (log scale)")
    ax.axvline(up, color="black", lw=0.8, ls=":")
    ax.legend(fontsize=8, loc="upper left"); ax2.legend(fontsize=8, loc="lower right")
    ax.set_title(f"{name}: the level of the direct index", fontsize=10)
    for k, (idx, ttl) in enumerate(((a, "frame A"), (b, "frame B"))):
        axk = fig.add_subplot(grid[1 + k])
        img = orb.load_rectified(mav0, str(seq.stamps[idx]), settings, "LEFT")
        axk.imshow(img, cmap="gray"); axk.axis("off"); axk.set_title(ttl + " (1 s later)" if k else ttl, fontsize=10)
        pts = seq.kps[idx][ia if k == 0 else ib][:, :2]
        axk.scatter(pts[ok, 0], pts[ok, 1], s=14, c="#2ca02c", label=f"on the epipolar line ({ok.sum()})")
        axk.scatter(pts[~ok, 0], pts[~ok, 1], s=14, c="#d62728", label=f"off the line ({(~ok).sum()})")
        axk.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(Path(out) / "direct_index.png", dpi=120)
