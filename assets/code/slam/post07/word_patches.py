"""Post 07: what a visual word looks like. The image patches around the keypoints whose descriptors fall into one word.

Run:  python3 word_patches.py <sequence>/mav0 <EuRoC.yaml> <cache_of_that_sequence> <vocabulary.npz> <output_dir>
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "post04"))
import orb_common as orb
import bow
from cache_features import load_frame

mav0, settings, cache, vocab_path, out = sys.argv[1:6]
vocab = bow.load_vocabulary(vocab_path)
stamps = sorted(int(p.stem) for p in Path(cache).glob("[0-9]*[0-9].npz"))[::3]       # every 30th frame of the sequence
SIZE, N_WORDS, N_PATCHES = 31, 6, 14                  # a patch is 31 x 31 pixels in the keypoint's own pyramid level

members = {}                                          # word -> list of (stamp, keypoint index)
frames = {}
for s in stamps:
    kps, desc, _, _ = load_frame(cache, s)
    frames[s] = kps
    leaf, _ = vocab.descend(desc)
    for i, w in enumerate(vocab.word[leaf]):
        members.setdefault(int(w), []).append((s, i))
crowded = sorted(members, key=lambda w: -len(members[w]))[:60]
rng = np.random.default_rng(3)
words = sorted(rng.choice(crowded, N_WORDS, replace=False), key=lambda w: -len(members[w]))
print("words shown:", {int(w): len(members[w]) for w in words}, "of", sum(len(v) for v in members.values()), "descriptors")


def patch(image, kp):
    """The patch the descriptor was computed on: turned by the keypoint angle, scaled back to its pyramid level."""
    x, y, octave, angle, _ = kp
    scale = orb.SCALE_FACTOR ** octave
    M = cv2.getRotationMatrix2D((float(x), float(y)), float(angle), 1.0 / scale)          # shrink by the level scale
    M[:, 2] += (SIZE / 2 - x, SIZE / 2 - y)
    return cv2.warpAffine(image, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR)


images = {}
fig, axes = plt.subplots(N_WORDS, N_PATCHES, figsize=(N_PATCHES * 0.9, N_WORDS * 1.0))
for r, w in enumerate(words):
    for c, j in enumerate(rng.choice(len(members[w]), N_PATCHES, replace=False)):
        s, i = members[w][j]
        if s not in images:
            images[s] = orb.load_rectified(mav0, str(s), settings, "LEFT")
        axes[r, c].imshow(patch(images[s], frames[s][i]), cmap="gray", vmin=0, vmax=255)
        axes[r, c].axis("off")
    axes[r, 0].set_title(f"word {r + 1}: {len(members[w])} descriptors", fontsize=8, loc="left")
fig.tight_layout(pad=0.3)
fig.savefig(Path(out) / "word_patches.png", dpi=140)
