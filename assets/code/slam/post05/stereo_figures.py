"""Post 05: figures that follow one left keypoint through the stereo matcher. The row search with its four filters,
the SAD window slid along the row, the idea of the parabola, and the SAD median test over all matches.

Run:  python3 stereo_figures.py <sequence>/mav0 <timestamp> <EuRoC.yaml> [output_dir]
"""
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import stereo_common as sc
import orb_common as orb

MAV0, STAMP, SETTINGS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
OUT = Path(sys.argv[4] if len(sys.argv) > 4 else ".")
ORANGE, BLUE, RED, GREEN, GREY = "#ff7f0e", "#1f77b4", "#d62728", "#2ca02c", "#7f7f7f"

img_l = orb.load_rectified(MAV0, STAMP, SETTINGS, "LEFT")
img_r = orb.load_rectified(MAV0, STAMP, SETTINGS, "RIGHT")
left, right = orb.extract(img_l), orb.extract(img_r)
kps_l, kps_r = left[1], right[1]
u_right, depth, _, _ = sc.compute_stereo_matches(left, right)
valid = ~np.isnan(depth)
disparity = kps_l[:, 0] - u_right
scales = [orb.SCALE_FACTOR ** k for k in range(orb.N_LEVELS)]
max_disp = sc.BF / sc.BASELINE

# The keypoint of the median disparity: the same one as sad_parabola.png in stereo_demo.py.
i = int(np.flatnonzero(valid)[np.argsort(disparity[valid])[len(np.flatnonzero(valid)) // 2]])
u, v, level = kps_l[i, 0], kps_l[i, 1], int(kps_l[i, 2])
s = scales[level]
print(f"keypoint {i}: u = {u:.1f}, v = {v:.1f}, level {level}, u_right = {u_right[i]:.1f}, "
      f"disparity {disparity[i]:.2f} px, depth {depth[i]:.2f} m")

# --- 1. The row search: which right keypoints survive which filter --------------------------------------------------
# The same tests as best_candidate() in stereo_common.py, kept apart so we can colour each right keypoint.
in_band, level_ok, in_range = [], [], []
for j, (ur, vr, lr, _, _) in enumerate(kps_r):
    band = sc.ROW_BAND_SCALE * scales[int(lr)]
    if not (math.floor(vr - band) <= round(v) <= math.ceil(vr + band)):
        continue
    in_band.append(j)
    if abs(int(lr) - level) > sc.LEVEL_TOLERANCE:
        continue
    level_ok.append(j)
    if u - max_disp <= ur <= u:
        in_range.append(j)
hamming = {j: orb.hamming(left[2][i], right[2][j]) for j in in_range}
winner, best = sc.best_candidate(kps_l[i], left[2][i], kps_r, right[2], scales, max_disp)
assert winner == min(hamming, key=hamming.get) and best == hamming[winner]
print(f"right keypoints: {len(in_band)} in the row band, {len(level_ok)} of them on levels {level - 1} to "
      f"{level + 1}, {len(in_range)} inside the disparity range; Hamming distances "
      f"{sorted(hamming.values())}, winner {best} bits")

X0, X1 = max(0, int(u - max_disp) - 25), min(img_l.shape[1], int(u) + 60)     # the whole search range
Y0, Y1 = int(v) - 45, int(v) + 45
ZX0, ZX1, ZY0, ZY1 = int(u) - 49, int(u) + 7, int(v) - 13, int(v) + 12          # the zoom on the candidates


def colour_of(j):
    return GREEN if j == winner else (BLUE if hamming[j] < sc.MAX_DESCRIPTOR_DISTANCE else RED)


fig = plt.figure(figsize=(13, 4.9))
gs = fig.add_gridspec(2, 2, width_ratios=[1.9, 1], hspace=0.3, wspace=0.06)
ax_l, ax_r, ax_z = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])

ax_l.imshow(img_l, cmap="gray", vmin=0, vmax=255)
ax_l.plot(u, v, "o", ms=9, mfc="none", mec=ORANGE, mew=2)
ax_l.axvline(u, color=ORANGE, ls="--", lw=1)
ax_l.set_title(f"left image: one keypoint (orange circle), level {level}, at u_L = {u:.1f}", fontsize=10)

ax_r.imshow(img_r, cmap="gray", vmin=0, vmax=255)
ax_r.set_title("right image: the search covers one row, from u_L − d_max to u_L", fontsize=10)


def draw_right(ax, zoom):
    """Shade the forbidden parts and draw the right keypoints by the filter that stops them."""
    ax.axvspan(u, 10_000, color=RED, alpha=0.18, lw=0)                           # negative disparity
    ax.axvspan(-10_000, u - max_disp, color=RED, alpha=0.18, lw=0)               # closer than one baseline
    ax.axvline(u, color=ORANGE, ls="--", lw=1)
    ax.axhline(v, color=ORANGE, ls="--", lw=1)
    other = [j for j in range(len(kps_r)) if j not in in_band]
    ax.plot(kps_r[other, 0], kps_r[other, 1], "x", color="white", ms=4, mew=0.8, alpha=0.8)
    wrong_level = [j for j in in_band if j not in level_ok]
    ax.plot(kps_r[wrong_level, 0], kps_r[wrong_level, 1], "o", ms=5, mfc="none", mec="#bbbbbb", mew=1)
    if zoom:                                                                     # each keypoint's own row band
        for j in level_ok:
            band = sc.ROW_BAND_SCALE * scales[int(kps_r[j, 2])]
            ax.plot([kps_r[j, 0]] * 2, [kps_r[j, 1] - band, kps_r[j, 1] + band], color="#ffd28a", lw=1.2)
    out_range = [j for j in level_ok if j not in in_range]
    ax.plot(kps_r[out_range, 0], kps_r[out_range, 1], "s", ms=5, mfc="none", mec=RED, mew=1.2)
    for j in in_range:
        ax.plot(kps_r[j, 0], kps_r[j, 1], "o", ms=7 if j == winner else 5, color=colour_of(j), mec="white", mew=0.6)


draw_right(ax_r, False)
ax_r.text(u - max_disp + 3, Y1 - 6, "u_L − d_max", color="white", fontsize=9)
ax_r.text(u - 3, Y1 - 6, "u_L", color="white", fontsize=9, ha="right")
ax_r.add_patch(Rectangle((ZX0, ZY0), ZX1 - ZX0, ZY1 - ZY0, fill=False, ec="yellow", lw=1.2))
for ax in (ax_l, ax_r):
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y1, Y0)
    ax.set_xticks([])
    ax.set_yticks([])

ax_z.imshow(img_r, cmap="gray", vmin=0, vmax=255)
draw_right(ax_z, True)
ordered = sorted(in_range, key=lambda j: kps_r[j, 0])
label_x = np.linspace(ZX0 + 4, ZX1 - 10, len(ordered))                          # labels in one row, spread out
for lxp, j in zip(label_x, ordered):
    ax_z.annotate(f"{hamming[j]}", (kps_r[j, 0], kps_r[j, 1]), (lxp, ZY0 + 2.2), ha="center", va="center",
                  fontsize=9, color="white", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.2", fc=colour_of(j), ec="none"),
                  arrowprops=dict(arrowstyle="-", color=colour_of(j), lw=1))
ax_z.annotate("", (u_right[i], ZY1 - 1.2), (u, ZY1 - 1.2), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
ax_z.text(u_right[i] - 1, ZY1 - 1.2, f"d = {disparity[i]:.1f} px", color=ORANGE, ha="right", va="center",
          fontsize=9, fontweight="bold")
ax_z.set_xlim(ZX0, ZX1)
ax_z.set_ylim(ZY1, ZY0)
ax_z.set_xticks([])
ax_z.set_yticks([])
ax_z.set_title("zoom (yellow box): Hamming distance [bits]", fontsize=10)
for side in ax_z.spines.values():
    side.set_edgecolor("yellow")

handles = [
    Line2D([], [], color=ORANGE, ls="--", label="row and column of the left keypoint"),
    Rectangle((0, 0), 1, 1, color=RED, alpha=0.3, label="outside the disparity range"),
    Line2D([], [], color="#ffd28a", lw=1.5, label=r"a keypoint's row band, $\pm 2 \times 1.2^{\mathrm{level}}$ px"),
    Line2D([], [], ls="none", marker="x", color=GREY, label="band misses the row"),
    Line2D([], [], ls="none", marker="o", mfc="none", mec="#999999", label=f"level not {level - 1} to {level + 1}"),
    Line2D([], [], ls="none", marker="s", mfc="none", mec=RED, label="right of u_L"),
    Line2D([], [], ls="none", marker="o", color=RED, label=f"candidate, ≥ {sc.MAX_DESCRIPTOR_DISTANCE} bits"),
    Line2D([], [], ls="none", marker="o", color=BLUE, label=f"candidate, < {sc.MAX_DESCRIPTOR_DISTANCE} bits"),
    Line2D([], [], ls="none", marker="o", color=GREEN, label="winner: smallest distance"),
]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.2)
fig.savefig(OUT / "row_search.png", dpi=130)

# --- 2. The SAD window slid along the row ---------------------------------------------------------------------------
lx, ly, rx = round(u / s), round(v / s), round(u_right[i] / s)
H, SH = sc.HALF, sc.SHIFT
pyr_l, pyr_r = left[0][level], right[0][level]
win_l = pyr_l[ly - H:ly + H + 1, lx - H:lx + H + 1].astype(np.int32)
strip = pyr_r[ly - H:ly + H + 1, rx - SH - H:rx + SH + H + 1].astype(np.int32)
sads = [sc.sad_window(pyr_l, lx, pyr_r, rx + k, ly) for k in range(-SH, SH + 1)]
k_best = int(np.argmin(sads)) - SH
k_bad = SH - 1                                                                   # a clearly wrong shift, not an end


def diff_at(k):
    """|left window - right window| at shift k, each minus its own centre pixel."""
    w = pyr_r[ly - H:ly + H + 1, rx + k - H:rx + k + H + 1].astype(np.int32)
    return np.abs((win_l - win_l[H, H]) - (w - w[H, H]))


d_best, d_bad = diff_at(k_best), diff_at(k_bad)
vmax = max(d_best.max(), d_bad.max())
g0, g1 = min(win_l.min(), strip.min()), max(win_l.max(), strip.max())         # contrast stretched, same for both
fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), gridspec_kw={"width_ratios": [1, 1.9, 1, 1]})
axes[0].imshow(win_l, cmap="gray", vmin=g0, vmax=g1, interpolation="nearest")
axes[0].plot(H, H, "o", color=ORANGE, ms=5)
axes[0].set_title(f"left window\n{2 * H + 1} × {2 * H + 1} px on level {level}", fontsize=10)
axes[1].imshow(strip, cmap="gray", vmin=g0, vmax=g1, interpolation="nearest")
for k, style, colour in ((k_bad, "--", RED), (k_best, "-", GREEN)):
    axes[1].add_patch(Rectangle((SH + k - 0.5, -0.5), 2 * H + 1, 2 * H + 1, fill=False, ls=style, ec=colour,
                                lw=2))
    axes[1].plot(SH + k + H, H, "o", color=colour, ms=5)
axes[1].annotate("", (2 * SH + H + 0.3, -2.2), (H - 0.3, -2.2), arrowprops=dict(arrowstyle="<->", color="black"))
axes[1].text(SH + H, -2.6, f"window centre: shift −{SH} … +{SH}", ha="center", va="bottom", fontsize=9)
axes[1].set_ylim(2 * H + 0.5, -4.5)
axes[1].axis("off")
axes[1].set_title("right image, same row", fontsize=10)
axes[2].imshow(d_best, cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
axes[2].set_title(f"shift {k_best:+d} (green)\nSAD = {sads[k_best + SH]}", fontsize=10, color=GREEN)
im = axes[3].imshow(d_bad, cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
axes[3].set_title(f"shift {k_bad:+d} (red)\nSAD = {sads[k_bad + SH]}", fontsize=10, color=RED)
for ax in (axes[0], axes[2], axes[3]):
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(im, ax=axes[2:], fraction=0.03, pad=0.02, label="|left − right| [grey levels]")
fig.savefig(OUT / "sad_slide.png", dpi=130, bbox_inches="tight")
print(f"SAD along the row: best shift {k_best:+d} (SAD {sads[k_best + SH]}), shift {k_bad:+d} "
      f"(SAD {sads[k_bad + SH]})")

# --- 3. The idea of the parabola (made-up SAD values) ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
for ax, (s_minus, s_zero, s_plus) in zip(axes, ((300, 100, 300), (160, 100, 300))):
    delta = (s_minus - s_plus) / (2 * (s_minus + s_plus - 2 * s_zero))
    xs = np.linspace(-1.3, 1.3, 100)
    ax.plot(xs, np.polyval(np.polyfit([-1, 0, 1], [s_minus, s_zero, s_plus], 2), xs), color=ORANGE)
    ax.plot([-1, 0, 1], [s_minus, s_zero, s_plus], "o", color=BLUE, zorder=3)
    for x, y, name in ((-1, s_minus, "S_-"), (0, s_zero, "S_0"), (1, s_plus, "S_+")):
        ax.annotate(f"${name} = {y}$", (x, y), (8, 4), textcoords="offset points", fontsize=10, color=BLUE)
    ax.axvline(delta, color=RED, ls="--")
    ax.text(delta, 380, f" $\\delta = {delta:+.2f}$", color=RED, fontsize=10, va="top")
    ax.set_xticks([-1, 0, 1])
    ax.set_xlabel("shift around the best integer shift [px]")
    ax.set_ylim(0, 400)
axes[0].set_title("equal neighbours: the minimum stays on the pixel", fontsize=10)
axes[1].set_title("lower left neighbour: the minimum moves left", fontsize=10)
axes[0].set_ylabel("SAD")
fig.tight_layout()
fig.savefig(OUT / "parabola_idea.png", dpi=130)

# --- 4. The median test over all matches ----------------------------------------------------------------------------
_, _, sad_all, _ = sc.compute_stereo_matches(left, right, outlier_rejection=False)
sad_all = sad_all[~np.isnan(sad_all)]
median = np.sort(sad_all)[len(sad_all) // 2]                                     # the upper median, as the matcher
limit = sc.OUTLIER_FACTOR * median
CLIP = 2500
kept, dropped = sad_all[sad_all <= limit], sad_all[sad_all > limit]
bins = np.arange(0, CLIP + 50, 50)
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.hist([np.minimum(kept, CLIP - 1), np.minimum(dropped, CLIP - 1)], bins=bins, stacked=True, color=[BLUE, RED],
        label=[f"kept: {len(kept)}", f"dropped: {len(dropped)}"])
ax.axvline(median, color="black", ls=":", label=f"median SAD {median:.0f}")
ax.axvline(limit, color=RED, ls="--", label=f"limit 2.1 × median = {limit:.0f}")
ax.set_xlabel(f"SAD of the match (the last bar holds every SAD ≥ {CLIP})")
ax.set_ylabel("matches")
ax.set_title(f"{len(sad_all)} matches after the SAD step", fontsize=10)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "median_test.png", dpi=130)
print(f"median test: {len(sad_all)} matches, median SAD {median:.0f}, limit {limit:.1f}, kept {len(kept)}, "
      f"dropped {len(dropped)}, {int((sad_all >= CLIP).sum())} with SAD >= {CLIP}")
