"""Post 10: the real frame pairs of sim3_real.py in one figure: matches per pair, and the error of the Sim3 before and after
the refinement.

Run:  python3 sim3_figure.py <figure_dir> <name=sim3_real.json> [<name=sim3_real.json> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, RED, GREY = "#1f77b4", "#ff7f0e", "#d62728", "#7f7f7f"
figs = Path(sys.argv[1])
figs.mkdir(parents=True, exist_ok=True)
sets = [a.split("=", 1) for a in sys.argv[2:]]
rows = {name: json.load(open(path)) for name, path in sets}

fig, ax = plt.subplots(1, 3, figsize=(13, 4.0))
# 1. matches per pair
for k, (name, r) in enumerate(rows.items()):
    for kind, col, dx in (("revisit", BLUE, 0.0), ("elsewhere", RED, 0.0)):
        m = np.array(sorted(x["matches"] for x in r if x["kind"] == kind))
        ax[0].plot(np.arange(len(m)) + 1, m, "o-" if k == 0 else "s--", color=col, ms=3, lw=1, alpha=0.9, label=f"{name}, {'a revisit' if kind == 'revisit' else 'another place'}")
ax[0].axhline(20, color=GREY, ls=":", lw=1)
ax[0].text(25, 6, "20 matches", color=GREY, fontsize=8)
ax[0].set_xlabel("pair, sorted by matches")
ax[0].set_ylabel("matches (ratio test, with depth)")
ax[0].legend(fontsize=7)
ax[0].set_title("Matches of the pairs")
# 2. error of the pose of the pairs where RANSAC found a Sim3
for k, (name, r) in enumerate(rows.items()):
    f = [x for x in r if x["found"]]
    ax[1].scatter([1000 * x["trans_err_m"] for x in f], [x["rot_err_deg"] for x in f], s=18, color=ORANGE, marker="o" if k == 0 else "s", label=f"{name}: RANSAC only")
    ax[1].scatter([1000 * x["refined_trans_err_m"] for x in f], [x["refined_rot_err_deg"] for x in f], s=18, color=BLUE, marker="o" if k == 0 else "s", label=f"{name}: after the refinement")
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel("translation error [mm]")
ax[1].set_ylabel("rotation error [deg]")
ax[1].legend(fontsize=7)
ax[1].set_title("Sim3 of the pairs that found one")
# 3. inliers after the refinement
for k, (name, r) in enumerate(rows.items()):
    f = sorted(x["refined_inliers"] for x in r if x["found"])
    ax[2].plot(np.arange(len(f)) + 1, f, "o-" if k == 0 else "s--", color=BLUE, ms=3, lw=1, label=name)
ax[2].axhline(20, color=GREY, ls=":", lw=1)
ax[2].text(8, 11, "20 inliers", color=GREY, fontsize=8)
ax[2].set_xlabel("pair, sorted")
ax[2].set_ylabel("inliers after the refinement")
ax[2].legend(fontsize=7)
ax[2].set_title("The 20-inlier rule")
fig.tight_layout()
fig.savefig(figs / "sim3_real.png", dpi=140)
