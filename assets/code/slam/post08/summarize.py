"""Post 08: tables and figures from the runs of run_mapper.py and ba_variants.py (see run_all.sh).

Run:  python3 summarize.py <run_dir> <figure_dir>
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS, FIGS = Path(sys.argv[1]), Path(sys.argv[2])
FIGS.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, RED, GREEN, GREY, PURPLE = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#7f7f7f", "#9467bd"
MODES = ["tracking", "cull", "triangulate", "ba-poses-only", "ba", "full-no-ba", "full-no-cull", "full-orientation", "full"]
LABEL = {"tracking": "no local mapping", "cull": "point culling only", "triangulate": "triangulation only", "ba": "local BA only", "ba-poses-only": "local BA, poses only",
         "full-no-ba": "all but local BA", "full-no-cull": "all but culling", "full": "all stages", "full-orientation": "all stages + orientation check"}
STARTS = [11, 12, 13, 14, 15]


def load(mode, first):
    return json.loads((RUNS / f"{mode}_{first}.json").read_text(encoding="utf-8"))


# --- 1. the ablation: every mode, five start frames ----------------------------------------------------------------------
# #region ablation
print("mode                    ATE online [mm]: median (min - max) | ATE keyframes | keyframes | points | frames lost | time")
ate = {}
for mode in MODES:
    r = [load(mode, s) for s in STARTS]
    a = np.array([x["ate_online_mm"] for x in r])
    ate[mode] = a
    print(f"{LABEL[mode]:<24}{np.median(a):6.1f} ({a.min():5.1f} - {a.max():5.1f}) | "
          f"{np.median([x['ate_keyframes_mm'] for x in r]):5.1f} | {np.median([x['keyframes_final'] for x in r]):4.0f} | "
          f"{np.median([x['points_final'] for x in r]):6.0f} | {sum(x['lost_frames'] for x in r)} | {np.median([x['wall_s'] for x in r]):4.0f} s")
r0 = load("full", STARTS[0])
print(f"\n{r0['frames']} frames per run = {r0['frames'] / 10:.0f} s, path length {r0['path_m']:.1f} m (ground truth), 5 starts 0.1 s apart")
# #endregion ablation

fig, ax = plt.subplots(figsize=(7.5, 3.6))
y = np.arange(len(MODES))
med = np.array([np.median(ate[m]) for m in MODES])
lo, hi = np.array([ate[m].min() for m in MODES]), np.array([ate[m].max() for m in MODES])
colors = [GREY, ORANGE, ORANGE, BLUE, BLUE, PURPLE, PURPLE, GREEN, GREEN]
ax.barh(y, med, color=colors, alpha=0.8)
ax.errorbar(med, y, xerr=[med - lo, hi - med], fmt="none", ecolor="black", capsize=3, lw=1)
for yi, m in zip(y, med):
    ax.text(m + 1.5, yi + 0.3, f"{m:.1f}", fontsize=8, va="center")
ax.set_yticks(y)
ax.set_yticklabels([LABEL[m] for m in MODES], fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("ATE [mm]: median of 5 starts, whiskers min to max")
fig.tight_layout()
fig.savefig(FIGS / "ablation.png", dpi=120)

# --- 2. what the stages did, in the run with all of them (first start) --------------------------------------------------
log = r0["kf_log"]
tot = Counter()
for k in log:
    tot["new stereo points (tracking)"] += k.get("new stereo points", 0)
    for name, v in k.get("culled points", {}).items():
        tot["culled: " + name] += v
    for name, v in k.get("triangulation", {}).items():
        tot["tri: " + name] += v
    for name, v in k.get("fusion", {}).items():
        tot["fusion: " + name] += v
    if "ba" in k:
        tot["BA calls"] += 1
        tot["BA observations"] += k["ba"]["observations"]
        tot["BA outliers"] += k["ba"]["outliers"]
    tot["keyframes culled"] += len(k.get("culled keyframes", []))
# #region stage_totals
print(f"\nstages, all of them on, {len(log)} keyframes created, {r0['keyframes_final']} left, {r0['points_final']} points left:")
for name, v in sorted(tot.items()):
    print(f"  {name:<52}{v:>8}")
# #endregion stage_totals
ba = [k["ba"] for k in log if "ba" in k]
print(f"\nlocal BA calls {len(ba)}: local keyframes median {np.median([b['local keyframes'] for b in ba]):.0f}, fixed keyframes "
      f"median {np.median([b['fixed keyframes'] for b in ba]):.0f}, points median {np.median([b['points'] for b in ba]):.0f}, "
      f"observations median {np.median([b['observations'] for b in ba]):.0f}; outliers {100 * sum(b['outliers'] for b in ba) / sum(b['observations'] for b in ba):.2f} % of the observations; "
      f"reprojection RMSE {np.median([b['rmse before'] for b in ba]):.2f} -> {np.median([b['rmse after'] for b in ba]):.2f} px (median); "
      f"time per keyframe of local mapping: median {1000 * np.median([k['time'] for k in log]):.0f} ms, 95th percentile {1000 * np.percentile([k['time'] for k in log], 95):.0f} ms")
shares = np.concatenate([k.get("redundant share", []) for k in log])
print(f"keyframe culling: {len(shares)} tests of a neighbouring keyframe; share of redundant close points: median {np.median(shares):.2f}, "
      f"95th percentile {np.percentile(shares, 95):.2f}; share above 0.9: {np.sum(shares > 0.9)} tests ({tot['keyframes culled']} keyframes culled)")
for mode in ("tracking", "full"):
    lg = load(mode, STARTS[0])["kf_log"]
    print(f"{mode}: keyframes created {len(lg)}; points in the map at the end of the local mapping of the last keyframe {lg[-1]['points in map']}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for mode, color in (("tracking", GREY), ("ba", BLUE), ("full-no-cull", ORANGE), ("full", GREEN)):
    lg = load(mode, STARTS[0])["kf_log"]
    t = (np.array([k["stamp"] for k in lg]) - lg[0]["stamp"]) / 1e9
    ax[0].plot(t, [k["points in map"] for k in lg], color=color, label=LABEL[mode])
    ax[1].plot(t, [k["keyframes in map"] for k in lg], color=color, label=LABEL[mode])
ax[0].set_ylabel("map points"); ax[1].set_ylabel("keyframes in the map")
ax[0].set_yscale("log")
for a in ax:
    a.set_xlabel("time [s]")
ax[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGS / "map_growth.png", dpi=120)

fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.hist(shares, bins=np.linspace(0, 1, 41), color=BLUE, alpha=0.8)
ax.axvline(0.9, color=RED, ls="--", label="0.9: culled above")
ax.set_xlabel("share of the close points of a keyframe that 3 other keyframes see")
ax.set_ylabel("tests"); ax.set_yscale("log"); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGS / "keyframe_culling.png", dpi=120)

# --- 3. local BA against ground truth ------------------------------------------------------------------------------------
rows = json.loads((RUNS / "ba_variants.json").read_text(encoding="utf-8"))
print(f"\nlocal BA against ground truth: {len(rows)} calls")
for key in ("start", "poses only", "joint"):
    t = np.array([row[key] for row in rows])
    p = np.array([row["reproj " + ("start" if key == "start" else key)] for row in rows])
    print(f"  {key:>10}: error of the free keyframes: median {np.median(t):.1f} mm (mean {t.mean():.1f}), "
          f"reprojection RMSE median {np.median(p):.2f} px")
for key in ("pose shift poses only", "pose shift joint", "point shift joint", "points moved more than 1 cm"):
    v = np.array([row[key] for row in rows])
    print(f"  {key}: median over the calls {np.median(v):.2f}, 95th percentile {np.percentile(v, 95):.2f}")
joint_better = np.mean([row["joint"] < row["start"] for row in rows])
po_better = np.mean([row["poses only"] < row["start"] for row in rows])
jp = np.mean([row["joint"] < row["poses only"] for row in rows])
print(f"  joint better than start in {100 * joint_better:.0f} % of the calls, poses only better than start in {100 * po_better:.0f} %, joint better than poses only in {100 * jp:.0f} %")
