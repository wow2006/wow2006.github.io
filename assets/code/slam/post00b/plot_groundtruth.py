"""Post 00b: plot the EuRoC ground truth of one sequence, and compare the speed of all local sequences.

Run:  python3 plot_groundtruth.py <euroc root> [sequence name] [output_dir]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from euroc import read_groundtruth

ROOT = Path(sys.argv[1])
SEQ = sys.argv[2] if len(sys.argv) > 2 else "V1_02_medium"
OUT = Path(sys.argv[3] if len(sys.argv) > 3 else ".")
GT_COLOR = "#0072B2"


def speeds(seq):
    """Speed [m/s] from the velocity columns v_RS_R_x, y, z (columns 8 to 10) of the ground truth."""
    csv = ROOT / seq / "mav0" / "state_groundtruth_estimate0" / "data.csv"
    v = np.loadtxt(csv, delimiter=",", usecols=(8, 9, 10), comments="#")
    return np.linalg.norm(v, axis=1)


stamps, xyz, _ = read_groundtruth(ROOT / SEQ / "mav0" / "state_groundtruth_estimate0" / "data.csv")
seconds = (stamps - stamps[0]) / 1e9
print(f"{SEQ}: {len(stamps)} poses over {seconds[-1]:.2f} s, "
      f"path length {np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum():.2f} m")
for k, name in enumerate("xyz"):
    print(f"  {name}: {xyz[:, k].min():+.2f} .. {xyz[:, k].max():+.2f} m")
print(f"  start {xyz[0].round(3)}, end {xyz[-1].round(3)}, start-to-end {np.linalg.norm(xyz[-1] - xyz[0]):.2f} m")

print(f"\n{'sequence':16s} {'mean speed':>11s} {'max speed':>10s}  [m/s]")
for seq in sorted(p.parent.name for p in ROOT.glob("*/mav0")):
    s = speeds(seq)
    print(f"{seq:16s} {s.mean():11.2f} {s.max():10.2f}")

fig = plt.figure(figsize=(12, 5.4))
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.plot(*xyz.T, color=GT_COLOR, lw=1)
ax.plot(*xyz[0], "o", color="#333333", ms=8)
ax.plot(*xyz[-1], "s", color="#333333", ms=8)
ax.text(*xyz[0] + [0, 0, 0.12], "start, end", fontsize=10)
ax.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]", title=f"{SEQ}: ground truth (body frame B, world W)")
ax.set_box_aspect(np.ptp(xyz, axis=0))
ax.view_init(elev=28, azim=-55)

ax = fig.add_subplot(1, 2, 2)
ax.plot(xyz[:, 0], xyz[:, 1], color=GT_COLOR, lw=1)
ax.plot(*xyz[0, :2], "o", color="#333333", ms=8, label="start")
ax.plot(*xyz[-1, :2], "s", color="#333333", ms=8, label="end")
ax.set(xlabel="x [m]", ylabel="y [m]", aspect="equal", title="top view (x-y)")
ax.grid(color="#dddddd", lw=0.6)
ax.legend(loc="upper right", frameon=False)
fig.tight_layout()
fig.savefig(OUT / "groundtruth_v1_02.png", dpi=150)
print("\nsaved groundtruth_v1_02.png")
