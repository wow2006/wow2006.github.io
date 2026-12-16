"""Post 00b: what is inside an EuRoC sequence (ASL format)?

Walks one sequence folder and prints what every sensor folder holds, then a one-line summary
for every sequence found next to it.
Run:  python3 euroc_tour.py <euroc root> [sequence name]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from euroc import read_cam_csv, read_groundtruth, read_yaml_list, read_yaml_value

ROOT = Path(sys.argv[1])
SEQ = sys.argv[2] if len(sys.argv) > 2 else "V1_02_medium"


def rows(csv):
    with open(csv, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip() and not line.startswith("#"))


def header(csv):
    with open(csv, encoding="utf-8") as f:
        return f.readline().strip()


# #region layout
mav0 = ROOT / SEQ / "mav0"
print(f"{SEQ}/mav0")
for item in sorted(mav0.iterdir()):
    if item.is_file():
        print(f"  {item.name:30s} {item.read_text().strip()}")
        continue
    kind = read_yaml_value(item / "sensor.yaml", "sensor_type")
    files = sorted(p.name + ("/" if p.is_dir() else "") for p in item.iterdir() if not p.name.startswith("."))
    extra = f"{rows(item / 'data.csv')} rows in data.csv" if (item / "data.csv").exists() else ""
    print(f"  {item.name + '/':30s} {kind:16s} {' '.join(files):32s} {extra}")
# #endregion layout

# #region numbers
cam0 = mav0 / "cam0"
print(f"\ncam0/data.csv header: {header(cam0 / 'data.csv')}")
with open(cam0 / "data.csv", encoding="utf-8") as f:
    print(f"cam0/data.csv line 1: {f.readlines()[1].strip()}")
stamps = read_cam_csv(cam0 / "data.csv")
image = cv2.imread(str(cam0 / "data" / f"{stamps[0]}.png"), cv2.IMREAD_UNCHANGED)
channels = 1 if image.ndim == 2 else image.shape[2]
print(f"first cam0 image: {image.shape[1]} x {image.shape[0]} pixels, {channels} channel, {image.dtype}")
print(f"sensor.yaml: rate_hz {read_yaml_value(cam0 / 'sensor.yaml', 'rate_hz')}, "
      f"resolution {[int(v) for v in read_yaml_list(cam0 / 'sensor.yaml', 'resolution')]}")
dt = np.diff(stamps)
print(f"cam0 period: median {np.median(dt) / 1e6:.6f} ms ({1e9 / np.median(dt):.3f} Hz), "
      f"min {dt.min() / 1e6:.6f} ms, max {dt.max() / 1e6:.6f} ms")
print(f"cam0 duration: {(stamps[-1] - stamps[0]) / 1e9:.2f} s")
stamps1 = read_cam_csv(mav0 / "cam1" / "data.csv")
both = np.intersect1d(stamps, stamps1)
print(f"cam0 {len(stamps)} images, cam1 {len(stamps1)} images, same timestamp in both: {len(both)}")
gt_ns, gt_xyz, _ = read_groundtruth(mav0 / "state_groundtruth_estimate0" / "data.csv")
print(f"ground truth: {len(gt_ns)} poses, median period {np.median(np.diff(gt_ns)) / 1e6:.6f} ms, "
      f"starts {(gt_ns[0] - stamps[0]) / 1e9:.3f} s after the first image, "
      f"ends {(stamps[-1] - gt_ns[-1]) / 1e9:.3f} s before the last one")
# #endregion numbers

print(f"\n{'sequence':16s} {'cam0':>5s} {'cam1':>5s} {'both':>5s} {'seconds':>8s} {'gt poses':>9s} "
      f"{'gt path [m]':>12s}")
for seq in sorted(p.parent.name for p in ROOT.glob("*/mav0")):
    m = ROOT / seq / "mav0"
    c0, c1 = read_cam_csv(m / "cam0" / "data.csv"), read_cam_csv(m / "cam1" / "data.csv")
    g_ns, g_xyz, _ = read_groundtruth(m / "state_groundtruth_estimate0" / "data.csv")
    path = np.linalg.norm(np.diff(g_xyz, axis=0), axis=1).sum()
    print(f"{seq:16s} {len(c0):5d} {len(c1):5d} {len(np.intersect1d(c0, c1)):5d} "
          f"{(c0[-1] - c0[0]) / 1e9:8.2f} {len(g_ns):9d} {path:12.2f}")
