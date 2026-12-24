"""Post 10: one table of the runs of run_loop.py: ATE of the keyframes and of the per-frame (online) poses, the loops, the map.

Run:  python3 loop_table.py <name=run.pkl> [<name=run.pkl> ...]
"""
import pickle
import sys

print(f"{'run':18s} {'loops':>5s} {'keyframes':>9s} {'points':>7s} {'ATE keyframes [mm]':>19s} {'ATE per frame [mm]':>19s} {'max kf error [mm]':>18s} {'time [s]':>8s}")
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    r = pickle.load(open(path, "rb"))
    loops = ", ".join(f"{a}->{b}" for a, b in r["loops"]) or "none"
    print(f"{name:18s} {len(r['loops']):5d} {r['keyframes_final']:9d} {r['points_final']:7d} {r['ate_keyframes_mm']:19.1f} {r['ate_online_mm']:19.1f} "
          f"{1000 * r['kf_err'].max():18.0f} {r['wall_s']:8.0f}   loops: {loops}")
