"""Post 09: our EPnP against OpenCV's EPnP (the only use of OpenCV in this folder), on random scenes without outliers.

Run:  python3 check_epnp.py
"""
import cv2
import numpy as np

import reloc_common as rc

rng = np.random.default_rng(1)
K = np.array([[rc.FX, 0, rc.CX], [0, rc.FY, rc.CY], [0, 0, 1.0]])
print("camera position error against the truth [mm] over 300 random scenes, noise 0.5 px: median (90th percentile)")
for n in (4, 6, 30):
    ours, theirs, same = [], [], []
    for _ in range(300):
        R = cv2.Rodrigues(rng.normal(size=3) * 0.3)[0]
        t = rng.normal(size=3) * 0.5
        pw = rng.uniform(-2, 2, (n, 3)) + np.array([0.0, 0.0, 5.0])
        pc = pw @ R.T + t
        uv = np.c_[rc.FX * pc[:, 0] / pc[:, 2] + rc.CX, rc.FY * pc[:, 1] / pc[:, 2] + rc.CY] + rng.normal(size=(n, 2)) * 0.5
        sol = rc.epnp(pw, uv)
        ok, rv, tv = cv2.solvePnP(pw, uv, K, None, flags=cv2.SOLVEPNP_EPNP)
        c0 = -R.T @ t
        ours.append(np.linalg.norm(-sol[0].T @ sol[1] - c0))
        theirs.append(np.linalg.norm(-cv2.Rodrigues(rv)[0].T @ tv.ravel() - c0))
        same.append(np.linalg.norm(-sol[0].T @ sol[1] + cv2.Rodrigues(rv)[0].T @ tv.ravel()))
    f = lambda a: f"{1000 * np.median(a):6.1f} ({1000 * np.percentile(a, 90):7.1f})"
    print(f"  {n:2d} points: ours {f(ours)}   OpenCV {f(theirs)}   distance between the two answers {f(same)}")
