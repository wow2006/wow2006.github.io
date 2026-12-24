---
title: "Post 03a3: cv2.stereoRectify on EuRoC, Checked Against EuRoC.yaml"
date: 2026-12-15T09:10:00+03:00
weight: 18
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - computer-vision
  - stereo
  - camera-calibration
  - python
  - cpp
---
In [post 03a](../post03a-stereo-rectification/) we saw what rectification does and what `cv2.stereoRectify` returns, and in [post 03a2](../post03a2-euroc-stereo-calibration/) we computed EuRoC's relative pose from the two `T_BS` matrices: a baseline of 0.110078 m, with the cameras 0.8184 degrees apart. This post makes the call itself, checks what rectification promises, and compares the result with ORB-SLAM2's `EuRoC.yaml`. [Post 03a4](../post03a4-rectifying-a-real-pair/) then rectifies a real pair.

All code is plain Python with NumPy, Matplotlib and OpenCV (`opencv-python`). Every number in this post comes from running these scripts.

## What We Will Learn

* What `cv2.stereoRectify` returns for the EuRoC pair, and how to check that the rectified cameras are parallel.
* How our rectification compares with ORB-SLAM2's `EuRoC.yaml`: the same rotations and baseline, a slightly different camera matrix.
* What `CALIB_ZERO_DISPARITY` changes, and which camera matrix tracking must use.

---

## 1. Rectify: The Call and Its Checks

Now the call itself:

{{< code file="slam/post03/euroc_stereo.py" region="rectify" title="cv2.stereoRectify with the EuRoC pair" >}}

The script prints the five matrices, checks what rectification promises, and compares them with [ORB-SLAM2's `EuRoC.yaml`](https://github.com/raulmur/ORB_SLAM2/blob/master/Examples/Stereo/EuRoC.yaml). That file uses OpenCV's `%YAML:1.0` format, so we read it with `cv2.FileStorage`:

{{< code file="slam/post03/rectify_calib.py" region="check" title="Check the rectified pair" >}}

{{< code file="slam/post03/rectify_calib.py" title="Full rectification script" >}}

```bash
python3 rectify_calib.py $EUROC/V1_02_medium/mav0 $EUROC/EuRoC.yaml
```

```text
OpenCV 5.1.0
R1 =
 [[ 0.999966 -0.001423  0.00808 ]
 [ 0.001366  0.999974  0.007056]
 [-0.008089 -0.007044  0.999942]] 
R2 =
 [[ 0.999963 -0.003626  0.007755]
 [ 0.00368   0.999968 -0.007036]
 [-0.00773   0.007064  0.999945]]
P1 =
 [[436.244296   0.       364.441235   0.      ]
 [  0.       436.244296 256.951675   0.      ]
 [  0.         0.         1.         0.      ]] 
P2 =
 [[436.244296   0.       364.441235 -48.020831]
 [  0.       436.244296 256.951675   0.      ]
 [  0.         0.         1.         0.      ]] 
Q =
 [[   1.          0.          0.       -364.441235]
 [   0.          1.          0.       -256.951675]
 [   0.          0.          0.        436.244296]
 [   0.          0.          9.08448    -0.      ]]

rectified focal length f = 436.2443 px, cx = 364.4412, cy = 256.9517
bf = -P2[0, 3] = 48.0208 px*m, baseline b = bf / f = 0.110078 m
R1 turns cam0 by 0.6198 deg, R2 turns cam1 by 0.6354 deg
max |R2 R R1^T - I| = 2.3e-13
R2 t = [-0.110078  0.       -0.      ] m  (only x is left)

ORB-SLAM2 EuRoC.yaml:
LEFT.P =
 [[435.204696   0.       367.451721   0.      ]
 [  0.       435.204696 252.200851   0.      ]
 [  0.         0.         1.         0.      ]] 
RIGHT.P =
 [[435.204696   0.       367.451721 -47.906394]
 [  0.       435.204696 252.200851   0.      ]
 [  0.         0.         1.         0.      ]]
Camera.bf = 47.9064, baseline = bf / fx = 0.110078 m
max |R1 - LEFT.R| = 5.7e-14, max |R2 - RIGHT.R| = 5.7e-14
ours minus EuRoC.yaml: f +1.0396 px, cx -3.0105 px, cy +4.7508 px, bf +0.1144
  alpha = -1: f = 456.7150, cx = 364.4412, cy = 256.9517, bf = 50.2742
  alpha =  0: f = 436.2443, cx = 364.4412, cy = 256.9517, bf = 48.0208
  alpha =  1: f = 313.1560, cx = 364.4412, cy = 256.9517, bf = 34.4715

without CALIB_ZERO_DISPARITY: cx left = 354.9567, cx right = 373.9257
bug, inverse transform: P2[0, 3] = +46.5081, so bf = -46.5081
bug, size given as (height, width): f = 420.0806, cx = 422.1916, cy = 196.3472
bug, raw fx instead of the rectified f: bf = 50.4876, every depth +5.14 %
```

Our rectification first:

* **The two rectifying rotations**: \(R_1\) turns cam0 by 0.6198 degrees, and \(R_2\) turns cam1 by 0.6354 degrees.
* **After the turn, the cameras are parallel**: \(R_2 R R_1^\top = I\) to \(2.3 \times 10^{-13}\).
* **The baseline lies on the new \(x\) axis**: \(R_2 t = (-0.110078, 0, 0)\) m.
* **\(P_1\) and \(P_2\) share \(K_{\text{new}}\)**, with \(f = 436.2443\) px. \(P_2\) adds \(-f b = -48.0208\), and dividing by \(f\) gives back \(b = 0.110078\) m.
* **\(Q\)** has \(1/b = 9.08448\) in its last row. That is how it turns a disparity into a depth.
* **Without `CALIB_ZERO_DISPARITY`**, the rectified principal points differ (354.96 and 373.93 px), and a point at infinity would have a disparity of \(c_{x,L} - c_{x,R}\), about \(-19\) px, instead of 0.

Now the comparison with ORB-SLAM2's `EuRoC.yaml`:

* **The rotations are identical**: \(R_1\) and \(R_2\) match `LEFT.R` and `RIGHT.R` to \(5.7 \times 10^{-14}\). Whoever made the file used the same calibration and the same rotation rule as OpenCV.
* **The baselines agree**: 0.110078 m in both.
* **The new camera matrix is different.** Ours has \(f\) larger by 1.04 px, and \(c_x\) and \(c_y\) shifted by 3.01 and 4.75 px, so `bf` is 0.1144 larger. No `alpha` value in OpenCV gives the file's matrix, so we do not know how it was made.

Does it matter? Not for correctness: both are rotated cameras with a slightly different zoom and shift. What matters is **consistency**: tracking must use the camera matrix and `bf` of the `P` that built the maps, as the file's own comment says. [Post 03a4](../post03a4-rectifying-a-real-pair/) checks that both align the rows.

## Key Takeaways

* `cv2.stereoRectify` turns cam0 by 0.6198 degrees and cam1 by 0.6354 degrees. After that, the cameras are parallel, the baseline lies on the new \(x\) axis, and \(P_2\) holds \(-f b = -48.0208\).
* The rotations in ORB-SLAM2's `EuRoC.yaml` match OpenCV's to \(10^{-13}\); its new camera matrix differs slightly from ours. Tracking must use the `P` that built the maps.

{{< quiz >}}
- q: 'After rectification with `CALIB_ZERO_DISPARITY`, which camera matrix should tracking use for projection and depth?'
  options:
    - 'The raw \(K\) of `cam0`, from `sensor.yaml`.'
    - 'The left 3 × 3 block of \(P_1\), with \(bf = -P_2[0, 3]\).'
    - 'The average of the raw \(K\) of both cameras.'
  answer: 1
  explain: 'The maps were built with \(P_1\) and \(P_2\) as the new camera matrices, so the rectified images follow them. With the raw \(f_x\), every EuRoC depth comes out 5.14 % too large.'
- q: 'What goes wrong without `CALIB_ZERO_DISPARITY`?'
  options:
    - 'The two rectified principal points \(c_x\) differ, so a point at infinity gets a disparity of about \(-19\) px instead of 0.'
    - '`stereoRectify` no longer returns \(R_1\) and \(R_2\), so the rectification maps cannot be built.'
    - 'The baseline term in \(P_2\) changes sign, so \(bf\) comes out negative and every depth flips.'
  answer: 0
  explain: 'The rectified principal points differ (354.96 and 373.93 px). With the flag, \(P_1\) and \(P_2\) share one \(K_{\text{new}}\); without it, a point at infinity has a disparity of \(c_{x,L} - c_{x,R}\) instead of 0.'
- q: 'How does the script check that the two rectified cameras are really parallel?'
  options:
    - 'It checks that \(R_1 = R_2\), so that both cameras were turned by the same rotation.'
    - 'It compares the two rectified images by eye, along a few horizontal lines.'
    - 'It checks that \(R_2 R R_1^\top = I\) (to \(2.3 \times 10^{-13}\)) and that \(R_2 t\) has only an \(x\) part.'
  answer: 2
  explain: 'After the turns, the relative rotation is the identity and the baseline lies on the new \(x\) axis: \(R_2 t = (-0.110078, 0, 0)\) m. \(R_1\) and \(R_2\) themselves differ: they turn cam0 by 0.6198 degrees and cam1 by 0.6354 degrees.'
{{< /quiz >}}

**Previous:** [Post 03a2: EuRoC's Stereo Calibration and the Relative Pose](../post03a2-euroc-stereo-calibration/)

**Next:** [Post 03a4: Rectifying a Real EuRoC Pair, Measured](../post03a4-rectifying-a-real-pair/)
