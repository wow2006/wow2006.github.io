---
title: "Post 03a: Stereo Rectification, Making Matches Lie on One Row"
date: 2026-12-15T09:00:00+03:00
weight: 6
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

In [post 02](../post02-lens-distortion/) we removed lens distortion from one camera. ORB-SLAM2's stereo example uses the *same* maps for a second job: it **rectifies** the pair, so a point appears on the same row in both images.

We start with why two cameras give depth and why the match must lie on a line. Then we rectify a real EuRoC pair and measure the rows. [Post 03b](../post03b-depth-from-disparity/) turns them into depth.

All code is plain Python with NumPy, Matplotlib and OpenCV (`opencv-python`). Every number in this post comes from running these scripts.

## What We Will Learn

* Why a second camera gives depth in metres from one frame, and why the match must lie on one (epipolar) line.
* What rectification does, and what `cv2.stereoRectify` returns: \(R_1, R_2, P_1, P_2, Q\).
* EuRoC's baseline (0.110078 m) and the rotation between its cameras (0.8184 degrees), from the two `T_BS` matrices.
* How well rectification works on a real pair: the median row difference of matches drops from 12.67 px to 0.12 px.

---

## 1. Two Eyes, One Depth

Hold a finger in front of your face and close one eye, then the other. The finger jumps sideways; the closer it is, the bigger the jump.

A stereo camera does the same. Two cameras sit a known distance \(b\) apart, the **baseline**, and see the same point at slightly different pixels. The shift is the **disparity** \(d\). Because \(b\) is in metres, every stereo match gives a depth in metres from one frame, which a single camera cannot do (see [post 00a](../post00a-what-is-slam/)).

To get there, we need two things:

1. **Find the match.** For a pixel in the left image, find the same point in the right image.
2. **Turn the match into depth.** That is the easy part: one division (post 03b).

The first is the hard part, and sections 2 to 5 make it cheap.

## 2. Epipolar Geometry: From an Area to a Line

Take one pixel \(x_L\) in the left image. A pixel gives only a direction: the 3D point is somewhere on the ray through \(x_L\).

<img src="/images/slam/post03/epipolar.svg" alt="Two cameras looking at a scene. A blue ray leaves the left camera through pixel x_L of the left image, with three possible 3D points marked X? on it. Dashed lines join each candidate to the right camera; they cross the right image at three points that all lie on one orange line, the epipolar line" class="center">

*Every candidate point on the left ray lands on the same orange line in the right image.*

Now look at that ray from the right camera. Every candidate point on it projects to a different pixel, but all those pixels lie on **one line**, the **epipolar line**. The two camera centers and the ray span one plane, and that plane cuts the right image in a line.{{< sidenote >}}The *epipole* is where one camera's center appears in the other image, and every epipolar line passes through it. Two parallel cameras see each other's center at infinity, so their epipolar lines never meet.{{< /sidenote >}}

This is the **epipolar constraint**. Without it, the match for \(x_L\) could be anywhere in the 752 × 480 image. With it, we search along one line.

The constraint is one 3 × 3 matrix \(F\), the **fundamental matrix**: every correct match satisfies \(\tilde{x}_R^\top F\, \tilde{x}_L = 0\).{{< sidenote >}}\(\tilde{x} = (u, v, 1)\) is the pixel in *homogeneous coordinates*: the pixel with a 1 appended. \(F \tilde{x}_L\) gives the coefficients \((a, b, c)\) of the epipolar line \(a u + b v + c = 0\) in the right image.{{< /sidenote >}} We use it in section 5 as an outlier filter.

Two catches with real cameras:

* **In a raw image, the "line" is a curve.** Lens distortion bends lines (post 02), so it bends epipolar lines too.
* **The line is tilted.** Unless the cameras are exactly parallel, searching along a slanted line means interpolating between pixels at every step.

## 3. Rectification: Make the Lines Rows

We cannot move the real cameras, but we can **rotate them virtually**. A pure rotation needs no depth: every ray turns by the same amount, so the rotated image comes from the real one with the same backward maps as in post 02.{{< sidenote >}}A pure rotation \(R\) maps pixels by the 3 × 3 *homography* \(K' R K^{-1}\), with no depth in it. A translation would need the depth of every pixel, which we do not have.{{< /sidenote >}}

Rectification picks one rotation for each camera so that afterwards:

* both cameras look in the same direction,
* their \(x\) axes lie along the baseline,
* and both use the **same** camera matrix \(K_{\text{new}}\).

Then the epipoles move to infinity along \(x\), every epipolar line becomes horizontal, and the line for a pixel on row \(v\) is row \(v\) of the other image. The 2D search becomes a 1D search along one row.

<img src="/images/slam/post03/rectification.svg" alt="Left panel, before: a left image with point x_L and a tilted right image whose orange epipolar line is slanted and below the dashed row of x_L. Right panel, after: two aligned images with one orange horizontal line through x_L in the left image and x_R in the right image" class="center">

*Before: the match is on a slanted line in a tilted image. After: it is on the same row.*

OpenCV computes all of this with one call, `cv2.stereoRectify`. It takes both cameras (\(K\) and distortion each), the image size, and the relative pose (section 4). It returns five matrices:

* **\(R_1\)**, **\(R_2\)**: the rotations that turn each camera into its rectified version.
* **\(P_1\)**: the rectified left camera, \(P_1 = [K_{\text{new}} \mid 0]\).
* **\(P_2\)**: the rectified right camera, \(P_2 = [K_{\text{new}} \mid (-f b, 0, 0)^\top]\). The last column holds the baseline, so \(f b\) can be read from \(P_2\).
* **\(Q\)**: a 4 × 4 matrix that turns \((u, v, d, 1)\) into a 3D point.

Two options matter:

* **`alpha`** works like `getOptimalNewCameraMatrix` in post 02. We use `alpha = 0`, which zooms in until no black borders are left, because black borders make fake corners.
* **`CALIB_ZERO_DISPARITY`** gives both rectified images the same principal point \(c_x\). ORB-SLAM2's EuRoC settings use this convention, and post 03b relies on it for depth.

ORB-SLAM2's stereo example does not call `stereoRectify`. [`stereo_euroc.cc`](https://github.com/raulmur/ORB_SLAM2/blob/master/Examples/Stereo/stereo_euroc.cc) reads `LEFT.K`, `LEFT.D`, `LEFT.R` and `LEFT.P` (and the same for `RIGHT`) from the settings file and builds its maps from them, so the rectification was run once, offline. We compare it with ours in the next section.

## 4. EuRoC's Real Stereo Calibration

Post 02 showed the intrinsics of `cam0`. Each `sensor.yaml` also holds `T_BS`: the camera's pose in the **body** frame (the drone's IMU). Here are the values from our local `V1_02_medium` download (the `cam1` file is byte-for-byte the same in all six V1/V2 sequences we have):

```yaml
# cam0/sensor.yaml
T_BS:
  cols: 4
  rows: 4
  data: [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975,
         0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768,
        -0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949,
         0.0, 0.0, 0.0, 1.0]

# cam1/sensor.yaml
T_BS:
  cols: 4
  rows: 4
  data: [0.0125552670891, -0.999755099723, 0.0182237714554, -0.0198435579556,
         0.999598781151, 0.0130119051815, 0.0251588363115, 0.0453689425024,
        -0.0253898008918, 0.0179005838253, 0.999517347078, 0.00786212447038,
         0.0, 0.0, 0.0, 1.0]
intrinsics: [457.587, 456.134, 379.999, 255.238] #fu, fv, cu, cv
distortion_model: radial-tangential
distortion_coefficients: [-0.28368365,  0.07451284, -0.00010473, -3.55590700e-05]
```

`cam0` is the left camera, `cam1` the right one. The lens of `cam1` is almost the same as `cam0`'s (\(k_1 = -0.2837\) against \(-0.2834\)), but its principal point is different: \((380.0, 255.2)\) against \((367.2, 248.4)\).

**The relative pose.** `stereoRectify` wants the transform from left-camera to right-camera coordinates, \(x_1 = R\, x_0 + T\). We go through the body frame, using \(T_{B c_0}\) (`c0` to body) and the inverse of \(T_{B c_1}\) (body to `c1`):

$$
T_{c_1 c_0} = T_{B c_1}^{-1}\; T_{B c_0}.
$$

Read it right to left: `c0` to body, then body to `c1`.{{< sidenote >}}With this naming, the inner indices cancel: \(T_{c_1 B}\, T_{B c_0} = T_{c_1 c_0}\). If they do not match, the product is wrong.{{< /sidenote >}}

{{< code file="slam/post03/euroc_stereo.py" region="relative" title="Relative pose from the two T_BS matrices" >}}

{{< code file="slam/post03/euroc_stereo.py" title="euroc_stereo.py: calibration, rectification and matching helpers" >}}

The script checks the composition on 1000 random points and measures the baseline and the angle:

{{< code file="slam/post03/relative_pose.py" region="compose" title="Compose and check" >}}

{{< code file="slam/post03/relative_pose.py" region="baseline" title="Baseline and rotation" >}}

{{< code file="slam/post03/relative_pose.py" title="Full relative-pose script" >}}

```bash
python3 relative_pose.py $EUROC/V1_02_medium/mav0
```

```text
camera centers in the body frame [m]:
  cam0: [-0.02164  -0.064677  0.009811]
  cam1: [-0.019844  0.045369  0.007862]
  cam0: |R^T R - I| max = 5.8e-13, det R = 1.000000000
  cam1: |R^T R - I| max = 4.5e-13, det R = 1.000000000

T_c1_c0 = inv(T_B_c1) @ T_B_c0 =
 [[ 0.999997  0.002312  0.000376 -0.110074]
 [-0.002317  0.999898  0.01409   0.000399]
 [-0.000343 -0.014091  0.999901 -0.000854]
 [ 0.        0.        0.        1.      ]]
max |T_c1_c0 p - inv(T_B_c1) (T_B_c0 p)| over 1000 points = 2.7e-15 m

t = [-0.110074  0.000399 -0.000854] m
baseline |t| = 0.110078 m, distance of the centers in the body frame = 0.110078 m
share of the baseline along x: 99.996 %
rotation between the cameras: 0.8184 deg
  as a rotation vector (x, y, z) in deg: [-0.807339  0.02061  -0.132621]

the other direction, T_c0_c1 = inv(T_c1_c0): t = [ 0.110074 -0.000157  0.000889] m
```

What the numbers say:

* **The rotation parts are clean rotations** (\(R^\top R = I\) to \(10^{-12}\), determinant 1), so inverting \(T\) with `np.linalg.inv` is safe.
* **The composition is right**: the one-matrix shortcut and the two-step path agree to \(2.7 \times 10^{-15}\) m, which is floating-point rounding.
* **The baseline is 0.110078 m**, about 11 cm. The distance between the two camera centers in the body frame gives the same number, as a distance must.
* **The translation is \(t \approx (-0.110, 0, 0)\) m.** The center of `cam0` sits 11 cm along the *negative* \(x\) axis of `cam1`. If you see \(+0.110\), you have the inverse, \(T_{c_0 c_1}\) (last line).
* **The cameras are 0.8184 degrees apart**, nearly all of it (\(-0.807\) degrees) around the \(x\) axis. Small, but as section 5 shows, it moves rows by several pixels.

**Rectify.** Now the call itself:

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

Does it matter? Not for correctness: both are rotated cameras with a slightly different zoom and shift. What matters is **consistency**: tracking must use the camera matrix and `bf` of the `P` that built the maps, as the file's own comment says. Section 5 checks that both align the rows.

## 5. Rectifying a Real Pair

Building the maps is post 02's `initUndistortRectifyMap`, with two new arguments: \(R_1\) (or \(R_2\)) and the left 3 × 3 block of \(P_1\) (or \(P_2\)). For each rectified pixel, the map turns the ray back by \(R^\top\), applies the lens model \(D\), and reads the raw image there.

{{< code file="slam/post03/euroc_stereo.py" region="maps" title="Maps for one camera" >}}

{{< code file="slam/post03/rectify_pair.py" region="remap" title="Build once, remap every frame" >}}

We take the same frame as in post 02, timestamp 1403715563912143104, now from both cameras:

<!-- TODO(author): EuRoC rights statement on the ETH Research Collection is "In Copyright - Non-Commercial Use Permitted". Confirm this blog counts as non-commercial use before publishing the EuRoC-derived figure (euroc_pair_lines). -->
<img src="/images/slam/post03/euroc_pair_lines.png" alt="Top: raw left and right EuRoC frames side by side with orange horizontal lines every 40 rows; the right image shows the same objects lower down. Bottom: the rectified pair with the same lines; each line now crosses the same features in both images" class="center">

*Top: raw. Bottom: rectified. Orange lines every 40 rows. Follow the top edge of the wooden panel: in the raw pair it sits lower on the right; after rectification, it sits on the same row.*

<small>Images: EuRoC MAV dataset, sequence V1_02_medium, cam0 and cam1, timestamp 1403715563912143104. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified, horizontal lines added.</small>

Looking is not measuring. To measure, we need matches: the same point found in both images. We use OpenCV's SIFT detector here; it is robust and needs no tuning.{{< sidenote >}}Our C++ code will use its own ORB features (post 04). Here we only need good matches to test the geometry, so any reliable detector will do.{{< /sidenote >}} Then two filters:

1. **The ratio test.** For each left feature, find the two closest right descriptors. Keep the match only if the best is clearly better than the second best (distance below 0.75 times).{{< sidenote >}}This is *Lowe's ratio test*, from the SIFT paper. If the two best candidates look almost the same, the match is a guess, so we drop it.{{< /sidenote >}}
2. **A fundamental-matrix RANSAC.** Fit \(F\) (section 2) to the matches and keep those within 1 px of their epipolar line.{{< sidenote >}}*RANSAC* fits a model to random small subsets of the data and keeps the model that most points agree with. Points that disagree are outliers.{{< /sidenote >}} The model only says \"the match is on *some* line\", so it does not favor the rectified images. For the raw images, we first undistort the keypoints with each camera's \(K\) and \(D\), since the line model needs distortion-free points. A fixed seed makes every run give the same inliers.

Then we measure, for each inlier, the row difference \(|v_L - v_R|\), and count matches with a disparity \(u_L - u_R \le 0\).

{{< code file="slam/post03/euroc_stereo.py" region="match" title="Match and filter" >}}

{{< code file="slam/post03/rectify_pair.py" region="measure" title="Row differences, raw and rectified" >}}

As a third check, we skip detection in the rectified images and push the raw inliers through `cv2.undistortPoints(..., R=R1, P=P1)`. The matches stay the same:

{{< code file="slam/post03/rectify_pair.py" region="analytic" title="The same matches, mapped through the rectification" >}}

{{< code file="slam/post03/rectify_pair.py" title="Full pair script" >}}

```bash
python3 rectify_pair.py $EUROC/V1_02_medium/mav0 1403715563912143104 $EUROC/EuRoC.yaml .
```

```text
SIFT keypoints: raw 332 / 334, rectified 246 / 250 (left / right)
raw images                          208 inliers (of 238 after the ratio test)
    |row difference| px: mean  12.56  median  12.67  95th pct  14.29  max  17.89
    disparity u_L - u_R <= 0: 24 matches
    signed v_R - v_L: median +12.67 px
    far point on the left axis: v_L = cy0 = 248.375, v_R = 261.665, offset +13.29 px (cy1 - cy0 alone: +6.863 px)
rectified (our stereoRectify)       158 inliers (of 184 after the ratio test)
    |row difference| px: mean   0.18  median   0.12  95th pct   0.54  max   1.50
    disparity u_L - u_R <= 0: 0 matches
raw inliers mapped by R1/P1, R2/P2  208 inliers
    |row difference| px: mean   0.19  median   0.10  95th pct   0.67  max   2.14
    disparity u_L - u_R <= 0: 0 matches
rectified (EuRoC.yaml R and P)      184 inliers (of 200 after the ratio test)
    |row difference| px: mean   0.19  median   0.13  95th pct   0.62  max   1.66
    disparity u_L - u_R <= 0: 0 matches

saved euroc_pair_lines.png, row_difference.png
```

![Histogram of the absolute row difference between left and right matches: raw matches form a hump between about 9 and 18 px, centered near 12.5 px; rectified matches are packed below 1 px, with a few up to 1.5 px](/images/slam/post03/row_difference.png)

*Row difference of the inlier matches. Raw: a hump around 12.7 px. Rectified: almost all below 0.5 px.*

What we learn:

* **In the raw pair, matches are 12.67 px apart in rows** (median), always in the same direction: the right image sees everything lower, so a search along "the same row" would miss them all. A far point on the left axis lands 13.29 px lower in the right image, and 6.863 px of that is the different \(c_y\). The rest may come from the 0.807 degree tilt around \(x\), which this post does not measure.
* **After rectification, the median is 0.12 px**, the 95th percentile 0.54 px, and the worst inlier 1.50 px. That is the level of keypoint noise, so the rows are as aligned as we can measure with this detector.
* **The mapped raw inliers agree**: median 0.10 px, 95th percentile 0.67 px. Their worst case (2.14 px) is larger, because those keypoints were detected in the distorted raw image, and the rectification magnifies the edges.
* **The rectification from `EuRoC.yaml` works just as well**: median 0.13 px, 95th percentile 0.62 px. Different \(K_{\text{new}}\), same quality. This check uses OpenCV's rectification, not our C++ rectifier, so it does not check that rectifier.
* **Raw disparities are not trustworthy**: 24 raw matches have \(u_L - u_R \le 0\), which would mean "behind the camera". In the rectified images, there are none.
* **Rectification costs features**: 332 left keypoints in the raw image, 246 in the rectified one. `alpha = 0` crops the border and the bilinear remap smooths a little. That is the price of the 1D search.

## Key Takeaways

* A stereo pair gives depth in metres from one frame, since the baseline \(b\) is known in metres. EuRoC's is 0.110078 m, from the two `T_BS` matrices.
* The match for a left pixel lies on one epipolar line of the right image. Rectification rotates both cameras virtually (\(R_1, R_2\)) and gives them one camera matrix (\(P_1, P_2\)), so that this line becomes the same row.
* On a real EuRoC pair, the median row difference of matches drops from 12.67 px (raw) to 0.12 px (rectified). The rotations in ORB-SLAM2's `EuRoC.yaml` match OpenCV's to \(10^{-13}\); its new camera matrix differs slightly from ours, and both align rows equally well.

{{< quiz >}}
- q: 'Why does the match of a left pixel have to lie on one line of the right image?'
  options:
    - 'Because the two cameras always have the same focal length.'
    - 'Because the pixel only fixes a ray, and every point on that ray projects into the right image on one line: the cut of the epipolar plane with the image.'
    - 'Because lens distortion makes all lines horizontal.'
  answer: 1
  explain: 'The two camera centers and the ray span one plane. Wherever the 3D point is on the ray, its right image lies where that plane cuts the right image: the epipolar line.'
- q: 'EuRoC gives `T_BS` (camera to body) for each camera. Which product maps a point from `cam0` coordinates to `cam1` coordinates?'
  options:
    - '\(T_{B c_0}^{-1}\, T_{B c_1}\)'
    - '\(T_{B c_1}\, T_{B c_0}^{-1}\)'
    - '\(T_{B c_1}^{-1}\, T_{B c_0}\)'
  answer: 2
  explain: 'Read right to left: `cam0` to body with \(T_{B c_0}\), then body to `cam1` with \(T_{B c_1}^{-1}\). Its translation is \((-0.110, 0, 0)\) m: the left camera sits on the negative \(x\) side of the right one.'
- q: 'After rectification with `CALIB_ZERO_DISPARITY`, which camera matrix should tracking use for projection and depth?'
  options:
    - 'The raw \(K\) of `cam0`, from `sensor.yaml`.'
    - 'The left 3 × 3 block of \(P_1\), with \(bf = -P_2[0, 3]\).'
    - 'The average of the raw \(K\) of both cameras.'
  answer: 1
  explain: 'The maps were built with \(P_1\) and \(P_2\) as the new camera matrices, so the rectified images follow them. With the raw \(f_x\), every EuRoC depth comes out 5.14 % too large.'
{{< /quiz >}}

**Previous:** [Post 02: Lens Distortion, Why Straight Lines Bend](../post02-lens-distortion/)

**Next:** [Post 03b: Depth from Disparity](../post03b-depth-from-disparity/)
