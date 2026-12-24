---
title: "Post 03a: Stereo Rectification, Making Matches Lie on One Row"
date: 2026-12-15T09:00:00+03:00
weight: 16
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

In posts [02](../post02-lens-distortion/) to [02e](../post02e-image-or-keypoints-and-common-bugs/) we removed lens distortion from one camera. ORB-SLAM2's stereo example uses the *same* maps for a second job: it **rectifies** the pair, so a point appears on the same row in both images.

We start with why two cameras give depth and why the match must lie on a line. Then posts [03a2](../post03a2-euroc-stereo-calibration/), [03a3](../post03a3-stereorectify-on-euroc/) and [03a4](../post03a4-rectifying-a-real-pair/) rectify a real EuRoC pair and measure the rows. [Post 03b](../post03b-depth-from-disparity/) turns them into depth.

All code in posts 03a2 to 03a4 is plain Python with NumPy, Matplotlib and OpenCV (`opencv-python`). Every number in them comes from running these scripts.

## What We Will Learn

* Why a second camera gives depth in metres from one frame, and why the match must lie on one (epipolar) line.
* What rectification does, and what `cv2.stereoRectify` returns: \(R_1, R_2, P_1, P_2, Q\).

---

## 1. Two Eyes, One Depth

Hold a finger in front of your face and close one eye, then the other. The finger jumps sideways; the closer it is, the bigger the jump.

A stereo camera does the same. Two cameras sit a known distance \(b\) apart, the **baseline**, and see the same point at slightly different pixels. The shift is the **disparity** \(d\). Because \(b\) is in metres, every stereo match gives a depth in metres from one frame, which a single camera cannot do (see [post 00a](../post00a-what-is-slam/)).

To get there, we need two things:

1. **Find the match.** For a pixel in the left image, find the same point in the right image.
2. **Turn the match into depth.** That is the easy part: one division (post 03b).

The first is the hard part, and sections 2 and 3 and posts 03a2 to 03a4 make it cheap.

## 2. Epipolar Geometry: From an Area to a Line

Take one pixel \(x_L\) in the left image. A pixel gives only a direction: the 3D point is somewhere on the ray through \(x_L\).

<img src="/images/slam/post03/epipolar.svg" alt="Two cameras looking at a scene. A blue ray leaves the left camera through pixel x_L of the left image, with three possible 3D points marked X? on it. Dashed lines join each candidate to the right camera; they cross the right image at three points that all lie on one orange line, the epipolar line" class="center">

*Every candidate point on the left ray lands on the same orange line in the right image.*

Now look at that ray from the right camera. Every candidate point on it projects to a different pixel, but all those pixels lie on **one line**, the **epipolar line**. The two camera centers and the ray span one plane, and that plane cuts the right image in a line.{{< sidenote >}}The *epipole* is where one camera's center appears in the other image, and every epipolar line passes through it. Two parallel cameras see each other's center at infinity, so their epipolar lines never meet.{{< /sidenote >}}

This is the **epipolar constraint**. Without it, the match for \(x_L\) could be anywhere in the 752 × 480 image. With it, we search along one line.

The constraint is one 3 × 3 matrix \(F\), the **fundamental matrix**: every correct match satisfies \(\tilde{x}_R^\top F\, \tilde{x}_L = 0\).{{< sidenote >}}\(\tilde{x} = (u, v, 1)\) is the pixel in *homogeneous coordinates*: the pixel with a 1 appended. \(F \tilde{x}_L\) gives the coefficients \((a, b, c)\) of the epipolar line \(a u + b v + c = 0\) in the right image.{{< /sidenote >}} We use it in [post 03a4](../post03a4-rectifying-a-real-pair/) as an outlier filter.

Two catches with real cameras:

* **In a raw image, the "line" is a curve.** Lens distortion bends lines (post 02), so it bends epipolar lines too.
* **The line is tilted.** Unless the cameras are exactly parallel, searching along a slanted line means interpolating between pixels at every step.

## 3. Rectification: Make the Lines Rows

We cannot move the real cameras, but we can **rotate them virtually**. A pure rotation needs no depth: every ray turns by the same amount, so the rotated image comes from the real one with the same backward maps as in post 02d.{{< sidenote >}}A pure rotation \(R\) maps pixels by the 3 × 3 *homography* \(K' R K^{-1}\), with no depth in it. A translation would need the depth of every pixel, which we do not have.{{< /sidenote >}}

Rectification picks one rotation for each camera so that afterwards:

* both cameras look in the same direction,
* their \(x\) axes lie along the baseline,
* and both use the **same** camera matrix \(K_{\text{new}}\).

Then the epipoles move to infinity along \(x\), every epipolar line becomes horizontal, and the line for a pixel on row \(v\) is row \(v\) of the other image. The 2D search becomes a 1D search along one row.

<img src="/images/slam/post03/rectification.svg" alt="Left panel, before: a left image with point x_L and a tilted right image whose orange epipolar line is slanted and below the dashed row of x_L. Right panel, after: two aligned images with one orange horizontal line through x_L in the left image and x_R in the right image" class="center">

*Before: the match is on a slanted line in a tilted image. After: it is on the same row.*

OpenCV computes all of this with one call, `cv2.stereoRectify`. It takes both cameras (\(K\) and distortion each), the image size, and the relative pose ([post 03a2](../post03a2-euroc-stereo-calibration/)). It returns five matrices:

* **\(R_1\)**, **\(R_2\)**: the rotations that turn each camera into its rectified version.
* **\(P_1\)**: the rectified left camera, \(P_1 = [K_{\text{new}} \mid 0]\).
* **\(P_2\)**: the rectified right camera, \(P_2 = [K_{\text{new}} \mid (-f b, 0, 0)^\top]\). The last column holds the baseline, so \(f b\) can be read from \(P_2\).
* **\(Q\)**: a 4 × 4 matrix that turns \((u, v, d, 1)\) into a 3D point.

Two options matter:

* **`alpha`** works like `getOptimalNewCameraMatrix` in post 02d. We use `alpha = 0`, which zooms in until no black borders are left, because black borders make fake corners.
* **`CALIB_ZERO_DISPARITY`** gives both rectified images the same principal point \(c_x\). ORB-SLAM2's EuRoC settings use this convention, and post 03b relies on it for depth.

ORB-SLAM2's stereo example does not call `stereoRectify`. [`stereo_euroc.cc`](https://github.com/raulmur/ORB_SLAM2/blob/master/Examples/Stereo/stereo_euroc.cc) reads `LEFT.K`, `LEFT.D`, `LEFT.R` and `LEFT.P` (and the same for `RIGHT`) from the settings file and builds its maps from them, so the rectification was run once, offline. We compare it with ours in [post 03a3](../post03a3-stereorectify-on-euroc/).

## Key Takeaways

* A stereo pair gives depth in metres from one frame, since the baseline \(b\) is known in metres.
* The match for a left pixel lies on one epipolar line of the right image. Rectification rotates both cameras virtually (\(R_1, R_2\)) and gives them one camera matrix (\(P_1, P_2\)), so that this line becomes the same row.

{{< quiz >}}
- q: 'Why does the match of a left pixel have to lie on one line of the right image?'
  options:
    - 'Because the two cameras always have the same focal length.'
    - 'Because the pixel only fixes a ray, and every point on that ray projects into the right image on one line: the cut of the epipolar plane with the image.'
    - 'Because lens distortion makes all lines horizontal.'
  answer: 1
  explain: 'The two camera centers and the ray span one plane. Wherever the 3D point is on the ray, its right image lies where that plane cuts the right image: the epipolar line.'
- q: 'Rectification only rotates the two cameras virtually; it never moves them. Why?'
  options:
    - 'A pure rotation needs no depth, so the new image comes from the old one through a fixed pixel map. A translation would need each pixel''s depth.'
    - 'Rotations are cheaper to compute than translations, so `stereoRectify` saves time when the maps are built at startup.'
    - 'A moved camera would need a new calibration: its \(K\) and its distortion coefficients would no longer hold at the new place.'
  answer: 0
  explain: 'A pure rotation maps pixels by a 3 × 3 homography with no depth in it, so the same backward maps as in post 02d do the job. We do not know the depth of every pixel.'
- q: 'After rectification, the match of a left pixel on row \(v\) lies on row \(v\) of the right image. What must the two rotated cameras share for that?'
  options:
    - 'The same position in the world, the same focal length, and no lens distortion left.'
    - 'The same distortion coefficients, the same image size, and principal points on the image center.'
    - 'The same viewing direction, \(x\) axes along the baseline, and the same camera matrix \(K_{\text{new}}\).'
  answer: 2
  explain: 'Then the epipoles move to infinity along \(x\) and every epipolar line becomes horizontal, so the 2D search becomes a 1D search along one row.'
{{< /quiz >}}

**Previous:** [Post 02e: Image or Keypoints? ORB-SLAM2, Our Rectifier and Common Bugs](../post02e-image-or-keypoints-and-common-bugs/)

**Next:** [Post 03a2: EuRoC's Stereo Calibration and the Relative Pose](../post03a2-euroc-stereo-calibration/)
