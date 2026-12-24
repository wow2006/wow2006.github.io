---
title: "Post 02: Lens Distortion, Why Straight Lines Bend"
date: 2026-12-14T13:00:00+03:00
weight: 11
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - computer-vision
  - camera-calibration
  - orb-slam2
  - python
  - cpp
---

In [post 01a](../post01a-the-pinhole-camera/) we built the pinhole camera. A 3D point \((X, Y, Z)\) becomes *normalized coordinates* \((x, y) = (X/Z,\ Y/Z)\), and the matrix \(K\) turns those into pixels. In that model, a straight line in the world is always a straight line in the image. Real lenses break this promise: in a raw EuRoC image, the edges of doors and boards curve like the side of a barrel.

This post and the four after it put that bend into numbers. We run the lens model forward ([post 02b](../post02b-euroc-lens-in-numbers/)) and backward ([post 02c](../post02c-undistorting-a-point/)), and remove it from a whole image ([post 02d](../post02d-undistorting-a-whole-image/)), using the real calibration of the EuRoC MAV dataset that our C++23 ORB-SLAM2 re-implementation runs on. At the end, in [post 02e](../post02e-image-or-keypoints-and-common-bugs/), we see how ORB-SLAM2 handles distortion, and the small C++ class in our own code that does it.

All code is plain Python with NumPy, Matplotlib and OpenCV (`opencv-python`). Every number in this post comes from running these scripts.

## What We Will Learn

* Where distortion sits in the camera model, and why it acts on normalized coordinates, not on pixels.
* Radial (barrel, pincushion) and tangential distortion, and the full radial-tangential model.

## Table of Contents

1. Straight Lines That Bend.
2. Where Distortion Sits.
3. Radial Distortion.
4. Tangential Distortion and the Full Model.

---

## 1. Straight Lines That Bend

Here is one raw frame from the left camera (`cam0`) of the EuRoC sequence `V1_02_medium`. The orange dashed lines are perfectly straight. Each one joins the two ends of an edge that is straight in the room: the right edge of the board on the left, and the top and left edges of the wooden panel.

<!-- TODO(author): EuRoC rights statement on the ETH Research Collection is "In Copyright - Non-Commercial Use Permitted". Confirm this blog counts as non-commercial use before publishing the three EuRoC-derived figures (euroc_raw_lines, euroc_undistorted, euroc_alpha). -->
<img src="/images/slam/post02/euroc_raw_lines.png" alt="Raw grayscale EuRoC cam0 frame of a room with a tall board on the left and a wooden panel on the right; orange dashed straight lines join the ends of their edges, and the board's real edge curves away from its dashed line in the middle" class="center">

*A raw `cam0` frame. The board's edge bends away from its dashed line. The panel's edges, closer to the image center, bend less.*

<small>Image: EuRoC MAV dataset, sequence V1_02_medium, cam0, timestamp 1403715563912143104. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: dashed lines added.</small>

How large is the bend? The script of [post 02d](../post02d-undistorting-a-whole-image/) straightens each edge with the lens model, pushes the straight line back through the lens, and measures how far the curve gets from its chord:{{< sidenote >}}A *chord* is the straight segment between the two ends of a curve.{{< /sidenote >}}

```text
bend of each straight edge in the raw image (max distance from its chord):
  board edge: 11.0 px
  panel top : 3.2 px
  panel side: 3.7 px
```

Eleven pixels is a lot. Feature matching and pose estimation work at the level of a pixel or better. If we ignore the bend, every point near the border is in the wrong place, and so is every pose we compute from those points.

## 2. Where Distortion Sits

The pinhole model has two steps: divide by depth, then apply \(K\). Distortion goes **between** them:

$$
\begin{pmatrix} X \\ Y \\ Z \end{pmatrix}
\;\xrightarrow{\ \div Z\ }\;
\begin{pmatrix} x \\ y \end{pmatrix}
\;\xrightarrow{\ \text{distort}\ }\;
\begin{pmatrix} x_d \\ y_d \end{pmatrix}
\;\xrightarrow{\ K\ }\;
\begin{pmatrix} u \\ v \end{pmatrix} =
\begin{pmatrix} f_x x_d + c_x \\ f_y y_d + c_y \end{pmatrix}.
$$

\((x, y)\) is where the ray would hit a plane at distance 1 in front of a perfect pinhole.{{< sidenote >}}*Normalized coordinates* have no unit. \(x = X/Z\) is the tangent of the ray's angle to the optical axis, so \(x = 1\) means 45 degrees to the side.{{< /sidenote >}} The lens moves that point to \((x_d, y_d)\). Only then does \(K\) scale and shift it into pixels.{{< sidenote >}}\(f_x, f_y\) are the focal lengths in pixels. \((c_x, c_y)\) is the *principal point*: the pixel where the optical axis hits the sensor.{{< /sidenote >}}

The order matters. The distortion coefficients describe the glass, and the glass bends rays by angle. It knows nothing about pixels. The same lens on a sensor with twice the resolution has twice the \(f_x\) and \(c_x\), but the **same** distortion coefficients. If we feed pixel coordinates to the formulas below, \(r^2\) becomes the square of hundreds of pixels instead of a number close to one, and the result is nonsense.

So the recipe is always: pixels to normalized coordinates with \(K^{-1}\), apply the model, back to pixels with \(K\).

## 3. Radial Distortion

A lens is round and (almost) symmetric around its axis. So the simplest error it can make depends only on the distance from the center, \(r = \sqrt{x^2 + y^2}\). The lens moves each point along the line from the center, by a factor that depends on \(r\):

$$
x_d = x \,(1 + k_1 r^2 + k_2 r^4), \qquad y_d = y \,(1 + k_1 r^2 + k_2 r^4).
$$

The factor is 1 at the center, so the center does not move. \(k_1\) and \(k_2\) are the **radial distortion coefficients**.{{< sidenote >}}Why only even powers? The factor must be the same on both sides of the center, for \(r\) and \(-r\). Even powers have that symmetry, and they need no square root.{{< /sidenote >}} The sign of \(k_1\) decides the look:

* **\(k_1 < 0\): barrel distortion.** The factor is below 1 away from the center, so points are pulled inward. The edges of a grid bow outward, like a barrel. Wide-angle lenses usually do this.
* **\(k_1 > 0\): pincushion distortion.** Points are pushed outward. The corners stretch out and the edges bow inward.

The script below bends a grid of straight lines over about the field of view of an EuRoC camera:

{{< code file="slam/post02/grid_distortion.py" title="Grid under barrel, pincushion and tangential distortion" >}}

```bash
python3 grid_distortion.py .
```

```text
corner (x, y) = (0.8, 0.54), r^2 = 0.9316
  barrel: k1 = -0.28           -> (+0.5913, +0.3991), radial factor 1 + k1 r^2 = 0.7392, moved 0.2518
  pincushion: k1 = +0.28       -> (+1.0087, +0.6809), radial factor 1 + k1 r^2 = 1.2608, moved 0.2518
  tangential: p1 = p2 = 0.03   -> (+0.8923, +0.6114), radial factor 1 + k1 r^2 = 1.0000, moved 0.1166
```

![A straight grid (grey) bent by three lens models (blue): barrel, where the border is pulled toward the center and the edges bow out; pincushion, where the corners stretch out; and tangential, where the grid is tilted and skewed](/images/slam/post02/grid_distortion.png)

At the corner, \(r^2 = 0.9316\). With \(k_1 = -0.28\), the factor is 0.7392: the corner moves about 26 % of the way to the center. With \(k_1 = +0.28\), the factor is 1.2608, and it moves out by the same amount. \(r^2\) grows fast toward the corners, so the corners always suffer most.

\(k_2\) is a correction on top of \(k_1\) that matters only far from the center, where \(r^4\) is large. Wider lenses need more terms; OpenCV supports a third one, \(k_3 r^6\).

## 4. Tangential Distortion and the Full Model

Radial distortion assumes that the lens is centered and parallel to the sensor. Real lens elements are never perfectly aligned. A lens that is a little tilted or off-center adds an error that is not symmetric around the center: **tangential** (or *decentering*) distortion, with two coefficients \(p_1\) and \(p_2\). The third panel above shows it with \(p_1 = p_2 = 0.03\), large on purpose. The grid is skewed: one side is stretched more than the other.

Together, they make the **radial-tangential** model, also called the **Brown-Conrady** model, after Duane Brown's 1966 paper "Decentering Distortion of Lenses" and Alexander Conrady's earlier work. With \(r^2 = x^2 + y^2\):

$$
\begin{aligned}
x_d &= x\,(1 + k_1 r^2 + k_2 r^4) + 2 p_1 x y + p_2\,(r^2 + 2 x^2), \\
y_d &= y\,(1 + k_1 r^2 + k_2 r^4) + p_1\,(r^2 + 2 y^2) + 2 p_2 x y .
\end{aligned}
$$

The first term is radial; the rest is tangential. In code, it is a few lines:

{{< code file="slam/post02/radtan.py" region="distort" title="Forward model: distort normalized coordinates" >}}

Two naming facts to get right:

* **OpenCV order is \((k_1, k_2, p_1, p_2[, k_3])\).** The fifth number, \(k_3\), comes *after* the tangential pair. OpenCV also accepts 8, 12 or 14 coefficients for richer models. ORB-SLAM2's settings files use the same order.
* **EuRoC and Kalibr call this model `radial-tangential` (`radtan`), with 4 coefficients \(k_1, k_2, p_1, p_2\).** No \(k_3\).{{< sidenote >}}[Kalibr](https://github.com/ethz-asl/kalibr/wiki/yaml-formats) is the calibration toolbox from ETH Zurich. Its YAML files give each camera a projection model (for example `pinhole`) and a distortion model (`radtan` or `equidistant`).{{< /sidenote >}} If a tool wants 5 numbers, add \(k_3 = 0\).

The forward direction has a closed form: given \((x, y)\), we just evaluate it. This is the key to [post 02d](../post02d-undistorting-a-whole-image/).

## Key Takeaways

* Distortion sits between "divide by depth" and "multiply by \(K\)". It acts on normalized coordinates, so its coefficients do not depend on the resolution.
* The radial-tangential (Brown-Conrady) model has radial terms \(k_1, k_2\) (barrel if \(k_1 < 0\), pincushion if \(k_1 > 0\)) and tangential terms \(p_1, p_2\). OpenCV order is \((k_1, k_2, p_1, p_2[, k_3])\); EuRoC and Kalibr `radtan` use the first four.

{{< quiz >}}
- q: 'On which coordinates does the radial-tangential distortion act?'
  options:
    - 'On pixel coordinates \((u, v)\), after \(K\).'
    - 'On normalized coordinates \((x, y) = (X/Z, Y/Z)\), before \(K\).'
    - 'On the 3D point \((X, Y, Z)\), before dividing by depth.'
  answer: 1
  explain: 'The chain is 3D point, divide by \(Z\), distort, then \(K\). That is why the same coefficients work at any resolution, and why plugging pixels into \(r^2\) gives garbage.'
- q: 'Where does OpenCV expect \(k_3\) in the distortion vector?'
  options:
    - 'Third, right after \(k_2\): \((k_1, k_2, k_3, p_1, p_2)\).'
    - 'First, because it is the strongest term.'
    - 'Fifth, after the tangential pair: \((k_1, k_2, p_1, p_2, k_3)\).'
  answer: 2
  explain: 'OpenCV order is \((k_1, k_2, p_1, p_2[, k_3])\). EuRoC and Kalibr `radtan` give only the first four, so \(k_3 = 0\).'
- q: 'What does tangential (decentering) distortion describe, and how does it differ from radial distortion?'
  options:
    - 'A lens that is a little tilted or off-center. Its error is not symmetric around the center, so a grid comes out skewed.'
    - 'A lens that bends rays more far from the center. It moves each point along the line from the center.'
    - 'A sensor whose rows are not straight. It shifts every row by a different amount.'
  answer: 0
  explain: 'Radial distortion assumes a lens that is centered and parallel to the sensor, and depends only on \(r\). Real lens elements are never perfectly aligned; \(p_1, p_2\) model the part that is not symmetric around the center.'
{{< /quiz >}}

**Previous:** [Post 01e: Derivatives on SO(3) and SE(3), the Jacobians an Optimizer Needs](../post01e-derivatives-on-so3-and-se3/)

**Next:** [Post 02b: EuRoC's Real Lens, in Numbers](../post02b-euroc-lens-in-numbers/)
