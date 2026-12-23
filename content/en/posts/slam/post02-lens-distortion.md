---
title: "Post 02: Lens Distortion, Why Straight Lines Bend"
date: 2026-12-14T13:00:00+03:00
weight: 8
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

This post puts that bend into numbers. We run the lens model forward and backward, and remove it from a whole image, using the real calibration of the EuRoC MAV dataset that our C++23 ORB-SLAM2 re-implementation runs on. At the end, we see how ORB-SLAM2 handles distortion, and the small C++ class in our own code that does it.

All code is plain Python with NumPy, Matplotlib and OpenCV (`opencv-python`). Every number in this post comes from running these scripts.

## What We Will Learn

* Where distortion sits in the camera model, and why it acts on normalized coordinates, not on pixels.
* Radial (barrel, pincushion) and tangential distortion, and the full radial-tangential model.
* How far the EuRoC lens moves each pixel: up to 95.57 px.
* Why undistortion has no closed form, and how a fixed-point iteration solves it.
* How to undistort a whole image with backward mapping, and why the maps are built once.
* Why ORB-SLAM2 undistorts whole images for stereo, but only keypoints for mono and RGB-D.

## Table of Contents

1. Straight Lines That Bend.
2. Where Distortion Sits.
3. Radial Distortion.
4. Tangential Distortion and the Full Model.
5. EuRoC's Real Numbers.
6. Going Backwards: Undistorting a Point.
7. Undistorting a Whole Image.
8. Image or Keypoints?
9. Common Bugs.

---

## 1. Straight Lines That Bend

Here is one raw frame from the left camera (`cam0`) of the EuRoC sequence `V1_02_medium`. The orange dashed lines are perfectly straight. Each one joins the two ends of an edge that is straight in the room: the right edge of the board on the left, and the top and left edges of the wooden panel.

<!-- TODO(author): EuRoC rights statement on the ETH Research Collection is "In Copyright - Non-Commercial Use Permitted". Confirm this blog counts as non-commercial use before publishing the three EuRoC-derived figures (euroc_raw_lines, euroc_undistorted, euroc_alpha). -->
<img src="/images/slam/post02/euroc_raw_lines.png" alt="Raw grayscale EuRoC cam0 frame of a room with a tall board on the left and a wooden panel on the right; orange dashed straight lines join the ends of their edges, and the board's real edge curves away from its dashed line in the middle" class="center">

*A raw `cam0` frame. The board's edge bends away from its dashed line. The panel's edges, closer to the image center, bend less.*

<small>Image: EuRoC MAV dataset, sequence V1_02_medium, cam0, timestamp 1403715563912143104. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: dashed lines added.</small>

How large is the bend? The script in section 7 straightens each edge with the lens model, pushes the straight line back through the lens, and measures how far the curve gets from its chord:{{< sidenote >}}A *chord* is the straight segment between the two ends of a curve.{{< /sidenote >}}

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

The forward direction has a closed form: given \((x, y)\), we just evaluate it. This is the key to section 7.

## 5. EuRoC's Real Numbers

Every EuRoC sequence has a `mav0/cam0/sensor.yaml`. We read ours from the local `V1_02_medium` download. The file is byte-for-byte the same in all six V1/V2 sequences we have, and its coefficients match the values other EuRoC mirrors publish:

```yaml
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [458.654, 457.296, 367.215, 248.375] #fu, fv, cu, cv
distortion_model: radial-tangential
distortion_coefficients: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]
```

\(k_1 = -0.283\): a strong barrel lens. \(k_2 = +0.074\) pulls back a little at large \(r\). \(p_1\) and \(p_2\) are tiny: the lens is well centered.

How far does it move each pixel? For every pixel \(u\) of an ideal 752 × 480 pinhole image, we compute where the real lens puts it, \(u_d = K \cdot \text{distort}(K^{-1} u)\), and measure \(|u_d - u|\). The module `radtan.py` holds the model and reads the YAML file with a regex (it is plain YAML, without OpenCV's `%YAML:1.0` header):

{{< code file="slam/post02/radtan.py" title="radtan.py: the shared lens model" >}}

The core of the experiment is three lines:

{{< code file="slam/post02/euroc_displacement.py" region="displacement" title="Displacement of every pixel" >}}

{{< code file="slam/post02/euroc_displacement.py" title="Full displacement script" >}}

```bash
python3 euroc_displacement.py $EUROC/V1_02_medium/mav0/cam0/sensor.yaml .
```

```text
K =
 [[458.654   0.    367.215]
 [  0.    457.296 248.375]
 [  0.      0.      1.   ]]
D (k1, k2, p1, p2) = [-0.28340811  0.07395907  0.00019359  0.00001762]
image size = 752 x 480

max displacement = 95.57 px at pixel (u, v) = (751, 0)
  top-left     corner (  0,   0): moves by (+73.71, +49.94) px, |d| = 89.04 px
  top-right    corner (751,   0): moves by (-80.19, +51.99) px, |d| = 95.57 px
  bottom-left  corner (  0, 479): moves by (+71.36, -44.73) px, |d| = 84.22 px
  bottom-right corner (751, 479): moves by (-77.87, -46.71) px, |d| = 90.80 px
  near the principal point (367, 248): |d| = 0.0000 px
  image center (375.5, 239.5), principal point - center = (-8.285, +8.875) px
  tangential part alone (p1, p2): at most 0.171 px
  pixels moved by more than  1.0 px: 92.8 %
  pixels moved by more than 10.0 px: 65.8 %
```

![Left: heatmap of pixel displacement over the 752 by 480 image, near zero at the principal point and rising in rings to about 95 px in the corners. Right: arrows on a grid, all pointing toward the image center, longest in the corners](/images/slam/post02/euroc_displacement.png)

*Left: how far each ideal pixel moves, with contours at 1, 5, 10, 20, 40 and 60 px. Right: the same as arrows, to scale. All arrows point inward: barrel distortion.*

What the numbers say:

* **The corners move by about 90 px.** The worst is the top-right corner, at 95.57 px; the top-left moves by 89.04 px.
* **Almost nothing is safe.** 92.8 % of the pixels move by more than 1 px, and 65.8 % by more than 10 px.
* **Tangential distortion is real but small:** at most 0.171 px. We keep it anyway; it costs nothing.
* **The rings are centered on the principal point,** not on the image center: 8.3 px to the left and 8.9 px lower. One more reason to work in normalized coordinates, measured from the principal point.

## 6. Going Backwards: Undistorting a Point

The forward model answers: "where does the lens send the ideal point \((x, y)\)?" SLAM needs the opposite. We *observe* a corner at pixel \((u, v)\) in the raw image; where would a perfect pinhole camera have seen it? That is **undistortion**: given \((x_d, y_d)\), find \((x, y)\).

The forward model is a polynomial of degree 5 in \(x\) and \(y\), and in general there is no closed-form inverse. But we can rearrange it so that \(x\) and \(y\) stand alone on the left:

$$
x = \frac{x_d - \big(2 p_1 x y + p_2 (r^2 + 2x^2)\big)}{1 + k_1 r^2 + k_2 r^4}, \qquad
y = \frac{y_d - \big(p_1 (r^2 + 2y^2) + 2 p_2 x y\big)}{1 + k_1 r^2 + k_2 r^4}.
$$

The right side still contains \(x\) and \(y\), so this is not a solution. It is a recipe: start with \((x, y) = (x_d, y_d)\) (no distortion), put the guess into the right side to get a better one, and repeat. This is a **fixed-point iteration**.{{< sidenote >}}A *fixed point* of a function \(g\) is a value with \(g(x) = x\). The iteration \(x \leftarrow g(x)\) finds it when \(g\) shrinks distances near the answer.{{< /sidenote >}}

{{< code file="slam/post02/radtan.py" region="undistort" title="Inverse model: fixed-point iteration" >}}

We run it on the hardest kind of point, the top-left pixel \((0, 0)\) of a raw image. Per iteration, we measure the distance to the final answer and the *residual*: how far the guess lands from the observed point when we push it forward through the lens.{{< sidenote >}}As in the optimization series, a *residual* is predicted minus measured: here \(\text{distort}(x, y) - (x_d, y_d)\).{{< /sidenote >}} Then we compare with `cv2.undistortPoints`:

{{< code file="slam/post02/undistort_points.py" region="iterate" title="Run the iteration on the corner pixel" >}}

{{< code file="slam/post02/undistort_points.py" region="opencv" title="Compare with OpenCV" >}}

{{< code file="slam/post02/undistort_points.py" title="Full point-undistortion script" >}}

```bash
python3 undistort_points.py $EUROC/V1_02_medium/mav0/cam0/sensor.yaml .
```

```text
OpenCV 5.1.0
raw pixel (0, 0) -> normalized distorted (-0.800636, -0.543138)
undistorted after 30 iterations: normalized (-1.096746, -0.744451) = pixel (-135.812, -92.060)
iteration   error to final [px]   residual [px]
    0           1.642e+02           8.912e+01
    1           5.276e+01           3.118e+01
    2           1.082e+01           6.853e+00
    3           1.461e+00           9.419e-01
    4           1.713e-01           1.107e-01
    5           1.966e-02           1.272e-02
    6           2.251e-03           1.456e-03
    8           2.948e-05           1.907e-05
   10           3.862e-07           2.498e-07
   15           7.542e-12           4.789e-12
  error below 1 px after 4 iterations
  error below 0.01 px after 6 iterations
  error below 1e-06 px after 10 iterations
  error ratio per iteration, k = 4..8: [0.115 0.114 0.114 0.114]
  predicted ratio |2 k1 r^2 + 4 k2 r^4| / f at the answer (r^2 = 1.757): 0.113

cv2.undistortPoints (default)        -> (-135.796, -92.049)
  ours after 5 iterations            -> (-135.796, -92.049), difference 1.14e-13 px
  ours (30 iterations) minus default -> 0.020 px
cv2.undistortPoints (100 it, eps)    -> (-135.812, -92.060)
  ours (30 iterations) minus that    -> 8.68e-13 px
```

![Error and residual in pixels versus iteration on a log scale for undistorting the top-left raw pixel: both fall in a straight line from about 100 px to below 1e-11 px in 15 iterations; a dashed line marks iteration 5](/images/slam/post02/undistort_iterations.png)

Four things to see:

1. **The corner pixel came from outside the image.** Raw pixel \((0, 0)\) undistorts to \((-135.8, -92.1)\), 164 px away. The barrel lens squeezed that ray *into* the frame, so a raw EuRoC image sees more than a pinhole camera with the same \(K\). We meet this again in section 7.
2. **The error shrinks by the same factor every step, about 0.114.** A straight line on a log plot means *linear convergence*. We can predict the factor: for the radial part, one step maps \(r \mapsto r_d / f(r)\) with \(f(r) = 1 + k_1 r^2 + k_2 r^4\), which near the answer shrinks errors by \(|2 k_1 r^2 + 4 k_2 r^4| / f\). That gives 0.113. Here \(k_2\) almost cancels \(k_1\); a stronger lens can push the factor close to 1, and then the iteration crawls or diverges.
3. **OpenCV's default stops after 5 iterations.** Our 5-iteration answer matches `undistortPoints` without criteria to \(10^{-13}\) px; in the OpenCV version we ran, its documentation says the default is exactly 5 iterations. At this corner, that leaves 0.020 px.
4. **With criteria `(COUNT + EPS, 100, 1e-12)`, OpenCV agrees with our converged answer to \(10^{-12}\) px.**

For EuRoC, 0.020 px is far below detector noise. For a stronger lens it grows fast, so pass criteria when the corners matter.

## 7. Undistorting a Whole Image

Now we want an image in which straight lines are straight. The obvious idea, **forward mapping**, undistorts each raw pixel and paints it at its new place. That needs the iteration for every pixel, and the pixels land at non-integer places, leaving holes in some areas and overlaps in others.

The standard trick turns the question around. **Backward mapping**: for each pixel of the *output* image, ask where it came from in the raw image. That needs only the **forward** model:

1. Convert output pixel \((u, v)\) to normalized coordinates with the *output* camera matrix.
2. Distort it with the forward model.
3. Convert to raw pixels with \(K\), giving a non-integer position \((\text{map}_x, \text{map}_y)\).
4. Read the raw image there with **bilinear interpolation**.{{< sidenote >}}*Bilinear interpolation* reads a non-integer position by mixing the four surrounding pixels, each weighted by how close it is.{{< /sidenote >}}

Every output pixel gets exactly one value: no holes, no iteration.

{{< code file="slam/post02/undistort_image.py" region="maps" title="Build the backward maps" >}}

{{< code file="slam/post02/undistort_image.py" region="remap" title="Bilinear sampling" >}}

The tables `map_x`, `map_y` are what OpenCV's `cv::initUndistortRectifyMap` computes, the sampling is `cv::remap`, and `cv::undistort` is the two together. So we can check our version against OpenCV:

{{< code file="slam/post02/undistort_image.py" region="compare" title="Compare with OpenCV" >}}

{{< code file="slam/post02/undistort_image.py" title="Full image-undistortion script" >}}

```bash
python3 undistort_image.py $EUROC/V1_02_medium/mav0/cam0/sensor.yaml \
    $EUROC/V1_02_medium/mav0/cam0/data/1403715563912143104.png .
```

```text
output size 752 x 480 = 360960 pixels, one lens-model evaluation each
map vs cv2.initUndistortRectifyMap (CV_32FC1): max |dx| = 3.05e-05 px, max |dy| = 1.53e-05 px
numpy remap vs cv2.undistort: mean |diff| = 0.036 gray levels, max = 2, pixels with |diff| > 1: 0.013 %
map range: x in [55.6, 688.8], y in [19.2, 463.5]
output pixels with no source (black) for new K = K: 0.00 %
alpha = 0: new fx = 356.3, fy = 418.2, cx = 363.0, cy = 250.3; pixels with no source: 0.0 %
alpha = 1: new fx = 334.4, fy = 333.4, cx = 366.8, cy = 248.8; pixels with no source: 14.6 %
```

![Side by side: the raw cam0 frame with bent edges next to its undistorted version, where the same edges lie exactly on straight orange dashed lines](/images/slam/post02/euroc_undistorted.png)

*Left: raw. Right: our NumPy undistortion. The dashed lines join the undistorted end points of each edge, and the edges now lie on them.*

Our maps agree with OpenCV's float maps to \(3 \times 10^{-5}\) px, which is float32 rounding. The images differ by 0.036 gray levels on average and at most 2; only 0.013 % of the pixels differ by more than 1. The rest comes from sampling: for 8-bit images, OpenCV's `remap` rounds the sample position to a fraction of a pixel and uses integer weights, while we use full floating point.

**Build once, use every frame.** The maps depend on \(K\), the distortion coefficients, the output camera matrix and the image size. None of these changes between frames. So we pay the 360,960 lens-model evaluations once at startup, and each frame costs one bilinear lookup per pixel. At 20 frames per second and two cameras, that matters.

**Which output camera matrix?** With the original \(K\), the maps only read raw columns 55.6 to 688.8 and rows 19.2 to 463.5. The extra view that the barrel lens squeezed into the border (section 6, point 1) is cut away. OpenCV's `getOptimalNewCameraMatrix` offers a trade-off with a parameter `alpha`:

* `alpha = 0` keeps only valid pixels: no black borders (0.0 %).
* `alpha = 1` keeps every raw pixel: a smaller focal length (334.4 instead of 458.654), and 14.6 % of the output is black, with no data behind it.

![Two undistorted versions of the frame: alpha 0 fills the whole image; alpha 1 shows the whole raw field of view with curved black borders at the top, bottom and sides](/images/slam/post02/euroc_alpha.png)

*Left: `alpha = 0`. Right: `alpha = 1`, with black borders where no ray reaches.*

For SLAM, black borders are a trap: the detector sees a strong edge between image and black, and puts fake corners on it. Cropping avoids that, at the price of some view. Note that `alpha = 0` also gave different focal lengths for \(x\) and \(y\) (356.3 and 418.2): it stretches the image to fill the frame. Any choice works, as long as later code uses the **new** matrix, not the old \(K\).

## 8. Image or Keypoints?

There are two places to remove distortion:

* **Undistort whole images** before feature detection, as in section 7. The rest of the system never sees distortion.
* **Detect on the raw image and undistort only the keypoints**, as in section 6. This touches only the keypoints, not all 360,960 pixels, and the detector also sees the outer border.

ORB-SLAM2 uses both. Its EuRoC stereo example builds the maps for both cameras once, with `cv::initUndistortRectifyMap`, before the main loop, and calls `cv::remap` on every left and right image before tracking. Its stereo settings file for EuRoC sets the tracking camera's distortion coefficients to zero, because the images are already corrected. Stereo needs whole images for a second reason: the same maps also *rectify* the pair, so that a point appears on the same row in both images.{{< sidenote >}}*Rectification* virtually rotates both images so that the two cameras look exactly parallel. The match for a left pixel then lies on the same row of the right image.{{< /sidenote >}} The stereo search becomes a search along one row. Post 03 covers this.

In monocular and RGB-D mode, ORB-SLAM2 detects ORB features on the raw image. Each new frame then calls [`Frame::UndistortKeyPoints`](https://github.com/raulmur/ORB_SLAM2/blob/master/src/Frame.cc), which passes the keypoint coordinates to `cv::undistortPoints` with \(K\) and the distortion coefficients, and keeps the corrected copies next to the raw ones. If the first coefficient is zero, it just copies the keypoints, so in the stereo case (zero coefficients) the same call does nothing. The same file finds the image bounds by undistorting the four image corners, because of our point 1 in section 6: undistorted keypoints can land outside the raw image rectangle.

Our re-implementation is stereo only, so we take the first road. Here is a short excerpt of the rectifier from our own C++23 code. The maps are built once, when the rectifier is created; each frame only runs `cv::remap`:

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpt is from src/io/stereo_rectifier.cpp. -->

```cpp
// buildMaps(): called once per camera from StereoRectifier::create
const cv::Mat distortion(cam.D, true);  // k1, k2, p1, p2[, k3] as an N x 1 column
const Eigen::Matrix3d newK = cam.P.leftCols<3>();
cv::Mat mapX;
cv::Mat mapY;
cv::initUndistortRectifyMap(toCvMatrix(cam.K), distortion, toCvMatrix(cam.R), toCvMatrix(newK), size, CV_32F, mapX,
                            mapY);

// StereoRectifier::rectify: every frame
if (raw.left.size() != imageSize || raw.right.size() != imageSize) {
  // ... return an IoError: the tables were built for another size
}
StereoImages out;
// Each output pixel samples the raw image at (x, y) of the table, with bilinear interpolation.
cv::remap(raw.left, out.left, left.x, left.y, cv::INTER_LINEAR);
cv::remap(raw.right, out.right, right.x, right.y, cv::INTER_LINEAR);
```

It matches section 7 piece by piece. `cam.K` and `distortion` describe the raw camera, `newK` is the output camera matrix (taken from the rectified projection matrix `P`, see post 03), and `CV_32F` asks for float maps like the ones we compared against. `cam.R` is the rectifying rotation, which our NumPy version did not have. The class accepts 4 or 5 coefficients, so a Kalibr `radtan` file works without padding, and it refuses images whose size does not match its maps.

## 9. Common Bugs

Distortion code is short, so its bugs hide well: the image looks "almost right", the trajectory is "a bit off". Check these first.

**1. Wrong coefficient order.** OpenCV expects \((k_1, k_2, p_1, p_2, k_3)\); some tools write \((k_1, k_2, k_3, p_1, p_2)\). Put \(k_3\) where OpenCV expects \(p_1\), and you add a big tangential term to a lens that has almost none (EuRoC's real tangential part is at most 0.171 px). Check the order in the documentation of both the tool that wrote the numbers and the one that reads them.

**2. Applying the model to pixels.** The model works on normalized coordinates (section 2). With pixels, \(r^2\) explodes and the output is garbage. A quieter version: subtracting the image center instead of the principal point. For EuRoC `cam0`, they are 8.3 px and 8.9 px apart, so the result is *almost* right, which is worse.

**3. The wrong model family.** Kalibr supports two common models for pinhole cameras, `radtan` and `equidistant` (see the [Kalibr YAML formats](https://github.com/ethz-asl/kalibr/wiki/yaml-formats)). Both have four coefficients, so the files look alike. But the equidistant (fisheye) model applies its polynomial to the angle of the ray, not to \(r\). Feed its coefficients to the radtan formulas and the image is wrong everywhere except near the center. Always read `distortion_model` from the file. For EuRoC, it is `radial-tangential`.

**4. Forgetting that maps depend on the image size.** Maps are built for one \(K\) and one size. If you scale the images, say to half resolution, scale \(f_x, f_y, c_x, c_y\) too and rebuild the maps. The distortion coefficients stay the same: they live in normalized coordinates. Old maps on new-size images read from the wrong places, without any error. That is why our rectifier checks the size on every frame.

## Key Takeaways

* Distortion sits between "divide by depth" and "multiply by \(K\)". It acts on normalized coordinates, so its coefficients do not depend on the resolution.
* The radial-tangential (Brown-Conrady) model has radial terms \(k_1, k_2\) (barrel if \(k_1 < 0\), pincushion if \(k_1 > 0\)) and tangential terms \(p_1, p_2\). OpenCV order is \((k_1, k_2, p_1, p_2[, k_3])\); EuRoC and Kalibr `radtan` use the first four.
* EuRoC `cam0` is a strong barrel lens: corners move by up to 95.57 px, and 92.8 % of the pixels move by more than 1 px.
* Undistortion has no closed form. A fixed-point iteration converges linearly (factor 0.114 at the corner). OpenCV's default 5 iterations leave 0.020 px there.
* Whole images are undistorted by backward mapping: the forward model plus bilinear sampling, with maps built once. Our NumPy version matches `cv2.undistort` to 0.036 gray levels on average.
* ORB-SLAM2 rectifies whole images for stereo EuRoC (needed for row-aligned matching) and undistorts only keypoints for mono and RGB-D.

{{< quiz >}}
- q: 'On which coordinates does the radial-tangential distortion act?'
  options:
    - 'On pixel coordinates \((u, v)\), after \(K\).'
    - 'On normalized coordinates \((x, y) = (X/Z, Y/Z)\), before \(K\).'
    - 'On the 3D point \((X, Y, Z)\), before dividing by depth.'
  answer: 1
  explain: 'The chain is 3D point, divide by \(Z\), distort, then \(K\). That is why the same coefficients work at any resolution, and why plugging pixels into \(r^2\) gives garbage.'
- q: 'EuRoC `cam0` has \(k_1 = -0.283\). What does a grid of straight lines look like in its raw image?'
  options:
    - 'Barrel: the border is pulled toward the center, and the edges bow outward.'
    - 'Pincushion: the corners are pushed out, and the edges bow inward.'
    - 'Skewed: one side is stretched more than the other.'
  answer: 0
  explain: 'With \(k_1 < 0\), the factor \(1 + k_1 r^2 + k_2 r^4\) is below 1 away from the center, so points move inward. The skewed look is tangential distortion.'
- q: 'Where does OpenCV expect \(k_3\) in the distortion vector?'
  options:
    - 'Third, right after \(k_2\): \((k_1, k_2, k_3, p_1, p_2)\).'
    - 'First, because it is the strongest term.'
    - 'Fifth, after the tangential pair: \((k_1, k_2, p_1, p_2, k_3)\).'
  answer: 2
  explain: 'OpenCV order is \((k_1, k_2, p_1, p_2[, k_3])\). EuRoC and Kalibr `radtan` give only the first four, so \(k_3 = 0\).'
- q: 'To undistort a whole image, why do we loop over the OUTPUT pixels and apply the FORWARD model?'
  options:
    - 'Because the forward model is more accurate than the inverse.'
    - 'Because the forward model has a closed form, and every output pixel gets exactly one value: no holes, no overlaps, no iteration.'
    - 'Because OpenCV can only remap in that direction.'
  answer: 1
  explain: 'Backward mapping asks "where did this output pixel come from?" and needs only \(K\), the forward model and a bilinear lookup. Mapping raw pixels forward needs the iterative inverse and leaves holes.'
- q: 'We undistort the raw corner pixel of EuRoC `cam0` with `cv2.undistortPoints` and no criteria. What happens?'
  options:
    - 'It returns the exact answer, because the inverse has a closed form.'
    - 'It fails, because the corner lies outside the undistorted image.'
    - 'It runs 5 fixed-point iterations and stops, about 0.020 px short of the converged answer.'
  answer: 2
  explain: 'Our 5-iteration result matched OpenCV''s default to \(10^{-13}\) px. With `(COUNT + EPS, 100, 1e-12)` as criteria, OpenCV agreed with our converged answer to \(10^{-12}\) px.'
{{< /quiz >}}

**Previous:** [Post 01e: Derivatives on SO(3) and SE(3), the Jacobians an Optimizer Needs](../post01e-derivatives-on-so3-and-se3/)

**Next:** [Post 03a: Stereo Rectification, Making Matches Lie on One Row](../post03a-stereo-rectification/)
