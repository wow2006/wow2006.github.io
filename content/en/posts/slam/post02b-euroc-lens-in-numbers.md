---
title: "Post 02b: EuRoC's Real Lens, in Numbers"
date: 2026-12-14T13:05:00+03:00
weight: 12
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
In [post 02](../post02-lens-distortion/) we saw where distortion sits in the camera model (on normalized coordinates, between dividing by depth and multiplying by \(K\)), and the radial-tangential model with its OpenCV order \((k_1, k_2, p_1, p_2[, k_3])\). This post reads the real calibration of EuRoC `cam0` and measures how far its lens moves each pixel.

All code is plain Python with NumPy, Matplotlib and OpenCV (`opencv-python`). Every number in this post comes from running these scripts.

## What We Will Learn

* How far the EuRoC lens moves each pixel: up to 95.57 px.
* How to read the lens model from EuRoC's `sensor.yaml`, and why the rings of distortion are centered on the principal point.

---

## 1. EuRoC's Real Numbers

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

## Key Takeaways

* EuRoC `cam0` is a strong barrel lens: corners move by up to 95.57 px, and 92.8 % of the pixels move by more than 1 px.

{{< quiz >}}
- q: 'EuRoC `cam0` has \(k_1 = -0.283\). What does a grid of straight lines look like in its raw image?'
  options:
    - 'Barrel: the border is pulled toward the center, and the edges bow outward.'
    - 'Pincushion: the corners are pushed out, and the edges bow inward.'
    - 'Skewed: one side is stretched more than the other.'
  answer: 0
  explain: 'With \(k_1 < 0\), the factor \(1 + k_1 r^2 + k_2 r^4\) is below 1 away from the center, so points move inward. The skewed look is tangential distortion.'
- q: 'Where are the rings of distortion of EuRoC `cam0` centered, and what follows from it?'
  options:
    - 'On the image center, pixel \((375.5, 239.5)\). So \(r\) can be measured in pixels from the middle of the image.'
    - 'On pixel \((0, 0)\), the origin of the pixel grid. So \(r\) is the distance of a pixel from the top-left corner.'
    - 'On the principal point, 8.3 px left of and 8.9 px below the image center. So \(r\) is measured from there, in normalized coordinates.'
  answer: 2
  explain: 'Near the principal point the displacement is 0.0000 px. The model works on normalized coordinates, which are measured from the principal point, not from the image center.'
- q: 'How do we measure how far the EuRoC lens moves each pixel?'
  options:
    - 'We apply the distortion formulas directly to each pixel''s coordinates \((u, v)\), and measure how far the result moves.'
    - 'For each pixel \(u\) of an ideal image, we compute \(u_d = K \cdot \text{distort}(K^{-1} u)\) and measure \(|u_d - u|\).'
    - 'We undistort every raw pixel with an iterative solver, and measure how far it moved from where it started.'
  answer: 1
  explain: 'Pixels go to normalized coordinates with \(K^{-1}\), through the forward model, and back to pixels with \(K\). The forward model needs no iteration, and the largest move is 95.57 px, at the top-right corner.'
{{< /quiz >}}

**Previous:** [Post 02: Lens Distortion, Why Straight Lines Bend](../post02-lens-distortion/)

**Next:** [Post 02c: Going Backwards, Undistorting a Point](../post02c-undistorting-a-point/)
