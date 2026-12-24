---
title: "Post 02d: Undistorting a Whole Image"
date: 2026-12-14T13:15:00+03:00
weight: 14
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
In [post 02c](../post02c-undistorting-a-point/) we undistorted single points with a fixed-point iteration. This post removes distortion from a whole image with backward mapping, which needs only the forward model of [post 02](../post02-lens-distortion/), and checks our NumPy version against OpenCV.

All code is plain Python with NumPy, Matplotlib and OpenCV (`opencv-python`). Every number in this post comes from running these scripts.

## What We Will Learn

* How to undistort a whole image with backward mapping, and why the maps are built once.
* Which output camera matrix to choose, and why black borders are a trap for SLAM.

---

## 1. Undistorting a Whole Image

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

**Which output camera matrix?** With the original \(K\), the maps only read raw columns 55.6 to 688.8 and rows 19.2 to 463.5. The extra view that the barrel lens squeezed into the border ([post 02c](../post02c-undistorting-a-point/), point 1) is cut away. OpenCV's `getOptimalNewCameraMatrix` offers a trade-off with a parameter `alpha`:

* `alpha = 0` keeps only valid pixels: no black borders (0.0 %).
* `alpha = 1` keeps every raw pixel: a smaller focal length (334.4 instead of 458.654), and 14.6 % of the output is black, with no data behind it.

![Two undistorted versions of the frame: alpha 0 fills the whole image; alpha 1 shows the whole raw field of view with curved black borders at the top, bottom and sides](/images/slam/post02/euroc_alpha.png)

*Left: `alpha = 0`. Right: `alpha = 1`, with black borders where no ray reaches.*

For SLAM, black borders are a trap: the detector sees a strong edge between image and black, and puts fake corners on it. Cropping avoids that, at the price of some view. Note that `alpha = 0` also gave different focal lengths for \(x\) and \(y\) (356.3 and 418.2): it stretches the image to fill the frame. Any choice works, as long as later code uses the **new** matrix, not the old \(K\).

## Key Takeaways

* Whole images are undistorted by backward mapping: the forward model plus bilinear sampling, with maps built once. Our NumPy version matches `cv2.undistort` to 0.036 gray levels on average.

{{< quiz >}}
- q: 'To undistort a whole image, why do we loop over the OUTPUT pixels and apply the FORWARD model?'
  options:
    - 'Because the forward model is more accurate than the inverse.'
    - 'Because the forward model has a closed form, and every output pixel gets exactly one value: no holes, no overlaps, no iteration.'
    - 'Because OpenCV can only remap in that direction.'
  answer: 1
  explain: 'Backward mapping asks "where did this output pixel come from?" and needs only \(K\), the forward model and a bilinear lookup. Mapping raw pixels forward needs the iterative inverse and leaves holes.'
- q: 'Why are the undistortion maps built once, at startup, and not for every frame?'
  options:
    - 'Their inputs (\(K\), the distortion coefficients, the output camera matrix and the image size) never change between frames.'
    - 'The maps depend on the image content, and the first frame of a sequence is the sharpest one to build them from.'
    - 'Building them needs the iterative inverse model, which is too slow to run at 20 frames per second.'
  answer: 0
  explain: 'Building the maps costs 360,960 lens-model evaluations. Paid once at startup, it leaves each frame, at 20 frames per second and two cameras, with only the lookup: one bilinear read per pixel. Building them needs only the forward model, no iteration.'
- q: '`alpha = 1` keeps every raw pixel, but 14.6 % of the output is black. Why is that a trap for SLAM?'
  options:
    - 'The black pixels make the output larger than 752 × 480, so the maps no longer fit it.'
    - 'The black border hides 14.6 % of the raw pixels, so less of the view is left for features.'
    - 'The detector sees a strong edge between the image and the black border, and puts fake corners on it.'
  answer: 2
  explain: '`alpha = 0` crops to valid pixels only (0.0 % black), at the price of some view. Either way, later code must use the new camera matrix, not the old \(K\).'
{{< /quiz >}}

**Previous:** [Post 02c: Going Backwards, Undistorting a Point](../post02c-undistorting-a-point/)

**Next:** [Post 02e: Image or Keypoints? ORB-SLAM2, Our Rectifier and Common Bugs](../post02e-image-or-keypoints-and-common-bugs/)
