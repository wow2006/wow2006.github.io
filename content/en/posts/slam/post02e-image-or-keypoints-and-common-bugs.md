---
title: "Post 02e: Image or Keypoints? ORB-SLAM2, Our Rectifier and Common Bugs"
date: 2026-12-14T13:20:00+03:00
weight: 15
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
In [post 02c](../post02c-undistorting-a-point/) we undistorted single points, and in [post 02d](../post02d-undistorting-a-whole-image/) whole images. This post asks which of the two a SLAM system should do, shows how ORB-SLAM2 answers and the small C++ class in our own code that does it, and ends with four common bugs of distortion code.

## What We Will Learn

* Why ORB-SLAM2 undistorts whole images for stereo, but only keypoints for mono and RGB-D.
* How our C++ rectifier builds its maps once and remaps every frame.
* Four common bugs in distortion code, and why they are hard to see.

---

## 1. Image or Keypoints?

There are two places to remove distortion:

* **Undistort whole images** before feature detection, as in [post 02d](../post02d-undistorting-a-whole-image/). The rest of the system never sees distortion.
* **Detect on the raw image and undistort only the keypoints**, as in [post 02c](../post02c-undistorting-a-point/). This touches only the keypoints, not all 360,960 pixels, and the detector also sees the outer border.

ORB-SLAM2 uses both. Its EuRoC stereo example builds the maps for both cameras once, with `cv::initUndistortRectifyMap`, before the main loop, and calls `cv::remap` on every left and right image before tracking. Its stereo settings file for EuRoC sets the tracking camera's distortion coefficients to zero, because the images are already corrected. Stereo needs whole images for a second reason: the same maps also *rectify* the pair, so that a point appears on the same row in both images.{{< sidenote >}}*Rectification* virtually rotates both images so that the two cameras look exactly parallel. The match for a left pixel then lies on the same row of the right image.{{< /sidenote >}} The stereo search becomes a search along one row. Post 03 covers this.

In monocular and RGB-D mode, ORB-SLAM2 detects ORB features on the raw image. Each new frame then calls [`Frame::UndistortKeyPoints`](https://github.com/raulmur/ORB_SLAM2/blob/master/src/Frame.cc), which passes the keypoint coordinates to `cv::undistortPoints` with \(K\) and the distortion coefficients, and keeps the corrected copies next to the raw ones. If the first coefficient is zero, it just copies the keypoints, so in the stereo case (zero coefficients) the same call does nothing. The same file finds the image bounds by undistorting the four image corners, because of our point 1 in [post 02c](../post02c-undistorting-a-point/): undistorted keypoints can land outside the raw image rectangle.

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

It matches [post 02d](../post02d-undistorting-a-whole-image/) piece by piece. `cam.K` and `distortion` describe the raw camera, `newK` is the output camera matrix (taken from the rectified projection matrix `P`, see post 03), and `CV_32F` asks for float maps like the ones we compared against. `cam.R` is the rectifying rotation, which our NumPy version did not have. The class accepts 4 or 5 coefficients, so a Kalibr `radtan` file works without padding, and it refuses images whose size does not match its maps.

## 2. Common Bugs

Distortion code is short, so its bugs hide well: the image looks "almost right", the trajectory is "a bit off". Check these first.

**1. Wrong coefficient order.** OpenCV expects \((k_1, k_2, p_1, p_2, k_3)\); some tools write \((k_1, k_2, k_3, p_1, p_2)\). Put \(k_3\) where OpenCV expects \(p_1\), and you add a big tangential term to a lens that has almost none (EuRoC's real tangential part is at most 0.171 px). Check the order in the documentation of both the tool that wrote the numbers and the one that reads them.

**2. Applying the model to pixels.** The model works on normalized coordinates ([post 02](../post02-lens-distortion/), section 2). With pixels, \(r^2\) explodes and the output is garbage. A quieter version: subtracting the image center instead of the principal point. For EuRoC `cam0`, they are 8.3 px and 8.9 px apart, so the result is *almost* right, which is worse.

**3. The wrong model family.** Kalibr supports two common models for pinhole cameras, `radtan` and `equidistant` (see the [Kalibr YAML formats](https://github.com/ethz-asl/kalibr/wiki/yaml-formats)). Both have four coefficients, so the files look alike. But the equidistant (fisheye) model applies its polynomial to the angle of the ray, not to \(r\). Feed its coefficients to the radtan formulas and the image is wrong everywhere except near the center. Always read `distortion_model` from the file. For EuRoC, it is `radial-tangential`.

**4. Forgetting that maps depend on the image size.** Maps are built for one \(K\) and one size. If you scale the images, say to half resolution, scale \(f_x, f_y, c_x, c_y\) too and rebuild the maps. The distortion coefficients stay the same: they live in normalized coordinates. Old maps on new-size images read from the wrong places, without any error. That is why our rectifier checks the size on every frame.

## Key Takeaways

* ORB-SLAM2 rectifies whole images for stereo EuRoC (needed for row-aligned matching) and undistorts only keypoints for mono and RGB-D.

{{< quiz >}}
- q: 'Why does ORB-SLAM2 undistort whole images for stereo EuRoC, and not only the keypoints?'
  options:
    - 'Because undistorting only the keypoints is slower than remapping all 360,960 pixels of each image.'
    - 'Because the same maps also rectify the pair, so that a match lies on the same row of both images.'
    - 'Because EuRoC images have no distortion, which is why the stereo settings file sets the coefficients to zero.'
  answer: 1
  explain: 'The maps remove distortion and rectify in one lookup, and the stereo search becomes a search along one row. Mono and RGB-D need no rectification, so there ORB-SLAM2 undistorts only the keypoints.'
- q: 'A Kalibr file has four coefficients and `distortion_model: equidistant`. What happens if we feed them to the radtan formulas?'
  options:
    - 'The image is wrong everywhere except near the center.'
    - 'It works, since both models have four coefficients.'
    - 'Only the tangential part comes out wrong.'
  answer: 0
  explain: 'The equidistant (fisheye) model applies its polynomial to the angle of the ray, not to \(r\). The files look alike, so always read `distortion_model`.'
- q: 'We halve the image resolution but keep the old maps. What happens, and what is the fix?'
  options:
    - '`cv::remap` stops with a size error, so we notice at once and rebuild the maps.'
    - 'The maps still fit, but the distortion coefficients must be halved, since the image is half as large.'
    - 'The maps read from the wrong places with no error. Scale \(f_x, f_y, c_x, c_y\) and rebuild the maps; the coefficients stay.'
  answer: 2
  explain: 'Maps are built for one \(K\) and one size. The coefficients live in normalized coordinates, so they do not change. That is why our rectifier checks the size on every frame.'
{{< /quiz >}}

**Previous:** [Post 02d: Undistorting a Whole Image](../post02d-undistorting-a-whole-image/)

**Next:** [Post 03a: Stereo Rectification, Making Matches Lie on One Row](../post03a-stereo-rectification/)
