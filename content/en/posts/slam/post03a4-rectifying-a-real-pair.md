---
title: "Post 03a4: Rectifying a Real EuRoC Pair, Measured"
date: 2026-12-15T09:15:00+03:00
weight: 19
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
In [post 03a3](../post03a3-stereorectify-on-euroc/) we ran `cv2.stereoRectify` on EuRoC's calibration, got \(R_1, R_2, P_1, P_2\), and compared them with ORB-SLAM2's `EuRoC.yaml`. This post builds the maps, rectifies a real pair, and measures how well the rows line up, with our matrices and with the file's.

All code is plain Python with NumPy, Matplotlib and OpenCV (`opencv-python`). Every number in this post comes from running these scripts.

## What We Will Learn

* How well rectification works on a real pair: the median row difference of matches drops from 12.67 px to 0.12 px.
* How we measure it: SIFT matches, a ratio test and a fundamental-matrix RANSAC.
* What rectification costs: fewer keypoints, since `alpha = 0` crops the border.

---

## 1. Rectifying a Real Pair

Building the maps is post 02d's `initUndistortRectifyMap`, with two new arguments: \(R_1\) (or \(R_2\)) and the left 3 × 3 block of \(P_1\) (or \(P_2\)). For each rectified pixel, the map turns the ray back by \(R^\top\), applies the lens model \(D\), and reads the raw image there.

{{< code file="slam/post03/euroc_stereo.py" region="maps" title="Maps for one camera" >}}

{{< code file="slam/post03/rectify_pair.py" region="remap" title="Build once, remap every frame" >}}

We take the same frame as in post 02, timestamp 1403715563912143104, now from both cameras:

<!-- TODO(author): EuRoC rights statement on the ETH Research Collection is "In Copyright - Non-Commercial Use Permitted". Confirm this blog counts as non-commercial use before publishing the EuRoC-derived figure (euroc_pair_lines). -->
<img src="/images/slam/post03/euroc_pair_lines.png" alt="Top: raw left and right EuRoC frames side by side with orange horizontal lines every 40 rows; the right image shows the same objects lower down. Bottom: the rectified pair with the same lines; each line now crosses the same features in both images" class="center">

*Top: raw. Bottom: rectified. Orange lines every 40 rows. Follow the top edge of the wooden panel: in the raw pair it sits lower on the right; after rectification, it sits on the same row.*

<small>Images: EuRoC MAV dataset, sequence V1_02_medium, cam0 and cam1, timestamp 1403715563912143104. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified, horizontal lines added.</small>

Looking is not measuring. To measure, we need matches: the same point found in both images. We use OpenCV's SIFT detector here; it is robust and needs no tuning.{{< sidenote >}}Our C++ code will use its own ORB features (post 04). Here we only need good matches to test the geometry, so any reliable detector will do.{{< /sidenote >}} Then two filters:

1. **The ratio test.** For each left feature, find the two closest right descriptors. Keep the match only if the best is clearly better than the second best (distance below 0.75 times).{{< sidenote >}}This is *Lowe's ratio test*, from the SIFT paper. If the two best candidates look almost the same, the match is a guess, so we drop it.{{< /sidenote >}}
2. **A fundamental-matrix RANSAC.** Fit \(F\) ([post 03a](../post03a-stereo-rectification/), section 2) to the matches and keep those within 1 px of their epipolar line.{{< sidenote >}}*RANSAC* fits a model to random small subsets of the data and keeps the model that most points agree with. Points that disagree are outliers.{{< /sidenote >}} The model only says \"the match is on *some* line\", so it does not favor the rectified images. For the raw images, we first undistort the keypoints with each camera's \(K\) and \(D\), since the line model needs distortion-free points. A fixed seed makes every run give the same inliers.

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

* On a real EuRoC pair, the median row difference of matches drops from 12.67 px (raw) to 0.12 px (rectified). Our matrices and those of ORB-SLAM2's `EuRoC.yaml` align the rows equally well.
* Raw disparities are not trustworthy: 24 raw matches have \(u_L - u_R \le 0\). In the rectified images, there are none.

{{< quiz >}}
- q: 'On the EuRoC pair, what is the median row difference of the inlier matches before and after rectification?'
  options:
    - '12.67 px raw, 0.12 px rectified.'
    - '0.12 px raw, 12.67 px rectified.'
    - '6.863 px raw, 0 px rectified.'
  answer: 0
  explain: 'In the raw pair, the right image sees everything about 12.67 px lower. After rectification, the median is 0.12 px, the level of keypoint noise.'
- q: 'Why does the fundamental-matrix RANSAC not favor the rectified images?'
  options:
    - 'Because it uses a fixed seed, so every run keeps the same inliers.'
    - 'Because its model only says that the match is on *some* epipolar line, not on the same row.'
    - 'Because it keeps only matches within 1 px of the same row, raw or rectified.'
  answer: 1
  explain: 'Any epipolar geometry fits \(F\), slanted lines included. So the filter keeps good matches in the raw and in the rectified pair alike, and the row difference is a fair test.'
- q: 'The raw left image has 332 SIFT keypoints, the rectified one 246. Why does rectification cost features?'
  options:
    - 'SIFT finds fewer features in rectified images, because their epipolar lines are horizontal.'
    - 'The ratio test is stricter on rectified images, so more keypoints are dropped.'
    - '`alpha = 0` crops the border, and the bilinear remap smooths the image a little.'
  answer: 2
  explain: 'The `alpha = 0` crop loses the border of the raw image, and the bilinear remap smooths what is left a little: that is the price of the 1D search. The ratio test comes later, and drops matches, not keypoints.'
{{< /quiz >}}

**Previous:** [Post 03a3: cv2.stereoRectify on EuRoC, Checked Against EuRoC.yaml](../post03a3-stereorectify-on-euroc/)

**Next:** [Post 03b: Depth from Disparity](../post03b-depth-from-disparity/)
