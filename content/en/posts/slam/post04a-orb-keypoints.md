---
title: "Post 04a: ORB Keypoints, FAST, the Pyramid and the Cell Grid"
date: 2026-12-16T09:00:00+03:00
weight: 21
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - computer-vision
  - features
  - orb
  - orb-slam2
  - python
  - cpp
---

In [post 03b](../post03b-depth-from-disparity/) we turned a stereo match into a depth. But we never said *which* pixels to match. A EuRoC image is 752 × 480, that is 360,960 pixels, and most of them are useless: a pixel on a white wall looks like its neighbours, so no algorithm can find it again in the next frame. We need to pick a few hundred points that are **easy to find again**, and give each one a short **fingerprint** so we can recognise it later. That is what ORB does, and it is the first block of ORB-SLAM2 that we write completely ourselves.

This post and [post 04a2](../post04a2-orb-keypoints-quadtree/) find the points. [Post 04b](../post04b-orb-descriptors/) gives each one its fingerprint. We build the extractor in Python first, on a real EuRoC frame, then show the C++ that does the same. Every number comes from running the scripts.

## What We Will Learn

* What a feature is: a **keypoint** (where) plus a **descriptor** (what it looks like), and why corners make good keypoints.
* How ORB-SLAM2 finds keypoints with FAST on an 8-level image pyramid, cell by cell.
* Real numbers on one EuRoC frame: 112 corners with one global threshold against 854 with the grid.

---

## 1. What Is a Feature?

Take two frames of the same scene, a few centimetres apart. To track the camera, we must say "this point in frame 1 is *that* point in frame 2". We do that for a handful of points, and the rest of SLAM works from those matches.

A **feature** has two parts:

* a **keypoint**: the position \((u, v)\) in the image, plus a scale (how big the patch around it is) and an angle (which way it points);
* a **descriptor**: a short vector of numbers that summarises the patch around the keypoint. Two descriptors of the same physical point, seen from two cameras, should be close. Descriptors of different points should be far apart.

Which points make good keypoints? Look at three places in an image:

* **A flat area** (a white wall): moving a window around changes nothing. Any position looks the same, so the point cannot be pinned down.
* **An edge**: moving the window *along* the edge changes nothing. We can pin the point down across the edge, but not along it.
* **A corner**: moving the window in *any* direction changes what we see. The point can be pinned down in both directions.

So we look for **corners**. ORB uses the **FAST** corner detector, because it is very fast, and a SLAM system runs it on every frame, twice (left and right).

## 2. FAST: Is This Pixel a Corner?

Take a pixel \(p\) with intensity \(I_p\) and look at the 16 pixels on a circle of radius 3 around it. Then choose a threshold \(t\). The pixel is a **corner** if at least 9 *neighbouring* pixels of that circle are all brighter than \(I_p + t\), or all darker than \(I_p - t\).{{< sidenote >}}This is the 9-of-16 variant, `FAST_FEATURE_DETECTOR_TYPE_9_16` in OpenCV, which is what `cv::FAST` uses by default. The original FAST paper used 12 of 16; fewer pixels make a more permissive test.{{< /sidenote >}}

Here is the test on three pixels of a real EuRoC frame (the one we use from section 4 on), around a small dark box on the wall. The numbers are pixel values. Look for the longest unbroken run of orange (brighter) or blue (darker) squares around the circle.

<img src="/images/slam/post04/fast_test.png" alt="Left: a close-up of a small dark box on a white wall, with three red squares marking where the crops come from. Right: three enlarged 11 by 11 pixel crops with the 16 circle pixels outlined and labelled with their values. (a) The box's top-left corner, value 126: 10 circle pixels in a row are brighter, so it is a corner. (b) A pixel on the box's top edge, value 160: 8 brighter and 8 darker, longest run 8, not a corner. (c) A pixel inside the box, value 40: all 16 similar, not a corner" class="center">

*With \(t = 20\). (a) A corner: 10 brighter pixels in a row. (b) An edge cuts the circle into two halves of 8, one short of 9. (c) A flat area: nothing is brighter or darker.*

<small>Images: EuRoC MAV dataset, sequence V1_02_medium, cam0, timestamp 1403715563912143104. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified, cropped and scaled; pixel values, FAST corners and keypoints drawn.</small>

In code, the test is a few lines. On this frame it marks exactly the same pixels as OpenCV's FAST with non-maximum suppression turned off:

{{< code file="slam/post04/fast_test.py" region="segment_test" title="The FAST segment test, one pixel" >}}

```bash
python3 fast_test.py $EUROC/V1_02_medium/mav0 1403715563912143104 $EUROC/EuRoC.yaml .
```

The threshold \(t\) sets how contrasty a corner must be: a low \(t\) accepts weak corners, a high \(t\) only strong ones. ORB-SLAM2 uses \(t = 20\) first, and \(t = 7\) as a fallback. We will see why in section 4.

In practice OpenCV does the test for us, much faster (`cv2.FastFeatureDetector_create`). With non-maximum suppression, it keeps only the strongest corner in each small neighbourhood. Its *response* is the corner score, which we use later to decide which corner to keep.

Two details matter later:

* The circle has radius 3, so FAST cannot report a corner closer than 3 pixels to the edge of the image it sees.
* The descriptor ([post 04b](../post04b-orb-descriptors/)) reads pixels up to about 18 pixels away from the keypoint, so ORB-SLAM2 keeps keypoints **19 pixels** away from every image border (`EDGE_THRESHOLD = 19`).

## 3. The Image Pyramid: Same Point, Different Sizes

When the camera moves closer, every detail grows. FAST's small circle and the fixed 31 × 31 patch of the descriptor then see a different part of the structure, so the same point looks different. To handle this, ORB looks at the image at **several sizes**. This is the **image pyramid**: level 0 is the original image, and each next level is the previous one shrunk by a factor of 1.2:

{{< code file="slam/post04/orb_common.py" region="pyramid" title="Image pyramid: 1.2 per level, 8 levels" >}}

Here are the 8 levels of our frame, drawn at their true sizes. The orange square is 31 × 31 pixels on every level, around the same corner of the scene. Watch how much of the scene it covers.

<img src="/images/slam/post04/pyramid.png" alt="The eight pyramid levels of the EuRoC frame side by side at their true relative sizes, from level 0 at 752 by 480 pixels down to level 7 at 210 by 134 pixels, each labelled with its size and its scale 1.2 to the power k. An orange 31 by 31 pixel square marks the same corner of a small dark box on every level: on level 0 it covers only the corner, on level 7 the whole box" class="center">

*Each level is 1.2 times smaller than the one before. Measured in level-0 pixels, the same 31 px square spans 31 px on level 0 and 111 px on level 7 (31 × 3.583).*

```bash
python3 pyramid_demo.py $EUROC/V1_02_medium/mav0 1403715563912143104 $EUROC/EuRoC.yaml .
```

A keypoint found on level \(k\) has coordinates in that level's pixels. To use it with the other blocks, we multiply by \(1.2^k\) to get level-0 coordinates, and we remember \(k\) in the `octave` field. A feature found at level 3 is a larger structure of the scene than one found at level 0, so its patch is \(1.2^3\) times larger. This is how ORB handles a change of scale.

How many keypoints does each level get? ORB-SLAM2 wants \(N = 1200\) in total. Level \(k\) is \(1.2^k\) times smaller in each direction, and it gets \(1.2^k\) times fewer keypoints. So each level gets 1/1.2, about 83 %, of the level above it. Level 0 gets \(s\), level 1 gets \(s r\), level 2 gets \(s r^2\), and so on, with \(r = 1/1.2\). This is a **geometric series**. The eight shares must add up to \(N\): \(s\,(1 + r + \dots + r^{7}) = N\). Adding them gives a short formula: \(s = N(1-r)/(1-r^8) \approx 260.6\), which rounds to 261. The code uses this formula:

{{< code file="slam/post04/orb_common.py" region="budgets" title="Keypoint budget per level" >}}

For \(N = 1200\) this gives **261, 217, 181, 151, 126, 105, 87, 72**, which sum to exactly 1200 (the last level takes the rest, so rounding never changes the total).

## 4. FAST Cell by Cell

If we ran FAST once on the whole image with \(t = 20\), the textured regions would give many corners and the smooth regions none. Here is a real EuRoC frame (V1_02_medium, timestamp 1403715563912143104, rectified as in [post 03a4](../post03a4-rectifying-a-real-pair/)): one global call at \(t = 20\) finds only **112** corners.

ORB-SLAM2 does it differently. It cuts the image into **cells of 30 × 30 pixels** and runs FAST in each cell with \(t = 20\). **If a cell finds nothing, FAST runs again in that cell with \(t = 7\)**. So a dark or smooth cell can still give a few weak corners. A cell that already has strong corners keeps only those.

{{< code file="slam/post04/orb_common.py" region="fast_cell" title="FAST per cell, with a fallback threshold" >}}

There is one subtlety: FAST needs 3 pixels around a pixel, so a corner on the edge of a cell would be missed. We search a rectangle **3 pixels larger** than the cell on every side, and then keep only the corners that fall inside the cell itself. So no corner is lost, and none is reported twice.

To compare, we count how many cells of the valid area contain no corner at all. The valid area is the image minus the 19 px border: 714 × 442 px, which is 24 × 15 = 360 cells of 30 px.

{{< code file="slam/post04/grid_vs_global.py" region="occupancy" title="Counting empty cells" >}}

```text
one global call, threshold 20        112 corners, 310 of 360 cells empty (86 %)
one global call, threshold 7        1088 corners, 179 of 360 cells empty (50 %)
per cell, 20 then 7 (ORB-SLAM2)      854 corners, 169 of 360 cells empty (47 %)
```

```bash
python3 grid_vs_global.py $EUROC/V1_02_medium/mav0 1403715563912143104 $EUROC/EuRoC.yaml .
```

<img src="/images/slam/post04/grid_vs_global.png" alt="Three copies of the same EuRoC frame with orange dots for FAST corners. Left: a global threshold of 20 gives 112 sparse corners. Middle: a global threshold of 7 gives 1088 corners, many crowded on the textured wall. Right: the per-cell search gives 854 corners with a similar spread" class="center">

*The same frame, three ways. Orange dots are FAST corners.*

What the numbers say, without overselling:

* A single threshold of 20 leaves 86 % of the cells empty. In a smooth scene this starves the tracker.
* The grid with fallback covers the image about as well as a global threshold of 7 (169 empty cells against 179), but with **234 fewer corners**: cells that already have strong corners keep only those.
* Many cells stay empty anyway. They are the white wall and the dark panel, where there is nothing to find. No threshold fixes that.

## 5. Common Bugs

* **Keypoints too close to the border.** A descriptor that reads outside the image crashes or reads garbage. Keep the 19 px margin.
* **Forgetting the scale.** A keypoint from level \(k\) is in that level's pixels. Multiply by \(1.2^k\) before using it anywhere else, and remember the level: its patch is \(31 \times 1.2^k\) pixels in the original image.
* **Rounding the budget.** If every level is rounded, the sum can differ from 1200. The last level takes the rest.

## Key Takeaways

* A feature is a keypoint (position, scale, angle) plus a descriptor. Corners make good keypoints because they can be pinned down in both directions.
* ORB-SLAM2 runs FAST on an 8-level pyramid (scale 1.2), in 30 × 30 cells with a fallback threshold (20, then 7). Each level gets its share of 1200: 261, 217, 181, 151, 126, 105, 87, 72.
* On our frame, one global threshold of 20 finds 112 corners and leaves 86 % of the cells empty; the grid finds 854.

{{< quiz >}}
- q: 'Why does ORB-SLAM2 run FAST in 30 × 30 cells, with a lower threshold for cells that find nothing, instead of once on the whole image?'
  options:
    - 'Because FAST cannot process an image larger than 30 × 30 pixels.'
    - 'Because one global threshold finds corners only in textured regions. The per-cell search with fallback gives every cell a chance to contribute, without flooding cells that already have strong corners.'
    - 'Because the cells make FAST rotation invariant.'
  answer: 1
  explain: 'On our frame a single threshold of 20 leaves 86 % of the cells empty. The grid with the fallback to 7 reduces that to 47 %, with fewer corners than a global threshold of 7.'
- q: 'A pixel lies on a straight edge. Why is it a poor keypoint?'
  options:
    - 'Moving a window along the edge changes nothing, so it is pinned down across the edge but not along it.'
    - 'All 16 pixels of its FAST circle are similar to it, as on a flat wall, so the test finds nothing.'
    - 'Its descriptor would read pixels outside the image, so it must be kept 19 px from the border.'
  answer: 0
  explain: 'A flat area cannot be pinned down at all, an edge only across it, a corner in every direction. FAST agrees: on the box''s top edge, the circle splits into two runs of 8, one short of 9.'
- q: 'Why does level 0 of the pyramid get 261 of the 1200 keypoints, and level 7 only 72?'
  options:
    - 'Because each level''s budget is the number of corners FAST finds on it, and coarse levels have fewer.'
    - 'Because coarse levels are blurrier and noisier, so ORB-SLAM2 trusts their keypoints less.'
    - 'Because level \(k\) is \(1.2^k\) times smaller in each direction, so it gets \(1.2^k\) times fewer: a geometric series that sums to 1200.'
  answer: 2
  explain: 'With \(r = 1/1.2\), level 0 gets \(s = N(1-r)/(1-r^8) \approx 260.6\), rounded to 261, and each next level about 83 % of the one above. The last level takes the rest, so the total stays exactly 1200.'
{{< /quiz >}}

**Previous:** [Post 03b: Depth from Disparity](../post03b-depth-from-disparity/)

**Next:** [Post 04a2: ORB Keypoints, the Quadtree and the Whole Extractor](../post04a2-orb-keypoints-quadtree/)
