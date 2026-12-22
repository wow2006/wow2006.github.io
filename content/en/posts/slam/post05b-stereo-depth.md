---
title: "Post 05b: Stereo Matching, the Median Test and Depth per Keypoint"
date: 2026-12-16T12:00:00+03:00
weight: 11
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - computer-vision
  - stereo
  - features
  - orb-slam2
  - python
  - cpp
---

In [post 05a](../post05a-stereo-row-search/) we built the first two steps of the stereo matcher. For each left keypoint, we **searched** one row of the right image for the keypoint with the closest descriptor, then **refined** its position to a fraction of a pixel with an SAD window and a parabola. Each match now has a disparity and an SAD: a number that says how well the two windows fit.

Some of these matches are still wrong. This post adds the last step, a **median test** that drops the worst of them. Then we run the whole matcher on a real EuRoC pair, look at the depths, and ask a hard question: how do we know the matcher is right?

We use the same frame as in post 05a (V1_02_medium, timestamp 1403715563912143104). Every number comes from running the scripts.

## What We Will Learn

* Why the final median test removes bad matches, and why it compares each match with the typical match of the frame.
* Real numbers: 653 of 1200 left keypoints get a depth, the median depth is 2.86 m, and 612 of them are close points.
* How to check a matcher against an independent method: our disparity is within 0.27 px (median) of a dense matcher.

---

## 1. The Median Test

Some matches pass all filters and are still wrong: a repeated pattern, or a keypoint on an occlusion edge (a point that one camera sees and the other does not, because something is in front of it). They tend to have a high SAD, because the two windows do not look alike.

But what is a "high" SAD? It depends on the frame: a contrasty, noisy image gives larger SADs everywhere than a dull one. So the matcher does not use a fixed limit. It compares each match with the typical match *of this frame*. It computes the **median SAD** of all its matches, and drops every match whose SAD is above \(1.5 \times 1.4 = 2.1\) times the median.

<img src="/images/slam/post05/median_test.png" alt="Histogram of the SAD of 815 matches. Most are between 50 and 600, peaking near 200. A dotted line marks the median SAD at 298 and a dashed red line the limit at 626. The 653 matches left of the limit are blue, the 162 right of it are red, in a long tail up to 2500 and beyond" class="center">

*The SAD of the 815 matches of our frame. The median is 298, so the limit is 626. Matches above it (red) are dropped. Most of the good matches are well below the limit; the dropped ones form a long tail.*

```bash
python3 stereo_figures.py $EUROC/V1_02_medium/mav0 1403715563912143104 $EUROC/EuRoC.yaml .
```

Here is the whole matcher: the search and the refinement of post 05a for every left keypoint, then the median test at the end.

{{< code file="slam/post05/stereo_common.py" region="match" title="The whole matcher" >}}

## 2. Running It on a Real Pair

We extract features from the rectified left and right images of one V1_02_medium frame and match them:

{{< code file="slam/post05/stereo_demo.py" region="run" title="Match one pair" >}}

```bash
python3 stereo_demo.py $EUROC/V1_02_medium/mav0 1403715563912143104 $EUROC/EuRoC.yaml .
```

```text
keypoints: left 1200, right 1200
left keypoints with a valid stereo match: 653 of 1200 (54 %)
  rejected by the SAD median test: 162 of 815
  descriptor distance of the matches: median 22 bits
  disparity: median 16.8 px, range 10.19 to 172.6 px
  depth: median 2.86 m, 5th to 95th percentile 2.30 to 3.91 m
  close points (depth < 35 baselines = 3.853 m): 612 of 653
```

What the numbers say:

* 815 left keypoints survived the descriptor search and the SAD refinement. The median test dropped 162 of them, and 653 keep a depth.
* The 547 without a depth are not an error. Some have no partner: the two cameras see slightly different areas, so a keypoint near the left edge of the left image is not visible in the right one. Many others sit on smooth or repeated areas, where the descriptor test fails.
* The median descriptor distance of the final matches is 22 bits, far below the 75 limit.
* The typical depth is 2.3 to 3.9 m, which is right for a room. 612 of 653 points are *close* (below 35 baselines = 3.853 m). In [post 03b](../post03b-depth-from-disparity/) we saw that close points are the ones whose depth is reliable.

<img src="/images/slam/post05/stereo_depth.png" alt="Left: the EuRoC frame with coloured dots for the keypoints that have a depth, red-orange near, green and blue far, and white crosses for keypoints without a depth. Right: a histogram of depths from 2 to 4.7 metres, peaking at about 2.8 metres, with a dashed line at the close and far border, 3.85 metres" class="center">

*Left: keypoints coloured by depth (m); white crosses have no match. Right: the depth histogram.*

<small>Images: EuRoC MAV dataset, sequence V1_02_medium, cam0 and cam1, timestamp 1403715563912143104. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified; keypoints and depths drawn.</small>

One keypoint came out at 0.28 m (the dark red dot on the wall): its disparity is 172.6 px, much larger than all others. It is almost certainly a wrong match that passed every test. The matcher cannot catch everything. That is why tracking has its own outlier rejection later (post 06b).

## 3. Is the Matcher Right?

Our own matcher agreeing with itself proves nothing. We need a second opinion from a method that works differently.

OpenCV's `StereoSGBM` is a **dense** matcher: it compares small blocks of pixels along the rows and estimates a disparity for every pixel where it is confident. It does not use ORB at all. We compute its disparity for the same rectified pair, and compare it with ours at our keypoints:

{{< code file="slam/post05/stereo_demo.py" region="sgbm" title="Dense disparity as a sanity check" >}}

```text
Against dense SGBM (a different algorithm, so a sanity check, not ground truth):
  ORB matcher, with sub-pixel           651 keypoints with an SGBM value: median |difference| 0.27 px, 90th percentile 0.74 px
  ORB matcher, integer SAD shift only   651 keypoints with an SGBM value: median |difference| 0.41 px, 90th percentile 1.09 px
  ORB matcher, no median test           813 keypoints with an SGBM value: median |difference| 0.29 px, 90th percentile 0.90 px
  only the matches the median test drops  162 keypoints with an SGBM value: median |difference| 0.44 px, 90th percentile 5.80 px
```

* The two methods agree to **0.27 px** at the median.
* The **parabola helps**: 0.41 px with integer shifts only, 0.27 px with it.
* The **median test is doing its job**. The 162 matches it drops are *not* much worse at the median (0.44 px). But their 90th percentile is 5.80 px, against 0.74 px for those it keeps. So it removes the tail of bad matches, and it does so by SAD alone.

SGBM is not ground truth: it has its own errors, and it only gives a value where it is confident. We use it to see that nothing is badly wrong. A check against true depth would need a reference scan of the room, which we do not use here.

## 4. In Our C++ Code

In `computeStereoMatches`, the median test is the last step, after the search and the refinement of post 05a:

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/features/stereo_matching.cpp and src/features/stereo_matching.hpp. -->

```cpp
// features/stereo_matching.cpp: a SAD much worse than the typical one is probably a wrong match
std::ranges::sort(sadAndIndex);
const auto median = static_cast<double>(sadAndIndex[sadAndIndex.size() / 2].first);
const double limit = params.outlierMedianFactor * median;   // 1.5 * 1.4
```

One C++ detail worth knowing: the comparison is `sad > limit`, so a perfect image with median SAD 0 does not reject everything.

A frame holds the result: `uRight` and `depth` per left keypoint, with \(-1\) where there is no match (in Python we use NaN). Our Python port has the same algorithm, but we have not compared its output match by match with the C++ output on this frame. The C++ tests check the grid, the depth from a known disparity and the matcher on synthetic images.

## 5. Common Bugs

* **Trusting far points.** A match at \(d = 10\) px has a depth error of about \(\Delta d / d\) (10 % for 1 px). That is why the keyframe decision and the creation of new map points (post 06b) count the *close* points.
* **Taking the sanity check for ground truth.** SGBM has its own errors. A small difference to it says that nothing is badly wrong, not that the depth is right.

## Key Takeaways

* A median test on the SAD removes the tail of bad matches (90th percentile 5.80 px against 0.74 px), but not all: one keypoint at 0.28 m survived.
* On a real EuRoC frame, 653 of 1200 left keypoints get a depth, median 2.86 m, and 612 of them are close (below 3.853 m).
* Against a dense matcher, our disparities differ by 0.27 px at the median, and by 0.41 px without the parabola of post 05a.
* These 3D points are the input of tracking, in [post 06a](../post06a-tracking-motion-model-and-search/).

{{< quiz >}}
- q: 'The matcher computes the median SAD of all its matches and drops those above 2.1 times the median. Why the median and not the mean?'
  options:
    - 'The median is faster to compute.'
    - 'A few very bad matches would raise the mean and then pass their own test. The median is not moved by a few extreme values.'
    - 'The mean cannot be computed for integers.'
  answer: 1
  explain: 'The limit must describe a typical good match. Using the median keeps it low even when a handful of matches have a huge SAD.'
- q: 'Against dense SGBM, the 162 matches dropped by the median test differ by 0.44 px at the median, not far from the 0.27 px of the kept matches. Why is the test still worth it?'
  options:
    - 'It is not: it removes good matches and should be turned off.'
    - 'It removes the tail of bad matches: the 90th percentile of the dropped matches is 5.80 px, against 0.74 px for the kept ones.'
    - 'Because SGBM is ground truth, and any match that differs from it must go.'
  answer: 1
  explain: 'The median hides the few very wrong matches. The 90th percentile shows them. And SGBM is a sanity check with its own errors, not ground truth.'
{{< /quiz >}}

**Previous:** [Post 05a: Stereo Matching, the Row Search and Sub-Pixel Disparity](../post05a-stereo-row-search/)

**Next:** [Post 06a: Tracking, the Motion Model and Search by Projection](../post06a-tracking-motion-model-and-search/)
