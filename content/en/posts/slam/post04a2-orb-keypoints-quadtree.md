---
title: "Post 04a2: ORB Keypoints, the Quadtree and the Whole Extractor"
date: 2026-12-16T09:05:00+03:00
weight: 22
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

In [post 04a](../post04a-orb-keypoints/) we found corners: FAST on an 8-level image pyramid, run in 30 × 30 cells with a fallback threshold. On our EuRoC frame (V1_02_medium, timestamp 1403715563912143104), level 0 gives 854 corners, and its budget is 261 of the 1200 keypoints. This post picks which corners to keep, with a quadtree, runs the extractor on all levels, and shows the C++ that does the same. [Post 04b](../post04b-orb-descriptors/) then gives each keypoint its fingerprint.

## What We Will Learn

* How ORB-SLAM2 thins the corners with a quadtree to exactly 1200, and why it does not keep the strongest ones.
* Real numbers on one EuRoC frame: median keypoint spacing 13.0 px with the quadtree, against 4.2 px for the strongest 261.

---

## 1. The Quadtree: Spread Keypoints Evenly

After FAST we have 854 corners on level 0 and a budget of 261. Which ones do we keep? The obvious choice is the 261 with the highest response. It is a bad choice. Strong corners cluster on the most textured object, here the wall on the right. The rest of the image gets nothing. A tracker with all its points on one wall cannot tell well how the camera turns.

ORB-SLAM2 instead spreads the points with a **quadtree**:

1. Start with a few big boxes that cover the valid area. On EuRoC there are two side by side, because the area is about 1.6 times wider than tall, which rounds to 2.

{{< code file="slam/post04/orb_common.py" region="quadtree_roots" title="Quadtree: the first boxes" >}}

2. **Split** every box that holds more than one corner into four equal boxes. Throw away the empty ones.

{{< code file="slam/post04/orb_common.py" region="quadtree_split" title="Quadtree: splitting one box" >}}

3. Repeat, as long as one more full round cannot push the number of boxes above the budget (261 on level 0).
4. When a full round would give too many boxes, split one box at a time instead. Start with the box that holds the most corners. Stop when the number of boxes reaches the budget.

{{< code file="slam/post04/orb_common.py" region="quadtree_rounds" title="Quadtree: full rounds, then one box at a time" >}}

5. Each box keeps one corner: the one with the highest response.

{{< code file="slam/post04/orb_common.py" region="quadtree_pick" title="Quadtree: one keypoint per box" >}}

Each box ends up with one keypoint, so crowded regions are thinned a lot and sparse ones not at all. We compare it with the naive choice:

{{< code file="slam/post04/quadtree_demo.py" region="spread" title="Two measures of spread" >}}

```text
all FAST corners        854 keypoints, 71 of 96 60-px cells occupied, median nearest-neighbour distance   4.1 px
261 strongest           261 keypoints, 62 of 96 60-px cells occupied, median nearest-neighbour distance   4.2 px
quadtree, 261 kept      261 keypoints, 67 of 96 60-px cells occupied, median nearest-neighbour distance  13.0 px
```

```bash
python3 quadtree_demo.py $EUROC/V1_02_medium/mav0 1403715563912143104 $EUROC/EuRoC.yaml .
```

<img src="/images/slam/post04/quadtree_vs_strongest.png" alt="Three copies of the EuRoC frame. Left: all 854 FAST corners, crowded on the textured wall. Middle: the 261 strongest corners, still clustered, with large empty areas. Right: the 261 quadtree keypoints, spread evenly over the textured areas" class="center">

*Left: all corners. Middle: the strongest 261. Right: the quadtree's 261.*

The quadtree covers 67 of the 96 cells of 60 px, the strongest 261 cover 62. The bigger change is the spacing: the median distance to the nearest other keypoint grows from 4.2 px to **13.0 px**. Keypoints 4 px apart carry almost the same information. If that patch of wall is hidden later, they are all lost together.

Run on all levels, the extractor returns exactly 1200 keypoints:

{{< code file="slam/post04/extract_levels.py" region="levels" title="All levels of one frame" >}}

```text
level  size        scale  budget  corners  kept
    0  752 x 480  1.000     261      854   261
    1  627 x 400  1.200     217      600   217
    2  522 x 333  1.440     181      454   181
    3  435 x 278  1.728     151      314   151
    4  363 x 231  2.074     126      229   126
    5  302 x 193  2.488     105      184   105
    6  252 x 161  2.986      87      128    87
    7  210 x 134  3.583      72      102    72
total budget 1200, total kept 1200
```

```bash
python3 extract_levels.py $EUROC/V1_02_medium/mav0 1403715563912143104 $EUROC/EuRoC.yaml .
```

This frame is a good case: every level had more corners than its budget. In a poor frame a level may have fewer, and the total is then below 1200.

<img src="/images/slam/post04/levels.png" alt="The EuRoC frame with circles at every keypoint. Circle radius grows with the pyramid level: small circles are level-0 keypoints, large circles are coarse-level keypoints on larger structures" class="center">

*Circle radius is proportional to the level's scale: big circles are coarse structure.*

## 2. In Our C++ Code

Our extractor follows the same steps. The budget split is the series of [post 04a](../post04a-orb-keypoints/), section 3:

{{< code file="slam/post04/cpp/orb_extractor_excerpt.cpp" region="budgets" title="Budget per level (orb_extractor.cpp)" >}}

`OrbExtractor::extract()` loops over the levels. Each level starts with the steps of posts 04a and 04a2, in order: FAST per cell, then the quadtree.

{{< code file="slam/post04/cpp/orb_extractor_excerpt.cpp" region="detect" title="Detection on one level (orb_extractor.cpp)" >}}

Next come the angle and the descriptor, the topic of [post 04b](../post04b-orb-descriptors/). Last, each keypoint goes back to level-0 coordinates and keeps its level:

{{< code file="slam/post04/cpp/orb_extractor_excerpt.cpp" region="to_level0" title="Back to level 0 (orb_extractor.cpp)" >}}

The Python and C++ versions follow the same algorithm, but we have not yet compared their output keypoint by keypoint on a real frame. The C++ tests check rotation invariance, keypoint counts, spread and determinism on synthetic images.

## Key Takeaways

* The quadtree thins the corners of each level to its share of 1200, one keypoint per box, so crowded regions are thinned a lot and sparse ones not at all. On our frame it raises the median keypoint spacing from 4.2 to 13.0 px, and the extractor returns exactly 1200 keypoints over the 8 levels.

{{< quiz >}}
- q: 'The quadtree keeps one keypoint per box, the one with the highest response. Why is that better than keeping the N strongest corners overall?'
  options:
    - 'The strongest corners are always the least stable ones.'
    - 'It gives the keypoints a spread over the whole image: strong corners cluster on the most textured object, so the N strongest leave large regions empty and keep many near-duplicates.'
    - 'It makes the descriptor shorter.'
  answer: 1
  explain: 'On our frame the median distance to the nearest other keypoint is 13.0 px with the quadtree and 4.2 px with the strongest 261.'
- q: 'One more full round of quadtree splits would push the number of boxes above the level''s budget. What does ORB-SLAM2 do then?'
  options:
    - 'It splits one box at a time, the box with the most corners first, until the number of boxes reaches the budget.'
    - 'It stops splitting at once, and keeps the strongest corners overall until the budget is filled.'
    - 'It lowers the FAST threshold for that level, and starts the quadtree again from the first boxes.'
  answer: 0
  explain: 'Full rounds go on as long as one more cannot overshoot the budget (261 on level 0). Then single splits fill it exactly, and each box keeps its corner with the highest response.'
- q: 'On our frame the extractor returns exactly 1200 keypoints. Is that always so?'
  options:
    - 'Yes: the quadtree keeps splitting boxes until their number reaches the budget of each level.'
    - 'Yes: as in the cell grid, FAST lowers its threshold until every level has its full budget.'
    - 'No. Here every level had more corners than its budget; in a poor frame a level may have fewer, and the total drops below 1200.'
  answer: 2
  explain: 'The quadtree can only thin corners out; it never adds new ones. On our frame even level 7 had 102 corners for a budget of 72.'
{{< /quiz >}}

**Previous:** [Post 04a: ORB Keypoints, FAST, the Pyramid and the Cell Grid](../post04a-orb-keypoints/)

**Next:** [Post 04b: ORB Descriptors](../post04b-orb-descriptors/)
