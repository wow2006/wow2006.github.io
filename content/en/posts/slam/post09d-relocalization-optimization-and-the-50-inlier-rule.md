---
title: "Post 09d: Relocalization, Optimization and the 50 Inlier Rule"
date: 2026-12-16T16:20:00+03:00
weight: 43
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - relocalization
  - pose-optimization
  - orb-slam2
  - python
  - cpp
---

[Post 09c](../post09c-relocalization-ransac/) ended with a pose from RANSAC and about 40 inliers. That is a **hypothesis**, and a lost tracker that accepts a wrong one is worse than a lost one: it carries on, and puts new points in the wrong place of the map. This post is the last gate, the 10, 30 and 50 rule of `Tracking::Relocalization`, and then the first experiment: 368 lost frames on EuRoC, with the numbers of success, accuracy, failure reasons and time.

## What We Will Learn

* How the pose is optimized with the inliers, and why **search by projection** can rescue a candidate that has too few matches.
* The rule with its numbers: under 10 drop, under 50 search, 50 accept.
* How often relocalization works on V1_01_easy, how accurate it is, why it fails when it fails, and what it costs.

---

## 1. Optimize, Then Search for More

The pose of RANSAC is optimized exactly as in [post 06b](../post06b-tracking-pose-optimization/): Gauss-Newton on 6 unknowns with the points fixed, the Huber kernel, four rounds of chi-square tests. The matches the tests call outliers are removed. The number of inliers that remains is `nGood`, and the original looks at it three times:

1. **`nGood < 10`: drop this candidate** and try the next one. The pose has nothing behind it.
2. **`nGood < 50`: look for more.** The keyframe has many map points that the bag of words did not match (the ratio test and the 50 bit limit are strict). With the pose we have, we can *project* each of them into the new frame and search a window: `SearchByProjection(frame, keyframe, found, 10, 100)`, a window of 10 px (times the level scale) and a descriptor distance of up to **100 bits** (no ratio test, since the window is small and the pose is already good). If the new matches together with `nGood` reach 50, optimize again.
3. **`30 < nGood < 50` after that: one narrower search**, `(3, 64)`: a window of 3 px, 64 bits, and optimize once more.

The frame is relocalized when `nGood >= 50`. Otherwise the candidate is dropped and the next one is tried. In the original code, the first candidate that reaches 50 ends the search.

{{< code file="slam/post09/reloc_common.py" region="projection" title="SearchByProjection(frame, keyframe) with a pose we trust a little" >}}

{{< code file="slam/post09/reloc_common.py" region="relocalize" title="Relocalization: candidates, BoW matches, PnP, optimization, the 10 / 30 / 50 rule" >}}

Our attempt of the previous posts (a loss at frame 530, a gap of 30 frames) shows the three numbers. The BoW matching gave 37 matches, RANSAC 30 inliers and the optimization kept all 30 (`nGood` = 30: more than 10, less than 50). Then the search by projection added **119** points (the orange dots of the figure in part a), the second optimization kept **109** inliers, and the frame was relocalized.

One detail we saw in the code: the set `sFound` that keeps the search from adding a point twice holds every point of the RANSAC inliers, also those that the optimization then flagged as outliers. A point that the pose optimization threw out cannot come back through the projection search.

### Why 50?

It is a trade between two mistakes. A low limit relocalizes more often and sometimes at the wrong place; a high limit makes fewer mistakes and stays lost longer. 50 inliers for a pose with 6 unknowns is a lot of evidence, but it is not a proof: we show below that a wrong pose can pass. The tracker then checks the pose once more: `TrackLocalMap` must find 50 inliers (not 30) in the first second after a relocalization.

## 2. The Experiment: 368 Lost Frames

The set-up is in part a: 126, 124 and 118 attempts for gaps of 10, 30 and 90 frames (1, 3 and 9 s at 10 frames per second), against the map frozen when the camera was lost. For every attempt the ground truth tells whether a keyframe of the map is near the query (within 1 m and 60 degrees), and the tracker's pose in the run with no gap tells what the right answer is: **correct** means within 10 cm and 5 degrees.

| Gap | Attempts | A keyframe near | Relocalized | Correct | Wrong | Keyframe near, relocalized |
|---|---|---|---|---|---|---|
| 10 frames (1 s) | 126 | 118 | 107 | 107 | 0 | 103 (87 %) |
| 30 frames (3 s) | 124 | 78 | 76 | 75 | 1 | 62 (79 %) |
| 90 frames (9 s) | 118 | 60 | 58 | 58 | 0 | 50 (83 %) |
| Total | 368 | 256 | 241 | 240 | 1 | 215 (84 %) |

*On the first frame after the gap.*

<img src="/images/slam/post09/reloc_results.png" alt="Three plots. Left: stacked bars for gaps of 10, 30 and 90 frames, showing correct relocalizations in green (107, 75 and 58), one wrong in red, failures with a keyframe near in orange and failures with no keyframe near in grey; the grey part grows with the gap. Middle: histograms of the inliers of the accepted pose; the poses that reached 50 inliers straight after the optimization (blue) lie between 50 and 90, the ones that needed the search by projection (orange) between 50 and 240, mostly 80 to 160. Right: histogram of the position error against the tracker's pose, most of them below 20 millimetres, the largest shown at about 87 millimetres; the one wrong pose, at 108 millimetres, is beyond the axis" class="center">

*Left: what happens on the first frame after the gap. Middle: the inliers of the accepted poses; the dashed line is 50. Right: the position error of the accepted poses against the tracker's own pose (the one wrong pose, 108 mm off, is beyond the axis).*

What the table and the figure say:

* **Where a keyframe is near, it works for 79 to 87 % of the attempts on the very first frame.** Where none is near the answer is mostly "I cannot" (86 of the 127 failures). The wrong 10.8 cm pose is a place where there was a keyframe 1.4 m and 50 degrees away; it got 81 inliers.
* **After the first try fails, trying the next frames usually works.** The lost tracker tries every following frame. Of the 127 first failures, 120 are relocalized later (the median is 2, 20 and 35 further frames for the three gaps; the largest is 292), and 7 did not succeed in 300 frames or before the end of the sequence.
* **Why the others fail** (127 first tries): every candidate has fewer than 15 BoW matches in 106, RANSAC finds no pose in 16, and 5 end below 50 inliers after the optimization. Of the 41 failures with a keyframe near, 23 had a near candidate.
* **The search by projection is the part that makes it work.** Only 85 of the 241 successes reached 50 inliers straight after the first optimization; **156** needed the search with the 10 px window, and none needed the second one with 3 px. The inliers of the successes: median 95, minimum 50.
* **The poses are accurate.** For the 240 correct ones, the position differs from the tracker's pose by a median of 9.4 mm (95th percentile 34 mm) and the rotation by 0.15 degrees; against the ground-truth position after the ATE alignment the median is 35.5 mm, the same as the ATE of the whole run (36 mm, post 08f). The relocalization is as good as the tracker, since it uses the same map.
* **Python takes a median of 12.8 ms per attempt** (candidates 3.2, matching 2.4, RANSAC and optimization 6.8); 95th percentile 29 ms, maximum 57 ms, one core.

This is one sequence, one map, and the attempts are 10 frames apart, so they are not independent. Treat the percentages as "what this map does", not as a rate for relocalization in general.

## 3. Common Bugs

* **Accepting the first hypothesis.** A pose with 12 inliers is not a relocalization. The rule is: under 10 drop, under 50 search for more, 50 accept.
* **A search by projection that takes the points that RANSAC already found.** It then counts them twice; that is what `sFound` prevents.
* **Searching with a ratio test in the small window.** The window is small and the pose good; the original takes the closest descriptor within 100 bits, with no ratio test.
* **Continuing as if nothing happened.** After a relocalization the tracker must run `TrackLocalMap`, and asks for 50 inliers for the first second (`mMaxFrames`).

## Key Takeaways

* After RANSAC: optimize with the inliers. Under 10: drop. Under 50: project the keyframe's other points (10 px window, 100 bits), optimize, and if there are 30 to 50: once more (3 px, 64 bits). At 50: relocalized.
* On 368 lost frames of V1_01_easy: 241 relocalized on the first frame, 240 within 10 cm and 5 degrees of the tracker's pose; where a keyframe was near, 79 to 87 %. The poses are as accurate as the tracker's (median 9.4 mm).
* The search by projection did the main work: 156 of the 241 successes needed it. Most failures (106 of 127) are candidates with fewer than 15 BoW matches.
* A relocalization costs a median of 12.8 ms in our Python on one core.

{{< quiz >}}
- q: 'After PnP and the optimization, a candidate has 32 inliers. What does ORB-SLAM2 do?'
  options:
    - 'It drops the candidate: it needs 50.'
    - 'It projects the keyframe''s other map points with the pose and searches (10 px, 100 bits); if the new matches bring it to 50 or more it optimizes again, and with 30 to 50 inliers left it searches once more (3 px, 64 bits).'
    - 'It accepts the pose: more than 30 is enough.'
  answer: 1
  explain: 'Under 10 the candidate is dropped, under 50 the search for more points starts, 50 inliers are needed to accept. 30 is the limit for the second, narrower search.'
- q: 'On our 368 attempts, which step was needed most often to reach 50 inliers?'
  options:
    - 'The second, narrow search by projection (3 px, 64 bits).'
    - 'The first search by projection (10 px, 100 bits): 156 of the 241 successes needed it, only 85 reached 50 right after the optimization.'
    - 'None: PnP always gave 50 inliers.'
  answer: 1
  explain: 'The bag-of-words matches are few (median 44); projecting the keyframe''s other points with the pose of RANSAC found many more (the winners end with a median of 95 inliers). The second search was never needed.'
- q: 'A pose is accepted with 81 inliers and is 10.8 cm off. What can the 50-inlier rule not do?'
  options:
    - 'Tell a pose that is slightly off (here 1.8 degrees) from the right one: inliers count agreement within pixel limits, not the exact accuracy.'
    - 'Reject a pose that has fewer than 50 inliers.'
    - 'Count the matches that agree with the pose.'
  answer: 0
  explain: 'A pose a few centimetres off can still agree with many points. The tracker and the local map refine it afterwards.'
{{< /quiz >}}

**Previous:** [Post 09c: Relocalization and RANSAC](../post09c-relocalization-ransac/)

**Next:** [Post 09e: Relocalization, Places Not in the Map and the Whole System](../post09e-relocalization-places-not-in-the-map-and-the-whole-system/)
