---
title: "Post 08f: Local Mapping, Keyframe Culling and the Whole Run"
date: 2026-12-16T15:40:00+03:00
weight: 26
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - local-mapping
  - keyframe-culling
  - ablation
  - orb-slam2
  - python
  - cpp
---

[Post 08a](../post08a-local-mapping-new-keyframe-and-culling/) processed a new keyframe and culled young points, [posts 08b](../post08b-local-mapping-epipolar-search-and-parallax/) and [08c](../post08c-local-mapping-triangulation-and-checks/) triangulated new ones, [post 08d](../post08d-local-mapping-fusion-and-local-bundle-adjustment/) fused duplicates and set up local bundle adjustment, and [post 08e](../post08e-local-mapping-schur-complement-and-what-bundle-adjustment-gains/) solved it. One job is left, **keyframe culling**, and then the question that matters: what does each of the six jobs contribute to the trajectory? We switch the stages on and off, one at a time, on the same 1,420 frames of V1_01_easy and measure. Then we say, honestly, how far our Python mapper is from ORB-SLAM2, and what the C++ project shows on the full sequence.

## What We Will Learn

* The **keyframe culling** rule, how the 90 % test works, and a small mismatch between the comment and the code of the original.
* What each stage of local mapping contributes, from runs with the stages switched on and off, over 5 start frames.
* Why some stages hurt when run alone.
* What our Python mapper does *not* do, compared with ORB-SLAM2.
* What the C++ implementation measures on the full sequence, and where it differs from the original.

---

## 1. Keyframe Culling

Keyframes cost: each adds observations to every bundle adjustment, and neighbours to every search. But a keyframe is useful only for the points that nobody else sees. If the camera stands still, or moves slowly over a scene that many keyframes already cover, a new keyframe adds almost nothing.

`KeyFrameCulling` goes through the covisible keyframes of the new keyframe (except the very first) and decides for each whether it is **redundant**. For its map points, it asks: is this point also seen by enough other keyframes? Only the *close* stereo points count (depth below 3.85 m), since they are the ones that constrain the poses. A point counts as covered if

* it has more than 3 (weighted) observations, and
* at least **3 other keyframes** see it, at the same pyramid level or a finer one.

If more than **90 %** of the keyframe's close points are covered, the keyframe is removed (`SetBadFlag`): its connections and observations are erased, and the covisibility graph is repaired.

{{< code file="slam/post08/mapper.py" region="cull_keyframes" title="KeyFrameCulling" >}}

The comment in `LocalMapping.cc` says "same or finer scale". The code is `scaleLeveli <= scaleLevel + 1`: it also lets a point seen **one level coarser** count. In our Python and our C++ we followed the code, not the comment.

<img src="/images/slam/post08/keyframe_culling.png" alt="Histogram of the fraction of close points that are covered by at least three other keyframes, one value per covisible keyframe examined, from 0 to 1, with a dashed vertical line at 0.9. Most of the mass is between 0.2 and 0.7. A small part lies to the right of the line, in red." class="center">

*The share of covered close points of each keyframe examined by the culling in the full run. Keyframes above the dashed line (red) were removed.*

In our run the culling tested a neighbouring keyframe 2,300 times. The median share of covered close points was 0.50 (95th percentile 0.81), and only 4 tests were above 0.9: **4 of the 110 keyframes** that were created were culled. On this sequence the camera moves all the time, so few keyframes are redundant, and the culling does little. It matters for a robot that stops or goes back and forth over the same ground.

## 2. What Each Stage Contributes

We ran the mapper over frames 11 to 1430 of V1_01_easy (1,420 frames, 58 m) with different stages switched on. Each configuration was run from **5 start frames** (11 to 15, the first frame with a ground-truth pose and the next four), and the table gives the median and the range of the ATE of the camera path against the ground truth ([post 00b](../post00b-orb-slam2-tour-euroc-and-error/)), after the usual Horn alignment. The start frame changes which frames become keyframes, so it is a cheap way to see how much of a difference is just luck.

| Stages switched on | Median ATE (mm) | Range (mm) | Keyframes (median) | Points in the map (median) |
|---|---|---|---|---|
| None (tracking only) | 76.1 | 46.1 to 301.4 | 84 | 30,306 |
| Point culling only | 45.6 | 42.2 to 91.8 | 96 | 5,090 |
| Triangulation only | 44.0 | 42.8 to 53.7 | 74 | 29,232 |
| Local BA, poses only (points fixed) | 75.8 | 46.4 to 92.2 | 86 | 30,735 |
| Local BA only | 39.7 | 38.5 to 41.8 | 68 | 23,684 |
| All stages except local BA | 94.3 | 49.7 to 100.5 | 293 | 23,724 |
| All stages except point culling | 39.9 | 38.5 to 41.2 | 85 | 26,607 |
| All stages, with the orientation check of our C++ | 37.2 | 35.6 to 37.5 | 106 | 7,567 |
| **All stages (ORB-SLAM2's recipe)** | **36.0** | **35.5 to 37.1** | **106** | **7,756** |

<img src="/images/slam/post08/ablation.png" alt="Bar chart with a bar for the median ATE of each configuration, from tracking only to all stages, with the range of the 5 start frames as a thin line over each bar. The two bars on the right are the lowest." class="center">

*The ATE of each configuration, median of 5 start frames, with the range.*

What the table says:

* **Joint local bundle adjustment is the stage that matters here.** With it (local BA only), the median goes from 76 to 40 mm, and the range from 255 mm wide to 3 mm. Without moving the points (poses only) nothing changes. The explanation is in post 08e.
* **Tracking alone is unstable.** The five starts gave 46, 57, 76, 92 and 301 mm. A different first frame makes a different set of keyframes, and in some of them the stereo points of our simple tracker drift away. Point culling alone (median 45.6) and triangulation alone (44.0) look better, but with a range like that of tracking alone we do not claim that either helps by itself.
* **All stages together are the best and the most stable:** 36.0 mm, range 35.5 to 37.1, which does not overlap the 38.5 to 41.8 of the bundle adjustment alone, so the other stages add a few millimetres on top of it. With 5 starts, this is the only small difference in the table that we trust: the ranges do not overlap.
* **Point culling costs no accuracy and shrinks the map by 3.4 times:** 7,756 points against 26,607 for "all except point culling", and the ATE is not worse (36.0 against 39.9 mm). A smaller map is what makes the searches and the bundle adjustments cheap.
* **Switching off the bundle adjustment while triangulating and fusing is the worst case:** 94 mm and 293 keyframes (the keyframe rule inserts one whenever the tracker sees few good points). New points that are never refined are not better than none; we did not isolate why, but with no joint adjustment the new points are only as good as two noisy poses make them.
* **The orientation check changes nothing we can see:** 37.2 against 36.0 mm, with overlapping ranges. We kept the original's choice (no check) as the default of the Python code.

<img src="/images/slam/post08/map_growth.png" alt="Two panels against time, from 0 to 142 seconds, with four lines each: tracking only, local BA only, all stages except point culling, and all stages. Left, the number of map points on a logarithmic axis: the first three rise together to between 24,000 and 29,000, the all-stages line stays much lower and ends near 8,000. Right, the number of keyframes: the all-stages line ends highest, near 106, the others between 68 and 89" class="center">

*The number of map points (left, logarithmic) and of keyframes (right) as the run goes on, for four configurations, start frame 11.*

With only tracking, every stereo point is kept and the map grows to about 26,000 points over the run (start 11). With all the stages it ends with 7,756, because the culling removes two thirds of the young points and fusion merges the copies. The keyframes go the other way, 73 against 106; presumably, with fewer points to track, the keyframe rule fires sooner (we did not check). All the local mapping of one keyframe took a median of 347 ms (95th percentile 1.08 s) in our Python on one core, for a run with a keyframe every 1.3 s on average. The original does the same in a parallel thread, in C++.

## 3. What Our Python Mapper Is Not

Everything above is a model of the original, not the original. For an honest reading, these are the differences that could matter:

* **One thread.** In ORB-SLAM2 the mapper runs in parallel with tracking, in the time between keyframes, and gets interrupted by new keyframes. Here the mapper always finishes before the next frame, and no keyframe is skipped or delayed. In the real system, a new keyframe can arrive while the bundle adjustment of the last is still running, and the adjustment is cut short.
* **No bag of words in the triangulation and in the tracker.** We compare all descriptors that pass the geometric test, which finds at least the matches the original finds and perhaps more.
* **A simplified tracker.** Fewer checks than `Tracking.cc`: no orientation filtering in the matching, a compressed `TrackLocalMap`, no relocalization.
* **A different optimizer.** Our Levenberg-Marquardt with a numpy Schur complement instead of g2o. The numerics are not identical (damping, convergence criteria); the structure is.
* **No loop closing.** The 58 m of V1_01_easy do not return to the start in a way that matters here, but the real system also has this thread, and it changes the map afterwards.
* **One sequence.** All numbers are for V1_01_easy, with ORB features from a cache, every second frame (10 frames per second). A harder sequence would show other things.
* **5 start frames** are a small sample. Differences of a few millimetres between two rows are not significant; the table is meant to show the order of magnitude and the direction.

## 4. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/mapping/culling.cpp. -->

The keyframe culling of our C++ is a direct translation:

{{< code file="slam/post08/cpp/culling_excerpt.cpp" region="keyframes" title="Keyframe culling (culling.cpp)" >}}

`scaleLevelSlack = 1` is the `+ 1` of the code. It never culls a keyframe newer than the current one, and never the oldest.

### The C++ runs

The C++ system has the three levels of mapping behind switches, and we ran the full V1_01_easy sequence (2,912 frames at 20 Hz, 58.56 m of ground-truth path), once each, with the release build:

| Command line | ATE RMSE (m) | Keyframes | Map points |
|---|---|---|---|
| `--track` (tracking, stereo points, no mapping) | 0.0390 | 79 | 25,967 |
| `--track --local-ba` (plus local bundle adjustment) | 0.0376 | 73 | 24,370 |
| `--track --local-mapping` (all six jobs) | 0.0367 | 117 | 8,432 |

The error is measured with `tools/eval/ate.py` (Horn alignment). These are single runs on a machine that was running other jobs; the time per frame of the tracker was 3.9, 3.4 and 5.3 ms. The direction agrees with the Python table: bundle adjustment alone helps a little, and the full mapping, which culls most points and adds keyframes, helps a bit more, with far fewer points in the map. The difference of 2 to 3 mm between runs is of the size we saw between start frames in Python, so we do not claim more than "no worse, and a smaller map".

### Where the C++ differs from the original

These differences were found by reading `LocalMapping.cc` and `Optimizer.cc` next to our code, not by a measurement of their effect:

* **Orientation filter** in the triangulation search: ours has it, the original does not (post 08c).
* **One-to-one matching** in the search: ours does, the original's `vbMatched2` is never set.
* **Stereo parallax test** with two stereo keypoints: ours takes the larger of the two stereo angles, the original the one of the first keyframe only.
* **The epipole zone**: `(10 * scale)^2` in ours, `100 * scaleFactor` in the original.
* **No bag of words**: brute force in both the triangulation and the fusion.
* **Point culling** checks the age but not, at age 3, the found ratio once more.
* **Local bundle adjustment**: in ours the outlier classification after round 1 looks at all observations again (post 08e).

## 5. Common Bugs

* **Culling the keyframe you are about to use.** The keyframes covisible with the new one are the ones culled, and the new one stays; and the one that anchors the bundle adjustment (the first) must never go.
* **Forgetting to repair the covisibility graph** when a keyframe is removed: the neighbours still list it, and the next local bundle adjustment crashes on a missing pose.
* **Counting all points, not just the close ones, in the 90 % test.** The original counts only the close ones; changing that changes which keyframes count as redundant.
* **Comparing runs from one start frame.** The ATE of one run changes by a few millimetres with the start; one run cannot tell two stages apart.

## Key Takeaways

* A keyframe is culled when more than 90 % of its close points are seen by at least 3 other keyframes at the same or a finer scale (the code lets one level coarser count too).
* On 1,420 frames of V1_01_easy and 5 start frames, joint local bundle adjustment is the stage that matters (76 to 40 mm of ATE, and the spread over starts from 255 to 3 mm). All stages together reach 36.0 mm with a map 3.4 times smaller than without the point culling.
* The Python mapper is a one-thread model of ORB-SLAM2's local mapping; it keeps the stages and thresholds but not the parallelism, the bag of words or g2o.
* Our C++ goes from 39.0 mm to 36.7 mm of ATE on the full sequence with 3 times fewer points in the map. A single run each, so the claim is only "no worse".

{{< quiz >}}
- q: 'A keyframe sees 200 close map points, and 185 of them are seen by at least 3 other keyframes at a similar scale. What does KeyFrameCulling do?'
  options:
    - 'Keeps it: 185 is less than 90 % of 200.'
    - 'Removes it: 185 is more than 90 % of 200 (180).'
    - 'Removes it only if the next keyframe is also redundant.'
  answer: 1
  explain: 'The condition is nRedundant > 0.9 * nMPs, and 185 > 180.'
- q: 'Why does the culling count only close points?'
  options:
    - 'Far points are never seen by 3 keyframes.'
    - 'The close points are the ones that constrain the pose; far points are seen by many keyframes and would make nearly every keyframe look redundant.'
    - 'Far points have no descriptor.'
  answer: 1
  explain: 'A far point is seen over a long path and barely changes with position, so it says little about how well the keyframe is needed.'
- q: 'Two configurations differ by 3 mm in the median ATE over 5 start frames, and the ranges overlap. What can we conclude?'
  options:
    - 'The better one is better.'
    - 'Not much: the start frame alone moves the result by a few millimetres, so the difference is within the noise of this experiment.'
    - 'The worse one has a bug.'
  answer: 1
  explain: 'We report ranges, and only trust differences that are larger than them.'
{{< /quiz >}}

**Previous:** [Post 08e: Local Mapping, the Schur Complement and What Bundle Adjustment Gains](../post08e-local-mapping-schur-complement-and-what-bundle-adjustment-gains/)

**Next:** Post 09: Relocalization (coming soon)
