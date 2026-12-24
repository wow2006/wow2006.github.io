---
title: "Post 09e: Relocalization, Places Not in the Map and the Whole System"
date: 2026-12-16T16:30:00+03:00
weight: 44
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - relocalization
  - orb-slam2
  - python
  - cpp
---

[Post 09d](../post09d-relocalization-optimization-and-the-50-inlier-rule/) measured the relocalizer on the map of the same sequence. This last part asks what it cannot do: it relocalizes against **other flights**, against **a map that does not yet contain the place**, and then inside the whole system, our C++ tracker with a gap of black frames in the middle of V1_01_easy. We also compare the original, our Python and our C++ step by step.

## What We Will Learn

* What happens with other sequences, and what a "new place" test really needs.
* Why relocalization answers "I do not know" for places that are not in the map, and the one confident wrong answer we found.
* What our C++ system does when we cut frames out of the sequence, with and without the vocabulary.
* Where the original, our Python and our C++ differ.

---

## 1. Other Sequences, and Places That Are Not in the Map

Two more tests with the final map of V1_01_easy (106 keyframes, 7,756 points):

* **V1_02_medium**, the same room, another flight: 171 test frames (every 10th). All 171 have a candidate, 124 have a candidate with 15 BoW matches, RANSAC gives a pose for 119 and **104 are relocalized**. Their error against the ground truth in the map frame: median 31 mm, 98 % within 10 cm, worst 20 cm. Another flight in the same room is no problem.
* **V2_01_easy**: 228 test frames, 56 with 15 BoW matches, **48 relocalized** (21 %). Their ground-truth world differs from V1_01's, so we cannot compare positions. We compare **distances between the relocalized frames**: they agree with the ground truth to a median of 13 mm (97 % within 10 cm). So these are right, and V2_01 shares scenery with V1_01 (a wooden wall, a radiator, a door can be seen in both: we looked at the images). Post 07 called V2_01 "another room"; our result says that at least part of what the camera sees is the same, so V2_01 is not a clean "new place" test.

A clean test needs a place that is not in the map. We get one by cutting the **map**: the map after the first 300 (or 600) frames, and queries from the later frames, where the camera has gone to parts of the room the map has not seen yet.

| Map | Queries | A keyframe near | Relocalized | None near | Relocalized | Correct | Nearest keyframe over 2 m | Relocalized | Wrong poses |
|---|---|---|---|---|---|---|---|---|---|
| First 300 frames (18 keyframes) | 223 | 93 | 59 (63 %) | 130 | 35 | 34 | 24 | **0** | 1 |
| First 600 frames | 163 | 96 | 64 (67 %) | 67 | 21 | 18 | 15 | **0** | 3 |

<img src="/images/slam/post09/new_place.png" alt="Two plots. Left: percentage of queries relocalized against the distance from the query to the nearest keyframe in bins of 0.5 metres from 0-0.5 to 2-3, for the map of 300 frames and the map of 600 frames; the lines start at 52 and 41 percent at 0 to 0.5 metres, stay between 40 and 73 percent up to 1.5 metres, fall to 22 and 36 percent at 1.5 to 2 metres and to zero at 2 to 3 metres. Right: histogram on a log scale of the inliers of the best candidate for queries with a keyframe within one metre and 60 degrees (green) and without (red); many queries with zero inliers, and the rest from 50 to 200" class="center">

*Left: share of the queries that are relocalized against the distance to the nearest keyframe (the numbers above the points are the queries in each bin). Right: inliers of the best candidate; most queries that are far from the map get no pose at all (zero), and nothing is accepted between 20 and 50.*

* **Beyond 2 m from every keyframe, nothing is relocalized** (0 of 24 queries for the first map, 0 of 15 for the second): no pose is wrongly accepted there. The right answer to a new place is "I do not know", and that is what it says.
* **Success falls with distance, it does not switch off at 1 m.** Queries with no keyframe within 1 m and 60 degrees still relocalize 27 to 31 % of the time, mostly right. The "near" of our definition is strict; BoW matches and a projection search work from a little further away.
* **The wrong poses are few and sometimes serious.** Of the 4 wrong ones in these two tables, three are 11 to 14 cm off with 50 to 58 inliers. One is **1.17 m and 11 degrees off with 61 inliers**: a confident, wrong answer, at a query whose nearest keyframe is 1.09 m away. The limit of 50 inliers did not catch it, and a tracker that accepts it continues in a wrong place of the map. In the real tracker the pose also has to pass `TrackLocalMap` (50 inliers in the first second); we did not run these queries through it, so we do not know whether it would have caught this one.

<small>Data: EuRoC MAV dataset, sequences V1_01_easy, V1_02_medium and V2_01_easy. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: figures drawn from measurements on the images and the ground truth.</small>

{{< code file="slam/post09/reloc_run.py" region="errors" title="How an answer is judged: the position and rotation error, and the alignment to the ground truth" >}}

## 2. The Whole System: Our C++ with a Gap

Python measured the relocalizer on a frozen map. Does it work in the system? Our C++ tracker with local mapping has a test option, `--drop-frames START,COUNT`, which replaces those frames with black images: the tracker is lost, and has the vocabulary to come back. We ran V1_01_easy (2,912 stereo frames) with 30 and with 100 lost frames, at six starting points, and with the ATE of the trajectory:

| Run | Relocalized at frame | ATE RMSE (mm) | Keyframes |
|---|---|---|---|
| No gap | none needed | 36.5 | 117 |
| 30 lost, from 400 | 430 (the first real frame) | 36.8 | 115 |
| 100 lost, from 400 | 893 (393 frames after the gap) | 35.2 | 105 |
| 30 lost, from 800 | 830 | 36.6 | 120 |
| 100 lost, from 800 | 900 | 36.7 | 118 |
| 30 lost, from 1200 | 1230 | 36.8 | 121 |
| 100 lost, from 1200 | 1300 | 36.5 | 117 |
| 30 lost, from 1600 | no relocalization logged | 36.6 | 119 |
| 100 lost, from 1600 | 1803 | 34.3 | 114 |
| 30 lost, from 2000 | 2030 | 36.8 | 118 |
| 100 lost, from 2000 | 2100 | 36.8 | 111 |
| 30 lost, from 2400 | 2430 | 36.5 | 116 |
| 100 lost, from 2400 | 2500 | 36.7 | 112 |
| 30 lost, from 1000, **no vocabulary** | none possible | **235.1** | 101 |

* **In 11 of the 12 runs with a vocabulary, the tracker relocalized, and the ATE stays at the level of the run without a gap** (34 to 37 mm). In 9 of the 11 the first real frame after the gap was enough; the run that lost frames 400 to 499 needed until frame 893, and the one that lost 1600 to 1699 until frame 1803.
* **The ATE of the shorter runs is not comparable.** Frames without a pose are not in the ATE (2,419 poses for the 400/100 run against 2,912 for the full run), so 35.2 and 34.3 mm do not mean "better". We read the table as "no harm".
* **Without a vocabulary** the tracker has nothing to relocalize with, drops its map after 11 lost frames (frame 1011) and starts again from scratch. The poses before and after are in different frames, which we believe is why the ATE is 235 mm. This is what relocalization prevents.
* **At 1600 with 30 lost frames, the log has no relocalization**, and the trajectory is normal: the ordinary tracking found the map again, most likely because the camera hardly moved in those frames. We did not check this further.

## 3. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpt is from src/tracking/tracker.cpp. -->

The 10, 30 and 50 rule of `relocalizeAgainst` has the same numbers as the original and our Python, as named parameters of `RelocalizationParams` (we compared the radii, the descriptor distances and the inlier limits with `Tracking.cc`):

{{< code file="slam/post09/cpp/relocalization_excerpt.cpp" region="thresholds" title="The 10 / 30 / 50 rule (tracker.cpp)" >}}

What is the same, and what is not, between the original, our Python and our C++:

| Step | Original | Our Python | Our C++ |
|---|---|---|---|
| Candidates | by first meeting order | by first meeting order | best score first |
| BoW matches | ratio 0.75, at least 15 | the same | the same (`kMinBowMatches` = 15) |
| PnP | EPnP, own RANSAC, `iterate(5, ...)` per call (the whole budget, as we read it, part c) | EPnP, own RANSAC | OpenCV `solvePnPRansac`, AP3P, 4 px |
| Inlier gate after PnP | half of the matches, at least 10 | the same | 10 |
| Optimization and the 10 / 30 / 50 rule | as in part d | the same | the same |
| When it is tried | the frame after the state is `LOST` | on the query frame | the same frame, after the motion model and the last-pose search fail |

We have not measured whether the C++ relocalizes more or less often than the original. The runs of section 2 only show that it works with this map and these gaps.

## 4. Common Bugs

* **Expecting relocalization to work anywhere.** It compares the frame with the keyframes of the map: a place the map has not seen has no answer, and the right result is a refusal.
* **Reading "relocalized" as "correct".** A pose with 61 inliers was 1.17 m off in our test. After a relocalization the local map tracking has to confirm it (50 inliers in the first second).
* **Testing with another sequence of the same lab and calling it a new place.** V2_01_easy shares scenery with V1_01_easy; 48 of 228 frames relocalized.
* **Relocalizing without a vocabulary.** Without it the map is dropped after 11 lost frames, and the ATE of our run went from 36.5 to 235 mm.

## Key Takeaways

* Another flight in the same room relocalizes well (104 of 171 frames, median error 31 mm). V2_01_easy does too for 48 of 228 frames, because it shares scenery with V1_01.
* Beyond 2 m from every keyframe of the map, none of the 39 queries was relocalized: for a place that is not in the map, relocalization says "I do not know". But 4 wrong poses were accepted among 386 queries, one of them 1.17 m off with 61 inliers.
* In our C++ system, 11 of 12 runs with a gap relocalized and kept the ATE at 34 to 37 mm; without a vocabulary the map is dropped and the ATE is 235 mm.
* The original, our Python and our C++ share the candidate query, the BoW matching and the 10, 30, 50 rule; they differ in the PnP solver and in when relocalization is tried.

{{< quiz >}}
- q: 'Why is "I did not relocalize" the right answer for a place that is not in the map?'
  options:
    - 'Because the vocabulary has too few words.'
    - 'Because the map has no keyframe that saw the place. Any pose found would come from the wrong places, and the tracker would continue with wrong points. In our test, none of the 39 queries beyond 2 m (24 and 15 in the two maps) was relocalized.'
    - 'Because RANSAC needs 300 iterations.'
  answer: 1
  explain: 'Relocalization compares the frame with the keyframes of the map. Without a keyframe that saw the scene, there is nothing to find; refusing is correct.'
- q: 'Our experiments accepted a pose with 61 inliers that was 1.17 m off. What does it show?'
  options:
    - 'That 50 inliers are a proof of a correct pose.'
    - 'That the 50-inlier rule is a safeguard, not a proof; a wrong pose can pass it, and a tracker that accepts it continues with the wrong places of the map.'
    - 'That the ground truth was wrong at this frame.'
  answer: 1
  explain: 'It happened once in 163 queries of the 600-frame map; three more poses were 11 to 14 cm off. The check cannot be perfect with the information of one frame.'
{{< /quiz >}}

**Previous:** [Post 09d: Relocalization, Optimization and the 50 Inlier Rule](../post09d-relocalization-optimization-and-the-50-inlier-rule/)

**Next:** Post 10: Loop Closing (coming soon)
