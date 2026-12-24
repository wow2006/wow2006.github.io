---
title: "Post 10a: Loop Closing, Drift and Loop Candidates"
date: 2026-12-16T16:40:00+03:00
weight: 45
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - loop-closing
  - place-recognition
  - bag-of-words
  - orb-slam2
  - python
  - cpp
---

[Post 09](../post09a-relocalization-candidates-and-bow-matches/) found the camera again after it was lost. This last post of the series is about a quieter problem: the camera is *not* lost, the map is good, and the pose is wrong by a few centimetres that grow with every metre. Tracking and local mapping only ever compare a frame with the recent past, so their small errors add up. **Loop closing** notices that the camera is back at a place it has seen long ago, measures how far off the estimate is, and spreads that correction over the whole trajectory. It is the third thread of ORB-SLAM2, and it is large enough for seven parts. This part is the first half of the question "is this a place I know?": the candidates.

## What We Will Learn

* Why the error grows, and what we measured without loop closing on three EuRoC sequences.
* The six stages of `LoopClosing` and the numbers that gate each of them (the map for parts a to g).
* The candidate query of `DetectLoop`: the lowest score against the covisible neighbours, the keyframe database, the 0.8 and 0.75 limits.
* Covisibility consistency: why a candidate must be confirmed by 3 keyframes in a row.
* What the query returned in our runs: how many candidates there were, and how few of them were at the same place.

---

## 1. Why the Error Grows

Every new pose of the tracker is the previous pose plus a measured motion, and every new map point is placed relative to poses that carry the same error. Nothing in tracking or local mapping ever compares the camera with something it saw ten minutes ago, so nothing pulls the estimate back. This is **drift**, the word of [post 00a2](../post00a2-drift-and-loop-closure/). It is small per metre, and it does not average out: the error of a pose is the sum of the errors of the steps before it.

We measured it. Our Python system of posts 06 and 08 (tracking and local mapping, **no** loop closing) on three sequences. The ATE of the keyframes is the root mean square position error after a rigid alignment to the ground truth, as in [post 00b2](../post00b2-measuring-error-ate-and-rpe/):

| Sequence | Keyframes | ATE of the keyframes | Largest keyframe error |
|---|---|---|---|
| V1_01_easy | 106 | 32.4 mm | 75 mm |
| V1_02_medium | 181 | 65.2 mm | 94 mm |
| V2_02_medium | 291 | 106.7 mm | 208 mm |

The errors are centimetres, not metres, because these flights are short (a few minutes in a room) and the stereo baseline fixes the scale. The *trend* is the point: the longer the path and the more it wanders, the larger the error, and the error is not the same everywhere. A map made this way is locally right and globally bent. If the camera comes back to the start, the keyframes of the start and the new keyframes disagree about where the wall is, by up to a few decimetres, even though they look at the same wall.

Loop closing has three jobs: **detect** that the camera is back at a place the map contains; **verify** it with geometry and measure the transform between the old and the new camera; **correct** every pose and point on the loop. Detection and verification must be conservative, because a wrong loop bends a good map. Correction is the numerical part.

<img src="/images/slam/post10/loop_pipeline.png" alt="Six boxes. In the top row, left to right: 1 Candidates (keyframe database, score at least minScore, groups, keep above 0.75 of the best), 2 Consistency (the same place in 3 keyframes in a row, 10 keyframes after a loop), 3 Sim3 (at least 20 bag-of-words matches, RANSAC, guided search, OptimizeSim3, at least 20 inliers and at least 40 matches), 4 Correct the loop (neighbours move with the current keyframe, their points follow, duplicates are fused). In the bottom row, right to left: 5 Essential graph (spanning tree, strong links, loop edges, 20 iterations), 6 Global bundle adjustment (all keyframes, 10 iterations, in its own thread). Red arrows from boxes 1, 2 and 3 lead to the words no candidate, not consistent, Sim3 refused, meaning no loop. A grey box says that local mapping is stopped for steps 4 and 5 and released before step 6." class="center">

*The stages of `LoopClosing::Run` and the numbers that gate them (from `LoopClosing.cc`). A keyframe leaves the pipeline at the first red arrow it meets.*

| Part | Stages | What we build |
|---|---|---|
| **10a** (this one) | 1, 2 | Candidates and consistency |
| 10b | 3 | The similarity transform: Horn's method and RANSAC |
| 10c | 3 | Checking a loop: guided search, `OptimizeSim3`, the 20-inlier rule |
| 10d | 1 to 3 | What the gates did in real runs: accepted loops, refused revisits |
| 10e | 4, 5 | Correcting the loop and the essential graph |
| 10f | 6 | Global bundle adjustment and the whole Python system |
| 10g | | Our C++ on five sequences, and the end of the series |

## 2. When the Query Runs

The loop closer works on every new keyframe, after local mapping has finished with it (in ORB-SLAM2 it is a thread that waits for a queue of keyframes). Two rules skip a keyframe: it does nothing for the first 10 keyframes of the map, and **for 10 keyframes after a loop**, because the keyframes just after a loop are all connected to it and would find the same loop again (`mLastLoopKFid + 10` in `DetectLoop`). A skipped keyframe is still added to the keyframe database.

Order matters in one detail: the current keyframe is added to the database **after** the query. Otherwise it would find itself. (Our first version of the Python code did this: it reported "loops" from a keyframe to itself, until we moved the insertion.)

## 3. The Query: `minScore` and the Database

The keyframe database of [post 07c](../post07c-bag-of-words-database-and-places/) is an inverted file: for every visual word, the keyframes that contain it. A loop query goes in three steps.

**The threshold, `minScore`.** [Post 09a](../post09a-relocalization-candidates-and-bow-matches/) accepted any keyframe with a high enough score. Here the threshold is not a constant: it is the *lowest score of the current keyframe against its own covisible neighbours*, the keyframes that share at least 15 map points with it (the original starts at 1 and takes the minimum). The idea: keyframes that surely look at the same place give a score. A candidate far away in time must be at least that similar, or the "same place" evidence is weaker than what we already have in the neighbourhood.

**Words in common.** Count, for every keyframe that shares a word with the query, the shared words. Keyframes connected to the query, which means *any* shared map point, are excluded: they are not a loop, they are the present. Only keyframes with **more than 0.8 times the largest count** are scored.

**Scores and groups.** Keep the scores of at least `minScore`. For each of those, add the scores of its 10 best covisible neighbours that were scored too (a *group*), and let the best member represent the group. Keep every group whose total is above **0.75 times the best total** (the best starts at `minScore`). The representatives are the candidates.

{{< code file="slam/post10/loop_closing.py" region="candidates" title="DetectLoopCandidates: shared words, 0.8 limit, minScore, groups, 0.75 limit" >}}

## 4. Covisibility Consistency

A candidate is one query, one keyframe, one frame of evidence. A place that looks like the current one by accident (a white wall, a shelf of similar boxes) can win once. A real place is seen from the next keyframe too, and the one after. So ORB-SLAM2 asks for the same place to be **confirmed three times in a row**.

Every candidate stands for a *group*: itself and every keyframe that shares at least one map point with it. A group is *consistent* with a group of the previous query if the two have a keyframe in common. The count of a chain goes up by one at each query. A candidate is accepted when its count reaches `mnCovisibilityConsistencyTh`, which is **3**. A new chain starts at 0, so the place must be found by one query and confirmed by the 3 that follow: 4 keyframes in a row in all, which is what "3 in a row" means in these posts. If a query returns no candidate at all, the history is erased.

{{< code file="slam/post10/loop_closing.py" region="consistency" title="The consistency check of DetectLoop" >}}

## 5. What the Query Returned

We ran the whole Python system on V2_02_medium (every frame of the 20 Hz stream: 2,309 frames with a ground truth) and recorded every query (the run is `run_loop.py`; the counts come from `loop_analysis.py`, which also looks every candidate up in the ground truth). "At the same place" is decided with the ground truth: the candidate's camera is within 1.5 m and 60 degrees of the current camera (looser than the 1 m of [post 07c](../post07c-bag-of-words-database-and-places/): the loop that our run on V1_02 closes is 1.26 m away).

| V2_02_medium, one run (seed 0) | Count |
|---|---|
| Queries (keyframes that run the query) | 287 |
| Queries with at least one candidate | 256 (89 %) |
| Candidates (summed over the queries) | 424 |
| of them at the same place (ground truth) | **16** |
| Candidates that are consistent in 3 keyframes in a row | 338 (in 207 queries) |
| of them at the same place | **14** |

<img src="/images/slam/post10/loop_candidates_v202.png" alt="A plot over the keyframe id of the BoW score. A grey line shows minScore, between 0 and 0.012. A blue line joins the best score at each query, mostly between 0.01 and 0.02. Red dots are candidates at another place, a few green dots are candidates at the same place near keyframes 85 to 88 and 135. Orange diamonds mark consistent candidates; there are very many, across the whole run. A dashed vertical line at keyframe 88 marks the closed loop." class="center">

*Every loop query of the run. The grey line is `minScore`: it is low, and the best score of the keyframes that are not connected is mostly above it, so almost every query has a candidate. Green: the candidate is at the same place by the ground truth. Orange diamonds: consistent in 3 keyframes in a row. The peak of the blue line at keyframe 85 to 88 is the real revisit.*

<small>Data: EuRoC MAV dataset, sequence V2_02_medium. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: figures drawn from the output of our own runs and the ground truth.</small>

What the numbers say, and what they do not say:

* **The candidate query is a coarse net.** 89 % of the queries have a candidate, and only 16 of 424 candidates (4 %) are at the same place. The low `minScore` (it is the *lowest* score among the neighbours) lets almost everything of the same vocabulary through. This is by design: the cheap stage may be wrong often, as long as it rarely misses.
* **Consistency removes few of them.** 338 of 424 candidates survive, and 14 of the 16 correct ones. The wrong candidates are consistent too: a wrong place that scores high once scores high for the next keyframes, since the camera still looks at similar scenery. So most of the work of rejecting wrong places is done by the *geometry* of the next parts, not by consistency. (We did not measure what the 3 would do as 1 or 2; the rule is the original's.)
* **The scores do not separate the places.** The best score of an unconnected keyframe is 0.01 to 0.02 almost everywhere, and the peak of the true revisit (0.03 at keyframe 87 and 88) is only twice that. A fixed threshold on the score would fail; the comparison with `minScore` and the groups is what we have.
* **A true revisit is not a guaranteed candidate.** In this run, 14 consistent candidates were at the same place, but only 3 of them had 20 bag-of-words matches (the next stage needs 20). We come back to this in part c.
* **One run.** The numbers are those of one run of one sequence; the same system with another random seed gives 406 to 437 candidates and 13 to 16 at the same place. We measured V1_02 (194 candidates, 5 at the same place) and V1_01 (129, **none** at the same place) once each.

## 6. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpt is from src/loop/loop_closing.hpp; the query is in src/loop/loop_closing.cpp and src/map/keyframe_database.cpp. -->

The thresholds of the loop closer are named constants, the same numbers as `LoopClosing.cc` (we compared them one by one):

{{< code file="slam/post10/cpp/loop_detection_excerpt.cpp" region="thresholds" title="The thresholds of the loop closer (loop_closing.hpp)" >}}

The query itself, `LoopClosing::detect`, takes the lowest `Vocabulary::score` of the current keyframe against its covisibility list, calls `detectLoopCandidates` with the connected keyframes excluded, and feeds the result to the consistency check. The history of consistent groups is a small class of its own (`loop_consistency.hpp`, written without any dependency on the map so that it can be tested alone), with the same rule as the Python above.

One difference from the original, found while writing this post: our `Map` keeps covisibility edges only for keyframes with at least 15 shared points (plus the strongest one if none reaches 15). The C++ uses that list for *both* the exclusion of the connected keyframes and the consistency group, so its groups are smaller than the original's, which use every keyframe that shares one map point (`GetConnectedKeyFrames`); our Python above follows the original. We did not measure how much this changes the result.

## 7. Common Bugs

* **Adding the current keyframe to the database before the query.** It finds itself as the best candidate. Add it afterwards.
* **Not excluding the connected keyframes.** The keyframes of the last seconds score best, by far. A loop is a keyframe that is *not* connected.
* **Using a fixed score threshold.** The scores of a good match depend on the number of words and on the scene; the original compares with the neighbours of the same keyframe.
* **Not clearing the consistency history when a query has no candidate.** The original clears the groups then; keeping them lets two chains that are far apart in time look consistent.
* **Reading "consistent" as "correct".** In our run 324 of the 338 consistent candidates were at another place.

## Key Takeaways

* Drift is the sum of small errors, and nothing in tracking or local mapping corrects it. Without loop closing our Python system had an ATE of 32 mm (V1_01), 65 mm (V1_02) and 107 mm (V2_02).
* A loop is closed in six stages; a keyframe leaves at the first gate that refuses it. Candidates and consistency are the first two.
* A candidate must score at least the lowest score against the covisible neighbours, share more than 0.8 times the maximum of words, and its group must reach 0.75 of the best group. The keyframes connected to the query are excluded, and the current keyframe is added to the database after the query.
* Covisibility consistency asks for the same place to be confirmed in 3 queries in a row (after the one that first finds it). In our run it removed 86 of 424 candidates and 2 of the 16 correct ones; most wrong candidates are consistent, so the geometry of part b and c decides.

{{< quiz >}}
- q: 'Why does the loop query use the lowest score against the covisible neighbours as its threshold, and not a fixed number?'
  options:
    - 'Because a fixed number cannot be stored in the keyframe database.'
    - 'Because the score of a good match depends on the scene and on the number of words; the keyframes that surely look at the same place (the neighbours) show what a same-place score is for this keyframe, and a loop candidate must be at least that similar.'
    - 'Because the neighbours are more than 15 keyframes away in time.'
  answer: 1
  explain: 'minScore starts at 1 and is lowered to the lowest score the current keyframe has against a covisible neighbour (at least 15 shared points). It adapts to each keyframe.'
- q: 'The query excludes every keyframe that shares at least one map point with the current keyframe. Why?'
  options:
    - 'Because those keyframes have no bag-of-words vector.'
    - 'Because they are the present, not a loop: the recent keyframes always look most similar and would be returned every time.'
    - 'Because they were already used by local mapping.'
  answer: 1
  explain: 'A loop is a place seen long ago; keyframes connected to the current one are not a revisit.'
- q: 'In our V2_02 run, 338 of 424 candidates were consistent in 3 keyframes in a row, and 14 of the 16 correct ones. What does that tell us?'
  options:
    - 'That consistency is the main protection against wrong loops.'
    - 'That consistency removes few candidates here: wrong places are often consistent too, so the geometry of the next parts has to reject them.'
    - 'That the ground truth is wrong in 2 of 16 cases.'
  answer: 1
  explain: 'A wrong place that scores high once scores high again at the next keyframe, because the camera still sees similar scenery. Consistency removed 86 candidates, most of the work comes later.'
{{< /quiz >}}

**Previous:** [Post 09e: Relocalization, Places Not in the Map and the Whole System](../post09e-relocalization-places-not-in-the-map-and-the-whole-system/)

**Next:** [Post 10b: Loop Closing, the Similarity Transform, Horn's Method and RANSAC](../post10b-loop-closing-similarity-transform-horn-and-ransac/)
