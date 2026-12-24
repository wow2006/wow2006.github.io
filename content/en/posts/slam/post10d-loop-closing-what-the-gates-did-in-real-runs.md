---
title: "Post 10d: Loop Closing, What the Gates Did in Real Runs"
date: 2026-12-16T17:10:00+03:00
weight: 36
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - loop-closing
  - sim3
  - failure-analysis
  - orb-slam2
  - python
  - cpp
---

[Post 10c](../post10c-loop-closing-checking-a-loop-guided-search-and-optimization/) listed the gates a loop must pass. This part follows them through whole runs of our Python system with loop closing switched on. Every consistent candidate was looked up in the ground truth and counted where it stopped. We report what we found, including the loop that was accepted with a poor transform, the true revisits that were refused, and a sequence where no loop is found at all.

## What We Will Learn

* How the five accepted loops of our runs look at every gate, and how much better the refinement made each Sim3.
* Where the attempts at other places and at the same place stopped.
* Why a RANSAC budget of 3 or 4 iterations refuses true revisits.
* Why V1_01 has no loop, and what we know and do not know about it.

---

We ran the whole Python system (post 08 tracker and mapper, plus the loop closer of posts 10a to 10f) on V2_02_medium (every frame, 2,309 frames), on V1_02_medium (1,671) and on V1_01_easy (1,435, every second frame), and on V2_02 with two more random seeds. The **seed** only changes RANSAC's random numbers, but a different loop can change the later map, so the runs differ.

## 1. Every Accepted Loop

**Five loops were accepted in four runs** (the truth is the ground-truth distance and angle between the two cameras):

| Run | Loop (current to old keyframe) | Truth | BoW matches | RANSAC inliers (iterations) | After guided search | After OptimizeSim3 | After projection | Sim3 error: RANSAC, then refined |
|---|---|---|---|---|---|---|---|---|
| V2_02, seed 0 | 88 to 7 | 0.93 m, 21.8 deg | 54 | 32 (45) | 37 | 56 | 130 | 0.192 m, 1.31 deg; 0.112 m, 0.85 deg |
| V2_02, seed 1 | 87 to 9 | 0.66 m, 6.9 deg | 59 | 24 (65) | 77 | 79 | 276 | 0.045 m, 0.62 deg; 0.009 m, 0.19 deg |
| V2_02, seed 1 | 119 to 49 | 1.02 m, 21.3 deg | 50 | 29 (14) | 66 | 58 | 252 | 0.329 m, 4.65 deg; **0.214 m, 3.00 deg** |
| V2_02, seed 2 | 87 to 9 | 0.66 m, 6.9 deg | 59 | 23 (75) | 75 | 80 | 274 | 0.082 m, 0.89 deg; 0.005 m, 0.25 deg |
| V1_02 | 80 to 46 | 1.26 m, 22.4 deg | 61 | 21 (39) | 96 | 81 | 270 | 0.280 m, 3.14 deg; 0.038 m, 0.26 deg |

* **All five loops are real revisits** (0.66 to 1.26 m from the old camera). In all five the refinement improved the Sim3 against the ground truth. Four are within 12 cm; one, 119 to 49, is **0.21 m and 3 degrees off** and was accepted anyway: it has 58 inliers and 252 matches after the projection, far above the limits, and the gates cannot see an error of this kind. Part e shows what such a loop does to the map.
* **Every accepted loop has far more than the gates ask for**: 56 to 81 inliers (the limit is 20), 130 to 276 matched points after the projection (the limit is 40). In RANSAC the inlier count at the stop was only 21 to 32.
* **The same revisit closes in some runs and not in others.** Keyframe 87 to 9 (59 bag-of-words matches) got no Sim3 in seed 0 in 116 iterations, and one in 65 and 75 iterations in seeds 1 and 2. In seed 0 the loop closed one keyframe later (88 to 7).

## 2. What Was Refused

In the five runs, every attempt (a consistent candidate that is looked at by the Sim3 stage) is judged with the ground truth, and counted where it stopped:

| Run | Attempts (consistent candidates) | At another place (truth over 1.5 m or 60 deg) | of those with 20 BoW matches | At the same place | of those with 20 BoW matches | Accepted |
|---|---|---|---|---|---|---|
| V2_02 seed 0 | 338 | 324 | 0 (most matches: 15) | 14 | 3 | 1 |
| V2_02 seed 1 | 342 | 329 | 0 (17) | 13 | 7 | 2 |
| V2_02 seed 2 | 340 | 332 | 0 (15) | 8 | 2 | 1 |
| V1_02 | 131 | 127 | 0 (12) | 4 | 3 | 1 |
| V1_01 | 90 | 90 | 0 (9) | 0 | 0 | 0 |

* **No candidate at another place got 20 bag-of-words matches**: 1,202 attempts, at most 17 matches. The false candidates of part a are stopped by the very first gate, before RANSAC. RANSAC and `OptimizeSim3` were never needed to reject a wrong place in these runs, which does not say what they would do for one.
* **True revisits are refused for lack of matches.** In seed 0, 11 of the 14 attempts at the same place had fewer than 20 matches (the median of the 14 is 8): the camera was there but the views were too different. Of the 3 with 20 or more, one was accepted; the others were `85 to 13` (22 matches, budget 4 iterations) and `87 to 9` (59 matches, no Sim3 in 116 iterations, see above).
* **The budget is tiny when the matches barely reach 20.** With 21 or 22 matches the formula of part b gives 3 or 4 iterations (the budget with \(\epsilon = 20/N\) close to 1). All six such attempts of the runs (22, 21, 22, 22, 21 and 22 matches) ended with the budget used up. A RANSAC that must find 21 good ones in 22 is a gate that few pass.
* **The rule of 20 and of 40 has not been tested by us.** We did not lower the limits to see which wrong loops come in; the numbers are the original's. What we can say is the above: in these runs the accepted loops were far over the limits and the refused attempts far under them.

## 3. V1_01: No Loop at All

**V1_01 has no loop.** It was queried 100 times, with 129 candidates (90 consistent), and **none of the candidates was at a place the camera had been** (1.5 m and 60 degrees). The best of the 90 attempts had 9 bag-of-words matches. Our C++ closes none either (part g), and we did not run the original ORB-SLAM2 on this sequence. Our guess is that the covisibility graph of this short flight already connects the places that the camera revisits, so no candidate is "far" from the current keyframe; we did not check this.

<img src="/images/slam/post10/loop_candidates_v101.png" alt="A plot over the keyframe id of the BoW score for V1_01_easy. A grey line shows minScore, a blue line the best score of the keyframes not connected to the query. All candidates are red dots: candidates at another place. There are no green dots. Orange diamonds mark the consistent candidates." class="center">

*V1_01_easy: every candidate is at another place (red), and no loop is closed.*

## 4. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). Code reference: src/loop/loop_closing.hpp and src/tracking/tracker.cpp. -->

Our C++ counts the same gates for every query in a small `LoopClosingStats` struct (candidates, consistent candidates, attempts with enough matches, Sim3 inliers, matched points after the projection), and the tracker writes one line when a loop is closed, with the frame, the Sim3 inliers, the matched points and how far the current keyframe moved. Part g reports those lines for the five EuRoC sequences. The tables above come from the Python system only, because the Python run is the one we instrumented against the ground truth.

## 5. Common Bugs

* **Judging a loop closer by the number of loops it closes.** More loops is not better: one of our five was imprecise, and a sequence with no loop is not a failure.
* **Testing only on a sequence where the loop closes.** The gates have two jobs, and V1_01 tests the second one (a candidate at another place must be refused).
* **Defining "the same place" too strictly.** At 1 m the 1.26 m loop of V1_02 would count as a false candidate; we use 1.5 m and 60 degrees here and say so.
* **Reading one run as the behaviour of the system.** The same revisit (87 to 9) had no Sim3 in one seed and a good one in two.

## Key Takeaways

* All five accepted loops were real revisits (0.66 to 1.26 m); the refinement improved the Sim3 of each, to within 12 cm in four. One was 0.21 m and 3 degrees off with 58 inliers: the gates measure agreement among matches, not accuracy.
* In five runs, 1,202 attempts at other places never reached 20 bag-of-words matches (at most 17): the first gate refused every one, and RANSAC was not needed to reject a wrong place.
* True revisits were refused for too few matches (median 8 in one run), or because a RANSAC with 21 or 22 matches has a budget of 3 or 4 iterations.
* V1_01 has no candidate at a place the camera had been, and no loop is closed; our C++ closes none either.

{{< quiz >}}
- q: 'In our five runs, 1,202 attempts at a place the camera had not been never reached 20 bag-of-words matches. What does this say about RANSAC and OptimizeSim3 as protection against wrong loops?'
  options:
    - 'That they are useless and can be removed.'
    - 'That in these runs they were not needed to refuse a wrong place, because the first gate did it; it does not say how they would behave on a harder scene, and we did not test that.'
    - 'That RANSAC found a Sim3 for all of them.'
  answer: 1
  explain: 'The maximum was 17 matches against a limit of 20. A scene with repeated structure could give more; we have no such run.'
- q: 'Why can a true revisit with 22 bag-of-words matches be refused?'
  options:
    - 'Because 22 matches is always too few for Horn.'
    - 'Because the RANSAC budget is computed from 20 / 22: only 4 iterations, and the loop must find a 3-point hypothesis with more than 20 inliers among 22 matches in 4 tries.'
    - 'Because the ground truth is too far.'
  answer: 1
  explain: 'All six attempts with 21 or 22 matches in our runs ended with the budget used up.'
- q: 'One accepted loop had a Sim3 error of 0.21 m and 3 degrees, with 58 inliers and 252 matches after the projection. What does it show?'
  options:
    - 'That the limits of 20 and 40 are too low and must be raised.'
    - 'That the gates measure agreement among matches, not accuracy against the truth: a true revisit can pass them with an imprecise transform. We did not test other limits.'
    - 'That a loop with fewer than 100 inliers must be refused.'
  answer: 1
  explain: 'The numbers far above the limits did not warn of the error. The effect on the map comes in the next parts.'
{{< /quiz >}}

**Previous:** [Post 10c: Loop Closing, Checking a Loop: Guided Search, Optimization and the 20-Inlier Rule](../post10c-loop-closing-checking-a-loop-guided-search-and-optimization/)

**Next:** [Post 10e: Loop Closing, Correcting the Map and the Essential Graph](../post10e-loop-closing-correcting-the-map-and-the-essential-graph/)
