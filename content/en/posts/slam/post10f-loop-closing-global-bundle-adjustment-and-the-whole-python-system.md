---
title: "Post 10f: Loop Closing, Global Bundle Adjustment and the Whole Python System"
date: 2026-12-16T17:30:00+03:00
weight: 50
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - loop-closing
  - bundle-adjustment
  - orb-slam2
  - python
  - cpp
---

The essential graph of [part e](../post10e-loop-closing-correcting-the-map-and-the-essential-graph/) uses relative poses only. It never looks at a pixel, so it cannot know which of its edges is a little wrong. The last stage of `CorrectLoop` goes back to the pixels: a **global bundle adjustment** over *all* keyframes and *all* map points. It is the same problem as the local bundle adjustment of [post 08d](../post08d-local-mapping-fusion-and-local-bundle-adjustment/), without the boundary: every keyframe is free (except the first), every point is free, and the observations decide. Then we put all the pieces together and measure whole runs with and without loop closing.

## What We Will Learn

* What the global bundle adjustment does, why ORB-SLAM2 runs it in a separate thread, and how it merges its result into a map that has moved on.
* What it did in our five loops.
* Whole runs of the Python system on three sequences: the ATE with and without loop closing, an ablation without the global BA, and how much one run can vary.
* Why the improvement comes after the loop, not at it.

---

## 1. Global Bundle Adjustment

After the essential graph, ORB-SLAM2 starts `RunGlobalBundleAdjustment` in a thread of its own:

* **The problem.** All keyframes and all map points, all observations. The first keyframe is held fixed (the gauge). **10 iterations** of Levenberg-Marquardt, and **no robust kernel** (`bRobust = false`): a plain sum of squared reprojection errors. (Local bundle adjustment of post 08 has a Huber kernel and a second round without the outliers; this one has neither.)
* **A thread, because it is slow.** On a large map it takes a long time. The tracker and the local mapping carry on meanwhile, and the map keeps growing.
* **The merge.** When the adjustment ends, the thread stops local mapping and merges: the keyframes and points that existed when it started take the optimized values. A keyframe that was created *during* the adjustment keeps its pose **relative to its parent in the spanning tree**: its new pose is its old relative pose composed with the parent's optimized pose. A point created meanwhile follows its reference keyframe. (This is why the spanning tree of part e matters beyond the graph.)
* **Abort.** If another loop is detected while it runs, the adjustment is stopped and the new loop's correction is applied first; the next adjustment starts after that.

Our Python version has the same problem and the same iteration count, as a sparse Schur-complement solver (the structure of [post 08e](../post08e-local-mapping-schur-complement-and-what-bundle-adjustment-gains/)), but it runs **to its end before tracking goes on**: no thread, nothing is added meanwhile, so there is no merge to test. We did not reproduce the thread, and we have no measurement of what the merge costs or changes.

{{< code file="slam/post10/global_ba.py" region="gba" title="Global bundle adjustment: Levenberg-Marquardt with the Schur complement, 10 iterations (NumPy and SciPy)" >}}

What it did in the five loops (the RMSE is the reprojection error of all observations in the left image, in pixels, before and after the 10 iterations; times are from our busy machine):

| Run, loop | Keyframes | Points | Observations | RMSE before, after | Time |
|---|---|---|---|---|---|
| V2_02 seed 0, 88 to 7 | 86 | 6,988 | 36,422 | 3.84, 1.99 px | 1.0 s |
| V2_02 seed 1, 87 to 9 | 85 | 6,748 | 36,109 | 2.31, 1.96 px | 1.7 s |
| V2_02 seed 1, 119 to 49 | 117 | 8,880 | 44,865 | 3.05, 1.89 px | 1.3 s |
| V2_02 seed 2, 87 to 9 | 85 | 6,748 | 36,119 | 2.26, 1.95 px | 1.8 s |
| V1_02, 80 to 46 | 79 | 7,318 | 32,109 | 1.60, 1.47 px | 0.8 s |

The reprojection error always falls, to about 2 px (1.5 px in V1_02). But this is the error on the observations of a *plain* least squares that includes the bad ones; the ATE against the ground truth did not always fall, as part e showed (two of the five loops: 35.5 to 65.8 mm and 35.7 to 62.2 mm at that moment). Lower reprojection error is not the same as a better trajectory.

## 2. The Whole Python System, With and Without Loop Closing

The runs: tracker and mapper of posts 06 and 08 (full mode), plus the loop closer. V2_02_medium and V1_02_medium use every frame (20 Hz), V1_01_easy every second frame (the cache of post 07). The runs *with* and *without* loop closing of one sequence are the same code and the same input; the *seed* of the loop closer only changes its RANSAC. The ATE is the RMSE after a rigid alignment of the final keyframe positions to the ground truth, "per frame" the same for the pose that the tracker had at every frame as it went (before any later correction).

| Run | Loops | Keyframes | Points | ATE keyframes | ATE per frame | Largest keyframe error | Time |
|---|---|---|---|---|---|---|---|
| V2_02, no loop closing | 0 | 291 | 18,406 | 106.7 mm | 101.7 mm | 208 mm | 259 s |
| V2_02, seed 0 | 1 (88 to 7) | 285 | 15,962 | **20.4 mm** | 45.2 mm | 75 mm | 430 s |
| V2_02, seed 1 | 2 (87 to 9, 119 to 49) | 277 | 15,297 | **19.4 mm** | 50.9 mm | 77 mm | 416 s |
| V2_02, seed 2 | 1 (87 to 9) | 289 | 17,041 | 47.4 mm | 58.0 mm | 160 mm | 358 s |
| V2_02, seed 0, **no global BA** | 1 (88 to 7) | 289 | 16,883 | 53.9 mm | 76.7 mm | 137 mm | 379 s |
| V1_02, no loop closing | 0 | 181 | 15,788 | 65.2 mm | 67.5 mm | 94 mm | 99 s |
| V1_02 | 1 (80 to 46) | 165 | 11,496 | **14.6 mm** | 20.0 mm | 40 mm | 171 s |
| V1_01, no loop closing | 0 | 106 | 7,756 | 32.4 mm | 35.9 mm | 75 mm | 97 s |
| V1_01 | 0 | 106 | 7,756 | 32.4 mm | 35.9 mm | 75 mm | 99 s |

<img src="/images/slam/post10/loop_run_v202.png" alt="Left: top view of the trajectory of V2_02_medium after SE3 alignment to the truth, a long path that crosses itself many times; the truth in thick grey, the run without loop closing in red and the run with loop closing in green, both close to the truth. A purple line joins the two keyframes of the loop. Right: the error of the final keyframes against the keyframe id. Without loop closing (red, RMSE 107 mm) it is between 160 and 208 mm for the first 50 keyframes, falls to 60 to 150 mm around keyframe 75, and is between 10 and 110 mm afterwards. With loop closing (green, RMSE 20 mm) it stays mostly below 40 mm with one peak of 75 mm near keyframe 33. A dashed vertical line at keyframe 88 marks the loop." class="center">

*V2_02_medium, seed 0. Right: the error of the keyframes of the final map, without (red) and with (green) loop closing; the dashed line is the loop (keyframe 88). The two runs are the same until the loop.*

<small>Data: EuRoC MAV dataset, sequences V2_02_medium, V1_02_medium and V1_01_easy. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: figures drawn from the output of our own runs and the ground truth.</small>

How to read it:

* **Loop closing lowers the final ATE of the keyframes in every run that closed a loop**: 107 to 19 to 47 mm on V2_02, 65 to 15 mm on V1_02, a factor of 2 to 6. **On V1_01 nothing changes**, because no loop is found: the two rows are identical in every column.
* **The improvement comes after the loop, not at it.** The runs are the same until the loop. At the loop of V2_02 (keyframe 88) the first 86 keyframes had an ATE of 53.6 mm in the run with loop closing, and 54.1 mm in the run without it, which carried on to 107 mm at the end. After the loop the tracker sees old points again, the loop-corrected and fused ones, and drift stops piling up. Our reading of the mechanism; we did not test it separately. This is also why the per-frame ATE improves less (102 to 45 mm): the poses of the frames *before* the loop stay as the tracker had them.
* **One run is not the system.** The same sequence with three seeds gives 20.4, 19.4 and 47.4 mm, with 1, 2 and 1 loops. Seed 2 closed the loop 87 to 9, as seed 1 did, and finished at 47.4 mm; seed 1 closed it and then a second one. We do not know how much of the 28 mm is the extra loop and how much is chaos in the tracking after it.
* **Part of the gain is the global BA.** Seed 0 without the global bundle adjustment ends at 53.9 mm, with it at 20.4 mm. One pair of runs, with the caveat above; but together with part e (the global BA both helped and hurt at the moment of the loop) it is not a clean "the global BA is good".
* **Fewer keyframes and points at the end** (285 against 291, 165 against 181): probably because the fusion merges duplicates and keyframes that became redundant are then culled by local mapping; we did not check.
* **Time.** With loop closing the runs take 1.4 to 1.7 times as long (430 against 259 s, 171 against 99 s) in our Python on a busy machine. Every keyframe runs a query, and each attempt runs a RANSAC; we did not profile which part costs most.

We checked that the spanning tree stays connected at the end of every run (`tree_connected`: true in all). Our `LoopMap` purges the links to a culled keyframe from every other keyframe, so the stale-covisibility `KeyError` in `best_covisible` that we had seen once in a run of post 09 (which we dropped) did not appear in any of these runs; the post-08 mapper itself is unchanged.

## 3. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpt is from src/optim/global_ba.cpp. -->

The global bundle adjustment of our C++ reuses the local bundle adjustment with every keyframe and every point, only keyframe 0 fixed, plain least squares and 10 iterations (`GlobalBaParams`: `robust = false`, `refineInliers = false`), as in the original:

{{< code file="slam/post10/cpp/correction_excerpt.cpp" region="global_ba" title="globalBundleAdjustment (global_ba.cpp)" >}}

Like our Python, it runs **synchronously**, inside `LoopClosing::correct`, right after the essential graph (the source says "nothing is added to the map meanwhile"), and has a stop token that is polled once per Ceres iteration. There is no second thread and no merge, so the part of the original that handles keyframes created meanwhile has no counterpart. If a stop is requested, the result is dropped.

## 4. Common Bugs

* **Calling the global BA after every keyframe.** It is the most expensive stage of the system; it runs once per closed loop.
* **Using the robust kernel of the local BA** and not noticing that the original's global BA has none, or the opposite. The two settings give different maps; ours follows the original (plain).
* **Reading a lower reprojection error as a better trajectory.** In two of our five loops it went the other way.
* **Letting the adjustment overwrite a keyframe created while it ran.** (A real thread needs the merge; our synchronous version has no such case.)
* **Comparing runs with and without loop closing as if they were the same path.** They are the same until the loop; after it, the later map is different.

## Key Takeaways

* The global bundle adjustment optimizes all keyframes and points on the pixels, 10 iterations, no robust kernel, in its own thread; the merge gives later keyframes their pose through the spanning tree. Ours runs synchronously.
* In five loops the reprojection RMSE fell from 1.6 to 3.8 px down to 1.5 to 2.0 px in 0.8 to 1.8 s, but the ATE at that moment went up in two of them.
* Whole runs: the final keyframe ATE fell from 107 to 19 to 47 mm on V2_02 and from 65 to 15 mm on V1_02, and stayed at 32.4 mm on V1_01 (no loop). Three seeds of V2_02 gave 20, 19 and 47 mm; without the global BA one run ended at 54 mm.
* The runs are the same until the loop and the gain comes afterwards, when the tracker sees the corrected old points; we measured the effect, not the cause.

{{< quiz >}}
- q: 'Why does ORB-SLAM2 run the global bundle adjustment in a separate thread and merge its result?'
  options:
    - 'Because it needs a GPU.'
    - 'Because it is slow on a big map; tracking and local mapping carry on, and a keyframe created meanwhile takes its pose from the optimized pose of its spanning-tree parent when the result is merged.'
    - 'Because bundle adjustment cannot be run on the main thread.'
  answer: 1
  explain: 'The thread keeps the system real-time. Our Python and C++ run it synchronously, so they never have a keyframe created meanwhile.'
- q: 'In our runs the global BA lowered the reprojection error of every loop, but the ATE of the keyframes went up in two of five. How do you explain it?'
  options:
    - 'The ground truth is wrong for those keyframes.'
    - 'The adjustment is a plain least squares that includes the outliers and minimizes pixel errors, not trajectory errors; a lower reprojection error is not guaranteed to be a better trajectory. We did not find a more specific cause.'
    - 'The global BA only changes the points, not the poses.'
  answer: 1
  explain: 'The global BA of the original uses no robust kernel. In part e the ATE after the essential graph was 35.5 and 35.7 mm, and after the global BA 65.8 and 62.2 mm.'
- q: 'At the loop of V2_02 the first 86 keyframes had an ATE of about 54 mm in both the run with and the run without loop closing. At the end the runs had 20 and 107 mm. What does this say?'
  options:
    - 'That loop closing corrected the first 86 keyframes by 34 mm.'
    - 'That the runs are the same until the loop and the difference grew afterwards: after the loop the tracker keeps seeing the corrected old points, and the run without it drifts further. We measured the effect and read the cause from it; we did not test the cause separately.'
    - 'That the run without loop closing lost tracking.'
  answer: 1
  explain: 'The run without loop closing had no lost frames. The correction at the loop itself was small in this run (the current keyframe moved 2 cm).'
{{< /quiz >}}

**Previous:** [Post 10e: Loop Closing, Correcting the Map and the Essential Graph](../post10e-loop-closing-correcting-the-map-and-the-essential-graph/)

**Next:** [Post 10g: Our C++ on Five Sequences, and the End of the Series](../post10g-our-cpp-on-five-sequences-and-the-end-of-the-series/)
