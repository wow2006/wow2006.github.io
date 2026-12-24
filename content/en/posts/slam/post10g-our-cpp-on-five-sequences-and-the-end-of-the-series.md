---
title: "Post 10g: Our C++ on Five Sequences, and the End of the Series"
date: 2026-12-16T17:40:00+03:00
weight: 51
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - loop-closing
  - orb-slam2
  - cpp
  - euroc
---

The Python system of [part f](../post10f-loop-closing-global-bundle-adjustment-and-the-whole-python-system/) showed what loop closing does on three sequences. The thing we set out to build is the C++ one, and its loop closer is the last block. This final part runs it on all the EuRoC sequences that we have in full, with and without loop closing, tells how the original, our Python and our C++ differ, and closes the series: what we built, what ORB-SLAM2 has that we did not cover, and where to go next.

## What We Will Learn

* What our C++ system does on five EuRoC sequences with loop closing on and off.
* How the loop closing of the original, our Python and our C++ differ.
* What the series built, and what ORB-SLAM2 contains that we left out.

---

## 1. The C++ System on Five Sequences

We ran `stereo_euroc` (our C++ system: stereo tracking, local mapping, relocalization, loop closing; built in Release) on the five sequences whose images we have in full, once with `--loop-closing` and once without. (`V2_03_difficult` is not here: its second camera's images are missing in our copy of the data.) The options are `--track --local-mapping --vocab` plus `--loop-closing`, and the script is `run_cpp.sh`, four runs at a time. The ATE is the RMSE after a rigid alignment, as in [post 00b2](../post00b2-measuring-error-ate-and-rpe/), computed by the same script (`tools/eval/ate.py`) for every run. For a run with loop closing the final trajectory is **rebuilt from the keyframes after the last correction**, and the "online" column is the pose the tracker had at every frame as it went.

| Sequence | Loops | Loop (frame: Sim3 inliers, matched points, camera moved) | Keyframes, points without, with | ATE without | ATE with (final) | ATE with (online) |
|---|---|---|---|---|---|---|
| V1_01_easy | 0 | | 117, 8,438 / 117, 8,438 | 36.5 mm | 35.3 mm | 36.5 mm |
| V1_02_medium | 1 | 870: 62, 237, 0.045 m | 184, 15,223 / 162, 10,957 | 49.7 mm | **20.9 mm** | 25.4 mm |
| V1_03_difficult | 1 | 472: 44, 72, 0.064 m | 268, 20,126 / 242, 14,163 | 97.0 mm | **28.7 mm** | 36.4 mm |
| V2_01_easy | 1 | 1932: 34, 73, 0.210 m | 120, 8,324 / 115, 8,031 | 58.9 mm | **28.2 mm** | 65.5 mm |
| V2_02_medium | 2 | 649: 55, 214, 0.285 m; 899: 46, 223, 0.152 m | 302, 18,239 / 280, 14,884 | 110.3 mm | **23.1 mm** | 62.4 mm |

Each cell is **one run** on a busy machine. The runs without loop closing are the same system without the stage, so we expect them to be repeatable; we did not run anything twice.

* **The same picture as in Python.** Loop closing lowers the final ATE on the four sequences where a loop is closed, by a factor of 2 to 5 (110 to 23 mm on V2_02, 97 to 29 mm on V1_03), and V1_01 has no loop and does not change (36.5 and 35.3 mm: the small difference is most likely because the "with" trajectory is rebuilt from the keyframes; we did not test it).
* **The online trajectory gains less, and in one case loses.** On V2_01 the final ATE falls from 58.9 to 28.2 mm, but the per-frame poses, which were made before the loop was closed (at frame 1932 of 2,280), score 65.5 mm against 58.9 mm for the run without the stage. A SLAM system that is used live gets the corrected map from the loop on, and its earlier poses are not changed.
* **The loop of V2_01, in numbers.** 34 Sim3 inliers (the limit is 20), 73 matched points (the limit is 40), and the correction moves the camera by 0.21 m. We did not compare it with the ground truth, as we did in Python.
* **The maps shrink.** 4 to 12 % fewer keyframes and 4 to 30 % fewer points with loop closing on the four sequences with a loop, as in Python (part f).
* **How these compare with the Python numbers.** Python: 107 to 19 to 47 mm (V2_02), 65 to 15 mm (V1_02), 32 mm unchanged (V1_01). C++: 110 to 23 mm, 50 to 21 mm, 36 to 35 mm. The two systems are separate implementations with different ORB extraction details and different random numbers, so we do not claim they agree, only that they show the same effect.
* **Each loop logs its own numbers.** For example the first loop of V2_02 reads: 55 Sim3 inliers, 214 matched points, camera moved 0.285 m, 1,141 points corrected, 291 merged, essential graph cost 0.0743 to 0.00105, global BA done. The five loops have costs from 0.0027 to 0.074 before the essential graph and 0.00012 to 0.0010 after.

## 2. The Original, Our Python and Our C++

What is the same and what is not, read from `LoopClosing.cc`, `Sim3Solver.cc`, `Optimizer.cc` and our own code:

| Step | Original ORB-SLAM2 | Our Python | Our C++ |
|---|---|---|---|
| When it runs | A thread, on a queue of keyframes | After local mapping of every keyframe | The same, in the same thread as local mapping (`--threaded` is not combined with it) |
| Skip after a loop | 10 keyframes | the same | `kMinKeyFramesBetweenLoops` = 10 |
| Candidates | `minScore` from covisible neighbours, 0.8, groups, 0.75; connected = every keyframe with a shared point | the same | the same query; the connected set and the consistency groups use only covisible links of 15 or more points |
| Consistency | 3 | 3 | 3 |
| Sim3 solver | Horn, RANSAC 0.99 / 20 / 300, turns of 5 | the same | the same, plus a refit on the inliers of the winner, symmetric scale if not fixed (unused for stereo) |
| Refinement | g2o `OptimizeSim3`, 5 + 10 iterations, Huber, chi-square 10 | Levenberg-Marquardt, the same rounds | Ceres relative pose, the same rounds |
| Gates | 20 BoW matches, 20 inliers, 40 matched points | the same | the same |
| Correction | local mapping stopped, neighbours moved with the current keyframe, points once, fusion | the same | the same (`planCorrection`, then applied under a lock) |
| Essential graph | g2o, 20 iterations, spanning tree, covisibility of 100 or more, loop edges, loop keyframe fixed | the same, Levenberg-Marquardt | Ceres, the same edges, 20 iterations; if it fails the loop is not recorded |
| Global BA | A thread, 10 iterations, plain, merge of what was added meanwhile, aborted by a new loop | 10 iterations, plain, **synchronous**, no merge | 10 iterations, plain, **synchronous**, no merge, a stop token |
| Loop edge | recorded on both keyframes (they are never culled) | the same | recorded only when the essential graph succeeds |

What we did **not** verify: whether the C++'s smaller consistency groups change which loops it closes; how often it closes a loop compared with the original (we did not run the original); the effect of the synchronous global BA on a long run; and whether the C++ closes the same loops as the Python on the same sequence (the logs of the two use different keyframe numbers).

## 3. What We Built

From a point in space to a closed loop, in 11 posts (00 to 10, most of them in several parts). In order:

* **Geometry** (posts 01 to 03): the pinhole camera, rotations and poses, derivatives on SO(3) and SE(3), lens distortion, stereo rectification and depth from disparity.
* **Features and stereo** (posts 04 and 05): ORB keypoints and descriptors, the stereo row search and sub-pixel depth.
* **Tracking** (post 06): the motion model, search by projection, motion-only bundle adjustment with Huber and chi-square rounds.
* **Place recognition** (post 07): the vocabulary tree, tf-idf, the keyframe database and the direct index.
* **Local mapping** (post 08): new keyframes, triangulation, fusion, local bundle adjustment with the Schur complement, culling.
* **Relocalization** (post 09): candidates, EPnP, RANSAC, the 50-inlier rule.
* **Loop closing** (post 10): candidates, the similarity transform, the gates, the correction, the essential graph, the global bundle adjustment.

At every step the Python version, written to be read, came first, was tested on synthetic data with a known answer and on EuRoC against the ground truth, and the C++ system was compared with the original source. The numbers of this post are the last: our C++ stereo system, on four sequences with a loop, ends with an ATE of 21 to 29 mm, and on the fifth, with no loop, 35 mm.

## 4. What ORB-SLAM2 Has That We Did Not Cover

The original ORB-SLAM2 is more than the stereo pipeline we built. From its source (`System.h`, `Tracking.cc`, `Viewer.cc`):

* **Monocular and RGB-D modes.** `eSensor` has `MONOCULAR`, `STEREO` and `RGBD`. The monocular case needs an **initializer** (`MonocularInitialization`) that chooses between a homography and a fundamental matrix to start the map, and it is the case where the 7-number Sim3 of part b is really used. We built stereo only.
* **Localization-only mode.** `ActivateLocalizationMode` switches local mapping off and only tracks against the existing map. We never needed it.
* **The viewer and the threads around it.** A viewer thread draws the map, and the system has the locks, the reset logic and the queues that keep tracking, local mapping and loop closing apart. We described the loop closer as a thread and then ran it synchronously.
* **The libraries we replaced.** The original uses g2o for every optimization and DBoW2 for bag of words; we wrote the algorithms ourselves (NumPy and SciPy in Python, Ceres and Eigen in C++), so the code is easier to read but not identical.

The later ORB-SLAM3 adds inertial sensors and multiple maps; it is a different system, and we did not read or run it.

## 5. Where to Go Next

* **Run it on a harder sequence.** V2_03_difficult is the obvious one; we do not have its second camera. A longer sequence with a repeated environment would test the gates for real.
* **Make the loop closer a thread.** Run the global bundle adjustment in its own thread with the merge, and measure what it costs and what it changes. Our synchronous version cannot tell.
* **Test the false-loop gates.** A scene with repeated structure (identical shelves, a long corridor): in our runs every loop was a real revisit and no false candidate reached RANSAC, so the gates were never really tested.
* **Test the limits.** Lower the 20 and 40 of the gates and count the wrong loops that come in; we kept the original's numbers.
* **Measure the original next to us on the same logs**, loop by loop (we only compared with its source).
* **Read the three papers.** Mur-Artal and Tardos, "ORB-SLAM2: an Open-Source SLAM System for Monocular, Stereo and RGB-D Cameras", IEEE Transactions on Robotics, 2017; Mur-Artal, Montiel and Tardos, "ORB-SLAM: A Versatile and Accurate Monocular SLAM System", IEEE Transactions on Robotics, 2015; and Galvez-Lopez and Tardos, "Bags of Binary Words for Fast Place Recognition in Image Sequences", IEEE Transactions on Robotics, 2012. Then read the source: where paper and code disagreed, we followed the code.
* **Read [post 00a3](../post00a3-the-orb-slam2-pipeline-and-the-plan/) again.** It is the map of the whole series, and by now every box in its pipeline has a post.

## 6. Common Bugs

* **Judging a run by one number.** The ATE of the final trajectory, the ATE of the online trajectory and the number of loops tell different things; V2_01 shows it.
* **Comparing runs of two implementations as if they were the same code.** Same effect, different numbers.
* **Believing that a closed loop is a correct loop.** Check it against the ground truth when you have one (part d).
* **Leaving `--loop-closing` on with `--threaded`.** They are not combined in our pipeline.

## Key Takeaways

* On five EuRoC sequences our C++ stereo system, with loop closing, ends with an ATE of 20.9 to 35.3 mm; without it, 36.5 to 110.3 mm. On the four sequences where a loop is closed (1 to 2 loops) the ATE falls by a factor of 2 to 5; on V1_01 there is no loop and nothing changes. One run each.
* The online trajectory gains less than the final one (V2_01: 65.5 mm online against 58.9 mm without loop closing), because the poses made before the loop stay as they were.
* The loop closer of our C++ follows the original, with a smaller consistency group, a Ceres solver for the Sim3 refinement and the essential graph, and a global bundle adjustment that runs synchronously.
* The series covers the stereo pipeline of ORB-SLAM2 from the pinhole camera to loop closing. It does not cover the monocular and RGB-D modes, the initializer, the localization-only mode, the viewer, the real threads or ORB-SLAM3.

{{< quiz >}}
- q: 'On V2_01 our C++ system with loop closing had a final ATE of 28.2 mm and an online ATE of 65.5 mm, against 58.9 mm without loop closing. Why do the two numbers with loop closing differ so much?'
  options:
    - 'Because the online run used a different sequence.'
    - 'Because the final trajectory is rebuilt from the corrected keyframes, while the online poses are the ones the tracker had at the time; the loop was closed at frame 1932 of 2,280, so the earlier poses are not corrected.'
    - 'Because the ATE is not computed the same way for the two.'
  answer: 1
  explain: 'A live system only gains from a loop after it is closed. The ATE of the final trajectory shows the quality of the map; the online ATE shows what the user would have seen.'
- q: 'Which part of the original ORB-SLAM2 loop closing does our C++ not reproduce?'
  options:
    - 'The Sim3 solver and its RANSAC.'
    - 'The thread of the global bundle adjustment and the merge of the keyframes and points added while it runs.'
    - 'The essential graph.'
  answer: 1
  explain: 'Our C++ runs the global bundle adjustment synchronously, after the essential graph, and has a stop token but no merge.'
- q: 'Why is the monocular case the one that really needs a Sim3 with a free scale?'
  options:
    - 'Because a monocular camera has no rotation.'
    - 'Because a monocular map has no metric scale and the scale drifts along the trajectory, so closing a loop has to correct the scale as well; a stereo camera has the scale of its baseline.'
    - 'Because monocular images are bigger.'
  answer: 1
  explain: 'ORB-SLAM2 sets fixScale to true for stereo and RGB-D, and to false for monocular.'
{{< /quiz >}}

**Previous:** [Post 10f: Loop Closing, Global Bundle Adjustment and the Whole Python System](../post10f-loop-closing-global-bundle-adjustment-and-the-whole-python-system/)

**Next:** This is the last post of the series. Start again at [Post 00a: What Is SLAM?](../post00a-what-is-slam/)
