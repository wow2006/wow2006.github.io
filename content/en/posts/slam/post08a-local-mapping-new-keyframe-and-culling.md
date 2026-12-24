---
title: "Post 08a: Local Mapping, a New Keyframe and Culling Young Points"
date: 2026-12-16T14:50:00+03:00
weight: 34
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - local-mapping
  - map-points
  - orb-slam2
  - python
  - cpp
---

[Post 06c](../post06c-tracking-ground-truth-and-keyframes/) ended with a frame becoming a **keyframe**, and with the tracker creating map points for it from the stereo depth of its keypoints. Then the tracker hands the keyframe to a second thread, **local mapping**, and goes on with the next frame. The map it hands over is rough. Its points have only a stereo depth, whose error grows with the square of the distance ([post 03b](../post03b-depth-from-disparity/)). Most of them have been seen by one keyframe. Some were wrong from the start, and will never be found again.

Local mapping is the thread that cleans and grows the map around each new keyframe. It does six jobs, and we need six posts for them and for the measurements. This one starts with what a keyframe triggers, how the keyframe is processed, and which young points are thrown away. [Post 08b](../post08b-local-mapping-epipolar-search-and-parallax/) and [post 08c](../post08c-local-mapping-triangulation-and-checks/) make new points by triangulation, [post 08d](../post08d-local-mapping-fusion-and-local-bundle-adjustment/) fuses duplicates and sets up local bundle adjustment, [post 08e](../post08e-local-mapping-schur-complement-and-what-bundle-adjustment-gains/) explains how it is solved so fast and what it gains, and [post 08f](../post08f-local-mapping-keyframe-culling-and-the-whole-run/) removes redundant keyframes and runs the whole mapper.

## What We Will Learn

* The six jobs that a new keyframe triggers, in order, and why local mapping runs apart from tracking.
* What our Python mapper keeps from ORB-SLAM2 and what it does differently.
* How a keyframe is **processed**: observations, the descriptor and viewing range of each point, and the **covisibility graph**.
* Which young map points are **culled**: the found-ratio rule and the observation-count rule, with the stereo twist in how observations are counted, and measured counts.

---

## 1. What a New Keyframe Triggers

In ORB-SLAM2 the tracker never waits for the mapper. A new keyframe goes into a queue (`LocalMapping::InsertKeyFrame`), which also raises a flag that tells a running bundle adjustment to stop. The local mapping thread takes the keyframe from the queue and does, in this order (`LocalMapping::Run`):

1. **Process the keyframe** (`ProcessNewKeyFrame`): compute its bag of words ([post 07](../post07a-bag-of-words-vocabulary-tree/)), attach it to the points it tracked, and update the covisibility graph.
2. **Cull recent map points** (`MapPointCulling`): throw away the new points that turn out not to be trackable.
3. **Create new map points** (`CreateNewMapPoints`): triangulate keypoint pairs between the new keyframe and its neighbours.
4. **Fuse duplicates** (`SearchInNeighbors`): merge the points that stand for the same 3D point.
5. **Local bundle adjustment** (`Optimizer::LocalBundleAdjustment`): refine the poses of the nearby keyframes and the positions of their points together.
6. **Cull redundant keyframes** (`KeyFrameCulling`): remove keyframes whose points are well covered by others.

Jobs 4, 5 and 6 only run if no other keyframe is waiting in the queue, and the bundle adjustment is cut short when one arrives. When the tracker wants a keyframe and the mapper is busy, it asks for the bundle adjustment to be interrupted, and (for stereo) inserts the keyframe only if fewer than 3 are waiting. In short, **tracking must never be slowed down by mapping**. The keyframe is then passed on to loop closing (post 10).

The six jobs change the map in four ways: they add points (3), remove points (2 and 4), move points and keyframes (5), and remove keyframes (6). Our Python mapper runs them one after the other for each keyframe, and the "mapper is idle" case is the only one it knows.

## 2. The Mapper We Run in Python

For these posts we wrote a small local mapper in Python, so that every stage can be run, measured and ablated on real frames. It follows `LocalMapping.cc` and `Optimizer::LocalBundleAdjustment` stage by stage, with the same thresholds, and it uses the ORB features and stereo depth cached for post 07 (every second frame of V1_01_easy, 10 frames per second). Unless a number says otherwise, it comes from a run of 1,420 frames (142 s, 58 m) that starts at frame 11, the first frame with a ground-truth pose; the sequence is 145 s long.

It is not ORB-SLAM2. What it keeps and what it changes:

* **One thread.** Tracking and mapping take turns, and the mapper is always idle when a keyframe is wanted, so no keyframe is ever skipped or waits.
* **No bag of words in the matching.** The original compares only the descriptors that sit under the same vocabulary node ([post 07d](../post07d-bag-of-words-direct-index-and-limits/)). We compare all the descriptors that pass the geometric test.
* **A short tracker.** Constant-velocity guess, matching of the last frame's points, then of the local map (the keyframes that see the matched points and their best neighbours), with the original's windows and ratio test, and motion-only bundle adjustment ([post 06b](../post06b-tracking-pose-optimization/)) twice. No orientation check in the matching, no relocalization, no loop closing.
* **Our own optimizer.** Levenberg-Marquardt with the Schur complement written in numpy (post 08e), where the original uses g2o.

The simplest check of the mapper is the run without any local mapping: 1,420 frames, the keyframes of [post 06c](../post06c-tracking-ground-truth-and-keyframes/) and their stereo points, nothing else. Over 5 start frames (11 to 15) its ATE over the 58 m is between 46 and 301 mm (median 76 mm), where our C++ tracker has 39.0 mm on the full sequence. So our Python tracker is a shorter and less stable version of the real one, and the numbers of post 08f must be read with that in mind: part of what local mapping gains here is a repair of this tracker.

## 3. Processing the Keyframe

The keyframe arrives with two kinds of points: the ones the tracker **matched** in the map, and the ones it **created** from the stereo depth of unmatched keypoints. `ProcessNewKeyFrame` does the following.

* **Observations.** For every matched point, the point records that this keyframe sees it at keypoint \(i\). A point is a list of such observations, and this list is what every later stage uses.
* **Descriptor, normal and range.** Each point keeps one descriptor, the one among its observations with the least median Hamming distance to the others. It keeps a *normal*, the mean direction from which it was seen, and a distance range \([d_{min}, d_{max}]\) computed from the distance to the first keyframe and the pyramid level of the keypoint there. Later searches use them to skip points seen from a very different side or distance.
* **The covisibility graph.** The keyframe is linked to every keyframe that shares at least **15** map points with it, with the number of shared points as the weight (or to the best one, if none reaches 15). "Best covisible neighbours" means the highest weights. The graph tells every later stage who is close in the map, without looking at positions.

The points created by the tracker go into a list of **recent** points, which is what the next job inspects.

## 4. Culling Recent Map Points

Stereo creates a point for every keypoint with a depth, and many are bad: a stereo match with a wrong disparity, a keypoint that is not detected again in the next frame, a point on a moving edge. If they stay, every search and every bundle adjustment carries them. So each recent point has to prove itself in the first keyframes.

Two counters decide. Every frame in which the point would be in view (projected inside the image, within its distance range, seen from less than 60 degrees from its normal) counts as **visible**, and every frame in which tracking matched it and kept it as an inlier counts as **found**. The rules:

{{< code file="slam/post08/mapper.py" region="cull_points" title="MapPointCulling" >}}

The **found ratio** is found over visible, and the point is thrown away below 0.25. The second rule counts **observations**, and here a stereo twist hides in `MapPoint::AddObservation`: an observation from a keypoint with a stereo depth counts **2**, not 1. For stereo the limit is 3, so a point that two stereo keyframes see (count 4) passes, one keyframe alone (count 2) does not. A monocular system with the limit 2 would need three keyframes.

In the run with all stages, 45,962 points entered the recent list (37,578 from the stereo depth of keyframes and 8,384 by the triangulation of posts 08b and 08c). The found-ratio rule culled 13,811, the observation rule 16,171, and fusion (post 08d) merged 8,195 as duplicates. About 7,800 stayed: the map has 7,756 points at the end. Two out of three young points are culled.

## 5. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/mapping/local_mapping.cpp and src/mapping/culling.cpp. -->

`processKeyFrame` in `src/mapping/local_mapping.cpp` is the six jobs as one function over a shared map. Each stage has its own switch, which is how the ablation of post 08f is done in C++ too:

{{< code file="slam/post08/cpp/local_mapping_excerpt.cpp" region="stages" title="The six stages of processKeyFrame (local_mapping.cpp)" >}}

The rules of the recent-point culling are the same as in the original:

{{< code file="slam/post08/cpp/culling_excerpt.cpp" region="points" title="The recent-point rules (culling.cpp)" >}}

One small difference we found by reading the two, not measured: our candidates are the points younger than 3 keyframes, while the original applies the two tests once more at age 3, before it takes the point off its list.

## 6. Common Bugs

* **Counting a stereo observation as one.** The culling then removes a stereo point after the second keyframe that sees it, or keeps a bad one a keyframe longer than the original does.
* **Counting a point as visible in frames that could not see it.** Without the view test (distance range, angle under 60 degrees) the found ratio comes out too low, and good points are culled.
* **Culling by age alone.** A point that is seen by many keyframes at age 2 is the best kind of point; the rules must test what the point has earned, not only how old it is.
* **Forgetting the covisibility update.** The next stage asks the graph for the neighbours of the new keyframe; if it was not updated, triangulation runs against the wrong keyframes.

## Key Takeaways

* A new keyframe triggers six jobs, in order: process, cull points, triangulate, fuse, local bundle adjustment, cull keyframes. Tracking never waits for them.
* The covisibility graph links keyframes that share 15 points or more. Every later stage asks it who the neighbours are.
* A recent point must be found in 25 % of its visible frames, and have more than 3 weighted observations (a stereo observation counts 2) two keyframes later, or it is culled.
* In our run, two out of three young points were culled (13,811 by the found ratio, 16,171 by the observation count, out of 45,962).

{{< quiz >}}
- q: 'Why does a stereo map point need fewer keyframes to survive the culling than a monocular one?'
  options:
    - 'Stereo points are more accurate, so the rule is relaxed.'
    - 'MapPoint::AddObservation counts an observation from a keypoint with a stereo depth twice, and the limit is 3 for stereo (2 for monocular): two stereo keyframes give 4.'
    - 'Stereo points are never culled.'
  answer: 1
  explain: 'A point seen by one stereo keyframe has a weighted count of 2 and is culled two keyframes later; by two stereo keyframes, 4 > 3, it stays.'
- q: 'A new keyframe arrives while local bundle adjustment of the previous one is still running. What does ORB-SLAM2 do?'
  options:
    - 'The keyframe waits until the bundle adjustment ends, so the tracker is blocked.'
    - 'InsertKeyFrame raises a flag that stops the bundle adjustment early, and the new keyframe is processed; the later jobs (fusion, bundle adjustment, keyframe culling) only run when no other keyframe is waiting.'
    - 'The keyframe is dropped.'
  answer: 1
  explain: 'Tracking must never wait for mapping. The queue and the abort flag are how the two threads stay independent.'
- q: 'When does the covisibility graph link two keyframes?'
  options:
    - 'When they share at least 15 map points (the weight of the link is the number of shared points), or, if none reaches 15, the one with the most.'
    - 'When they were created one after the other.'
    - 'When the camera centres are less than one metre apart.'
  answer: 0
  explain: 'The graph is built from what the keyframes see, not from where they are, so it finds the useful neighbours even when the camera has come back to a place.'
{{< /quiz >}}

**Previous:** [Post 07d: Bag of Words, the Direct Index and What It Cannot Do](../post07d-bag-of-words-direct-index-and-limits/)

**Next:** [Post 08b: Local Mapping, the Epipolar Search and the Parallax Rule](../post08b-local-mapping-epipolar-search-and-parallax/)
