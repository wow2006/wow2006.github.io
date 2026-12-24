---
title: "Post 06c: Tracking Against Ground Truth, Keyframes and the Local Map"
date: 2026-12-16T14:05:00+03:00
weight: 17
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - tracking
  - optimization
  - pose-estimation
  - orb-slam2
  - python
  - cpp
---

In [post 06a](../post06a-tracking-motion-model-and-search/) we **guessed** the pose of a new frame with the constant-velocity model, and in [post 06a2](../post06a2-tracking-search-by-projection/) we **matched** the 3D points of the last frame by projection. In [post 06b](../post06b-tracking-pose-optimization/) we **refined** that pose with motion-only bundle adjustment: Gauss-Newton on the 6 numbers of the pose, the Huber kernel and four rounds of chi-square tests. On our one step, the refined pose is 6.0 mm and 0.077 degrees from the ground truth, within the ground truth's own uncertainty, so one step cannot tell us how good the tracker is.

This post runs the whole tracker over 60 steps and compares it with the ground truth, and we see why ORB-SLAM2 needs more than the last frame: keyframes and a local map.

## What We Will Learn

* Real numbers against ground truth: a median error of 4.2 mm per 35 mm step, what the robust optimizer and the motion model buy, and why frame-to-frame tracking drifts.
* What ORB-SLAM2 keeps instead of the last frame: a **local map** of points that live for many frames, and **keyframes**, chosen by a rule we write down for stereo.
* How our C++ tracker is organised, and what keyframes and the local map do to its error on a whole sequence.

---

## 1. Measuring It Against Ground Truth

We track 60 steps of V1_02_medium (61 consecutive frames, starting at the frame of the previous posts). Each frame is rectified and goes through the extractor and the stereo matcher of posts 04 and 05, with a median of **738 keypoints with depth** per frame. The 3D points of frame \(k\) are the "map" for frame \(k+1\); we chain the steps.

To judge a step, we compare it with the true relative motion between the two frames, from the ground truth. As in [post 00b](../post00b-orb-slam2-tour-euroc-and-error/), the camera pose needs `T_BS`; and our camera is the *rectified* one, which is the raw camera turned by `LEFT.R`, so the true step must be turned the same way:

{{< code file="slam/post06/track_demo.py" region="gt" title="Ground-truth pose of the rectified camera" >}}

We run three variants on the same 61 frames. The very first step has no velocity yet, so all three start it from the last pose with a window four times wider (28 px):

{{< code file="slam/post06/track_demo.py" region="variants" title="Three variants" >}}

```text
61 frames, features and stereo depth: 130 s
left keypoints with a depth per frame: median 738

per-step error against ground truth (translation mm / rotation deg), true step length: median 35 mm
  A  motion model + robust BA              translation median   4.2 mm, 95th pct    7.9 mm; rotation median 0.064 deg, 95th pct 0.136 deg
  B  no motion model (28 px window)        translation median   4.1 mm, 95th pct    8.7 mm; rotation median 0.066 deg, 95th pct 0.142 deg
  C  motion model, no outlier rejection    translation median   5.3 mm, 95th pct   10.4 mm; rotation median 0.082 deg, 95th pct 0.198 deg

variant A: matches per frame median 466, inliers median 418 (90 % of the matches)
A  motion model + robust BA              chained over 60 steps, ATE rmse 38.9 mm (path length 2292 mm)
C  motion model, no outlier rejection    chained over 60 steps, ATE rmse 39.2 mm (path length 2292 mm)
```

<img src="/images/slam/post06/step_errors.png" alt="Two line plots over 60 tracking steps on a logarithmic axis. Left: translation error per step in millimetres, between about 1 and 13. Right: rotation error in degrees, between about 0.01 and 0.2. Three lines, for the variants A, B and C, are close together, with variant C slightly higher on average" class="center">

*Per-step error against ground truth. The three variants are close.*

What we read from it, honestly:

* **A step is accurate to 4.2 mm at the median, for a 35 mm step** (0.064 degrees in rotation). Of the 466 matches per frame, 418 (90 %) are inliers.
* **The outlier rejection helps, a little.** Without it, the median goes from 4.2 to 5.3 mm and the 95th percentile from 7.9 to 10.4 mm. The robust optimizer is a cheap insurance; on this easy stretch, the gain is not dramatic.
* **The motion model does not improve the accuracy here.** B reaches the same 4.1 mm median: after the wide window finds the matches, the optimizer converges to the same pose. What the motion model buys is a **narrow window** (7 px against 28 px, which is 16 times fewer pixels to search), so fewer candidates to compare and fewer chances to pick a wrong one. At this speed, 35 mm per step, a 28 px window is still enough. A faster motion needs the model.
* **Chained, the error grows.** Over 60 steps (2.29 m), the trajectory is off by 38.9 mm (RMSE after aligning with the ground truth), 1.7 % of the path, even though each step is accurate. Errors of the steps add up: this is the **drift** of [post 00a2](../post00a2-drift-and-loop-closure/). A single step with a few millimetres of error, repeated, becomes centimetres.

{{< sidenote >}}This is a single 3-second stretch of one sequence, run in Python. The numbers show the size of the effects, not a benchmark. We did not separate how much of the 4 mm per step comes from the ground truth and its timing against the camera, so the true tracking error may be smaller.{{< /sidenote >}}

## 2. Why Not Just Keep Chaining? Keyframes and the Local Map

In our Python demo, the "map" is only the last frame: every point is used for one step and then thrown away. Points that are visible for 100 frames are re-created from stereo depth every time, with a new depth error each time. That is why the error adds up.

ORB-SLAM2 keeps a **map**: 3D points that live for many frames, and **keyframes**, a subset of frames that anchor them. Tracking then has a second stage after the motion-model step:

1. **Local map.** Collect the keyframes that see the points matched in the current frame (and their best covisible neighbours: keyframes that see many of the same points), and all their map points that could be visible from the current pose (in front of the camera, at a distance within the point's valid range).
2. **Match them** by projection into the frame (a ratio test of 0.8), and run the pose optimization again with *all* matches. A point seen in many frames has a better position than a point computed from one frame, so the pose is more accurate and drifts more slowly.

A frame becomes a **keyframe** when it adds enough information. For stereo, our rule (from ORB-SLAM2) is:

\[
\bigl(\text{inliers} < 0.75 \cdot \text{reference matches}\;\;\text{OR}\;\;
(\text{tracked close} < 100 \;\text{AND}\; \text{untracked close} > 70)\bigr)
\;\text{AND}\; \text{inliers} > 15.
\]

"Close" means a depth below 35 baselines, 3.853 m (post 03b). In words, the frame is a keyframe in two cases:

* it sees much less of the reference keyframe than before: the camera has moved away from the part of the map it tracks;{{< sidenote >}}ORB-SLAM2 uses a ratio of 0.4 instead of 0.75 while the map has fewer than 2 keyframes. Our code always uses 0.75.{{< /sidenote >}} or
* it tracks few close points, but many more could be added.

And never when the pose is too weak (15 inliers or fewer) to anchor new points. At that moment, the new keyframe also creates new map points from the stereo depth of its untracked keypoints: all the close ones, and the nearest far ones until it has at least 100.{{< sidenote >}}Our code counts only the new points toward the 100. ORB-SLAM2 counts the tracked and the new points together, nearest first, and stops at the first far point once the count is past 100. So it adds fewer points when many are already tracked.{{< /sidenote >}}

## 3. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). This section describes src/tracking/motion_model.hpp and src/tracking/tracker.hpp. -->

The tracker is a state machine, `notInitialized -> ok <-> lost`. In the state `ok`, per frame, it does what we described: predict, search the points of the last frame, refine; if that fails, retry around the last pose with a window four times wider (ORB-SLAM2 instead matches the frame against its reference keyframe with bag of words, `TrackReferenceKeyFrame`, which needs post 07 (coming soon); our wider window is a stand-in for it); then track the local map, optimize again, and decide on a keyframe. After 10 lost frames in a row, it drops the map and initializes again. (This window four times wider is not the window twice as large of [post 06a2](../post06a2-tracking-search-by-projection/): that one repeats the search once, with the same guess, when it finds fewer than 20 matches; this one drops the guess and retries around the last pose when tracking has failed or is lost.)

The C++ repo records full runs of this tracker on V1_01_easy (single thread, 58.6 m of trajectory). The first, frame-to-frame version gave an **ATE RMSE of 0.1361 m**, at about 44 ms per frame, of which `Tracker::track` took 1.1 ms and the rest is feature extraction and stereo matching. With keyframes and the local map (2912 of 2912 frames tracked, 67 keyframes): **0.0393 m**, at about 2.1 ms per frame in `Tracker::track`. Still no local mapping or loop closing. These figures come from the project notes, not from the Python code of this post, and they show what we expect: the local map cuts the drift, but does not remove it, which is what the next posts address.

## 4. Common Bugs

* **A rectified frame.** The pose we estimate is in the rectified camera frame. Compared with a ground truth, it must be turned by `LEFT.R`, or every step has a constant rotation error.

## Key Takeaways

* On a real EuRoC stretch, one step is accurate to 4.2 mm (median) for a 35 mm step. Outlier rejection improves it a bit, and the motion model mostly makes the search 16 times smaller. Chained over 60 steps, the position error is 38.9 mm: tracking from the last frame alone drifts.
* ORB-SLAM2 keeps keyframes and a local map of points that live for many frames, to track against a better map. The next posts (coming soon) add what a map needs: recognising places (post 07), refining the map (post 08), and closing the loop (post 10).

{{< quiz >}}
- q: 'Without the motion model (a 28 px window around the last pose), the median step error is 4.1 mm, the same as with it. What does the motion model buy, then?'
  options:
    - 'Nothing; it can be removed.'
    - 'A narrow window: 7 px instead of 28 px, 16 times fewer pixels to search, so fewer candidates and fewer chances to pick a wrong one. A faster motion than 35 mm per step needs it.'
    - 'A better final pose, because the optimizer starts closer.'
  answer: 1
  explain: 'Once the wide window has found the matches, the optimizer converges to the same pose. The gain is in the search, and it grows with the speed of the camera.'
- q: 'Each step is accurate to about 4 mm, but after 60 chained steps the trajectory is off by 38.9 mm. Why?'
  options:
    - 'The ground truth is wrong over long stretches.'
    - 'The errors of the steps add up (drift): every point is re-created from stereo depth each frame, with a new depth error, and nothing ties the steps together.'
    - 'The motion model stops working after a few steps.'
  answer: 1
  explain: 'This is why ORB-SLAM2 keeps map points that live for many frames and tracks against a local map: a point seen many times has a better position, so the pose drifts more slowly.'
- q: 'A frame tracks only 12 inliers, and the camera has moved far from the reference keyframe. Does it become a keyframe?'
  options:
    - 'Yes, because it sees much less of the reference keyframe.'
    - 'No: a keyframe needs more than 15 inliers, whatever else holds. A pose that weak cannot anchor new points.'
    - 'Yes, if it has more than 70 untracked close points.'
  answer: 1
  explain: 'The rule is (fewer than 0.75 of the reference matches OR few tracked and many untracked close points) AND more than 15 inliers. The last condition is required.'
{{< /quiz >}}

**Previous:** [Post 06b: Tracking, Motion-Only Bundle Adjustment and Outliers](../post06b-tracking-pose-optimization/)

**Next:** Post 07: Bag of Words (coming soon)
