---
title: "Post 06a: Tracking, the Motion Model and Search by Projection"
date: 2026-12-16T13:00:00+03:00
weight: 15
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - tracking
  - pose-estimation
  - orb-slam2
  - python
  - cpp
---

In [post 05b](../post05b-stereo-depth/) every frame got about 650 to 740 keypoints with a depth. With the pinhole model of [post 01a](../post01a-the-pinhole-camera/), a pixel plus a depth is a 3D point in the camera frame. Now we use these points to answer the question that ORB-SLAM2 asks on every frame: **where is the camera now?** This is **tracking**.

The idea is simple. The points of the last frame are still out there in the room. If we knew the pose of the new camera, we could project them into the new image (post 01b), and each one would land on its own keypoint. We do not know the pose, so we turn the problem around: we look for the pose that makes the points land on their keypoints.

Tracking does this in three steps:

1. **Guess** the new pose from the motion so far.
2. **Match**: project the points with the guess, and look for each point's keypoint near where it lands.
3. **Refine** the pose, so that the points land exactly on their matched keypoints.

This post covers steps 1 and 2. [Post 06b](../post06b-tracking-pose-optimization/) covers step 3, and [post 06c](../post06c-tracking-ground-truth-and-keyframes/) measures the whole tracker against the ground truth and shows what ORB-SLAM2 adds on top: keyframes and a local map.

As before, we write the idea in Python and test it on real EuRoC frames. We follow **one tracking step** from start to end: from the frame of posts 04 and 05 (V1_02_medium, timestamp 1403715563912143104) to the next frame, 50 ms later. Every number comes from running the scripts.

## What We Will Learn

* How a pose is written, and how the **constant-velocity motion model** guesses the next one.
* How **search by projection** uses the guess to match each 3D point inside a small window, and why each of its checks is there.
* Real numbers for one step: with the guess, the points land 1.3 px from their keypoints (median), against 20 px without it. One point, followed through, finds its keypoint at 5 bits among 9 candidates. The step ends with 369 matches.

---

## 1. The Problem

We have two frames: the **last** frame \(k-1\) and the **current** frame \(k\). From the last frame we know a list of 3D points \(P_i\). We want the pose of frame \(k\): the rotation and translation that make every \(P_i\) project onto its keypoint in frame \(k\).

Two things make this hard:

* **We do not know which keypoint is which.** The new frame has 1200 keypoints. Comparing every 3D point with every keypoint is slow, and it invites mistakes: the corner of one window looks like the corner of the next window.
* **Some matches will be wrong anyway.** A single bad match, pulled into a least-squares fit, can move the pose by a lot.

The answer to the first is a good **guess** of the pose (this post). With a guess, each point is compared with only a few keypoints. The answer to the second is a **robust** optimizer ([post 06b](../post06b-tracking-pose-optimization/)).

## 2. Writing Down a Pose

From [post 01d](../post01d-poses-se3-and-small-updates/): a pose is a rotation \(R\) and a translation \(t\), packed into one \(4 \times 4\) matrix \(T\). We use \(T_{cw}\), read "world to camera". It takes a point from the world frame into the camera frame:

\[
P_c = R\,P_w + t .
\]

Then the pinhole model of post 01a turns \(P_c = (X, Y, Z)\) into a pixel: \(u = f_x X / Z + c_x\) and \(v = f_y Y / Z + c_y\).

In our Python demo there is no world map yet, so we let the **last camera be the world**. Its pose is then the identity, and the pose of the current camera is simply the motion from the last camera to the current one. That keeps the numbers small and easy to read.

## 3. Step 1: Guess the Pose with Constant Velocity

Think of a car on a highway. If it drove 30 m in the last second, the best guess for the next second is about 30 m more, in the same direction. It will not be exactly right, but it will be close.

A camera on a drone works the same way. It cannot jump: between two frames, 50 ms apart, its motion changes only a little. So if it moved by \(V\) between frames \(k-2\) and \(k-1\), we guess that it moves by the same \(V\) between \(k-1\) and \(k\). With world-to-camera poses:

\[
V = T_{cw}(k-1)\, T_{cw}(k-2)^{-1}, \qquad
\hat T_{cw}(k) = V\, T_{cw}(k-1).
\]

{{< sidenote >}}Read \(V\) from right to left. \(T_{cw}(k-2)^{-1}\) takes a point from camera \(k-2\) back to the world, and \(T_{cw}(k-1)\) takes it into camera \(k-1\). So \(V\) takes points from camera \(k-2\) to camera \(k-1\): it is the motion of one frame. Multiplying \(T_{cw}(k-1)\) by \(V\) once more moves the camera one more frame along.{{< /sidenote >}}

\(V\) is called the **velocity**, but it is not a speed. \(V\) is the camera motion as a transform between camera frames: a rotation and a translation, per frame. The hat on \(\hat T\) marks a guess. Our C++ code has exactly these two lines, in `tracking/motion_model.hpp` (section 6). With the last camera as the world, \(T_{cw}(k-1)\) is the identity, so the guess is \(V\) itself: the last step, applied again.

How good is the guess? On our step the drone is turning fast: the true motion is 55.8 mm and 2.74 degrees in 50 ms. If we assumed that the camera did not move, the pose would be off by exactly that. The constant-velocity guess is off by only **3.0 mm and 0.35 degrees**.

This is only a *guess*: the optimizer of post 06b will correct it. It only has to be good enough that the points land close to their keypoints, so that a small search window is enough.

## 4. Where Do the Points Land?

Let us see what the guess buys. We project every 3D point of the last frame twice, once with "the camera did not move" and once with the guess, and measure how far each one lands from its keypoint. (As the true keypoints we use the 343 matches that the optimizer of post 06b keeps in the end.)

<img src="/images/slam/post06/prediction_offsets.png" alt="Two overlapping histograms of the distance between a projected point and its keypoint, in pixels of the point's pyramid level, from 0 to 48. Blue, for the motion model guess: a narrow peak between 0 and 3 pixels, all below 7. Grey, for the last pose: spread flat from about 7 to 46 pixels. Dashed red lines mark the 7 px and 28 px windows" class="center">

*For each of the 343 final matches: the distance from where the point lands to its keypoint. Blue: projected with the constant-velocity guess. Grey: projected with the last pose, as if the camera had not moved.*

With the guess, the points land **1.3 px** from their keypoints (median), and all of them within 7 px. Without it, they land 20 px away (median). Only 1 % are within 7 px, and even a window of 28 px catches only 78 %. On this fast-turning step, the motion model is what makes a small window possible.

Why "pixels of the point's level"? A keypoint found on pyramid level \(\ell\) was detected in an image \(1.2^{\ell}\) times smaller ([post 04a](../post04a-orb-keypoints/)), so its position is only known to about \(1.2^{\ell}\) pixels of the full image. The distance in the plot is the larger of \(|\Delta u|\) and \(|\Delta v|\), divided by \(1.2^{\ell}\). That is also how the search window is sized, as we see next.

## 5. Step 2: Search by Projection

Now the matching. Recall the cinema of [post 05a](../post05a-stereo-row-search/): to find a friend, you walk along their row and check the faces you pass. This time we even have a seat number. The guess tells us roughly where each point should be, so we only check the faces next to that seat.

For each 3D point of the last frame, project it with the guess to \((\hat u, \hat v)\). (A point that lands behind the camera, \(Z \le 0\), is skipped.) Then a keypoint of the current frame must pass these checks:

1. **The window.** The window is a square of half side \(7 \times 1.2^{\ell}\) pixels, where \(\ell\) is the level of the point's keypoint in the last frame. A keypoint from a coarse level has a less precise position, so it gets a larger window.
2. **The level.** Only keypoints from levels \(\ell - 1\) to \(\ell + 1\) are candidates. In 50 ms the camera moves only a few centimetres closer or further, so the point keeps about the same size in the image, and so about the same pyramid level.{{< sidenote >}}With stereo, ORB-SLAM2 changes this when the camera clearly moves along its axis, by more than one baseline since the last frame (`bForward` and `bBackward` in `ORBmatcher.cc`). Moving forward, the point grows, so it searches levels \(\ge \ell\); moving backward, levels \(\le \ell\).{{< /sidenote >}}
3. **The right image.** If the candidate has a stereo match, its right-image position must agree too: \(\hat u - bf / Z\) must be close to its \(u_R\) (within the window radius). This test uses the stereo information of [post 05b](../post05b-stereo-depth/) as a second, free check.{{< sidenote >}}This is \(d = bf / Z\) from [post 03b](../post03b-depth-from-disparity/), rearranged: the point at depth \(Z\) appears \(bf / Z\) pixels further left in the right image, so \(u_R = u - bf / Z\).{{< /sidenote >}}
4. **The descriptor.** The candidate with the smallest Hamming distance wins, if it is at most 100 bits.
5. **One keypoint, one point.** A keypoint claimed by two points keeps only the closer one (the smaller Hamming distance). (ORB-SLAM2 does not compare the distances: the first map point to claim a keypoint keeps it, and a temporary point made from the last frame's stereo depth is simply overwritten by a later one. Our code keeps the closer one, so no observation counts twice.)
6. **Orientation check.** The angle difference between the point's keypoint and its match is put into a 30-bin histogram, and the matches in the three fullest bins are kept; the 2nd and 3rd only if they hold at least 10 % of the fullest. Our Python skips that 10 % rule.{{< sidenote >}}In ORB-SLAM2's frame-to-frame `SearchByProjection`, the bin is `round(rot * factor)` with `factor = 1.0f/HISTO_LENGTH`, and the angle is in degrees. So its bins are in practice 30 degrees wide, not 12.{{< /sidenote >}} We look at this one in the next subsection.

{{< code file="slam/post06/track_common.py" region="project" title="Search by projection" >}}

### One point, followed through

To see the checks at work, we follow one point. We pick a point on level 2 that has many keypoints near it, so the search has real work to do. It is the corner of a dark frame on the wall, 3.35 m from the camera.

<img src="/images/slam/post06/search_window.png" alt="Left: a 40 by 40 pixel crop of the last frame with one keypoint circled in orange, at the corner where a dark vertical bar meets a bright area. Right: a crop of the current frame around the predicted position. A yellow square of half side 10.1 pixels is centred on an orange plus. White crosses mark keypoints outside the square, grey circles keypoints on the wrong level, blue dots the nine candidates, connected to labels of 96, 168, 133, 105, 104, 94, 182, 5 and 42 bits; the 5-bit candidate is green and sits next to the orange plus. A purple plus, the projection with the last pose, is about 26 pixels to the left, outside the square" class="center">

*Left: the point's keypoint in the last frame. Right: the search in the current frame. The guess (orange +) lands 1.5 px from the keypoint that wins. 19 keypoints fall inside the window of half side \(7 \times 1.2^2 = 10.1\) px, 9 of them on levels 1 to 3, and all 9 agree in the right image. The winner is at **5 bits**; the next best is at 42. The purple + is where the point would land if we assumed the camera had not moved: 27 px away, far outside the window.*

<small>Images: EuRoC MAV dataset, sequence V1_02_medium, cam0, timestamps 1403715563912143104 and 1403715563962142976. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified and cropped; keypoints, projections and the search window drawn.</small>

```bash
python3 track_figures.py $EUROC/V1_02_medium/mav0 1403715563912143104 $EUROC/EuRoC.yaml .
```

```text
running example: keypoint 572 of the last frame, level 2, P = (-0.844, -0.256, 3.347) m
search: projection (283.7, 219.3), window half side 7 x 1.2^2 = 10.1 px; 19 keypoints in the window, 9 on levels 1 to 3, 9 agree in the right image; Hamming [5, 42, 94, 96, 104, 105, 133, 168, 182], winner 5 bits
  with the last pose the projection would be at (257.8, 218.9), 27.4 px from the match; with the guess 1.5 px
```

Not every point is found again. The keypoint we followed through post 05 gets no match in this step: its best candidate is 68 bits away, and that keypoint goes to another point whose descriptor is closer (40 bits). Tracking does not need every point, only enough of them.

### The orientation check

Every ORB keypoint has an angle ([post 04b](../post04b-orb-descriptors/)). If the camera rolls by 10 degrees between two frames, the angle of every correct match changes by about 10 degrees, all together. A wrong match has no reason to follow the others: its angle difference is random. So we put the angle differences of all matches into a histogram, and keep the matches in the three fullest bins.

<img src="/images/slam/post06/orientation_hist.png" alt="Bar chart of the number of matches per angle difference, 30 bins of 12 degrees from minus 180 to 180, on a logarithmic axis. Three green bars at minus 12, 0 and plus 12 degrees hold 28, 305 and 36 matches. Red bars nearby hold 1, 6 and 9 matches, and two more red bars at about 48 and 96 degrees hold one match each" class="center">

*The angle difference of the 387 matches of our step, before the check. The three fullest bins (green) are around 0 degrees: the camera hardly rolled. The 18 matches elsewhere (red) are dropped.*

The step keeps 369 of 387 matches. They come from 653 3D points in the last frame (the 653 keypoints with a depth of post 05b). The other points found no candidate under 100 bits in their window, lost their keypoint to a closer point, or failed the orientation check.

### Too few matches

If fewer than 20 matches are found, the search is repeated with a window twice as large. Our step found 369, far more than needed.

## 6. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/tracking/motion_model.hpp, src/optim/pose_optimizer.hpp, src/optim/pose_residual.hpp and src/tracking/tracker.hpp. -->

The motion model is two lines:

```cpp
// tracking/motion_model.hpp
inline Sophus::SE3d computeVelocity(const Sophus::SE3d& tcwNewer, const Sophus::SE3d& tcwOlder) {
  return tcwNewer * tcwOlder.inverse();
}
inline Sophus::SE3d predictPose(const Sophus::SE3d& velocity, const Sophus::SE3d& tcwLast) {
  return velocity * tcwLast;
}
```

The search by projection is `searchByProjection` in `features/projection_matching.cpp`. The tracker calls it with the guess, and then hands the matches to the pose optimizer of [post 06b](../post06b-tracking-pose-optimization/).

## 7. Common Bugs

* **Pose direction.** The velocity \(V = T_k T_{k-1}^{-1}\) is for world-to-camera poses. With camera-to-world poses, the formula is the other way round.
* **A stale velocity.** The velocity only describes the motion between two frames that were both tracked. If a frame was lost, the old velocity says nothing about the next one. Our C++ tracker forgets it, and searches around the last pose with a window four times wider instead ([post 06c](../post06c-tracking-ground-truth-and-keyframes/)).
* **The window in the wrong units.** The half side \(7 \times 1.2^{\ell}\) is in full-image pixels, with \(\ell\) the level of the point's keypoint in the *last* frame. Without the level factor, the coarse keypoints, whose positions are the least precise, get a window that is too small for them, and their correct matches are missed.

## Key Takeaways

* Tracking finds the pose of each new frame from the 3D points of the last one, in three steps: guess, match, refine.
* The constant-velocity model guesses the next pose by repeating the last motion. On our fast-turning step it is off by 3.0 mm and 0.35 degrees, where "the camera did not move" is off by 55.8 mm and 2.74 degrees. It lands the points 1.3 px from their keypoints (median), against 20 px.
* Search by projection compares each point only with the keypoints in a small window (7 px times the level scale), on nearby levels, that agree in the right image. The smallest Hamming distance wins if it is at most 100 bits, each keypoint goes to one point, and an orientation histogram drops the matches that rotated differently. Our step ends with 369 matches.
* [Post 06b](../post06b-tracking-pose-optimization/) turns these matches into a precise pose.

{{< quiz >}}
- q: 'The camera moved by V between frames k-2 and k-1. Why is it a good guess that it moves by V again?'
  options:
    - 'Because a camera always moves at constant speed.'
    - 'Because at 20 frames per second a real camera changes its motion only a little between frames. It is only a guess: the points are then matched in a small window and the optimizer corrects the pose.'
    - 'Because the optimizer needs exactly the right pose to start.'
  answer: 1
  explain: 'The model only has to land the projected points close to their keypoints, so that a small window is enough. The optimizer fixes the rest. On our step, with the guess the points land 1.3 px from their keypoints (median), all within 7 px. Without it they land 20 px away, and even a 28 px window catches only 78 % of them. (Post 06c shows that a 4 times wider window can still find the pose, at a higher cost.)'
- q: 'A point''s keypoint in the last frame is on pyramid level 3. Why does its search window have a half side of 7 × 1.2³ ≈ 12 px, instead of 7 px?'
  options:
    - 'Because coarse levels have more keypoints.'
    - 'Because the keypoint was found in an image 1.2³ times smaller, so its position in the full image is less precise by that factor.'
    - 'Because points on level 3 are always far away.'
  answer: 1
  explain: 'One pixel on level 3 is 1.2³ ≈ 1.7 pixels of the full image. The window grows with the uncertainty of the position.'
- q: 'In one step, most matches have an angle difference near 0 degrees, but one has 96 degrees. What does the orientation check do with it, and why?'
  options:
    - 'It keeps it, because a large angle means a strong corner.'
    - 'It drops it: the camera rotates all correct matches together, so a match that rotated very differently from the rest is probably wrong.'
    - 'It rotates the descriptor by 96 degrees and compares again.'
  answer: 1
  explain: 'On our step the three fullest bins are around 0 degrees and hold 369 of the 387 matches; the 18 others are dropped.'
{{< /quiz >}}

**Previous:** [Post 05b: Stereo Matching, the Median Test and Depth](../post05b-stereo-depth/)

**Next:** [Post 06b: Tracking, Motion-Only Bundle Adjustment and Outliers](../post06b-tracking-pose-optimization/)
