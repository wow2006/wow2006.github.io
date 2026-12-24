---
title: "Post 06a2: Tracking, Search by Projection"
date: 2026-12-16T13:05:00+03:00
weight: 27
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

In [post 06a](../post06a-tracking-motion-model-and-search/) we did step 1 of tracking: we **guessed** the pose of the new frame with the constant-velocity model. On our step, from the frame of posts 04 and 05 (V1_02_medium, timestamp 1403715563912143104) to the next frame, 50 ms later, the guess is off by 3.0 mm and 0.35 degrees, and it lands the 3D points of the last frame 1.3 px from their keypoints (median).

This post does step 2: **match** each point to a keypoint of the new frame, by searching a small window around where the guess makes it land. [Post 06b](../post06b-tracking-pose-optimization/) then refines the pose (step 3).

## What We Will Learn

* How **search by projection** uses the guess to match each 3D point inside a small window, and why each of its checks is there.
* Real numbers for one step: one point, followed through, finds its keypoint at 5 bits among 9 candidates. The step ends with 369 matches.

---

## 1. Step 2: Search by Projection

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

## 2. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/tracking/motion_model.hpp, src/optim/pose_optimizer.hpp, src/optim/pose_residual.hpp and src/tracking/tracker.hpp. -->

The search by projection is `searchByProjection` in `features/projection_matching.cpp`. The tracker calls it with the guess, and then hands the matches to the pose optimizer of [post 06b](../post06b-tracking-pose-optimization/).

## 3. Common Bugs

* **The window in the wrong units.** The half side \(7 \times 1.2^{\ell}\) is in full-image pixels, with \(\ell\) the level of the point's keypoint in the *last* frame. Without the level factor, the coarse keypoints, whose positions are the least precise, get a window that is too small for them, and their correct matches are missed.

## Key Takeaways

* Search by projection compares each point only with the keypoints in a small window (7 px times the level scale), on nearby levels, that agree in the right image. The smallest Hamming distance wins if it is at most 100 bits, each keypoint goes to one point, and an orientation histogram drops the matches that rotated differently. Our step ends with 369 matches.
* [Post 06b](../post06b-tracking-pose-optimization/) turns these matches into a precise pose.

{{< quiz >}}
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
- q: 'A candidate keypoint in the window also has a stereo match at \(u_R\). What extra check does search by projection make with it?'
  options:
    - 'That its descriptor is within 100 bits of the descriptor of its own right-image keypoint.'
    - 'That its depth equals the depth of the point''s keypoint in the last frame.'
    - 'That the predicted right-image position \(\hat u - bf / Z\) lies within the window radius of \(u_R\).'
  answer: 2
  explain: 'A point at depth \(Z\) appears \(bf / Z\) pixels further left in the right image. The stereo match of post 05b gives this second check for free; in the example, all 9 candidates on levels 1 to 3 pass it.'
{{< /quiz >}}

**Previous:** [Post 06a: Tracking and the Constant-Velocity Motion Model](../post06a-tracking-motion-model-and-search/)

**Next:** [Post 06b: Tracking, Motion-Only Bundle Adjustment and Outliers](../post06b-tracking-pose-optimization/)
