---
title: "Post 08c: Local Mapping, Triangulation and Its Checks"
date: 2026-12-16T15:10:00+03:00
weight: 24
draft: true
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - local-mapping
  - triangulation
  - orb-slam2
  - python
  - cpp
---

[Post 08b](../post08b-local-mapping-epipolar-search-and-parallax/) found, for keypoints of the new keyframe that have no map point, matches in the neighbouring keyframes along the epipolar line, and decided when two rays make a wide enough angle. This post turns the matches into 3D points: the linear solve, three checks that reject bad points, and what came out of a real run of 1,420 frames of V1_01_easy. Then we read our C++ next to the original.

## What We Will Learn

* The linear triangulation (DLT) and the three checks: positive depth, reprojection error, scale consistency.
* What came out of the run: how many pairs, how many points, how many rejections of each kind.
* Where our C++ differs from `CreateNewMapPoints`.

---

## 1. Turning a Match into a Point

### Linear triangulation and three checks

With the matched pixels \((u_1, v_1)\) and \((u_2, v_2)\) in normalized coordinates \((x_1, y_1)\) and \((x_2, y_2)\), and the \(3 \times 4\) matrices \(P_i = [R_i \mid t_i]\) of the two keyframes, a world point \(\mathbf{X}\) (homogeneous) must satisfy four linear equations:

\[
x_1\,P_1^{(3)}\mathbf{X} - P_1^{(1)}\mathbf{X} = 0,\quad
y_1\,P_1^{(3)}\mathbf{X} - P_1^{(2)}\mathbf{X} = 0,\quad
x_2\,P_2^{(3)}\mathbf{X} - P_2^{(1)}\mathbf{X} = 0,\quad
y_2\,P_2^{(3)}\mathbf{X} - P_2^{(2)}\mathbf{X} = 0
\]

where \(P^{(k)}\) is row \(k\) of \(P\). The solution is the last right singular vector of the \(4 \times 4\) matrix of these rows (the **DLT**, direct linear transform). Then the point must pass three checks, in the order of `CreateNewMapPoints`:

1. **Positive depth** in both keyframes. The epipolar test and the linear solve do not forbid a point behind a camera.
2. **Reprojection error** in both keyframes, within the chi-square limit times \(\sigma^2\) of the level: 5.991 for a mono keypoint (2 degrees of freedom), 7.8 for a stereo one (3, with the right image).
3. **Scale consistency.** A keypoint detected at pyramid level \(k\) covers a patch \(1.2^k\) times bigger. So the ratio of the point's distances to the two cameras must match the ratio of the two keypoint scales, within a factor of \(1.5 \times 1.2\).

{{< code file="slam/post08/mapping_common.py" region="triangulate" title="Triangulation and the checks of CreateNewMapPoints" >}}

### What we got

Over the run, with all stages on:

```text
epipolar pairs found                               11,731
  rejected: keypoint already has a point            1,235
  rejected: behind a camera                           234
  rejected: no parallax                               320
  rejected: reprojection error                      1,024
  rejected: scale consistency                         534
new points                                          8,384
  from two rays                                     7,918
  from the stereo depth                               466
neighbours skipped (closer than 0.11 m)                86
```

Of the pairs that pass the epipolar test, 71 % become points. The biggest losses are the pairs whose keypoint already has a point (1,235) and the reprojection check (1,024), then the scale check (534). The parallax angle of the points that passed the geometry has a median of 6.3 degrees (5th to 95th percentile 1.3 to 31.0), well above the stereo pair's 2.4: most new points are triangulated from keyframes that are far apart, which is what the stereo depth cannot give. Only 466 points (6 %) fall back to the stereo depth.

## 2. In Our C++ Code

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/mapping/triangulation.cpp. -->

The triangulation is in `src/mapping/triangulation.cpp`: the neighbour loop with the baseline test, the epipolar test, the parallax rule and the checks.

{{< code file="slam/post08/cpp/triangulation_excerpt.cpp" region="neighbors" title="Neighbours and baseline (triangulation.cpp)" >}}

{{< code file="slam/post08/cpp/triangulation_excerpt.cpp" region="parallax" title="Two rays or a stereo depth (triangulation.cpp)" >}}

Reading the two codes side by side shows where ours differs from `LocalMapping.cc`:

* **The orientation filter.** Our `matchEpipolar` keeps only the pairs whose keypoint angle differences fall in the three fullest bins of a 30-bin histogram (`TriangulationParams::orientationBins`), as the matching of post 06a2 does. The original does not: `CreateNewMapPoints` builds its matcher with `checkOrientation = false`. Post 08f measures what the filter does in the Python mapper.
* **One-to-one.** The original has a `vbMatched2` array that would stop two keypoints of the new keyframe from taking the same keypoint of the neighbour, but nothing ever sets it, so two pairs can share a keypoint. Ours makes the matches one-to-one, the smaller distance wins.
* **Two stereo keypoints.** When both keypoints of a pair have a stereo depth, the original compares the ray angle only with the stereo angle of the first keyframe; ours takes the larger of the two stereo angles.
* **The epipole.** The original skips a mono pair when the distance to the epipole is below `100 * scaleFactor`; ours uses `(10 * scale)^2`, which is `100 * scale^2`, a larger zone at the coarse levels.
* **No bag of words yet.** Ours compares all the descriptors, as our Python does.

## 3. Common Bugs

* **No parallax test.** A pair with two almost parallel rays triangulates to a point at an arbitrary depth that satisfies the epipolar test and the reprojection test. Both views look right, and the point is far from the truth.
* **Triangulating a keypoint that has a map point.** The result is a duplicate, which fusion (post 08d) will then have to find.
* **An epipolar threshold in pixels.** It must grow with the pyramid level of the keypoint, since a keypoint at level 4 is located with an error of about \(1.2^4\) pixels.
* **Forgetting the positive-depth check.** The linear solve returns a point behind a camera for a bad match as readily as one in front of it.

## Key Takeaways

* A matched pair becomes a point by the DLT (the singular vector of four linear equations), if the rays make a wide enough angle; else the stereo depth is used.
* Three checks reject bad points: positive depth, reprojection error within the chi-square limit, and scale consistency between the two pyramid levels.
* In our run 71 % of the epipolar pairs became points, and 94 % of the new points came from two rays; the biggest losses were pairs whose keypoint already had a point (1,235) and the reprojection check (1,024).
* The original does not use the orientation check or the ratio test in this search; our C++ adds the first, and makes the matches one-to-one.

{{< quiz >}}
- q: 'A new point reprojects well in both keyframes and is in front of both cameras, but it is rejected. Which check can still reject it?'
  options:
    - 'The scale consistency: the ratio of the distances to the two cameras must match the ratio of the pyramid scales of the two keypoints.'
    - 'The bag of words: the two keypoints must be in the same word.'
    - 'The Hamming distance of the pair is checked a second time.'
  answer: 0
  explain: 'A keypoint of level 4 sees a patch 2.07 times larger than one of level 0, so the point must be about that much farther from the camera of the level-0 keypoint (within 1.5 x 1.2). It catches wrong matches that happen to lie on the epipolar line.'
- q: 'How is a 3D point obtained from two matched keypoints by the DLT?'
  options:
    - 'Each keypoint gives two linear equations in the homogeneous point; the solution is the last right singular vector of the 4 x 4 matrix of the four rows.'
    - 'By averaging the two stereo depths.'
    - 'By minimizing the Hamming distance.'
  answer: 0
  explain: 'x * P3 - P1 and y * P3 - P2 for each view give four equations; the singular vector with the smallest singular value is the least-squares answer.'
- q: 'Our C++ differs from the original in the triangulation search. Which statement is true?'
  options:
    - 'Ours applies an orientation filter and makes the matches one-to-one; the original does neither (its matcher is built with checkOrientation = false, and vbMatched2 is never set).'
    - 'The original applies an orientation filter; ours does not.'
    - 'Both use the bag of words.'
  answer: 0
  explain: 'Both differences were found by reading LocalMapping.cc next to our code; post 08f measures the effect of the filter in the Python mapper.'
{{< /quiz >}}

**Previous:** [Post 08b: Local Mapping, the Epipolar Search and the Parallax Rule](../post08b-local-mapping-epipolar-search-and-parallax/)

**Next:** [Post 08d: Local Mapping, Fusion and Local Bundle Adjustment](../post08d-local-mapping-fusion-and-local-bundle-adjustment/)
