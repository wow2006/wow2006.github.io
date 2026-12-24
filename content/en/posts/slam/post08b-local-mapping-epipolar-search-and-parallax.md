---
title: "Post 08b: Local Mapping, the Epipolar Search and the Parallax Rule"
date: 2026-12-16T15:00:00+03:00
weight: 23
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

[Post 08a](../post08a-local-mapping-new-keyframe-and-culling/) processed a new keyframe and culled the young points that did not prove themselves. The next job adds to the map. Stereo depth has two limits: it exists only where the stereo matcher worked, and it is good only for close points. But two keyframes that see the same point from two positions can give its depth by **triangulation**, whatever the stereo says. This post covers the first half: which keyframes are paired, how a keypoint is matched along the **epipolar line**, and when the two rays are good enough to use (the **parallax** rule), with the numbers of a real run of 1,420 frames of V1_01_easy. [Post 08c](../post08c-local-mapping-triangulation-and-checks/) does the linear solve, the checks and the C++.

## What We Will Learn

* Which keyframes are paired with the new one, and which keypoints take part.
* How the **epipolar search** finds a match for a keypoint along a line, with measured counts.
* When to triangulate from two rays and when to keep the stereo depth, with a measured plot of the **parallax**.

---

## 1. New Points by Triangulation: Which Pairs and Which Matches

A keyframe has many keypoints without a map point: far points (a keyframe takes stereo points up to 35 baselines, 3.85 m, and then only the nearest far ones until it has 100 points in all), and keypoints that the stereo matcher could not match.

### Which pairs

The keyframe of [post 08a](../post08a-local-mapping-new-keyframe-and-culling/) is matched with its **10 best covisible neighbours**, one after the other. A neighbour that is closer than the stereo baseline (0.11 m) is skipped, since two rays that close in space can only meet at a poorly determined point. And only keypoints that have *no map point yet*, in both keyframes, take part.

### The epipolar search

We know the two poses, so for a keypoint \(\mathbf{x}_1\) of the new keyframe we know the line it must lie on in the other image: the **epipolar line** \(\mathbf{l} = F\mathbf{x}_1\) of [post 03a](../post03a-stereo-rectification/), where \(F\) is built from the relative pose and the two camera matrices. A candidate must pass:

* a distance to the line below \(\sqrt{3.84}\,\sigma\) (3.84 is the chi-square limit at 95 % for one degree of freedom, \(\sigma\) is the scale of the pyramid level of the candidate);
* a Hamming distance of at most 50;
* for a pair where neither keypoint has a stereo depth, a position not too close to the **epipole**, the image of the other camera's centre, where the line says nothing about the depth.

The closest descriptor wins.

{{< code file="slam/post08/mapping_common.py" region="triangulation_search" title="The epipolar search of SearchForTriangulation" >}}

<img src="/images/slam/post08/epipolar_search.png" alt="Two grey images of the same room from two positions less than a metre apart: padded mats on the walls, a checkerboard and a play mat on the floor. Left: the keypoints of the new keyframe with no map point, as small white dots, and six of them marked with coloured stars. Right: the covisible keyframe with six coloured lines, one per star. Each line crosses the image, a few small circles of its colour sit along it, and one of them is a star: the match" class="center">

*One keyframe pair of V1_01_easy, 756 mm apart. Each coloured star on the left has an epipolar line on the right. The circles are the keypoints that lie near the line (6 to 15 per line), and the star is the one with the closest descriptor (Hamming distance 7 to 39).*

<small>Images: EuRoC MAV dataset, sequence V1_01_easy, cam0, timestamps 1403715352662142976 and 1403715351262142976. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified; keypoints and lines drawn.</small>

On this pair the search has 572 and 610 free keypoints to choose from and returns 48 pairs. Of them, 46 become new points (one is behind a camera, one reprojects badly), all from the two rays. The original calls this search with the orientation check **off** and without the ratio test (`ORBmatcher matcher(0.6, false)`, and `SearchForTriangulation` never reads the ratio); the epipolar line, the descriptor and the later checks do the filtering. [Post 08c](../post08c-local-mapping-triangulation-and-checks/) comes back to this.

### Two rays or a stereo depth

For a matched pair we need a 3D point. There are two ways to get it: intersect the two rays, or, if one keypoint has a stereo depth, use it. Intersecting two rays is only good if they make a wide enough angle. The depth error of a triangulation grows as the angle shrinks: at an angle \(\theta\), a pixel error \(\delta\) moves the intersection by about \(\delta\,z / (f\,\theta)\) along the ray, so a small \(\theta\) amplifies it. The stereo pair has its own angle, the one under which its 11 cm baseline is seen from the measured depth \(z\): \(\theta_{st} = 2\arctan(b/2z)\). The rule of the original:

* if the two rays make a larger angle than \(\theta_{st}\) (and at least 1.15 degrees if neither keypoint has a stereo depth, i.e. \(\cos\theta < 0.9998\)): **triangulate from the two rays**;
* else, if a keypoint has a stereo depth, **use it**;
* else, give up: no depth and no parallax.

To see why, we took the keypoints that have a stereo depth, matched them to the neighbours, triangulated them from two views, and compared with the stereo depth:

<img src="/images/slam/post08/parallax_error.png" alt="Scatter plot of the relative difference between the two-view depth and the stereo depth, in percent from 0 to 60, against the parallax between the two rays in degrees from 0 to 20. The points are widely scattered for parallax below 1 degree and cluster near the bottom above 3 degrees. A red line joins the median of each bin and falls from about 36 percent below half a degree to about 2 percent above 12 degrees. A blue band marks the stereo parallax of these points, between 1.7 and 4.6 degrees, and a dashed line marks 1.15 degrees" class="center">

*The depth of two-view triangulation against the stereo depth of the same keypoint, as a function of the parallax of the two rays. The stereo depth is itself noisy (a few percent at 3 m), so the plot shows how well the two agree, not an error against the truth.*

With the real matches of the run (56,662 pairs of a keypoint with a stereo depth below 3.85 m and its match in a neighbour), the two depths agree to a median of 2 % when the rays make 12 degrees or more, and to 3.9 % at 2 to 3 degrees. Under 1 degree the median difference is 14 % (0.5 to 1 degree) and 36 % (under 0.5 degrees), and the 90th percentile is far beyond: a pixel of error then moves the point by metres. The stereo pair itself makes a median of 2.4 degrees for these points (5th to 95th percentile 1.7 to 4.6). That is why the rule takes the stereo depth whenever the two keyframes see the point under a smaller angle than the stereo pair does, and why a pair without a stereo depth needs at least 1.15 degrees.

## Key Takeaways

* A new keyframe is paired with its 10 best covisible neighbours, skipping any closer than the stereo baseline (0.11 m); only keypoints without a map point take part.
* The epipolar search takes, for each keypoint, the closest descriptor (Hamming at most 50) among the keypoints near its line.
* Two rays that are nearly parallel give a depth that is wrong by tens of percent: the median difference from the stereo depth is 36 % under 0.5 degrees and 2 % above 12 degrees. The rule needs 1.15 degrees without a stereo depth, and more than the stereo pair's own angle with one.

{{< quiz >}}
- q: 'Why does CreateNewMapPoints skip a neighbour whose camera is closer than the stereo baseline (0.11 m)?'
  options:
    - 'The two rays are then almost parallel, so any point they give is poorly determined in depth.'
    - 'The epipolar line is undefined for such a pair.'
    - 'Their descriptors would be too different to match.'
  answer: 0
  explain: 'With a short baseline the parallax is tiny and a pixel of error moves the intersection by a very large amount.'
- q: 'A keypoint of the new keyframe has several keypoints of the neighbour near its epipolar line. Which one does the search choose?'
  options:
    - 'The one nearest to the line.'
    - 'The one with the closest descriptor (smallest Hamming distance, at most 50) among those within the chi-square distance of the line.'
    - 'All of them, and the best is picked after triangulation.'
  answer: 1
  explain: 'The line only limits the candidates (a distance below sqrt(3.84) sigma of the level); the descriptor decides.'
- q: 'Two keyframes see a point, and the rays make an angle of 0.5 degrees. Neither keypoint has a stereo depth. What does CreateNewMapPoints do?'
  options:
    - 'It triangulates anyway: the DLT always gives a point.'
    - 'It gives up on the pair: with no stereo depth it needs the rays to make at least 1.15 degrees (cos < 0.9998).'
    - 'It uses the average depth of the neighbours.'
  answer: 1
  explain: 'At 0.5 degrees a pixel of error moves the depth by a very large amount. The pair is counted as no parallax and dropped.'
{{< /quiz >}}

**Previous:** [Post 08a: Local Mapping, a New Keyframe and Culling Young Points](../post08a-local-mapping-new-keyframe-and-culling/)

**Next:** [Post 08c: Local Mapping, Triangulation and Its Checks](../post08c-local-mapping-triangulation-and-checks/)
