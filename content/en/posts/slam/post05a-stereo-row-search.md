---
title: "Post 05a: Stereo Matching, the Row Search and Sub-Pixel Disparity"
date: 2026-12-16T11:00:00+03:00
weight: 24
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - computer-vision
  - stereo
  - features
  - orb-slam2
  - python
  - cpp
---

We now have all the pieces. In [post 03a4](../post03a4-rectifying-a-real-pair/) we rectified the pair, so a point appears on the **same row** in both images. In [post 03b](../post03b-depth-from-disparity/) we saw that the horizontal shift between the two images, the disparity \(d = u_L - u_R\), gives the depth \(Z = bf / d\). In posts [04a](../post04a-orb-keypoints/), [04a2](../post04a2-orb-keypoints-quadtree/) and [04b](../post04b-orb-descriptors/) we found 1200 ORB keypoints per image, each with a 256-bit descriptor.

What is missing is the link between the two images. For every **left** keypoint, we must find the same point in the **right** image. Then we know \(u_R\), so we know \(d\), so we know the depth. The result is what tracking needs in [post 06a](../post06a-tracking-motion-model-and-search/): a 3D point, in camera coordinates, for about half of the left keypoints.

The stereo matcher works in three steps:

1. **Search.** Look along one row of the right image and pick the right keypoint with the most similar descriptor. This gives a match to about one pixel.
2. **Refine.** Compare the pixels around the two points to get the position to a fraction of a pixel.
3. **Clean.** Drop the matches that look much worse than the typical one.

This post covers steps 1 and 2. [Post 05b](../post05b-stereo-depth/) adds step 3, runs the whole matcher on a real frame, and checks it against an independent method.

The matcher is the Python port of our C++ code, which follows ORB-SLAM2's `ComputeStereoMatches`. We use the same EuRoC frame as in post 04a (V1_02_medium, timestamp 1403715563912143104), and we follow one keypoint through every step. Every number comes from running the scripts.

## What We Will Learn

* How to find a keypoint's partner on one row of the right image, using the pyramid level, the disparity range and the Hamming distance.
* How an 11 × 11 SAD window and a parabola turn an integer match into a **sub-pixel** disparity.
* Real numbers for one keypoint: 7 of 1200 right keypoints are candidates, the winner is at 8 bits (the next best at 52), and the parabola moves the match by \(-0.08\) of a level-4 pixel. Its disparity is 16.76 px, a depth of 2.86 m.

---

## 1. The Search: One Row, a Few Candidates

Think of finding a friend in a cinema when you know their row number. You do not check every seat in the hall. You walk along that one row, and you check the faces you pass. Here the row comes from rectification, and the "face" is the descriptor.

Why not compare the left keypoint with all 1200 right keypoints? It would be slow, and it would invite mistakes: a patch of textured wall can look like another patch on the other side of the room. Geometry tells us where the partner *can* be, so we only compare with keypoints that are possible.

Take a left keypoint at \((u_L, v_L)\) on pyramid level \(\ell\). A right keypoint is a **candidate** only if it passes the first three filters below. The fourth filter picks the winner.

1. **Row.** The pair is rectified, so the partner is on the same row. But a keypoint position is not perfect, so we allow some room. Each right keypoint is listed in every row within \(\pm 2 \times 1.2^{\ell_R}\) of its own \(y\), where \(\ell_R\) is the **right** keypoint's pyramid level (not \(\ell\)). A keypoint found on a coarser level has a less precise \(y\), so it covers more rows. A right keypoint passes if row \(v_L\) is one of its rows.
2. **Level.** The same point, seen from two cameras 11 cm apart, has about the same size in both images. So its pyramid level differs from \(\ell\) by at most 1.
3. **Disparity range.** Its \(x\) must satisfy \(u_L - d_{\max} \le u_R \le u_L\).
   * The upper limit, \(u_R \le u_L\), means a *non-negative* disparity. The right camera sits to the right, so a point in front of the cameras appears further **left** in the right image (post 03b). A point cannot be behind the cameras.
   * The lower limit is \(u_L - d_{\max}\), with \(d_{\max} = bf / b = f_x = 435.2\) px, from "nothing is closer than one baseline" (\(Z \ge b\), so \(d \le bf / b\)).{{< sidenote >}}Depth and disparity move in opposite directions: \(d = bf / Z\). So a *smallest* depth gives a *largest* disparity. With \(Z \ge b\), the largest disparity is \(bf / b = f\), the focal length in pixels.{{< /sidenote >}}
4. **Descriptor.** Of the candidates left, the one with the smallest Hamming distance wins, if that distance is below 75 bits. (The original code uses \((50 + 100)/2\): the average of its low and high thresholds.)

{{< code file="slam/post05/stereo_common.py" region="candidates" title="Best right candidate for one left keypoint" >}}

Here is the search for one left keypoint of our frame. It sits on the textured wall, on level 4. We will follow the same keypoint through the whole post.

<img src="/images/slam/post05/row_search.png" alt="Top: a horizontal strip of the left image with one keypoint circled in orange at u_L = 580.6, on level 4. Middle: the same rows of the right image, with a dashed orange line along the keypoint's row, red shading right of u_L and left of u_L minus d_max, and the right keypoints drawn as white crosses, grey circles, red squares and coloured dots. Right: a zoom on seven candidates just left of u_L, labelled with their Hamming distances 150, 88, 59, 52, 8, 99 and 72 bits; the 8-bit candidate is green, and an orange arrow shows the disparity of 16.8 px" class="center">

*The search for one left keypoint. Each right keypoint is drawn by the first filter that stops it: a white cross if its band misses the row, a grey circle if its level is not 3 to 5, a red square if it lies right of \(u_L\). In the zoom, each yellow line is a keypoint's row band. Of the 7 candidates, 4 are below 75 bits, and the one at **8 bits** wins clearly. The next best is at 52.*

<small>Images: EuRoC MAV dataset, sequence V1_02_medium, cam0 and cam1, timestamp 1403715563912143104. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified and cropped; keypoints, search range and windows drawn.</small>

```bash
python3 stereo_figures.py $EUROC/V1_02_medium/mav0 1403715563912143104 $EUROC/EuRoC.yaml .
```

```text
keypoint 886: u = 580.6, v = 389.8, level 4, u_right = 563.8, disparity 16.76 px, depth 2.86 m
right keypoints: 31 in the row band, 9 of them on levels 3 to 5, 7 inside the disparity range; Hamming distances [8, 52, 59, 72, 88, 99, 150], winner 8 bits
```

The filters do most of the work: of 1200 right keypoints, only 7 are compared by descriptor.

Why 75 bits? Recall post 04b: two *different* keypoints are about 124 bits apart (median), and the same point is within about 16 bits. A threshold of 75 is far from both.

## 2. Sub-Pixel Disparity: SAD and a Parabola

### Why one pixel is not enough

The descriptor tells us *which* right keypoint, but a keypoint position is an integer pixel on its level. So the disparity can be off by up to about one pixel, and more on coarse levels. How much does that cost? From post 03b, the relative depth error is about \(\delta d / d\). A disparity of 16 px with an error of 1 px is a 6 % depth error, and at 40 px it is 2.5 %. We want better, so we refine on the **pixels** themselves.

### Sliding a window: SAD

The idea: take a small patch of pixels around the left keypoint, slide it along the row of the right image, and find where it fits best.

On the left keypoint's pyramid level, take the \(11 \times 11\) window around the left keypoint. Slide a window of the same size over the right image, from \(-5\) to \(+5\) pixels around the match. At each shift \(k\), compute the **sum of absolute differences (SAD)**: subtract the two windows pixel by pixel, take the absolute values, and add them up. Similar windows give a small SAD; a perfect fit gives 0.

There is one twist. The two cameras may not see the same brightness: one image can be a little darker than the other. So, before comparing, each window has its own center pixel subtracted, so a brightness offset between the cameras does not matter. With \(L\) and \(R_k\) the two windows at shift \(k\), and \(L_c\), \(R_{k,c}\) their center pixels:

\[
\text{SAD}(k) = \sum_{11 \times 11 \text{ pixels}} \Big| \big(L - L_c\big) - \big(R_k - R_{k,c}\big) \Big| .
\]

<img src="/images/slam/post05/sad_slide.png" alt="Four panels. First: the 11 by 11 pixel left window on level 4, a bright area on top and dark below, with its center pixel marked. Second: the same row of the right image, 21 pixels wide, with a green window at shift 0 that looks like the left window and a dashed red window at shift plus 4; an arrow above says the window centre goes from shift minus 5 to plus 5. Third: the absolute difference at shift 0, almost all black, SAD 146. Fourth: the absolute difference at shift plus 4, with many bright pixels, SAD 1283" class="center">

*The same keypoint as above, on level 4 (contrast stretched). At the right shift (green) the two windows are almost the same, and the difference image is nearly black: SAD 146. Four pixels further (red) they differ everywhere: SAD 1283. The dots mark the center pixels.*

{{< code file="slam/post05/stereo_common.py" region="sad" title="SAD window and the parabola" >}}

### Between two pixels: the parabola

The minimum SAD gives an integer shift. But the true best position is usually *between* two pixels. Think of the SAD at the integer shifts as a few samples of a smooth valley. The bottom of the valley is rarely exactly on a sample.

We can guess where it is from the two neighbours of the best shift. If both neighbours have the same SAD, the valley is symmetric, and its bottom is on the best pixel. If the left neighbour is lower, the bottom leans to the left:

<img src="/images/slam/post05/parabola_idea.png" alt="Two plots of SAD against shift from minus one to plus one, with made-up values. Left: S minus and S plus are both 300, S zero is 100; the parabola through them has its minimum at delta = 0. Right: S minus is 160, S zero is 100, S plus is 300; the parabola's minimum moves left, to delta = minus 0.27" class="center">

*Made-up SAD values. A lower neighbour pulls the minimum toward it.*

To turn this into a number, fit a parabola through the SAD at the best shift and its two neighbours, \(S_-\), \(S_0\), \(S_+\), and take its minimum:{{< sidenote >}}Put the best shift at \(x = 0\) and fit \(y = a x^2 + b x + c\) through \((-1, S_-)\), \((0, S_0)\), \((1, S_+)\). This gives \(c = S_0\), \(b = (S_+ - S_-)/2\) and \(a = (S_- + S_+ - 2 S_0)/2\). A parabola has its lowest point at \(x = -b / (2a)\), which is the formula for \(\delta\).{{< /sidenote >}}

\[
\delta = \frac{S_- - S_+}{2\,(S_- + S_+ - 2 S_0)}.
\]

Here is the real SAD curve of our keypoint:

<img src="/images/slam/post05/sad_parabola.png" alt="A plot of SAD against the shift of the right window from minus five to plus five pixels. The curve has a valley at shift zero. An orange parabola through the three points around the minimum has its lowest point slightly to the left of zero, marked by a red dashed line at minus 0.08 pixels" class="center">

*The SAD curve of the same keypoint (level 4). The parabola puts the minimum at \(-0.08\) of a level-4 pixel.*

### Guards, scale and the final disparity

Three guards keep this honest. The match is dropped if:

* a window would leave the image;
* the minimum is at an end of the \(\pm 5\) range (there is no neighbour on one side, so no parabola);
* the parabola moves the minimum by more than one pixel (the curve has no clear valley).

The search ran on level \(\ell\), so the result is in level-\(\ell\) pixels. It is scaled back to level 0 by multiplying by \(1.2^{\ell}\). Note that a coarse-level match has a *coarser* result: one pixel at level 7 is 3.6 pixels at level 0.

The disparity is \(d = u_L - u_R\). It must lie in \([0, d_{\max}]\).{{< sidenote >}}Upstream ORB-SLAM2 leaves out \(d_{\max}\) itself (it uses `disparity < maxD`); our code includes it. In practice this makes almost no difference.{{< /sidenote >}} A disparity of exactly zero or less (a point at infinity) is set to 0.01 px, so it still has a (very large) depth.

For our keypoint, \(u_R = 563.8\) and the disparity is 16.76 px, so its depth is \(bf / d = 2.86\) m (first line of the output above).

## 3. In Our C++ Code

The same steps, in the same order, in `computeStereoMatches`. The disparity limit is the one from section 1:

<!-- TODO(author): link to the repo once it is public (git remote origin: github.com/ahmedhussein89/orb_slam2_learning). The excerpts are from src/features/stereo_matching.cpp and src/features/stereo_matching.hpp. -->

```cpp
// features/stereo_matching.cpp: disparity range, from 0 (infinitely far) to bf / minDepth with minDepth = baseline
const float minDisparity = 0.0F;
const auto maxDisparity = static_cast<float>(camera.bf / camera.baseline());
```

The parabola and its guards are the ones of section 2:

```cpp
// features/stereo_matching.cpp, refineWithSad()
if (bestShift == -range || bestShift == range) {
  return std::nullopt;  // no neighbour on one side: no parabola
}
const double curvature = sadBefore + sadAfter - 2.0 * bestSad;
const double delta = curvature > 0.0 ? (sadBefore - sadAfter) / (2.0 * curvature) : 0.0;
if (std::abs(delta) > 1.0) {
  return std::nullopt;
}
return Refined{.uRight = scale * static_cast<float>(rightX + bestShift + delta), .sad = bestSad};
```

The last step, the median test, is in [post 05b](../post05b-stereo-depth/). Our Python port has the same algorithm, but we have not compared its output match by match with the C++ output on this frame.

## 4. Common Bugs

* **Reading the SAD windows from the wrong level.** The refinement uses the left keypoint's pyramid level for *both* windows, and then scales back. Mixing level-0 coordinates and level coordinates gives matches that are 1.2 or 1.44 times off.
* **A band that is too narrow on coarse levels.** A level-7 keypoint is located within a few level-0 pixels at best. With a band of one pixel, valid matches are lost.
* **Skipping the descriptor limit.** Without it, the best of a bad lot wins, and the SAD refines a match that was never a match.
* **Negative disparity.** If the images are swapped or not rectified, \(u_L - u_R\) is negative for correct matches, and all of them are dropped by the range test. The check from post 03a4 (\(u_L - u_R > 0\)) catches this.

## Key Takeaways

* A left keypoint's partner is found among right keypoints on the same row band, similar level and valid disparity range, by smallest Hamming distance (under 75 bits). For our keypoint, the filters leave 7 of 1200 right keypoints, and the winner is at 8 bits.
* An 11 × 11 SAD window slid over \(\pm 5\) px, plus a parabola through three points, refines the integer match to a sub-pixel disparity. [Post 05b](../post05b-stereo-depth/) measures the gain on the whole frame: the median difference to a dense matcher drops from 0.41 px to 0.27 px.

{{< quiz >}}
- q: 'Why does the matcher refine the disparity with an SAD window and a parabola, when the Hamming search already found a partner keypoint?'
  options:
    - 'The Hamming search is wrong most of the time.'
    - 'The partner keypoint lies on an integer pixel of its pyramid level, so the disparity would have an error of up to about one pixel. Comparing the pixel windows and fitting a parabola gives a fraction of a pixel.'
    - 'The parabola makes the match rotation invariant.'
  answer: 1
  explain: 'A 1 px error is 6 % of the depth at a disparity of 16 px. On our frame the sub-pixel step lowers the median difference to a dense matcher from 0.41 to 0.27 px (post 05b).'
- q: 'Around the best integer shift, the SAD values are S- = 160, S0 = 100 and S+ = 300. Where is the sub-pixel minimum?'
  options:
    - 'Exactly on the best integer shift, because S0 is the smallest of the three.'
    - 'A little to the left of it (about -0.27 px), because the left neighbour has the lower SAD.'
    - 'A little to the right of it, because the right neighbour has the higher SAD.'
  answer: 1
  explain: 'delta = (S- - S+) / (2 (S- + S+ - 2 S0)) = (160 - 300) / (2 × 260) = -0.27. A lower neighbour pulls the bottom of the valley toward it.'
- q: 'A left keypoint is at u = 300 on level 0. The disparity limit is d_max = 435 px. Which right keypoints are candidates (on the right row)?'
  options:
    - 'Those with x between 300 and 735.'
    - 'Those with x between 0 and 300 (here the lower limit is negative, so 0 in practice).'
    - 'Those with x between 300 - 435 and 300 + 435.'
  answer: 1
  explain: 'The disparity u_L - u_R is between 0 and d_max, so u_R is between u_L - d_max and u_L: a point in the right image appears to the left of its left-image position.'
{{< /quiz >}}

**Previous:** [Post 04b: ORB Descriptors](../post04b-orb-descriptors/)

**Next:** [Post 05b: Stereo Matching, the Median Test and Depth](../post05b-stereo-depth/)
