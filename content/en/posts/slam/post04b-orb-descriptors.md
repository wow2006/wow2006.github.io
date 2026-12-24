---
title: "Post 04b: ORB Descriptors, Orientation, rBRIEF and Hamming"
date: 2026-12-16T10:00:00+03:00
weight: 23
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - computer-vision
  - features
  - orb
  - orb-slam2
  - python
  - cpp
---

In posts [04a](../post04a-orb-keypoints/) and [04a2](../post04a2-orb-keypoints-quadtree/) we found the keypoints: 1200 per image, spread over 8 pyramid levels, 261 of them on level 0. Each keypoint is a position \((x, y)\), a level and a FAST response. That tells us *where* a point is, but not *what it looks like*. To find the same point in another image, we need a **descriptor**: a short fingerprint of the patch around the keypoint. ORB's fingerprint is 256 bits, and it must survive a roll of the camera. So we first give each keypoint an angle, then read the patch turned by that angle.

We use the same EuRoC frame as in post 04a (V1_02_medium, timestamp 1403715563912143104). Every number comes from running the scripts.

## What We Will Learn

* How a keypoint gets an orientation (intensity centroid) and a 256-bit descriptor (rBRIEF), and why both make it rotation invariant (the same descriptor when the camera rolls).
* How two descriptors are compared: the Hamming distance, an XOR and a bit count.
* Real numbers on one EuRoC frame: descriptor distance 16 bits for the same point turned by 30 degrees, against 124 bits for two different points.

---

## 1. Orientation: Which Way Does the Patch Point?

If the camera rolls, the same patch appears rotated. A descriptor that reads pixels in a fixed pattern would then read different pixels and fail. The fix has two steps: give each keypoint an **angle**, then read the pattern **in a frame turned by that angle**. The angle must come from the image itself, so that the same physical point gets the same angle whichever way the camera rolled.

ORB uses the **intensity centroid**. Weigh each pixel of the patch by its brightness and find the balance point, the *centroid*. Around a corner the bright side is heavier, so the centroid moves toward it. The direction from the keypoint to the centroid is the angle.

Here is one keypoint of our frame: the top-left corner of the small dark box from post 04a's FAST figure. The red dot is the centroid, 2.8 px from the keypoint, toward the bright wall. On the right the whole image is turned by 30 degrees, as in the test below, and the arrow turns with it.

<img src="/images/slam/post04/orientation.png" alt="Two enlarged 37 by 37 pixel crops of a dark box corner on a white wall, each with a green staircase outline of the circular patch, a white cross at the keypoint, a red dot at the intensity centroid just up and left of it, and an orange arrow from the keypoint through the centroid. Left: angle 233.2 degrees. Right: the same corner in the image turned by 30 degrees, angle 201.8 degrees" class="center">

*The angle is measured from the dashed line (the \(+x\) axis), clockwise on screen, because the image \(y\) axis points down. The turn changes it by −31.4 degrees, 1.4 degrees from the expected −30. The arrow is drawn longer than the true 2.8 px shift.*

<small>Images: EuRoC MAV dataset, sequence V1_02_medium, cam0, timestamp 1403715563912143104. M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. Achtelik, R. Siegwart, "The EuRoC micro aerial vehicle datasets", International Journal of Robotics Research, 2016. Via [ASL, ETH Zurich](https://projects.asl.ethz.ch/datasets/euroc-mav/). Rights: In Copyright, Non-Commercial Use Permitted. Modified: rectified, cropped, rotated and blurred; patch outline, centroid and test pairs drawn.</small>

In formulas, take the circular patch of radius 15 around the keypoint. Its *moments* are

\[
m_{00} = \sum_{(u,v)} I(u,v), \qquad m_{10} = \sum_{(u,v)} u\, I(u,v), \qquad m_{01} = \sum_{(u,v)} v\, I(u,v),
\]

with \((u, v)\) measured from the keypoint. \(m_{00}\) is the total brightness. The centroid of the brightness is at \((m_{10}, m_{01}) / m_{00}\).{{< sidenote >}}We only need the *direction* of the centroid, so we never divide by \(m_{00}\).{{< /sidenote >}} Its direction from the center is the keypoint's angle:

\[
\theta = \operatorname{atan2}(m_{01},\, m_{10}).
\]

The patch is a circle, not a square, because a circle contains the same pixels whichever way it is turned. The table `umax` gives the half-width of each row; ORB-SLAM2 builds it so that the patch is symmetric when \(u\) and \(v\) swap:

{{< code file="slam/post04/orb_common.py" region="umax" title="The circular patch" >}}

{{< code file="slam/post04/orb_common.py" region="orientation" title="Orientation from the intensity centroid" >}}

We test it by turning the whole frame and measuring how the angle changes. The image \(y\) axis points down, so turning the picture counter-clockwise by \(\theta\) should *decrease* the angle by \(\theta\):

{{< code file="slam/post04/describe_demo.py" region="rotate" title="Turning the image and the keypoints" >}}

```text
orientation: angle(rotated) - angle(original), against the expected -theta (image y axis points down)
  theta =  30 deg: 222 keypoints, median error  0.84 deg, 95th percentile  7.50 deg
  theta =  90 deg: 166 keypoints, median error  0.00 deg, 95th percentile  0.00 deg
  theta = 180 deg: 261 keypoints, median error  0.00 deg, 95th percentile  0.00 deg
```

```bash
python3 describe_demo.py $EUROC/V1_02_medium/mav0 1403715563912143104 $EUROC/EuRoC.yaml .
```

At 90 and 180 degrees the turn moves whole pixels, so the angle is exact. At 30 degrees the new pixels are interpolated, and the circle covers slightly different pixels. The error stays small: 0.84 degrees at the median and 7.5 degrees at the 95th percentile. That is good enough for the descriptor.

ORB-SLAM2 computes the angle on the **sharp** pyramid level, before any blur. Do the same, or your angles will not match ORB-SLAM2's.

## 2. rBRIEF: A 256-Bit Fingerprint

The descriptor is a list of **256 yes/no tests**. Each test picks two pixels \(p_1, p_2\) near the keypoint and asks: *is \(p_1\) darker than \(p_2\)?* The answers are 256 bits, or **32 bytes**. This is BRIEF; ORB's version, **rBRIEF**, changes two things and keeps a third.

**The pairs are learned.** A random choice of pairs wastes bits: many tests would repeat each other, or always give the same answer. ORB's authors picked 256 pairs, inside a 31 × 31 patch, that each give "yes" about half the time (so a bit carries real information) and that do not repeat each other (knowing one bit tells you little about another). The table is fixed (`bit_pattern_31`, from OpenCV's `orb.cpp`); our Python module is generated from the table in our C++ source.

**The pairs are rotated.** Before sampling, each pair \((x, y)\) is rotated by the keypoint's angle:

\[
\begin{pmatrix} x' \\ y' \end{pmatrix} =
\begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}
\begin{pmatrix} x \\ y \end{pmatrix}.
\]

So a keypoint turned by 30 degrees reads the same *physical* pixels as before. The test points lie at most 13 px from the center along x and along y. The farthest one, \((-13, -13)\), is at a corner of that square, \(\sqrt{13^2+13^2} = 13\sqrt2 \approx 18.4\) px away. A rotation can turn it onto an axis, so a sample can land up to 18 px from the keypoint in x or y. A 19 px border keeps every sample inside the image.

**The image is blurred first, as in plain BRIEF.** Each test compares two *single* pixels, so one noisy pixel flips a bit. ORB-SLAM2 smooths every pyramid level with a 7 × 7 Gaussian (\(\sigma = 2\)) before building descriptors.

{{< code file="slam/post04/orb_common.py" region="descriptor" title="Blur and rBRIEF" >}}

### How far apart are two descriptors?

Two descriptors are compared with the **Hamming distance**: the number of bits in which they differ. It is an XOR followed by a bit count, which a CPU does in a few instructions for 256 bits. That is why binary descriptors are fast, and why ORB-SLAM2 can match thousands of them per frame.

{{< code file="slam/post04/orb_common.py" region="hamming" title="Hamming distance" >}}

Here is the descriptor of the same corner, step by step. Left: 16 of the 256 tests on the blurred patch, turned by the keypoint's angle. Middle: all 256 answers. Right: the bits that change when the image is turned by 30 degrees.

<img src="/images/slam/post04/descriptor.png" alt="Left: the blurred 37 by 37 pixel patch around the corner, with 16 line segments, each one test between two pixels, coloured orange for bit 1 and blue for bit 0. Middle: a 16 by 16 grid of black and white squares, the 256 bits of the descriptor, with the first row outlined. Right: a 16 by 16 grid, grey except for 15 red squares, the bits that differ after the 30 degree turn" class="center">

*Each line is one test. The dot marks \(p_1\). Orange means \(p_1\) is darker than \(p_2\), so the bit is 1. The middle grid's first row holds these 16 bits (black = 1). After the turn, 15 of 256 bits differ: a Hamming distance of 15. Over all 222 keypoints the median is 16 (below).*

```bash
python3 keypoint_closeup.py $EUROC/V1_02_medium/mav0 1403715563912143104 $EUROC/EuRoC.yaml .
```

For two unrelated patches, each test is like a coin flip: it agrees half the time. So two random 256-bit strings differ in about 256 / 2 = 128 bits. Real descriptors of different points are close to that; descriptors of the same point should be much lower. We measure both with the turned image:

```text
Hamming distance between the descriptor of a point and of the same point in the rotated image
  theta =  30 deg: rotated pattern median  16.0 bits, fixed pattern (plain BRIEF) median  81.0 bits
  theta =  90 deg: rotated pattern median   0.0 bits, fixed pattern (plain BRIEF) median 133.0 bits
  theta = 180 deg: rotated pattern median   0.0 bits, fixed pattern (plain BRIEF) median 144.0 bits

Two different keypoints of the same image: median 124.0 bits, 5th percentile 86.0 bits
```

<img src="/images/slam/post04/hamming_hist.png" alt="Histogram of Hamming distances. The same point after a 30 degree turn with a rotated pattern is concentrated at low distances, around 16 bits. The same point with a fixed pattern and two different keypoints are both spread over high distances, around 80 to 130 bits" class="center">

*Same point, rotated pattern (blue) against fixed pattern (orange) and two different keypoints (grey).*

* With the **rotated pattern**, the same point after a 30 degree turn is at a median distance of **16 bits**, against **124 bits** for two different points. A threshold between them separates the two well.
* With a **fixed pattern**, the same point is at 81 bits after 30 degrees, and 133 to 144 bits after 90 and 180 degrees: no better than two unrelated points.

The blur matters just as much. We add Gaussian noise (\(\sigma = 8\) grey levels) to the image and compare each keypoint with itself:

{{< code file="slam/post04/describe_demo.py" region="noise" title="Noise test" >}}

```text
Noise: the same keypoints in the image plus Gaussian noise (sigma = 8 grey levels)
  blur first (ORB-SLAM2)   median  17.0 bits, 95th percentile  53.0 bits
  no blur                  median  62.0 bits, 95th percentile  96.0 bits
```

Without the blur, the same point is already 62 bits away from itself under mild noise.

{{< sidenote >}}These numbers come from one frame and one noise level. The point is the size of the gap, not the exact value.{{< /sidenote >}}

## 3. In Our C++ Code

In `OrbExtractor::extract()`, the angle and the descriptor come right after the quadtree of post 04a2. Note that orientation is computed on `image` and the descriptor on the blurred copy:

{{< code file="slam/post04/cpp/orb_extractor_excerpt.cpp" region="describe" title="Angle and descriptor on one level (orb_extractor.cpp)" >}}

The Hamming distance is four 64-bit XOR and popcount (count of 1 bits) steps:

{{< code file="slam/post04/cpp/hamming_excerpt.hpp" region="hamming" title="Hamming distance (hamming.hpp)" >}}

The Python and C++ versions follow the same algorithm, but we have not yet compared their output keypoint by keypoint on a real frame. The C++ tests check rotation invariance, keypoint counts, spread and determinism on synthetic images.

## 4. Common Bugs

* **Keypoints too close to the border.** A descriptor that reads outside the image crashes or reads garbage. Keep the 19 px margin.
* **Orientation on the blurred image.** ORB-SLAM2 computes the angle on the sharp level, and the descriptor on the blurred one. Do the same, or your angles will not match ORB-SLAM2's.
* **Sign of the angle.** In an image the \(y\) axis points down, so a counter-clockwise turn of the picture *decreases* the centroid angle. Check your sign with a rotation test, as above.

## Key Takeaways

* The angle comes from the intensity centroid of a circular patch. The descriptor is 256 learned tests on a blurred image, rotated by the angle. After a 30 degree turn, the rotated pattern changes 16 of 256 bits. A fixed pattern changes 81. Two different points differ by about 124.
* Descriptors are compared by Hamming distance (XOR and bit count). That is what [post 05a](../post05a-stereo-row-search/) uses to find a left keypoint in the right image.

{{< quiz >}}
- q: 'A keypoint is turned by 30 degrees between two frames. Why does the fixed BRIEF pattern fail, and what does rBRIEF change?'
  options:
    - 'The fixed pattern reads other pixels of the patch after the turn. rBRIEF rotates the 256 test positions by the keypoint angle first, so they land on the same physical pixels.'
    - 'The fixed pattern is too short. rBRIEF uses 512 bits.'
    - 'The fixed pattern ignores the blur. rBRIEF adds a blur.'
  answer: 0
  explain: 'The angle comes from the intensity centroid, which turns with the image. After rotating the pattern by it, the same point gives a median 16-bit distance instead of 81 bits.'
- q: 'Why does ORB-SLAM2 blur each pyramid level before the 256 rBRIEF tests?'
  options:
    - 'To make the level smaller, so the tests run faster.'
    - 'Each test compares two single pixels, so one noisy pixel flips a bit. The blur smooths the noise out first.'
    - 'To compute the keypoint angle.'
  answer: 1
  explain: 'With Gaussian noise of 8 grey levels, the same point is a median 17 bits from itself with the blur, and 62 bits without it. The angle is computed on the sharp level, not the blurred one.'
{{< /quiz >}}

**Previous:** [Post 04a2: ORB Keypoints, the Quadtree](../post04a2-orb-keypoints-quadtree/)

**Next:** [Post 05a: Stereo Matching, the Row Search and Sub-Pixel Disparity](../post05a-stereo-row-search/)
