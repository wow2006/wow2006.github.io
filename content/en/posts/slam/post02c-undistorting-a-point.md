---
title: "Post 02c: Going Backwards, Undistorting a Point"
date: 2026-12-14T13:10:00+03:00
weight: 13
draft: false
toc: false
images:
math: true
series: ["slam"]
tags:
  - slam
  - computer-vision
  - camera-calibration
  - orb-slam2
  - python
  - cpp
---
In [post 02b](../post02b-euroc-lens-in-numbers/) we measured how far the EuRoC lens moves each ideal pixel: up to 95.57 px in a corner. That was the forward model, which has a closed form. This post goes backwards: from a raw pixel to where a perfect pinhole camera would have seen it.

All code is plain Python with NumPy, Matplotlib and OpenCV (`opencv-python`). Every number in this post comes from running these scripts.

## What We Will Learn

* Why undistortion has no closed form, and how a fixed-point iteration solves it.
* How many iterations OpenCV's `undistortPoints` runs by default, and what that leaves at the corner.

---

## 1. Going Backwards: Undistorting a Point

The forward model answers: "where does the lens send the ideal point \((x, y)\)?" SLAM needs the opposite. We *observe* a corner at pixel \((u, v)\) in the raw image; where would a perfect pinhole camera have seen it? That is **undistortion**: given \((x_d, y_d)\), find \((x, y)\).

The forward model is a polynomial of degree 5 in \(x\) and \(y\), and in general there is no closed-form inverse. But we can rearrange it so that \(x\) and \(y\) stand alone on the left:

$$
x = \frac{x_d - \big(2 p_1 x y + p_2 (r^2 + 2x^2)\big)}{1 + k_1 r^2 + k_2 r^4}, \qquad
y = \frac{y_d - \big(p_1 (r^2 + 2y^2) + 2 p_2 x y\big)}{1 + k_1 r^2 + k_2 r^4}.
$$

The right side still contains \(x\) and \(y\), so this is not a solution. It is a recipe: start with \((x, y) = (x_d, y_d)\) (no distortion), put the guess into the right side to get a better one, and repeat. This is a **fixed-point iteration**.{{< sidenote >}}A *fixed point* of a function \(g\) is a value with \(g(x) = x\). The iteration \(x \leftarrow g(x)\) finds it when \(g\) shrinks distances near the answer.{{< /sidenote >}}

{{< code file="slam/post02/radtan.py" region="undistort" title="Inverse model: fixed-point iteration" >}}

We run it on the hardest kind of point, the top-left pixel \((0, 0)\) of a raw image. Per iteration, we measure the distance to the final answer and the *residual*: how far the guess lands from the observed point when we push it forward through the lens.{{< sidenote >}}As in the optimization series, a *residual* is predicted minus measured: here \(\text{distort}(x, y) - (x_d, y_d)\).{{< /sidenote >}} Then we compare with `cv2.undistortPoints`:

{{< code file="slam/post02/undistort_points.py" region="iterate" title="Run the iteration on the corner pixel" >}}

{{< code file="slam/post02/undistort_points.py" region="opencv" title="Compare with OpenCV" >}}

{{< code file="slam/post02/undistort_points.py" title="Full point-undistortion script" >}}

```bash
python3 undistort_points.py $EUROC/V1_02_medium/mav0/cam0/sensor.yaml .
```

```text
OpenCV 5.1.0
raw pixel (0, 0) -> normalized distorted (-0.800636, -0.543138)
undistorted after 30 iterations: normalized (-1.096746, -0.744451) = pixel (-135.812, -92.060)
iteration   error to final [px]   residual [px]
    0           1.642e+02           8.912e+01
    1           5.276e+01           3.118e+01
    2           1.082e+01           6.853e+00
    3           1.461e+00           9.419e-01
    4           1.713e-01           1.107e-01
    5           1.966e-02           1.272e-02
    6           2.251e-03           1.456e-03
    8           2.948e-05           1.907e-05
   10           3.862e-07           2.498e-07
   15           7.542e-12           4.789e-12
  error below 1 px after 4 iterations
  error below 0.01 px after 6 iterations
  error below 1e-06 px after 10 iterations
  error ratio per iteration, k = 4..8: [0.115 0.114 0.114 0.114]
  predicted ratio |2 k1 r^2 + 4 k2 r^4| / f at the answer (r^2 = 1.757): 0.113

cv2.undistortPoints (default)        -> (-135.796, -92.049)
  ours after 5 iterations            -> (-135.796, -92.049), difference 1.14e-13 px
  ours (30 iterations) minus default -> 0.020 px
cv2.undistortPoints (100 it, eps)    -> (-135.812, -92.060)
  ours (30 iterations) minus that    -> 8.68e-13 px
```

![Error and residual in pixels versus iteration on a log scale for undistorting the top-left raw pixel: both fall in a straight line from about 100 px to below 1e-11 px in 15 iterations; a dashed line marks iteration 5](/images/slam/post02/undistort_iterations.png)

Four things to see:

1. **The corner pixel came from outside the image.** Raw pixel \((0, 0)\) undistorts to \((-135.8, -92.1)\), 164 px away. The barrel lens squeezed that ray *into* the frame, so a raw EuRoC image sees more than a pinhole camera with the same \(K\). We meet this again in [post 02d](../post02d-undistorting-a-whole-image/).
2. **The error shrinks by the same factor every step, about 0.114.** A straight line on a log plot means *linear convergence*. We can predict the factor: for the radial part, one step maps \(r \mapsto r_d / f(r)\) with \(f(r) = 1 + k_1 r^2 + k_2 r^4\), which near the answer shrinks errors by \(|2 k_1 r^2 + 4 k_2 r^4| / f\). That gives 0.113. Here \(k_2\) almost cancels \(k_1\); a stronger lens can push the factor close to 1, and then the iteration crawls or diverges.
3. **OpenCV's default stops after 5 iterations.** Our 5-iteration answer matches `undistortPoints` without criteria to \(10^{-13}\) px; in the OpenCV version we ran, its documentation says the default is exactly 5 iterations. At this corner, that leaves 0.020 px.
4. **With criteria `(COUNT + EPS, 100, 1e-12)`, OpenCV agrees with our converged answer to \(10^{-12}\) px.**

For EuRoC, 0.020 px is far below detector noise. For a stronger lens it grows fast, so pass criteria when the corners matter.

## Key Takeaways

* Undistortion has no closed form. A fixed-point iteration converges linearly (factor 0.114 at the corner). OpenCV's default 5 iterations leave 0.020 px there.

{{< quiz >}}
- q: 'We undistort the raw corner pixel of EuRoC `cam0` with `cv2.undistortPoints` and no criteria. What happens?'
  options:
    - 'It returns the exact answer, because the inverse has a closed form.'
    - 'It fails, because the corner lies outside the undistorted image.'
    - 'It runs 5 fixed-point iterations and stops, about 0.020 px short of the converged answer.'
  answer: 2
  explain: 'Our 5-iteration result matched OpenCV''s default to \(10^{-13}\) px. With `(COUNT + EPS, 100, 1e-12)` as criteria, OpenCV agreed with our converged answer to \(10^{-12}\) px.'
- q: 'The raw corner pixel \((0, 0)\) undistorts to \((-135.8, -92.1)\), outside the image. What does that tell us?'
  options:
    - 'The fixed-point iteration diverged at the corner, so the point it returned is not a real answer.'
    - 'The barrel lens squeezed that ray into the frame, so a raw EuRoC image sees more than a pinhole camera with the same \(K\).'
    - 'The calibration must be wrong, because a point that the camera sees cannot lie outside the image.'
  answer: 1
  explain: 'The iteration converged (error below \(10^{-6}\) px after 10 iterations). The point really is 164 px away: the barrel lens pulled that ray inward, into the raw frame.'
- q: 'At the EuRoC corner, the error shrinks by about 0.114 per iteration. What can happen with a stronger lens?'
  options:
    - 'The factor \(|2 k_1 r^2 + 4 k_2 r^4| / f\) can get close to 1, and then the iteration crawls or diverges.'
    - 'Nothing changes: the factor depends only on the iteration, not on the lens, so it stays near 0.114.'
    - 'The iteration converges faster, because a stronger lens gives a larger residual to correct at each step.'
  answer: 0
  explain: 'The factor predicts 0.113 here, because \(k_2\) almost cancels \(k_1\). With a stronger lens, OpenCV''s default 5 iterations leave a larger error, so pass criteria when the corners matter.'
{{< /quiz >}}

**Previous:** [Post 02b: EuRoC's Real Lens, in Numbers](../post02b-euroc-lens-in-numbers/)

**Next:** [Post 02d: Undistorting a Whole Image](../post02d-undistorting-a-whole-image/)
