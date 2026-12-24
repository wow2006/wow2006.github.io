---
title: "Post 03b: Gauss-Newton in Practice"
date: 2026-11-10T12:30:00+03:00
weight: 9
toc: false
images:
math: true
series: ["numerical-optimization"]
tags:
  - optimization
  - least-squares
  - python
  - slam
---

This is part two of post 03. In [post 03a](../post03a-gauss-newton-derived/), we derived Gauss-Newton (GN) twice, by dropping the term \(S\) from Newton's Hessian and by linearizing the residuals, and got the same step, \(J^\top J\, \delta = -J^\top r\). Here we run it on the range-only problem, see when it is fast, and break it on purpose.

## What We Will Learn

* Why GN is fast when residuals are small, measured.
* When GN fails: singular \(J^\top J\), overshooting, and large residuals, with a run that goes off to infinity.{{< sidenote >}}\(J\) is the Jacobian, a table of slopes of the residuals. \(J^\top\) ("J transpose") is that table turned on its side, and \(J^\top J\) is the small square table we get by multiplying the two.{{< /sidenote >}}

## Table of Contents

6. GN on the Range-Only Problem.
7. When Is GN Fast? The Dropped Term Decides.
8. When GN Fails.
9. The Full Program.

---

## 6. GN on the Range-Only Problem

Same beacons, same ranges, same start \((-2, 8)\) as in post 02 (case A):

```text {title="Output: case A (clean)"}
case A (clean)
  GN: 10 iterations, final x = [6.6615 5.3421], F = 0.0180216
  scipy least_squares: x = [6.6615 5.3421], F* = 0.0180216
  cost per iteration: [7.5966e+00 3.3456e+01 4.7852e+00 8.4401e-02 1.8381e-02 1.8022e-02 1.8022e-02 ...]
```

10 iterations instead of 258, and the same minimum as SciPy (the script asserts it). But look at the first step: the cost went **up**, from 7.60 to 33.46. GN made a big jump to \((6.1, 10.9)\), past the valley. From there, the linear model was good, and the next steps came straight down.

![Gauss-Newton paths: (A) clean ranges, converges in 10 iterations; (B) one range 4 m too long, the iterates run away from the minimum](/images/numerical-optimization/post03/gn_path.png)

![Cost gap vs iteration for Gauss-Newton on the clean problem, dropping about two orders of magnitude per iteration](/images/numerical-optimization/post03/gn_cost.png)

After the first wild step, the cost gap drops by about two orders of magnitude per iteration. Compare that with GD, which needed about 33 iterations for the same drop.

## 7. When Is GN Fast? The Dropped Term Decides

Can we predict that speed? Yes. Near the minimum \(x^*\), one GN step does this to the error \(e = x - x^*\) (a short Taylor argument, using \(\nabla^2 F = J^\top J + S\)):{{< sidenote >}}\(x^*\) ("x star") is the minimum we are looking for, so \(e\) is how far we still are from it. \(e_k\) is that error after \(k\) steps.{{< /sidenote >}}

$$
e_{k+1} \approx -(J^\top J)^{-1} S \; e_k .
$$

So the error is multiplied by the matrix \(-(J^\top J)^{-1} S\) at every step:

* If \(S = 0\), which happens when the residuals at the solution are zero (a perfect fit), GN behaves like Newton and converges **quadratically**.
* If \(S\) is small compared with \(J^\top J\), GN converges **linearly, but with a tiny factor**: very fast in practice.
* If \(S\) is as large as \(J^\top J\) in some direction, the factor is close to or above 1. Then GN is slow, or it **does not converge at all**, not even when started next to the answer.

The size of that factor is the largest eigenvalue (in absolute value) of \((J^\top J)^{-1} S\). The script computes it at the minimum. It gets the true Hessian by finite differences of the gradient, and subtracts \(J^\top J\) to get \(S\):

{{< code file="optimization/post03/gauss_newton.py" region="hessian_terms" title="Split the Hessian" >}}

For case A:

```text
  at x*: eig(J^T J) = [0.134 3.866], |S| = 0.011, GN local rate = 0.084  (< 1 needed, near 0 is fast)
```

The error is multiplied by 0.084 per step, so the cost gap (which is quadratic in the error) by about \(0.084^2 \approx 0.007\): two orders of magnitude, exactly what the plot shows. Note how the condition number, which made GD slow, does not appear here at all: GN undoes the stretch of the valley by solving with \(J^\top J\).

## 8. When GN Fails

Pure GN has no safety net. Here are the ways it breaks.

**1. \(J^\top J\) is singular or nearly singular.** Then \(H\delta = -g\) has no unique solution, or a huge one. This happens when the measurements do not pin down all the variables. Examples: too few beacons, and, in every pose graph, the freedom to move the whole map (post 05). (A robot exactly on a beacon is a different problem: the unit vector is undefined there, so \(J\) itself is undefined.) A nearly singular \(J^\top J\) is worse than an exactly singular one, because the solver does not complain. It just returns an enormous step.

**2. Overshoot from a far start.** The linear model is only good for small steps (post 01b showed its error grows like \(\lVert\delta\rVert^2\)). Far from the minimum, GN may take a step that the linear model loves and the real cost hates. We saw it in case A: the cost went from 7.60 to 33.46 in the first step. Here GN was lucky and recovered. Nothing guarantees that.

**3. Large residuals.** This is the subtle one. Suppose one beacon's signal bounces off a wall, so its range is 4 m too long (case B). Nothing else changes: same beacons, same start. Now the best fit cannot explain all four ranges, so the residuals at the minimum are large, and \(S\) is not small any more:

```text {title="Output: case B (bad range)"}
case B (one bad range)
  GN: 50 iterations, final x = …, F = …
  scipy least_squares: x = [7.4584 5.9917], F* = 6.21294
  at x*: eig(J^T J) = [0.101 3.899], |S| = 0.105, GN local rate = 1.039  (< 1 needed, near 0 is fast)
  cost per iteration: [1.7023e+01 1.7465e+02 3.3513e+01 1.2933e+02 1.4270e+02 3.9746e+02 6.3499e+02 1.7282e+03 ...]
```

A minimum exists, at \((7.46, 5.99)\), and SciPy finds it. But GN bounces from side to side across it, further each time, and after 50 iterations it ends tens of millions of meters away or more (once GN diverges, the exact end point depends on floating-point rounding). The right panel of the figure above shows the first steps, numbered.

Why? \(\lVert S \rVert = 0.105\) looks small next to the large eigenvalue of \(J^\top J\) (3.9). But what matters is the *weak* direction, where \(J^\top J\) has eigenvalue 0.101, as small as \(S\) itself. In that direction, dropping \(S\) is a big mistake, and the local rate becomes 1.039. A rate above 1 means GN is not even locally convergent: started a millimeter from the minimum, it would still drift away, while flipping sides at each step (the negative sign in \(e_{k+1} \approx -(J^\top J)^{-1} S\, e_k\)).

This is not a strange corner case. Bad geometry (a weak direction) plus one bad measurement (a large residual) is everyday robotics.

**4. Wrong basin.** Even when GN converges, it converges to the minimum of the basin it lands in. With the two-beacon problem of post 01b, starting below the beacons leads to the mirror solution. This is true for every local method, not just GN.

All four failures come from the same root: GN trusts its linear model fully, everywhere, no matter how far the step goes. The fix is to trust it *only within a region where it has proved itself*, and to fall back toward gradient descent where it has not. That is Levenberg-Marquardt, next.

## 9. The Full Program

{{< code file="optimization/post03/gauss_newton.py" title="Full Gauss-Newton program" >}}

```bash
python3 gauss_newton.py .
```

## Key Takeaways

* Near the minimum, the error is multiplied by \(-(J^\top J)^{-1} S\) per step. Small residuals mean GN is very fast: 10 iterations instead of 258 on our problem, with a local rate of 0.084.
* Pure GN has no step control. It can increase the cost (7.60 to 33.46 in our first step), fail on a singular \(J^\top J\), and with one bad range (local rate 1.039) it ran tens of millions of meters or more away from a perfectly good minimum.

{{< quiz >}}
- q: 'In case A, the cost went up from 7.60 to 33.46 in the first step. Why did GN accept that step?'
  options:
    - 'Its Jacobian had a bug, so the linear model pointed the wrong way.'
    - 'Pure GN never checks the cost: it takes the full step its linear model gives.'
    - 'Its line search allowed one uphill step to escape the starting valley.'
  answer: 1
  explain: 'Pure GN has no step size and no line search: it trusts its linear model and takes the full step, even if the cost goes up. Here GN was lucky and recovered, converging in 10 iterations. Nothing guarantees that. Trusting the model only where it has proved itself is Levenberg-Marquardt, next.'
- q: 'Near the minimum, one GN step gives \(e_{k+1} \approx -(J^\top J)^{-1} S\, e_k\). If the residuals at the solution are zero (a perfect fit), how does GN converge?'
  options: ['It does not converge', 'Linearly, with a factor close to 1', 'In exactly one step, from any start', 'Quadratically, like Newton']
  answer: 3
  explain: 'Zero residuals make \(S = 0\). In case A, \(S\) was small but not zero: the local rate was 0.084, so the cost gap dropped by about two orders of magnitude per iteration.'
- q: 'Why is a nearly singular \(J^\top J\) worse than an exactly singular one?'
  options:
    - 'It always makes the cost go up, while a singular one leaves it unchanged.'
    - 'The solver does not complain: it quietly returns an enormous step.'
    - 'It only happens in pose graphs, where it is much harder to detect.'
  answer: 1
  explain: 'It happens when the measurements do not pin down all the variables: too few beacons, or the freedom to move a whole pose graph (post 05).'
- q: 'In case B (one range 4 m too long), \(\lVert S \rVert = 0.105\) looks small next to the large eigenvalue 3.9 of \(J^\top J\). Why does GN still run away?'
  options:
    - 'Because the bad range leaves no minimum near the start for GN to converge to.'
    - 'Because the start \((-2, 8)\) is too far from the minimum for the linear model to hold.'
    - 'Because in the weak direction \(J^\top J\) has eigenvalue 0.101, as small as \(S\) itself.'
  answer: 2
  explain: 'In that direction, dropping \(S\) is a big error, and the local rate becomes 1.039. A rate above 1 means GN is not even locally convergent: started a millimeter from the minimum, it would still drift away, flipping sides at each step.'
- q: 'With the two-beacon problem of post 01b, GN started below the beacons converges to the mirror solution. Which failure is this?'
  options:
    - 'A wrong basin: GN converges to the minimum of the valley it lands in.'
    - 'A singular \(J^\top J\): the solver returns a huge step that lands on the mirror.'
    - 'A large-residual problem: \(S\) is large there, so GN settles at the wrong point.'
  answer: 0
  explain: 'Even when GN converges, it converges to the minimum of the basin it lands in. This is true for every local method, not just GN.'
{{< /quiz >}}

**Previous:** [Post 03a: Gauss-Newton, Derived](../post03a-gauss-newton-derived/)
**Next:** [Post 04a: Levenberg-Marquardt, Damping and the Gain Ratio](../post04a-levenberg-marquardt/)
