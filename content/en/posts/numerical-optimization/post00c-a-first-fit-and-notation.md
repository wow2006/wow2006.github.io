---
title: "Post 00c: A First Fit and the Series Notation"
date: 2026-11-10T09:45:00+03:00
weight: 3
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

This is part three of post 00. In [post 00a](../post00a-the-least-squares-problem/), we defined the state \(x\), the measurements \(z_i\), the residuals \(r_i\) and the cost \(F\); in [post 00b](../post00b-weights-and-constraints/), we added weights (the information matrix \(\Omega_i\)) and cleared up the word "constraint". Here we fit a first line, and fix the notation for the whole series.

## What We Will Learn

* A tiny example: fitting a line to noisy points.
* The symbols we use in every post of the series.

## Table of Contents

6. Example: Fitting a Line.
7. Notation for the Whole Series.

---

## 6. Example: Fitting a Line

Let us make this concrete with the smallest problem we know. We measure a quantity at 20 places \(t_1, \dots, t_{20}\), and we believe it grows along a straight line. The state is the slope and the intercept of that line:

$$
x = (a, b), \qquad h_i(x) = a\, t_i + b, \qquad r_i(x) = a\, t_i + b - z_i .
$$

Here \(t_i\) is *where* we measured (it is known, not part of the state), and \(z_i\) is what we measured there. We generate the data ourselves from a true line \(a = 0.8\), \(b = 1.5\), plus Gaussian noise with \(\sigma = 0.6\), using a fixed random seed so every run gives the same points:

{{< code file="optimization/post00/line_fit.py" region="data" title="Generate noisy line data" >}}

The model, the residuals and the cost are three tiny functions that follow the definitions above word for word:

{{< code file="optimization/post00/line_fit.py" region="model" title="Model, residuals and cost" >}}

We will learn how to *find* the best line in [the next post](../post01a-linear-least-squares/). For now, the script uses `numpy.linalg.lstsq` and prints:

```text {title="Output: true vs best line"}
true x  = [0.8 1.5]
best x  = [0.7969 1.5833]
F(true) = 2.2048
F(best) = 2.1610
```

![Noisy points, the fitted line, and the residuals drawn as vertical segments](/images/numerical-optimization/post00/line_fit_residuals.png)

The pink segments are the residuals. Least squares picks the line that makes the sum of their squared lengths as small as possible. Note that the residuals are *vertical*, not perpendicular to the line: we assume the \(t_i\) are exact and only the \(z_i\) are noisy.

![The line-fit example with labels: black dots are the observations z_i, the blue line is the model h_i(x) = a t_i + b, a box gives the variables x = (a, b), and the residuals r_i = h_i(x) - z_i are drawn as springs, one highlighted, with the cost F as their total energy](/images/numerical-optimization/post00/vocabulary_annotated.png)

*The same fit with every word labelled: if each residual is a spring that stores ½ r_i² of energy, the least-squares line is where the springs leave it at rest, at the smallest total energy F.*

Try it yourself below. Move the line and watch its cost against the best line and the true line. Then add a faulty reading, and see how a weight of 1/25 ([post 00b, section 4](../post00b-weights-and-constraints/#4-trusting-some-measurements-more-the-information-matrix)) mostly stops one bad sensor from pulling the fit.

<details><summary style="cursor:pointer;margin:.5em 0">Interactive: move the line, add a faulty reading, watch the cost</summary>

<iframe src="/tools/line-fit-explorer/?lang=en" title="Interactive line-fit explorer: move the line, compare its cost with the best and the true line, and change how much each measurement is trusted" style="width:100%;height:700px;border:0" loading="lazy"></iframe>

<p><a href="/tools/line-fit-explorer/?lang=en">Open the interactive line-fit explorer in its own page</a>.</p>

</details>

One result may surprise you: the best line has a **lower** cost than the true line (2.1610 vs 2.2048). This is not a bug. The best line fits *this particular* noise as well as possible, and the true line does not care about our noise. With more data, the best line gets closer to the true one, but it fits the data it has, not the truth.

The script has a few `assert` checks right after the printout: moving the best \(x\) a little in any direction makes the cost worse, and the residuals of a line with an intercept sum to zero.

{{< code file="optimization/post00/line_fit.py" title="Full line-fit program" >}}

To run it:

```bash
python3 line_fit.py .
```

## 7. Notation for the Whole Series

We will use these symbols in every post:{{< sidenote >}}\(J = \partial r / \partial x\) ("partial r by partial x") is a table of slopes: how much each residual changes when we nudge each unknown. It has \(m\) rows (residuals) and \(n\) columns (unknowns).{{< /sidenote >}}{{< sidenote >}}The gradient \(g\) points uphill: for each unknown, how fast the cost rises if we nudge it.{{< /sidenote >}}{{< sidenote >}}\(H\) describes the curvature of the cost: how fast the slope itself changes.{{< /sidenote >}}{{< sidenote >}}\(\delta\) (delta) is a small step, and \(\leftarrow\) means "replace by". \(\boxplus\) ("box-plus") is addition that also wraps angles back into one turn.{{< /sidenote >}}

| symbol | meaning |
|---|---|
| \(x \in \mathbb{R}^n\) | the state (variables) |
| \(z_i\) | observation \(i\) |
| \(h_i(x)\) | measurement model: what we predict sensor \(i\) reads |
| \(r_i(x) = h_i(x) - z_i\) | residual (predicted minus measured); stacked: \(r(x) \in \mathbb{R}^m\) |
| \(\Omega_i = \Sigma_i^{-1}\) | information matrix (inverse covariance) |
| \(F(x) = \frac{1}{2}\sum_i r_i^\top \Omega_i r_i\) | cost; \(= \frac{1}{2}\lVert r \rVert^2\) when \(\Omega = I\) |
| \(J = \partial r / \partial x\) | Jacobian, an \(m \times n\) matrix ([post 01b](../post01b-nonlinear-least-squares/)) |
| \(g = J^\top \Omega r\) | gradient of \(F\) ([post 02](../post02a-gradient-descent/)) |
| \(H = J^\top \Omega J\) | Gauss-Newton approximation of the Hessian ([post 03](../post03a-gauss-newton-derived/)) |
| \(x \leftarrow x + \delta\) | update step; for poses \(x \leftarrow x \boxplus \delta\), with angle wrapping ([post 05](../post05a-pose-graph-residuals-and-jacobians/)) |

## Key Takeaways

* A line fit is the smallest least-squares problem: the state is \(x = (a, b)\), and the residuals \(r_i = a\, t_i + b - z_i\) are measured vertically, because only the \(z_i\) are noisy.
* With noisy data, the best fit is not the truth. It is the best explanation of the data we have.
* The notation table of section 7 is the one every later post uses.

{{< quiz >}}
- q: 'In the line fit, what is the state \(x\), and what are the \(t_i\)?'
  options:
    - '\(x = (t_1, \dots, t_{20})\), the places where we measured; \(a\) and \(b\) are known.'
    - '\(x = (a, b)\), the slope and the intercept; the \(t_i\) are known places.'
    - '\(x = (z_1, \dots, z_{20})\), the measurements; the \(t_i\) are their residuals.'
  answer: 1
  explain: 'The \(t_i\) are where we measured: known, not part of the state. The model \(h_i(x) = a\, t_i + b\) predicts what we should measure at the known place \(t_i\).'
- q: 'In the line fit, the best line has a lower cost than the true line (2.1610 vs 2.2048). Why?'
  options:
    - 'The best line fits this particular noise; the true line does not care about it.'
    - 'A small rounding bug in how `numpy.linalg.lstsq` solves the system.'
    - 'The true line was generated with a slightly wrong slope and intercept.'
  answer: 0
  explain: 'With noisy data, the best fit is the best explanation of the data we have, not the truth. More data brings it closer to the true line.'
- q: 'Why are the residuals in the line fit drawn vertical, not perpendicular to the line?'
  options:
    - 'Vertical segments are always shorter than perpendicular ones.'
    - 'Perpendicular residuals cannot be squared and added up.'
    - 'We assume the \(t_i\) are exact and only the \(z_i\) are noisy.'
  answer: 2
  explain: '\(r_i = a\, t_i + b - z_i\) only measures the error in \(z\), at the known place \(t_i\).'
- q: 'In the notation table, what is \(H = J^\top \Omega J\)?'
  options:
    - 'The information matrix of one measurement, \(\Sigma_i^{-1}\).'
    - 'The Gauss-Newton approximation of the Hessian.'
    - 'The gradient of \(F\), with the weights \(\Omega\).'
  answer: 1
  explain: 'It is the Hessian approximation of [post 03](../post03a-gauss-newton-derived/). The gradient is \(g = J^\top \Omega r\) ([post 02](../post02a-gradient-descent/)), and the information matrix is \(\Omega_i = \Sigma_i^{-1}\).'
{{< /quiz >}}

**Previous:** [Post 00b: Weights and Constraints](../post00b-weights-and-constraints/)
**Next:** [Post 01a: Linear Least Squares and the Normal Equations](../post01a-linear-least-squares/)
