---
title: "Post 02a: Gradient Descent and the Line Search"
date: 2026-11-10T11:00:00+03:00
weight: 6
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

At the end of [post 01b](../post01b-nonlinear-least-squares/), we saw that nonlinear least squares has no formula for the answer. We have to search: start somewhere, and improve step by step. The simplest search there is: look at which way is downhill, and take a step that way. That is **gradient descent** (GD). In this post, we derive it for least squares, add a line search so it never makes things worse, and watch it zig-zag down the curved valley of our range-only problem. [Post 02b](../post02b-why-gradient-descent-zig-zags/) then shows exactly why it is slow.

## What We Will Learn

* How to derive the gradient of the least-squares cost: \(g = J^\top \Omega r\).{{< sidenote >}}\(g\) is the gradient: for each unknown, how fast the cost rises if we nudge it. It points uphill, so \(-g\) points downhill.{{< /sidenote >}}{{< sidenote >}}\(J\) is the Jacobian, a table of slopes of the residuals. \(J^\top\) ("J transpose") is that table turned on its side: rows become columns.{{< /sidenote >}}{{< sidenote >}}\(r\) is the list of residuals (predicted minus measured), and \(\Omega\) (omega) weights each one by how much we trust its sensor.{{< /sidenote >}}
* Why \(-g\) is the steepest way down.
* How to pick the step size with a backtracking (Armijo) line search.
* GD on the range-only problem, and what its zig-zag path looks like.

## Table of Contents

1. The Gradient of a Least-Squares Cost.
2. The Steepest Way Down.
3. How Big a Step? Backtracking Line Search.
4. GD on the Range-Only Problem.

---

## 1. The Gradient of a Least-Squares Cost

The **gradient** \(\nabla F(x)\) is the vector of partial derivatives of \(F\). Each entry says how fast the cost rises if we nudge one variable. We will call it \(g\).

Start with \(\Omega = I\):{{< sidenote >}}\(I\) is the identity matrix, the matrix version of the number 1. \(\Omega = I\) means every measurement gets the same weight.{{< /sidenote >}}

$$
F(x) = \frac{1}{2} \sum_i r_i(x)^2 .
$$

Take the derivative with respect to one variable \(x_j\).{{< sidenote >}}\(\sum_i\) means "add up over all measurements \(i\)". Small letters like \(i\) and \(j\) are just counters: \(x_j\) is unknown number \(j\).{{< /sidenote >}} By the chain rule, the derivative of \(\frac{1}{2} r_i^2\) is \(r_i \cdot \partial r_i / \partial x_j\) (the \(\frac{1}{2}\) cancels the 2, as promised in post 00):{{< sidenote >}}\(\partial r_i / \partial x_j\) is a partial derivative: how much \(r_i\) changes when we nudge only \(x_j\), keeping the other unknowns fixed.{{< /sidenote >}}

$$
\frac{\partial F}{\partial x_j} = \sum_i r_i \, \frac{\partial r_i}{\partial x_j} = \sum_i J_{ij}\, r_i .
$$

The sum over \(i\) of \(J_{ij} r_i\) is entry \(j\) of the matrix-vector product \(J^\top r\). So, for all \(j\) at once:

$$
\boxed{g = \nabla F(x) = J^\top r}
$$

With an information matrix, the cost is \(\frac{1}{2} \sum_i r_i^\top \Omega_i r_i\), and the same steps give \(g = J^\top \Omega\, r\) (where \(\Omega\) is block-diagonal with the \(\Omega_i\) on its diagonal). In code, we usually *whiten* the problem instead: multiply each residual and its Jacobian rows by \(\Omega_i^{1/2}\). Then \(\Omega\) disappears and every formula looks like the \(\Omega = I\) case. We will do that in [post 05](../post05a-pose-graph-residuals-and-jacobians/).

Notice what we need: only the residuals and the Jacobian. We already have both from post 01b. For our range-only problem, the gradient is one line:

{{< code file="optimization/post02/gradient_descent.py" region="gradient" title="Gradient of the range-only cost" >}}

The script checks it against finite differences of \(F\).

## 2. The Steepest Way Down

Stand at \(x\) and take a tiny step in direction \(d\) (a unit vector).{{< sidenote >}}Below, \(\epsilon\) (epsilon) is the tiny length of that step, and \(g^\top d\) multiplies matching entries of \(g\) and \(d\) and adds them up. \(\approx\) means "approximately equal".{{< /sidenote >}} By the first-order Taylor expansion, the cost changes by about:

$$
F(x + \epsilon d) - F(x) \approx \epsilon\, g^\top d .
$$

To go down as fast as possible, we want \(g^\top d\) as negative as possible. A dot product of two vectors is smallest when they point in opposite directions, so the best \(d\) is \(-g / \lVert g \rVert\).{{< sidenote >}}\(\lVert g \rVert\) is the length of the vector \(g\). Dividing by it keeps the direction and makes the length 1.{{< /sidenote >}} The negative gradient is the **direction of steepest descent**. This gives the update:

$$
x \leftarrow x - \alpha\, g ,
$$

where \(\alpha > 0\) is the **step size** (in machine learning, it is called the *learning rate*).{{< sidenote >}}The arrow \(\leftarrow\) means "replace by": compute the right side, then store the result in \(x\).{{< /sidenote >}}

<img src="/images/numerical-optimization/post02/gradient_descent_commons.svg" alt="Contour lines of a bowl-shaped cost with gradient-descent steps x0, x1, x2, x3, x4 heading toward the centre" width="360" class="center">

*Gradient descent on a round bowl. The blue lines are contour lines (points of equal cost), and each red arrow is one step, \(x_0 \to x_1 \to x_2 \to \dots\), straight downhill. The steepest direction always crosses the contour line at a right angle. On a round bowl like this, that points almost straight at the minimum; [section 5](../post02b-why-gradient-descent-zig-zags/#5-why-it-zig-zags-linear-convergence-and-the-condition-number) (post 02b) shows what happens in a narrow one.*

<small>Image: Zerodamage, based on a figure by Oleg Alexandrov, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Gradient_descent.svg), public domain. Modified: no.</small>

## 3. How Big a Step? Backtracking Line Search

The direction is easy. The step size is the hard part.

* Too small, and we crawl.
* Too big, and we jump over the valley and land higher than where we started.

And the "right" size changes from place to place. So instead of fixing \(\alpha\), we search for a good one at every iteration. This is a **line search**: we search along the line \(x - \alpha g\) for a good \(\alpha\).

What counts as good? Not just "the cost went down". A step that reduces the cost by \(10^{-15}\) technically went down, but it is useless. The **Armijo condition** asks for a reduction that is at least a small fraction \(c\) of what the slope promised:

$$
F(x - \alpha g) \le F(x) - c\, \alpha\, \lVert g \rVert^2 , \qquad c = 10^{-4} .
$$

The term \(\alpha \lVert g \rVert^2\) is the drop that the linear model predicts. We ask for at least 0.01% of it. (Small \(c\) is the standard choice. The condition mainly rules out steps that are too long.)

**Backtracking** is the simplest way to satisfy it: try a step, and while the Armijo condition fails, halve \(\alpha\). Because \(-g\) points downhill, a small enough \(\alpha\) always works, so the loop always ends.

One small trick: at each iteration, we start from twice the last accepted step, not from 1. If the last step was fine, the next one probably is too, and this way the step can also grow again when the valley gets wider.

{{< code file="optimization/post02/gradient_descent.py" region="gd" title="Gradient descent with backtracking" >}}

Stopping rules: we stop when the gradient is tiny (\(\lVert g \rVert_\infty < 10^{-8}\)), when the step is tiny (\(< 10^{-10}\)), or after 1000 iterations.{{< sidenote >}}\(\lVert g \rVert_\infty\) is the largest entry of \(g\), ignoring its sign.{{< /sidenote >}} We will use the same rules for Gauss-Newton and Levenberg-Marquardt (which adds one more, see [post 04a](../post04a-levenberg-marquardt/#6-the-algorithm)), so the comparison in [post 04](../post04b-levenberg-marquardt-in-practice/#8-three-methods-one-problem) is fair.

## 4. GD on the Range-Only Problem

We use the same four beacons and the same noisy ranges as in post 01b, and start at \((-2, 8)\), far from the minimum at \((6.66, 5.34)\):

```text {title="Output: gradient descent run"}
start [-2.  8.], F = 7.5966
GD: 258 iterations, x = [6.661476 5.342091], F = 0.01802162
scipy least_squares: x = [6.661477 5.342091], F = 0.01802162
  iter    0: F - F* = 7.579e+00
  iter    1: F - F* = 6.562e+00
  iter    2: F - F* = 5.725e+00
  iter    5: F - F* = 3.598e+00
  iter   10: F - F* = 1.656e+00
  iter   50: F - F* = 4.387e-03
  iter  100: F - F* = 2.838e-06
  iter  200: F - F* = 1.489e-12
```

It works: GD reaches the same minimum as SciPy's solver. But it needs 258 iterations for a problem with only two unknowns. The path shows why:

![Gradient descent path on the range-only cost contours: a zig-zag down the curved valley](/images/numerical-optimization/post02/gd_path.png)

GD never walks *along* the valley. At each point, the steepest direction points mostly *across* the valley, toward the nearest wall. So it steps across, overshoots a bit, and the next gradient points back across. The result is a zig-zag that makes only a little progress along the valley floor with each step. The zoom on the right shows that the zig-zag continues all the way to the minimum.

![Cost gap F - F* vs iteration for gradient descent, a straight line on a log scale](/images/numerical-optimization/post02/gd_cost.png)

On a log scale, the cost gap is a straight line. A straight line on a log plot means the error is multiplied by the same factor at every step. This is called **linear convergence**. (The wiggle at the very end is rounding noise: we are at the limit of double precision.)

Why GD zig-zags, and what sets that factor, is the topic of [post 02b](../post02b-why-gradient-descent-zig-zags/).

## Key Takeaways

* The gradient of a least-squares cost is \(g = J^\top \Omega r\): only residuals and the Jacobian are needed.
* Gradient descent steps along \(-g\). A backtracking line search with the Armijo condition picks a step that is guaranteed to lower the cost enough.
* On the range-only problem, GD reaches the same minimum as SciPy, but needs 258 iterations for two unknowns: it zig-zags across the valley, and its cost gap falls on a straight line on a log plot (linear convergence).

{{< quiz >}}
- q: 'What is the gradient of the least-squares cost \(F(x) = \frac{1}{2} \sum_i r_i(x)^2\)?'
  options: ['\(J r\)', '\(J^\top r\)', '\(J^\top J\)']
  answer: 1
  explain: 'By the chain rule, \(\partial F / \partial x_j = \sum_i J_{ij} r_i\), which is entry \(j\) of \(J^\top r\). With an information matrix, it becomes \(J^\top \Omega r\).'
- q: 'Why does gradient descent step along \(-g\)?'
  options:
    - 'Because it always points straight at the minimum of the cost.'
    - 'Because it is the only direction in which the cost goes down.'
    - 'Because \(g^\top d\) is most negative when \(d\) points opposite to \(g\).'
  answer: 2
  explain: 'That makes \(-g\) the direction of steepest descent. It points almost straight at the minimum only on a round bowl; in a narrow valley, it points mostly across the valley.'
- q: 'What does the Armijo condition ask of a step size \(\alpha\)?'
  options:
    - 'That the cost drops by at least a fraction \(c\) of the predicted drop \(\alpha \lVert g \rVert^2\).'
    - 'Only that the cost goes down, \(F(x - \alpha g) < F(x)\), by any amount at all.'
    - 'That the gradient at the new point \(x - \alpha g\) is exactly zero.'
  answer: 0
  explain: 'With \(c = 10^{-4}\), we ask for at least 0.01% of the predicted drop. Backtracking halves \(\alpha\) until the condition holds.'
- q: 'Why does GD zig-zag down the curved valley of the range-only problem?'
  options:
    - 'Because the line search halves the step too often, so steps stay too short.'
    - 'Because the steepest direction points mostly across the valley, not along it.'
    - 'Because the step size is fixed at 1, so every step overshoots the floor.'
  answer: 1
  explain: 'It steps across, overshoots a bit, and the next gradient points back across. Each step makes only a little progress along the valley floor.'
{{< /quiz >}}

**Previous:** [Post 01b: Nonlinear Least Squares and Linearization](../post01b-nonlinear-least-squares/)
**Next:** [Post 02b: Why Gradient Descent Zig-Zags](../post02b-why-gradient-descent-zig-zags/)
