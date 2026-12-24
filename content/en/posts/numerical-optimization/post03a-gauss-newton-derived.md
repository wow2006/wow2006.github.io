---
title: "Post 03a: Gauss-Newton, Derived"
date: 2026-11-10T12:00:00+03:00
weight: 8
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

Gradient descent in [post 02](../post02a-gradient-descent/) only knew the *slope* of the cost, so it could not tell a steep wall from a long valley floor, and it zig-zagged for 258 iterations. If we also knew the *curvature*, we could jump straight to the bottom of the local bowl. That is Newton's method. For least squares, there is a cheap and clever version of it that needs nothing more than the Jacobian we already have: **Gauss-Newton** (GN). We will derive it in two different ways and get the same equation; [post 03b](../post03b-gauss-newton-in-practice/) then runs it on the range-only problem, and breaks it on purpose.

## What We Will Learn

* Newton's method, and the exact Hessian of a least-squares cost.
* Gauss-Newton, derived twice: by dropping a term from Newton, and by solving the linearized problem.
* The pure GN algorithm: one linear solve per iteration, with no step size and no line search.

## Table of Contents

1. Newton's Method.
2. The Hessian of a Least-Squares Cost.
3. Derivation 1: Drop the Second-Order Term.
4. Derivation 2: Linearize, Then Solve.
5. The Algorithm.

---

## 1. Newton's Method

GD used a first-order (linear) model of the cost. Newton's method uses a second-order (quadratic) one. Around the current \(x\), the Taylor expansion of \(F\) to second order is:{{< sidenote >}}As in post 00, \(x\) is the list of unknowns and \(F(x)\) the cost: one number that says how bad the guess \(x\) is.{{< /sidenote >}}

$$
F(x + \delta) \approx F(x) + g^\top \delta + \frac{1}{2} \delta^\top \nabla^2 F(x)\, \delta ,
$$

where \(\nabla^2 F\) is the **Hessian**, the \(n \times n\) matrix of second derivatives. It describes the curvature: how fast the slope itself changes.{{< sidenote >}}\(\delta\) (delta) is the step we are about to take, a small change of \(x\). \(\approx\) means "approximately equal".{{< /sidenote >}}{{< sidenote >}}\(g\) is the gradient: the slope of the cost, pointing uphill. \(g^\top \delta\) multiplies matching entries of \(g\) and \(\delta\) and adds them up.{{< /sidenote >}}{{< sidenote >}}The \(\frac{1}{2}\) is part of Taylor's formula: the slope of \(\delta^2\) is \(2\delta\), and the \(\frac{1}{2}\) cancels that 2.{{< /sidenote >}}{{< sidenote >}}An \(n \times n\) matrix is a square table of numbers, with one row and one column per unknown.{{< /sidenote >}}

This model is a quadratic bowl in \(\delta\), and from post 01a we know how to find the bottom of a bowl: set its gradient to zero. That gives \(g + \nabla^2 F\, \delta = 0\), or:

$$
\nabla^2 F(x)\, \delta = -g .
$$

<img src="/images/numerical-optimization/post03/newton_iteration.svg" alt="A curve y = f(x) with its tangent line at the point (x_n, f(x_n)); the tangent crosses the x-axis at x_{n+1}" width="400" class="center">

*Newton's method as Newton first used it: to find a root, the \(x\) where a curve \(f(x)\) crosses zero. At the current guess \(x_n\), replace the curve by its tangent line and jump to where the tangent hits zero; that is the next guess \(x_{n+1}\). Minimizing a cost is the same job one level up: at the minimum, the slope \(g\) is zero. So we apply the tangent trick to the slope. The slope of the slope is the Hessian, and "where the tangent of \(g\) hits zero" is exactly the equation above.*

<small>Image: Olegalexandrov (original) and Pbroks13 (vector version), via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Newton_iteration.svg), public domain. Modified: no.</small>

Solve it, take the step, repeat. On a true quadratic, Newton lands on the minimum in one step, whatever the condition number. Near a minimum of any smooth function, it converges *quadratically*: the number of correct digits roughly doubles each iteration. The steep-wall-versus-flat-floor problem of GD is gone, because the Hessian measures both curvatures and scales the step for each direction separately.

<img src="/images/numerical-optimization/post03/newton_vs_gradient_descent.svg" alt="Contour lines of a cost; a green curved path (gradient descent) and a red, more direct path (Newton's method) from the same start to the minimum x" width="300" class="center">

*Gradient descent (green) and Newton's method (red) from the same start, both drawn with very small steps, so each path looks like a smooth curve. Gradient descent follows the steepest slope, which bends with the contour lines; Newton's method also uses the curvature and heads much more directly to the minimum \(x\).*

<small>Image: Oleg Alexandrov, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Newton_optimization_vs_grad_descent.svg), public domain. Modified: no.</small>

The price: we need the Hessian.

**A little history.** The two names in "Gauss-Newton" belong to people born more than a century apart. Isaac Newton described his method for finding the roots of an equation around 1669; Joseph Raphson published a simpler version in 1690, which is why it is also called Newton-Raphson. Carl Friedrich Gauss used least squares in 1801 to predict where the newly found dwarf planet Ceres would reappear after it was lost in the Sun's glare, and published the method in 1809 (Adrien-Marie Legendre had published it first, in 1805). The method of this post puts the two together: Newton's tangent trick, applied to Gauss's sum of squares.

<div style="display: flex; gap: 1.5rem; justify-content: center; flex-wrap: wrap; text-align: center;">
<figure style="margin: 0;"><img src="/images/numerical-optimization/post03/newton.jpg" alt="Portrait of Isaac Newton by James Thornhill after Godfrey Kneller, 1689" width="150"><figcaption>Isaac Newton (1643&ndash;1727)</figcaption></figure>
<figure style="margin: 0;"><img src="/images/numerical-optimization/post03/gauss.jpg" alt="Portrait of Carl Friedrich Gauss by Gottlieb Biermann, 1887" width="150"><figcaption>Carl Friedrich Gauss (1777&ndash;1855)</figcaption></figure>
</div>

<small>Image (Newton): James Thornhill after Godfrey Kneller (1689), via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:GodfreyKneller-IsaacNewton-1689.jpg), public domain. Modified: scaled down to 300 px wide.<br>
Image (Gauss): Gottlieb Biermann, 1887, after Christian Albrecht Jensen, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Carl_Friedrich_Gauss.jpg), public domain. Modified: scaled down to 300 px wide.</small>

## 2. The Hessian of a Least-Squares Cost

Let us compute it (with \(\Omega = I\)).{{< sidenote >}}\(\Omega\) (omega) weights each measurement by how much we trust it. \(\Omega = I\) means all weights are equal: \(I\) is the matrix version of the number 1.{{< /sidenote >}} From post 02, the gradient is{{< sidenote >}}\(\partial F / \partial x_j\) is a partial derivative: how much \(F\) changes when we nudge only the unknown \(x_j\). \(\partial^2\) means doing that twice.{{< /sidenote >}}

$$
\frac{\partial F}{\partial x_j} = \sum_i r_i \frac{\partial r_i}{\partial x_j} .
$$

Differentiate once more, with respect to \(x_k\).{{< sidenote >}}\(\sum_i\) means "add up over all residuals \(i\)", and \(r_i\) is residual number \(i\) (predicted minus measured). \(j\) and \(k\) are counters too: \(x_k\) is unknown number \(k\).{{< /sidenote >}} By the product rule, there are two terms:

$$
\frac{\partial^2 F}{\partial x_j \partial x_k} = \sum_i \frac{\partial r_i}{\partial x_k}\frac{\partial r_i}{\partial x_j} + \sum_i r_i \frac{\partial^2 r_i}{\partial x_j \partial x_k} .
$$

The first sum is entry \((j, k)\) of \(J^\top J\). The second one uses the Hessian of each residual, \(\nabla^2 r_i\). So:

$$
\nabla^2 F = \underbrace{J^\top J}_{\text{first derivatives only}} + \underbrace{\sum_i r_i \, \nabla^2 r_i}_{S \text{: second derivatives}} .
$$

We will call the second term \(S\).

## 3. Derivation 1: Drop the Second-Order Term

Gauss-Newton is Newton's method with \(S\) thrown away:{{< sidenote >}}In the formula below, \(\Rightarrow\) means "which leads to", and the box marks the result to remember.{{< /sidenote >}}

$$
\nabla^2 F \approx J^\top J
\qquad\Rightarrow\qquad
\boxed{J^\top J\, \delta = -J^\top r}
$$

With an information matrix, the same steps give \(H = J^\top \Omega J\) and \(H\delta = -J^\top \Omega r = -g\). This \(H\) is the **Gauss-Newton approximation of the Hessian**, and it is the \(H\) you will see in every SLAM paper.

Why is dropping \(S\) a good idea? Three reasons:

1. **It is free.** \(J^\top J\) needs only the Jacobian, which we already compute for the gradient. \(S\) needs a second-derivative matrix *for every residual*, which is expensive and easy to get wrong.
2. **It is small when the fit is good.** Each \(\nabla^2 r_i\) is multiplied by its residual \(r_i\). Near a solution that fits the data well, the residuals are small, so \(S\) is small, and \(J^\top J\) is close to the true Hessian.
3. **It always points downhill.** \(J^\top J\) is positive semi-definite (\(v^\top J^\top J v = \lVert Jv \rVert^2 \ge 0\)).{{< sidenote >}}\(\lVert Jv \rVert\) is the length of the vector \(Jv\). A squared length can never be negative.{{< /sidenote >}} If it is invertible, \(g^\top \delta = -g^\top (J^\top J)^{-1} g < 0\), so \(\delta\) is a descent direction.{{< sidenote >}}\(^{-1}\) means inverse, the matrix version of "divide by": \((J^\top J)^{-1}\) undoes multiplication by \(J^\top J\).{{< /sidenote >}} The full Hessian can have negative curvature far from the minimum, and then Newton's step can point uphill.

## 4. Derivation 2: Linearize, Then Solve

Now the second route, which we already prepared at the end of post 01b. Replace each residual by its linear model:

$$
r(x + \delta) \approx r(x) + J\delta .
$$

Then the cost becomes

$$
F(x + \delta) \approx \frac{1}{2} \lVert J\delta + r \rVert^2 ,
$$

which is a *linear* least-squares problem in \(\delta\), of the form \(\lVert A\delta - b \rVert^2\) with \(A = J\) and \(b = -r\). The normal equations \(A^\top A \delta = A^\top b\) from post 01a give:

$$
J^\top J\, \delta = -J^\top r .
$$

The same equation. This second view is the more useful one in practice:

* GN does not approximate \(F\) directly. It approximates the **residuals** linearly, and then solves the resulting least-squares problem *exactly*.
* So each GN iteration is just a linear least-squares solve. We can use Cholesky on \(J^\top J\), or QR on \(J\) when the conditioning is bad, exactly like in post 01a.
* The approximation is good when the residual functions are close to linear over the length of the step. It does not care whether the residuals are *small*. But derivation 1 shows that it *does* care, through \(S\), and [section 7](../post03b-gauss-newton-in-practice/#7-when-is-gn-fast-the-dropped-term-decides) (post 03b) will make this precise.

## 5. The Algorithm

{{< code file="optimization/post03/gauss_newton.py" region="gn" title="Gauss-Newton loop" >}}

Compared with GD, the only change is how the step is computed: instead of \(-\alpha g\), we solve the \(n \times n\) system \(H\delta = -g\). There is no step size and no line search. This is the *pure* Gauss-Newton method, the textbook version. It trusts its model completely and takes the full step, even if the cost goes up. Keep that in mind for [section 8](../post03b-gauss-newton-in-practice/#8-when-gn-fails) (post 03b). The stopping rules are the same as for GD.

In [post 03b](../post03b-gauss-newton-in-practice/), we run it on the range-only problem.

## Key Takeaways

* The Hessian of a least-squares cost is \(J^\top J + S\), with \(S = \sum_i r_i \nabla^2 r_i\). Gauss-Newton drops \(S\) and solves \(J^\top \Omega J\, \delta = -J^\top \Omega r\).
* The same equation comes from linearizing the residuals and solving the linear least-squares problem exactly. Each GN iteration is a linear solve.
* Pure GN takes the full step \(H\delta = -g\) every time: no step size, no line search. When \(J^\top J\) is invertible, that step always points downhill.

{{< quiz >}}
- q: 'On a true quadratic cost, how many steps does Newton''s method need?'
  options:
    - 'One, whatever the condition number.'
    - 'About \(\kappa\) steps, like gradient descent.'
    - 'Two: one per curvature direction.'
  answer: 0
  explain: 'The quadratic model is then exact, so its minimum is the minimum. Near a minimum of any smooth function, Newton converges quadratically: the number of correct digits roughly doubles each iteration.'
- q: 'Who published the method of least squares first?'
  options:
    - 'Isaac Newton, around 1669.'
    - 'Carl Friedrich Gauss, in 1801.'
    - 'Adrien-Marie Legendre, in 1805.'
  answer: 2
  explain: 'Gauss used least squares in 1801 to predict where Ceres would reappear, but he published the method in 1809, after Legendre.'
- q: 'The Hessian of a least-squares cost is \(J^\top J + S\). Which part does Gauss-Newton keep?'
  options:
    - 'Only \(S = \sum_i r_i \nabla^2 r_i\), the part that holds the second derivatives.'
    - 'Only \(J^\top J\), the part that needs nothing beyond the first derivatives.'
    - 'Both \(J^\top J\) and \(S\), so its step is exactly the Newton step.'
  answer: 1
  explain: '\(J^\top J\) needs only the Jacobian, which we already compute for the gradient. \(S\) needs a second-derivative matrix for every residual, which is expensive and easy to get wrong. GN throws it away and solves \(J^\top J\, \delta = -J^\top r\).'
- q: 'Why does the Gauss-Newton step always point downhill when \(J^\top J\) is invertible?'
  options:
    - 'Because \(J^\top J\) is positive semi-definite, so \(g^\top \delta = -g^\top (J^\top J)^{-1} g < 0\).'
    - 'Because the residuals are small near a good fit, so dropping \(S\) costs nothing.'
    - 'Because GN runs a backtracking line search after every step, as gradient descent does.'
  answer: 0
  explain: 'For every \(v\), \(v^\top J^\top J v = \lVert Jv \rVert^2 \ge 0\), and the argument holds even when the residuals are large. The full Hessian can have negative curvature far from the minimum, and then the Newton step can point uphill.'
- q: 'In the second derivation (linearize, then solve), what is one Gauss-Newton iteration?'
  options:
    - 'A step of size \(\alpha\) along \(-g\), with \(\alpha\) chosen by a line search.'
    - 'A Newton step that uses the second derivatives of every residual.'
    - 'A linear least-squares solve, \(\min_\delta \lVert J\delta + r \rVert^2\).'
  answer: 2
  explain: 'It has the form \(\lVert A\delta - b \rVert^2\) with \(A = J\) and \(b = -r\). GN approximates the residuals linearly and then solves the resulting least-squares problem exactly, with Cholesky on \(J^\top J\) or QR on \(J\), as in post 01a.'
{{< /quiz >}}

**Previous:** [Post 02b: Why Gradient Descent Zig-Zags](../post02b-why-gradient-descent-zig-zags/)
**Next:** [Post 03b: Gauss-Newton in Practice](../post03b-gauss-newton-in-practice/)
