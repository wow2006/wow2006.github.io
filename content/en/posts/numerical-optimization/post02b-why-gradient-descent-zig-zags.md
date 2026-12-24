---
title: "Post 02b: Why Gradient Descent Zig-Zags"
date: 2026-11-10T11:30:00+03:00
weight: 7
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

This is part two of post 02. In [post 02a](../post02a-gradient-descent/), we derived the gradient \(g = J^\top \Omega r\), stepped along \(-g\) with a backtracking line search, and watched gradient descent (GD) need 258 iterations to zig-zag down the curved valley of the range-only problem. Here we see exactly why it is slow: linear convergence and the condition number.

## What We Will Learn

* Why GD zig-zags, and what *linear convergence* means.
* How the condition number decides the speed, measured on two problems.

## Table of Contents

5. Why It Zig-Zags: Linear Convergence and the Condition Number.
6. The Full Program.

---

## 5. Why It Zig-Zags: Linear Convergence and the Condition Number

Close to the minimum, any smooth cost looks like a quadratic bowl, with curvatures given by the eigenvalues of the Hessian, \(\lambda_{\min}\) and \(\lambda_{\max}\).{{< sidenote >}}The Hessian is the table of second derivatives: how curved the cost is. Each eigenvalue \(\lambda\) (lambda) is its curvature along one main direction of the bowl. (In [post 04](../post04a-levenberg-marquardt/), the same letter gets a different job.){{< /sidenote >}} Imagine a long, thin bowl:

* Across the bowl (the \(\lambda_{\max}\) direction), the walls are steep. With a step size above \(2/\lambda_{\max}\), the step in that direction would bounce up the other wall higher than we started. So the step size must stay below about \(2/\lambda_{\max}\).
* Along the bowl (the \(\lambda_{\min}\) direction), the floor is almost flat. With a step of about \(1/\lambda_{\max}\), we only remove a fraction \(\lambda_{\min}/\lambda_{\max} = 1/\kappa\) of the remaining error per step.

One step size must serve both directions, and the steep one wins. The classic result for GD on a quadratic (with the best possible step size) is that the error shrinks per iteration by at most

$$
\frac{\kappa - 1}{\kappa + 1}, \qquad \kappa = \frac{\lambda_{\max}}{\lambda_{\min}},
$$

and the cost gap, which is quadratic in the error, by the square of that. If \(\kappa = 1\) (a round bowl), one step is enough. If \(\kappa = 1000\), each step removes only about 0.2% of the error.

Let us check this on our problem. Near the minimum, the Hessian is close to \(J^\top J\) ([post 03](../post03a-gauss-newton-derived/#2-the-hessian-of-a-least-squares-cost) explains why), so the script computes its eigenvalues there:

{{< code file="optimization/post02/gradient_descent.py" region="rate" title="Predict the convergence rate" >}}

```text {title="Output: predicted vs measured rate"}
eig(J^T J) at x* = [0.134 3.866], kappa = 28.9
predicted rate ((k-1)/(k+1))^2 = 0.871, measured (iter 100->200) = 0.865
```

The prediction and the measurement agree well. The valley is 29 times more curved across than along, and so each GD step only keeps about 87% of the cost gap, that is, it removes 13%. To remove 12 orders of magnitude, we need about \(\ln(10^{-12}) / \ln(0.87) \approx 200\) steps, which is what we saw.{{< sidenote >}}\(\ln\) is the natural logarithm. Here it simply counts how many times we must multiply by 0.87 to shrink the gap by a factor \(10^{12}\).{{< /sidenote >}}

The beacon geometry causes this. All four beacons are on one side, so the ranges pin down the *distance* to them well, but the *direction* poorly. Bad geometry means a high condition number, and a high condition number means slow GD.

**A second test: the line fit.** The condition number of the line fit was 223 in post 01a. A well-known trick reduces it: center the input, \(t \to t - \bar{t}\).{{< sidenote >}}\(\bar t\) ("t bar") is the average of all the \(t_i\). Subtracting it slides the data so that it is centered on zero.{{< /sidenote >}} This does not change the problem (the fitted line is the same, only the intercept is measured at \(\bar t\) instead of at 0), but it makes the two columns of \(A\) uncorrelated:

{{< code file="optimization/post02/gradient_descent.py" region="kappa" title="Raw vs centered line fit" >}}

```text {title="Output: raw vs centered line fit"}
GD on the line fit (tolerance |g| < 1e-5):
  raw t       kappa(A^T A) =   223.2   iterations = 1331
  centered t  kappa(A^T A) =     7.7   iterations = 54
```

Same data, same answer, same algorithm. (In this demo, we stop at \(\lVert g \rVert_\infty < 10^{-5}\). With the \(10^{-8}\) of post 02a, rounding errors would stall both runs first, and the counts would change from machine to machine.) The condition number dropped 29 times, and the number of iterations dropped about 25 times. This is the main lesson of GD: its speed is not set by how hard the problem is, but by how badly *scaled* it is. Rescaling the variables (called *preconditioning*) helps a lot, but finding a good scaling by hand for a problem with thousands of variables is not realistic.

In a pose graph, angles and positions have different units and different information weights, and the graph is long and thin. Its condition number is huge. In [post 05](../post05c-pose-graph-benchmark-gd-gn-lm/), we will see what that does to GD. The fix is to use the curvature itself to choose the step, and that is Gauss-Newton, next.

## 6. The Full Program

{{< code file="optimization/post02/gradient_descent.py" title="Full gradient descent program" >}}

```bash
python3 gradient_descent.py .
```

## Key Takeaways

* GD converges *linearly*: the cost gap shrinks by about the same factor each step, roughly \(((\kappa-1)/(\kappa+1))^2\). We predicted 0.871 and measured 0.865.
* In a narrow valley (high condition number), GD zig-zags across instead of walking along. Our 2-variable problem needed 258 iterations; centering the line-fit data cut GD's iterations from 1331 to 54.

{{< quiz >}}
- q: 'In a long, thin bowl, why must the GD step size stay below about \(2/\lambda_{\max}\)?'
  options:
    - 'Otherwise the line search fails and never finds a step.'
    - 'Because \(\lambda_{\min}\) is too small to allow a larger step size.'
    - 'A larger step size makes the step across the steep direction bounce higher than it started.'
  answer: 2
  explain: 'One step size must serve both directions, and the steep one wins: along the flat floor, a step of about \(1/\lambda_{\max}\) removes only a fraction \(1/\kappa\) of the error.'
- q: 'On a quadratic bowl with condition number \(\kappa = 1000\), about how much of the error does one GD step remove?'
  options: ['About 0.2%', 'About 13%', 'About 50%', 'All of it']
  answer: 0
  explain: 'The error shrinks per step by at most \((\kappa - 1)/(\kappa + 1) = 999/1001\). Only a round bowl, \(\kappa = 1\), is solved in one step.'
- q: 'Near the minimum of the range-only problem, \(\kappa = 28.9\). What does that predict for GD, and what was measured?'
  options:
    - 'Each step removes about 87% of the cost gap: 0.871 predicted, 0.865 measured.'
    - 'Each step keeps about 87% of the cost gap: 0.871 predicted, 0.865 measured.'
    - 'Each step keeps about 93% of the cost gap: 0.933 predicted, 0.930 measured.'
  answer: 1
  explain: 'The cost-gap factor is \(((\kappa-1)/(\kappa+1))^2 = 0.871\): each step keeps 87% and removes 13%. (0.933 is \((\kappa-1)/(\kappa+1)\), the factor for the error, not for the cost gap.) Removing 12 orders of magnitude at that rate takes about 200 steps, which is what GD needed.'
- q: 'Why is the range-only problem badly conditioned?'
  options:
    - 'The noise on the ranges is too large, about 0.3 m for every beacon.'
    - 'The start \((-2, 8)\) is too far from the minimum at \((6.66, 5.34)\).'
    - 'All four beacons are on one side: ranges fix the distance well, the direction poorly.'
  answer: 2
  explain: 'Bad geometry means a high condition number, and a high condition number means slow GD.'
- q: 'Centering the line-fit input, \(t \to t - \bar t\), cut the GD iterations from 1331 to 54. Why?'
  options:
    - 'It lowers \(\kappa(A^\top A)\) from 223 to 7.7: the same problem, better scaled.'
    - 'It turns the problem into an easier one, with a different fitted line.'
    - 'It removes the noise from the data, so GD has an easier fit.'
  answer: 0
  explain: 'The fitted line is the same; only the intercept is measured at \(\bar t\). The speed of GD is set by how badly scaled the problem is, not by how hard it is.'
{{< /quiz >}}

**Previous:** [Post 02a: Gradient Descent and the Line Search](../post02a-gradient-descent/)
**Next:** [Post 03a: Gauss-Newton, Derived](../post03a-gauss-newton-derived/)
