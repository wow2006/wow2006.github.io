---
title: "Post 00b: Weights and Constraints"
date: 2026-11-10T09:30:00+03:00
weight: 2
aliases:
  - /posts/numerical-optimization/post00b-weights-constraints-and-a-first-fit/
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

This is part two of post 00. In [post 00a](../post00a-the-least-squares-problem/), we defined the state \(x\), the measurements \(z_i\), the residuals \(r_i\) and the cost \(F\). Here we add weights and clear up the word "constraint"; [post 00c](../post00c-a-first-fit-and-notation/) fits a first line.

## What We Will Learn

* What the *information matrix* is, and why some measurements count more than others.
* The two meanings of the word *constraint*, and which one this series is about.

## Table of Contents

4. Trusting Some Measurements More: the Information Matrix.
5. Two Meanings of "Constraint".

---

## 4. Trusting Some Measurements More: the Information Matrix

Not all sensors are equally good. A laser rangefinder may be accurate to 1 cm; wheel odometry may be off by 5 cm per meter. If we add their squared residuals with the same weight, the bad sensor can pull the answer as much as the good one.

The fix is to weight each residual by how much we trust it. If measurement \(i\) has noise with covariance \(\Sigma_i\) (for a single number, \(\Sigma_i = \sigma_i^2\), the variance), we use its inverse:{{< sidenote >}}Careful: this \(\Sigma_i\) is not a sum. It is the covariance: how spread out sensor \(i\)'s noise is. Its small cousin \(\sigma\) (sigma) is the standard deviation, the typical size of the noise.{{< /sidenote >}}{{< sidenote >}}\(^{-1}\) means inverse. For one number, it is "one over": \(4^{-1} = 1/4\). So small noise gives a big weight.{{< /sidenote >}}

$$
\Omega_i = \Sigma_i^{-1}.
$$

\(\Omega_i\) is called the **information matrix**. Small noise means big information. The cost becomes:

$$
F(x) = \frac{1}{2} \sum_i r_i(x)^\top \, \Omega_i \, r_i(x).
$$

For a single number, this is just \(\frac{1}{2} \sum_i r_i^2 / \sigma_i^2\): each residual is measured in units of its own standard deviation.{{< sidenote >}}\(^\top\) (transpose) turns a column of numbers into a row. \(r^\top \Omega\, r\) is a weighted sum of the squared entries of \(r\) when \(\Omega\) is diagonal (independent noise); a full \(\Omega\) also adds cross terms \(r_j \Omega_{jk} r_k\) with \(j \ne k\). With all weights 1, it is just \(\lVert r \rVert^2\).{{< /sidenote >}} A 5 cm error on a sensor with \(\sigma = 1\) cm counts as "5 sigmas", which is a lot. The same 5 cm error on a sensor with \(\sigma = 5\) cm counts as "1 sigma", which is normal.

When all measurements are equally good, \(\Omega_i = I\) (the identity matrix) and we are back to \(\frac{1}{2}\lVert r \rVert^2\).{{< sidenote >}}\(I\) is the matrix version of the number 1: multiplying by it changes nothing.{{< /sidenote >}} Apart from the robot picture in post 00a, posts 00 to 04 use \(\Omega = I\) to keep the math short. In [post 05](../post05a-pose-graph-residuals-and-jacobians/), the pose graph has position and angle residuals with very different units, and \(\Omega\) becomes important.

### What is covariance, really?

**Covariance is a number (or a small table of numbers) that says how much a measurement wanders around the truth.** Imagine measuring a target that is exactly 0 cm away, many times. A good sensor gives answers close to 0; a bad one gives answers all over the place. The *variance* \(\sigma^2\) is the average squared distance of the answers from the truth. Small variance means a narrow bump, large variance means a wide one:

![Two bell curves centred on zero: a tall narrow one for sigma = 1 cm and a short wide one for sigma = 5 cm, with the weight 1/sigma^2 in the legend](/images/numerical-optimization/post00/covariance_1d.png)

*The narrow sensor (blue) has variance 1 and weight 1. The wide sensor (orange) has variance 25 and weight 1/25, so its squared residuals count 25 times less.*

That is the whole idea for one number. When a measurement has *several* numbers (for example an \(x\) and a \(y\) position), noise in one can be linked to noise in the other, so we need a table. For two numbers it is a \(2 \times 2\) matrix:

$$
\Sigma = \begin{pmatrix} \sigma_x^2 & \sigma_{xy} \\ \sigma_{xy} & \sigma_y^2 \end{pmatrix}.
$$

* The **diagonal** entries are the variances of each number on its own: how much \(x\) wanders, how much \(y\) wanders.
* The **off-diagonal** entry \(\sigma_{xy}\) is the *covariance proper*: do the two errors move together? Zero means "independent". Positive means "when \(x\) is too big, \(y\) tends to be too big as well".

The picture below shows 400 noisy readings for three different \(\Sigma\). Each grey dot is one measurement error; the red ellipses are the 1-sigma (solid) and 2-sigma (dashed) contours. The 2-sigma ellipse contains most of the dots.

![Three clouds of dots with red ellipses: a round cloud for the identity covariance, a wide flat cloud when x is noisier than y, and a tilted thin cloud when x and y errors are correlated](/images/numerical-optimization/post00/covariance_2d.png)

*Left: equal, independent noise gives a circle. Middle: \(x\) is noisier than \(y\), so the cloud is stretched along \(x\). Right: the errors are correlated, so the cloud leans along the diagonal.*

Now the link to the cost. The inverse \(\Omega = \Sigma^{-1}\) turns the picture upside down: directions where the cloud is **long** (lots of noise) get a **small** weight, and directions where it is **thin** (little noise) get a **big** weight. So \(r^\top \Omega\, r\) measures how far the residual \(r\) is from zero *in units of the ellipse*, not in plain centimetres. A residual of 3 cm along the long axis of the ellipse is unremarkable; the same 3 cm along the thin axis is a surprise, and the cost punishes it much more.

For a diagonal \(\Sigma\) (no correlation) this reduces exactly to the per-number weights \(1/\sigma^2\) above. Every weight in this series is diagonal, even in the pose graph of [post 05](../post05a-pose-graph-residuals-and-jacobians/), so you can ignore the off-diagonal part.

## 5. Two Meanings of "Constraint"

In robotics papers and libraries, you will see the word **constraint** all the time. Be careful: it is used for two different things.

**(a) Soft constraints: residual terms.** In a pose graph, every measurement between two poses is drawn as an edge, and these edges are usually called *constraints*. "Pose 7 is about 1 m in front of pose 6" is a constraint in this sense. But it does not have to hold exactly. It only adds a term \(\frac{1}{2} r_i^\top \Omega_i r_i\) to the cost, and the optimizer is free to break it a little if other measurements disagree. The information matrix says how expensive breaking it is. That is why it is *soft*.

**(b) Hard constraints: rules that must hold exactly.** These come from classical constrained optimization: *equality* constraints like \(c(x) = 0\) and *inequality* constraints like \(c(x) \le 0\). They are not part of the cost. No amount of cost reduction is allowed to break them. Examples: "the first pose is at the origin", or "the speed is at most 2 m/s".

This series is almost entirely about **(a)**. Every method we build minimizes a sum of soft terms. We meet **(b)** only once, in [post 05](../post05b-sparsity-gauge-and-a-fair-comparison/#6-gauge-freedom-fixing-the-first-pose): a pose graph only contains *relative* measurements, so we can move the whole map without changing any residual. To get a single answer, we fix the first pose exactly. This is called **gauge fixing**, and it is a hard equality constraint. We will handle it the simple way: we just do not let the solver change that pose.

![Flow diagram: variables x go into the model h_i(x); its prediction and the observation z_i give the residual r_i = h_i(x) - z_i; squaring and adding gives the cost F; the optimizer changes x to make F smaller and the loop repeats; a side box says soft constraints are residual terms and hard constraints must hold exactly](/images/numerical-optimization/post00/vocabulary_loop.png)

*The least-squares loop: everything up to the cost F is defined in posts 00a and 00b, and [posts 02–04](../post02a-gradient-descent/) are three different ways to fill in the optimizer box.*

In [post 00c](../post00c-a-first-fit-and-notation/), we fit a first line and fix the notation for the whole series.

## Key Takeaways

* Weight each residual by its information matrix \(\Omega_i = \Sigma_i^{-1}\): small noise means big information, and \(r^\top \Omega\, r\) measures a residual in units of its own noise ellipse.
* "Constraint" means two things: a soft residual term (a pose-graph edge), or a hard rule that must hold exactly. This series is about soft terms; the only hard one is fixing the first pose.

{{< quiz >}}
- q: 'Sensor A has \(\sigma = 1\) cm and sensor B has \(\sigma = 5\) cm. With \(\Omega_i = \Sigma_i^{-1}\), how much does a squared residual of B count compared with A?'
  options: ["5 times more", "The same", "1/5 as much", "1/25 as much"]
  answer: 3
  explain: 'For one number the weight is \(1/\sigma^2\): \(1/1\) for A and \(1/25\) for B. Small noise means big information.'
- q: 'In a \(2 \times 2\) covariance \(\Sigma\), what does a positive off-diagonal \(\sigma_{xy}\) mean?'
  options:
    - 'The \(x\) and \(y\) errors are independent of each other.'
    - 'The \(y\) error tends to be larger than the \(x\) error.'
    - 'When the \(x\) error is too big, the \(y\) error tends to be too.'
  answer: 2
  explain: 'Zero means independent. A non-zero \(\sigma_{xy}\) tilts the noise ellipse along the diagonal.'
- q: 'A pose-graph edge says "pose 7 is about 1 m in front of pose 6". What kind of constraint is it?'
  options:
    - 'A soft constraint: a cost term that the optimizer may break a little.'
    - 'A hard equality constraint: the solver must make it hold exactly.'
    - 'An inequality constraint \(c(x) \le 0\) on the distance between poses.'
  answer: 0
  explain: 'It only adds a term \(\frac{1}{2} r_i^\top \Omega_i r_i\) to the cost, and the information matrix \(\Omega_i\) says how expensive breaking it is.'
- q: 'What is the only hard constraint in this series, and why is it needed?'
  options:
    - 'A speed limit of 2 m/s, so that the robot cannot jump between poses.'
    - 'Fixing the first pose: with only relative measurements, the map can move.'
    - 'Setting \(\Omega = I\), so that every measurement counts the same.'
  answer: 1
  explain: 'Moving the whole map changes no residual, so fixing the first pose exactly (gauge fixing) picks one answer. The speed limit is only an example of a hard constraint; the series does not use it.'
{{< /quiz >}}

**Previous:** [Post 00a: The Least-Squares Problem, Words and Cost](../post00a-the-least-squares-problem/)
**Next:** [Post 00c: A First Fit and the Series Notation](../post00c-a-first-fit-and-notation/)
