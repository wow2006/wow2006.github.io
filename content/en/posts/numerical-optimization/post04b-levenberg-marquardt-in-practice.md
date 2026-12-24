---
title: "Post 04b: Levenberg-Marquardt in Practice"
date: 2026-11-10T13:30:00+03:00
weight: 11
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

This is part two of post 04. In [post 04a](../post04a-levenberg-marquardt/), we built Levenberg-Marquardt (LM): the damped normal equations \((J^\top J + \lambda I)\delta = -J^\top r\), the gain ratio \(\rho\), and Nielsen's rule for turning the knob \(\lambda\). Here we run GD, GN and LM side by side on the same problem, and return to the bad-range case that broke GN.

## What We Will Learn

* GD, GN and LM side by side on the same problem, from the same start.
* How LM handles the bad-range case that sent GN off to infinity, and what it does not fix.

## Table of Contents

8. Three Methods, One Problem.
9. The Bad-Range Case Again.
10. The Full Program.

---

## 8. Three Methods, One Problem

Same beacons, same ranges, same start \((-2, 8)\), same stopping rules (\(\lVert g\rVert_\infty < 10^{-8}\) or step \(< 10^{-10}\); LM also stops when an accepted step barely lowers the cost, see post 04a):

```text {title="Output: GD vs GN vs LM"}
start [-2.  8.], F = 7.5966;  scipy (MINPACK lm) F* = 0.0180216191
  GD:  258 iterations (258 accepted steps), x = [6.661476 5.342091], F - F* = 4.2e-17
  GN:   10 iterations (10 accepted steps), x = [6.661477 5.342091], F - F* = -4.2e-17
  LM:   13 iterations (10 accepted steps), x = [6.661477 5.342091], F - F* = 1.0e-16
```

All three reach the minimum that SciPy's MINPACK LM finds (the script asserts it). The tiny negative \(F - F^*\) only means GN is \(10^{-17}\) below SciPy, at the level of rounding noise.

![GD, GN and LM paths from the same start on the range-only cost](/images/numerical-optimization/post04/all_paths.png)

![Cost gap vs iteration for GD, GN and LM](/images/numerical-optimization/post04/all_costs.png)

The paths tell the story:

* **GD** zig-zags along the valley, 258 iterations.
* **GN** jumps far past the valley on its first step (the cost goes from 7.60 to 33.46), then comes back down fast, 10 iterations.
* **LM** never goes uphill. Look at its first iterations:

```text
  LM lambda per iteration: [3.159e-03 6.319e-03 2.527e-02 2.022e-01 1.395e-01 1.155e-01 5.058e-02 2.286e-02 ...]
  LM cost per iteration:   [7.5966 7.5966 7.5966 7.5966 3.9146 1.6155 0.33   0.0495 0.0182 0.018 ...]
```

The first step, with a tiny \(\lambda\), is almost the GN step that overshoots. LM computes it, sees that the cost went up (\(\rho < 0\)), and rejects it: \(\lambda\) doubles. Rejected again: \(\times 4\). Then \(\times 8\), to \(\lambda = 0.20\). Now the step is shorter and bent toward the gradient, and it is accepted. From then on, \(\rho\) is good at every step, \(\lambda\) shrinks by up to 3 per step, and LM turns into GN for the final fast approach.

So on this clean problem, LM needs 3 more iterations than GN: the 3 rejected steps are the price of never going uphill. The cost curve shows that after the start, LM and GN converge at the same fast rate. That is the general pattern: LM is "GN with a seat belt". When GN would have been fine, the seat belt costs a little. When GN would have crashed, it saves the run. That is the next section.

## 9. The Bad-Range Case Again

In post 03, one range was 4 m too long, and GN ran tens of millions of meters away or more. Same data, same start, LM:

```text
case B (bad range): LM 21 iterations (18 accepted), x = [7.4584 5.9917], F = 6.212942, scipy F* = 6.212942
```

LM converges to the same minimum as SciPy. Near that minimum, GN's local rate was 1.039 (post 03): pure GN steps make the error slightly *bigger* each time. LM's gain ratio sees that the model promises more than it delivers (\(\rho\) stays between about 0.2 and 0.4), so Nielsen's rule raises \(\lambda\) a little each step (from 0.012 to 0.033), and the damped steps converge. The extra 8 iterations compared with the clean case (21 against 13) are the cost of fighting a large-residual problem; but the answer is correct, and the cost never increased on the way.

One thing LM does *not* fix: wrong basins. Like GN and GD, it finds the minimum of the valley it starts in. With two beacons (post 01b), starting below them still leads to the mirror solution. Damping makes the search safe, not global.

## 10. The Full Program

{{< code file="optimization/post04/levenberg_marquardt.py" title="Full Levenberg-Marquardt program" >}}

```bash
python3 levenberg_marquardt.py .
```

## Key Takeaways

* On our problem: GD 258 iterations, GN 10, LM 13 (3 of them rejected steps). With one bad range, GN diverged and LM converged in 21 iterations to the same minimum as SciPy.
* On the clean problem, LM is "GN with a seat belt": 3 rejected steps at the start, then the same fast rate as GN. Like GN and GD, it finds only the minimum of the valley it starts in.

{{< quiz >}}
- q: 'On the clean range-only problem, GN needs 10 iterations and LM 13. Where do LM''s 3 extra iterations come from?'
  options:
    - 'LM converges more slowly than GN near the minimum, because of the damping.'
    - 'LM runs a line search at every step, and each trial counts as an iteration.'
    - 'Three steps at the start raised the cost, and LM rejected them.'
  answer: 2
  explain: 'They were near-GN steps, so LM rejected them and raised \(\lambda\). A rejected step costs a linear solve and a cost evaluation, so it counts as an iteration. After the start, LM and GN converge at the same fast rate: LM is "GN with a seat belt".'
- q: 'On the clean problem, LM''s first accepted step comes at \(\lambda = 0.20\). What happens to \(\lambda\) after that?'
  options:
    - 'It keeps doubling until the end, so LM turns into gradient descent.'
    - 'It shrinks by up to 3 per step, so LM turns into GN near the end.'
    - 'It stays at 0.20, so LM keeps the same damped steps to the end.'
  answer: 1
  explain: '\(\rho\) is good at every step, and the printed \(\lambda\) goes 0.202, 0.140, 0.116, 0.051, 0.023, ... LM turns into GN for the final fast approach.'
- q: 'With one range 4 m too long (case B), pure GN ran away. What did LM do?'
  options:
    - 'It diverged too, only more slowly, because damping shortens every step.'
    - 'It stalled near the start: it rejected step after step as \(\lambda\) grew.'
    - 'It converged in 21 iterations to SciPy''s minimum, and the cost never went up.'
  answer: 2
  explain: '18 of the 21 iterations were accepted steps. Near that minimum, GN''s local rate was 1.039. LM''s gain ratio sees that the model promises more than it delivers (\(\rho\) between about 0.2 and 0.4), so Nielsen''s rule raises \(\lambda\) a little each step (from 0.012 to 0.033), and the damped steps converge.'
- q: 'With two beacons (post 01b), LM starts below them. Where does it end?'
  options:
    - 'At the mirror solution, like GN and GD started from the same point.'
    - 'At the true position, because damping makes the search global.'
    - 'Nowhere: it diverges, as GN did with the bad range.'
  answer: 0
  explain: 'Like GN and GD, LM finds the minimum of the valley it starts in. Damping makes the search safe, not global.'
{{< /quiz >}}

**Previous:** [Post 04a: Levenberg-Marquardt, Damping and the Gain Ratio](../post04a-levenberg-marquardt/)
**Next:** [Post 05a: A 2D Pose Graph, Residuals and Jacobians](../post05a-pose-graph-residuals-and-jacobians/)
