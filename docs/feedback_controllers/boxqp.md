# BoxQP

`util::BoxQP<T, N>` solves a box-constrained quadratic programme with a projected-Newton method with Armijo back-tracking, using Cholesky factorisations of the free-variable sub-Hessian (after Tassa's `boxQP` for control-limited DDP). It is part of the DDP library but **`DDP::run` currently does not call it** (the `boxqp_` member is only constructed; control limits are handled by clamping), so it is available for control-limited backward passes.

**Source:** `include/mppi/ddp/boxqp.h`

## Problem

$$\min_{x}\ \tfrac12 x^\top H x + g^\top x\quad\text{s.t.}\quad l\le x\le u,\qquad H\succ0$$

> **In words:** find the point $x$ that minimises a bowl-shaped quadratic ($H$ is its curvature, $g$ its linear tilt) while staying inside the box $l\le x\le u$; in DDP this models control limits.

Code names: `H`, `g`, `lower_bound`=$l$, `upper_bound`=$u$, `x0` (clamped into the box on entry).

## `BoxQPOptions<T>`
| Field | Default | Meaning |
|---|---|---|
| `max_iter` | 100 | Max outer iterations |
| `min_grad_norm` | 1e-8 | Stop when free-set gradient norm below |
| `min_rel_improvement` | 1e-8 | Stop when $(v_{old}-v)<\text{tol}\,|v_{old}|$ |
| `step_dec` | 0.6 | Line-search step shrink factor |
| `min_step` | 1e-22 | Smallest allowed step |
| `armijo` | 0.1 | Armijo sufficient-decrease constant $c$ |
| `verbose` | false | Log iteration info |

## `BoxQP<T,N>`
Constructors: `(max_iter, min_grad_norm, min_rel_improvement, step_dec, min_step, armijo, Logger*, verbose)`, `(BoxQPOptions, Logger*)`, `(Logger*)`. Typedefs: `Vector`, `SquareMatrix`=`Hessian`, `Gradient`, `Solution`, `FreeIndices`, `Result`.

`Result operator()(H, g, lower_bound, upper_bound, x0)` returns `BoxQPResult{solution, free_chol (Eigen::LLT of free sub-Hessian), free_indices, result_code}`.

Algorithm per iteration, with $v(x)=g^\top x+\tfrac12x^\top Hx$ and gradient $\nabla=g+Hx$:

1. Clamped set: $i$ clamped if $(x_i\le l_i\wedge\nabla_i>0)\ \vee\ (x_i\ge u_i\wedge\nabla_i<0)$; free otherwise. All clamped -> stop.
2. If clamped set changed (or first iteration) refactor $H_{ff}=LL^\top$ (fail -> `HESSIAN_NOT_POSITIVE_DEFINITE`).
3. Stop if $\|\nabla_f\|<$ `min_grad_norm`.
4. Newton step on the free variables: $d_f=-H_{ff}^{-1}(g_f+H_{fc}x_c)-x_f$, $d_c=0$ (code: `grad_clamped = g + H*(x∘clamped)`). If $d^\top\nabla\ge0$ -> `NO_DESCENT_DIRECTION`.
5. Projected Armijo search: $x_c=\Pi_{[l,u]}(x+sd)$, shrink $s\leftarrow s\cdot$`step_dec` while
$$\frac{v(x_c)-v(x)}{s\,d^\top\nabla}<c.$$

> **In words:** Armijo test: the step $s$ is kept only if the real decrease of $v$ is at least a fraction $c$ of the decrease the slope $d^\top\nabla$ predicted; while the ratio is below $c$, the step is shrunk.

Abort with `MAX_LINESEARCH_ITERATIONS_EXCEEDED` when $s<$`min_step` (the current candidate is still accepted).

## Result codes
| Constant | Value |
|---|---|
| `HESSIAN_NOT_POSITIVE_DEFINITE` | -1 |
| `NO_DESCENT_DIRECTION` | 0 (also the initial "running" value) |
| `MAX_ITERATIONS_EXCEEDED` | 1 |
| `MAX_LINESEARCH_ITERATIONS_EXCEEDED` | 2 |
| `NO_BOUNDS` | 3 (declared, never returned) |
| `IMPROVEMENT_TOO_SMALL` | 4 |
| `GRADIENT_NORM_TOO_SMALL` | 5 |
| `ALL_DIMENSIONS_CLAMPED` | 6 |

Source oddities: `result == 0` is both "keep iterating" and `NO_DESCENT_DIRECTION`, so a no-descent break is indistinguishable from continuing in the loop-top check (it breaks immediately anyway); after the loop `iter >= max_iter_` overwrites the code with `MAX_ITERATIONS_EXCEEDED` even when an earlier stopping code broke at `iter == max_iter_`. The `llt_` member is returned by value (copy) in the result.

```cpp
util::DefaultLogger log;
util::BoxQP<float, 2> qp(&log);
auto r = qp(H, g, lo, hi, Eigen::Vector2f::Zero());
if (r.result_code != util::BoxQP<float,2>::HESSIAN_NOT_POSITIVE_DEFINITE) use(r.solution);
```
