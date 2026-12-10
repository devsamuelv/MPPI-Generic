# Quadratic cost (`quadratic_cost.cuh/.cu`)

A generic, dynamics-agnostic diagonal quadratic tracking cost over the whole output vector, with an optional goal trajectory indexed by time. `QuadraticCost<DYN_T>` uses a single constant goal; `QuadraticCostTrajectory<DYN_T, HORIZON>` stores `HORIZON` goal states.

**Source:** `include/mppi/cost_functions/quadratic_cost/quadratic_cost.cuh`, `include/mppi/cost_functions/quadratic_cost/quadratic_cost.cu`

## Math

With $y_t$ the output, $y^*_{k(t)}$ the desired output and $q_i$ = `s_coeffs[i]`:

$$
c(y_t, t) = \sum_{i=0}^{n_y-1} q_i\,\big(y_{t,i} - y^{*}_{k(t),i}\big)^2,
\qquad
k(t) = \min\big(\texttt{current\_time} + t,\; \texttt{TIME\_HORIZON}-1\big)
$$

> **In words:** each output component's squared error from its goal, weighted by $q_i$ (bigger $q_i$ = more important), summed up. For a goal trajectory the goal is read at index $k(t)$, which advances with time and then holds at the last goal.


Terminal cost $\phi \equiv 0$. Control cost: none in the cost (use the sampler). The Lipschitz-style helper `getLipshitzConstantCost()` returns $2\max_i |q_i|$ (used by Robust MPPI bounds).

## `QuadraticCostTrajectoryParams<DYN_T, SIM_TIME_HORIZON = 1>`

Derives from `CostParams<DYN_T::CONTROL_DIM>`.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `TIME_HORIZON` | `static const int` | `SIM_TIME_HORIZON` | number of stored goal states |
| `s_goal[OUTPUT_DIM*SIM_TIME_HORIZON]` | `float[]` | zeros | goal outputs, state-major per timestep (`s_goal[k*OUTPUT_DIM + i]`) |
| `s_coeffs[OUTPUT_DIM]` | `float[]` | ones (set in ctor) | diagonal weights $q_i$ |
| `current_time` | `int` | `0` | offset into the goal trajectory |
| `control_cost_coeff[]` | | all `0` (ctor) | overrides the base default of 1 |

Methods: `getDesiredState(t)` (host, returns `Eigen` column copy), `getGoalStatePointer(t)` (device pointer into `s_goal`), `getIndex(t)` (host+device; clamps to the last goal then multiplies by `OUTPUT_DIM`), `setCurrentTime(new_time)`.

## Classes

`QuadraticCostImpl<CLASS_T, DYN_T, PARAMS_T>` : `Cost<CLASS_T, PARAMS_T, typename DYN_T::DYN_PARAMS_T>`; requires `DYN_T::OUTPUT_DIM`, `DYN_T::CONTROL_DIM`, `DYN_T::DYN_PARAMS_T`. `static constexpr float MAX_COST_VALUE = 1e16` (declared but not applied in this class). Name: `"Quadratic Cost"`. Constructor `QuadraticCostImpl(cudaStream_t stream = nullptr)` binds the stream.

- Host: `computeStateCost(s, timestep=0, crash=nullptr)`, `terminalCost(s)` (0).
- Device: `computeStateCost(s, timestep=0, theta_c=nullptr, crash=nullptr)` (uses `powf(.,2)`), `terminalCost` (0).

Concrete: `QuadraticCost<DYN_T>` (horizon 1) and `QuadraticCostTrajectory<DYN_T, SIM_TIME_HORIZON>`.

## Usage

```cpp
using COST_T = QuadraticCost<DoubleIntegratorDynamics>;   // any dynamics with OUTPUT_DIM
COST_T cost;
auto p = cost.getParams();
p.s_goal[0] = 1.0f;           // desired output 0
p.s_coeffs[2] = 0.1f;         // weight on output 2
cost.setParams(p);
```

For a trajectory goal, fill `p.s_goal[k*OUTPUT_DIM + i]` and call `p.setCurrentTime(n)` as the plant advances (the offset advances the window; goals beyond the end hold the last value).

Gotchas: the default `control_cost_coeff` is 0; the host and device versions use the same math, but `getDesiredState` copies the goal each call.
