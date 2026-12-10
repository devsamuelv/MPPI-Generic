# PrimitivesController

`PrimitivesController` augments Colored MPPI with a **primitive planner**: before the MPPI iterations it evaluates a population of hand-designed control "primitives" (the previous plan, the previous plan perturbed by colored noise or piecewise-linear noise, and brand-new piecewise-linear trajectories), picks the single best one by plain arg-min of the rollout cost, and then runs a Tsallis/exponential MPPI update around that choice. At the end it returns whichever of the two results (MPPI or primitive) has the lower baseline cost. It can also emit an emergency **stopping trajectory** when the best primitive's cost exceeds a threshold.

**Source:** `include/mppi/controllers/Primitives/primitives_controller.cuh`, `include/mppi/controllers/Primitives/primitives_controller.cu`

[Back to controllers index](README.md) · base class: [controller.md](controller.md) · parent variant: [colored_mppi_controller.md](colored_mppi_controller.md)

> **Status: legacy API.** This controller was written against an older `Controller` interface and has **not** been ported to the current one. It is a header-only template that is never instantiated by the library, tests, examples or CMake targets, so none of the problems below surface at build time. It will not compile as written:
>
> * It derives from `Controller<DYN_T, COST_T, FB_T, MAX_TIMESTEPS, NUM_ROLLOUTS, BDIM_X, BDIM_Y, PARAMS_T>`, but the current base is `Controller<DYN_T, COST_T, FB_T, SAMPLING_T, MAX_TIMESTEPS, NUM_ROLLOUTS, PARAMS_T>`.
> * It calls members that no longer exist (`control_noise_d_`, `control_std_dev_d_`, `copyControlStdDevToDevice()`, `sampled_noise_d_`, `params_.offset_decay_rate`, `params_.colored_noise_exponents_`), the old `mppi_common::` namespace (now `mppi::kernels::`), `model_->model_d_`/`cost_->cost_d_`, and the legacy constructor signature with `control_std_dev`.
> * `launchFastRolloutKernel` and `launchStateAndCostTrajectoryKernel` are no longer provided.
>
> Use [ColoredMPPIController](colored_mppi_controller.md) (Tsallis weights, colored-noise sampler) or a primitives-style sampler from [../sampling_distributions/README.md](../sampling_distributions/README.md) for new work. The remainder of this page documents the intended behaviour as it is written in the source, for porting purposes.

## Params

```cpp
template <int S_DIM, int C_DIM, int MAX_TIMESTEPS>
struct PrimitivesParams : public ColoredMPPIParams<S_DIM, C_DIM, MAX_TIMESTEPS> {
  int   num_primitive_iters_ ;                 // number of primitive-planner iterations (uninitialised!)
  int   num_piecewise_segments_ = 5;           // max segments of a piecewise-linear primitive
  std::vector<float> scale_piecewise_noise_;   // per-control amplitude of piecewise noise  (size C_DIM)
  std::vector<float> frac_add_nominal_traj_;   // [f0, f1]: fractions of samples that perturb the nominal (see below)
  std::vector<float> scale_add_nominal_noise_; // [s0, s1]: noise scales for those two groups
  float stopping_cost_threshold_  = 1.0e8;     // primitive baseline above this triggers the stopping trajectory
  float hysteresis_cost_threshold_ = 0.0;      // bias in favour of the primitive when comparing with MPPI
  bool  visualize_primitives_ = false;         // copy sampled trajectories for the primitive stage instead of MPPI stage
};
```

Inherited from `ColoredMPPIParams`: `r`, `gamma` (Tsallis), `state_leash_dist_`; from `ControllerParams`: everything else. As with `ColoredMPPIParams`, the hand-written copy constructors copy only the base-class part and the three `std::vector` members; `num_primitive_iters_`, `num_piecewise_segments_`, `stopping_cost_threshold_`, `hysteresis_cost_threshold_` and `visualize_primitives_` are **not** copied by them.

## Template (as written)

```cpp
template <class DYN_T, class COST_T, class FB_T, int MAX_TIMESTEPS, int NUM_ROLLOUTS, int BDIM_X, int BDIM_Y,
          int COST_B_X = 64, int COST_B_Y = 2,
          class PARAMS_T = PrimitivesParams<DYN_T::STATE_DIM, DYN_T::CONTROL_DIM, MAX_TIMESTEPS>>
class PrimitivesController;
```

`BDIM_X`, `BDIM_Y` (dynamics rollout block) and `COST_B_X`, `COST_B_Y` (cost block) were compile-time kernel shape parameters in the old API; they correspond to `dynamics_rollout_dim_` / `cost_rollout_dim_` in the current API.

## Algorithm

State: `control_` (the *primitives* plan, what is returned), `control_mppi_` (the MPPI plan, separate sequence with its own history `control_mppi_history_`), device copy `control_mppi_d_`.

### Stage 1 — primitive planner (`num_primitive_iters_` iterations)

Per iteration:

1. Upload `control_` as the nominal sequence $\bar u$.
2. Generate colored noise $\epsilon^k_t$ for all $K$ samples (`powerlaw_psd_gaussian` with per-channel exponents $\beta_j$ and decay rate), then overwrite them with `piecewise_linear_noise`, which constructs for each sample $k$ a *target control trajectory* $v^k$ (the kernel writes `noise = v/σ - ū`, so that the rollout kernel's `ū + σ·noise` reproduces $v^k$ exactly):

| Sample index $k$ | Target controls $v^k_t$ |
|---|---|
| $0$ | zero control trajectory (replaced by zeros in the rollout kernel) |
| $1$ | $\bar u_t$ unchanged (previous plan) |
| $t<$ `optimization_stride` (any $k$) | $\bar u_t$ |
| $2\le k < f_0K$ | $\bar u_t + s_0\,\epsilon^k_t$ (colored noise on the nominal) |
| $f_0K\le k<(f_0+f_1)K$ | $\bar u_t + s_1\,p^k_t$ ($p^k$ = piecewise-linear trajectory) |
| $k\ge(f_0+f_1)K$ | $p^k_t$ alone — a brand-new piecewise-linear trajectory |

   where $f_i$ = `frac_add_nominal_traj_[i]`, $s_i$ = `scale_add_nominal_noise_[i]`, and a piecewise-linear trajectory $p^k_t = \sigma^{pw}_j\big(2\,\mathrm{lerp}(a_{m},a_{m+1};\tau)-1\big)$ with $a\sim U[0,1]$ values at $\le$ `num_piecewise_segments_` random switch times (the switch count is Poisson with mean `0.5 * num_piecewise_segments_`), $\sigma^{pw}$ = `scale_piecewise_noise_`; the first value after the stride is pinned to $\bar u$ at `optimization_stride`. Rolling out $v^k$ gives costs $S_k$.
3. `launchFastRolloutKernel` with the **nominal control sequence `control_d_`** and noise; download costs.
4. $\rho_{\mathrm{prim}}=\min_k S_k$ (`primitives_baseline`). `baseline_prev` = cost of sample index 1 (the previous plan).
5. If `stopping_cost_threshold_ > 0` and $\rho_{\mathrm{prim}} >$ `stopping_cost_threshold_`: `computeStoppingTrajectory(local_state)` overwrites `control_` with the model's `getStoppingControl` (feed-forward closed-loop braking rollout, clamped by `enforceConstraints`) and $\rho_{\mathrm{prim}}$ is set to `numeric_limits<float>::min()`; else `control_` $\leftarrow v^{k^\star}$, $k^\star=\arg\min_kS_k$ (copied from `control_noise_d_`).
6. Re-upload `control_` as the new nominal. (The hysteresis branch that would reuse the previous plan if the improvement is smaller than `hysteresis_cost_threshold_` is commented out.)

### Stage 2 — MPPI (`getNumIters()` iterations)

Standard (Colored) MPPI around `control_mppi_` (uploaded with `copyMPPIControlToDevice`): colored noise $\epsilon$, rollout, baseline $\rho$, weights — exponential or Tsallis exactly as in [ColoredMPPI](colored_mppi_controller.md#weight-transform) — normaliser $\eta$, free-energy statistics, and the weighted reduction

$$
u^{\mathrm{mppi},\text{new}}_t=\frac1\eta\sum_k w_k\,\big(u^{\mathrm{mppi}}_t+\sigma\epsilon^k_t\big)
$$

> **In words:** the MPPI plan is updated as the weighted average of its perturbed samples (nominal plus noise scaled by $\sigma$); samples with lower cost have larger weights $w_k$, and $\eta$ is the sum of weights.

into `control_mppi_` (`launchWeightedReductionKernel`).

### Selection

With $\rho_{\mathrm{mppi}}$ = `getBaselineCost()` and $h$ = `hysteresis_cost_threshold_`:

$$
\text{use MPPI plan if}\quad (N_{\mathrm{prim}}=0\wedge N_{\mathrm{iters}}>0)\ \vee\ \big(N_{\mathrm{prim}}>0\wedge N_{\mathrm{iters}}>0\wedge \rho_{\mathrm{mppi}}<\rho_{\mathrm{prim}}+h\big)
$$

> **In words:** MPPI is used only if iterations are enabled and either there are no primitives, or its best cost $\rho_{\mathrm{mppi}}$ is less than the best primitive cost plus a slack $h$. Otherwise the primitive plan is kept.

In that case `control_ = control_mppi_`, it is uploaded as the nominal, and `nominal_state_used = 0`. Otherwise the primitive plan stays in `control_` and `nominal_state_used` records which primitive class won, from the winning sample index `best_idx` (using $f_0,f_1$): $1$ if `0 < best_idx <= f0*K` (colored noise on nominal), $2$ if `best_idx <= (f0+f1)*K` (piecewise noise on nominal), $3$ otherwise (new piecewise trajectory). (If both iteration counts are zero the primitive result is kept.)

Finally: smooth both `control_` and `control_mppi_` with the Savitzky–Golay filter (separate histories), compute the state trajectory from `local_state` under `control_`, apply `enforceConstraints` to both sequences, and copy the sampled/top trajectories (after Stage 1 if `visualize_primitives_`, after the end otherwise).

```mermaid
flowchart TD
    A["computeControl(x, stride)"] --> B{"leash active?"}
    B -- yes --> C["local_state = enforceLeash(...)"]
    B -- no --> D["local_state = x"]
    C --> E["upload local_state"]
    D --> E
    E --> P{"prim iter < num_primitive_iters ?"}
    P -- yes --> P1["upload control_ as nominal;<br/>colored noise then piecewise_linear_noise"]
    P1 --> P2["rollout kernel with nominal control_d_;<br/>download costs"]
    P2 --> P3{"min cost > stopping threshold?"}
    P3 -- yes --> P4["computeStoppingTrajectory -> control_"]
    P3 -- no --> P5["control_ = best sample (arg-min)"]
    P4 --> P6["re-upload control_"]
    P5 --> P6
    P6 --> P
    P -- no --> V{"visualize_primitives?"}
    V -- yes --> V1["copy sampled + top-n"]
    V -- no --> M
    V1 --> M{"mppi iter < num_iters ?"}
    M -- yes --> M1["upload control_mppi; colored noise;<br/>rollout; baseline; exp or Tsallis weights;<br/>weighted reduction -> control_mppi"]
    M1 --> M
    M -- no --> S{"MPPI baseline < primitive baseline + hysteresis?"}
    S -- yes --> S1["control_ = control_mppi; upload; nominal_state_used = 0"]
    S -- no --> S2["keep primitive control_; nominal_state_used = 1, 2 or 3"]
    S1 --> Z["smooth both; state trajectory; enforceConstraints"]
    S2 --> Z
    Z --> Y{"visualize_primitives?"}
    Y -- no --> Y1["copy sampled + top-n"]
```

## Public API

| Member | Description |
|---|---|
| Constructors | Legacy: `(model, cost, fb, dt, max_iter, lambda, alpha, control_std_dev, num_timesteps, init_control_traj, stream)` and `(model, cost, fb, PARAMS_T& params, stream)`. Both allocate memory (`allocateCUDAMemoryHelper()` + `control_mppi_d_`), default the exponent / piecewise-scale vectors to zeros of size `CONTROL_DIM`, and (legacy) upload the std-dev. |
| `getControllerName()` | `"Primitives"` (non-`const`, no `override`). |
| `computeControl(state, optimization_stride = 1)` | Described above. |
| `slideControlSequence(steps)` | `leash_jump_ = steps`; saves history and slides both `control_` and `control_mppi_`. |
| `setNumPrimitiveIterations` / `getNumPrimitiveIterations` | `num_primitive_iters_`. |
| `setGamma/getGamma`, `setRExp/getRExp` | Tsallis. |
| `setOffsetDecayRate/get…`, `setColoredNoiseExponents`, `getColoredNoiseExponent(i)` | Legacy colored-noise parameters stored in params. |
| `setPiecewiseSegments/getPiecewiseSegments` | `num_piecewise_segments_`. |
| `setScalePiecewiseNoise/get…` | `scale_piecewise_noise_`. |
| `setFracRandomNoiseTraj/getFracRandomNoiseTraj` | `frac_add_nominal_traj_`. |
| `setScaleAddNominalNoise/get…` | `scale_add_nominal_noise_`. |
| `setStateLeashLength`, `getStateLeashLength`, `getLeashActive`, `setLeashActive` | Same as ColoredMPPI. |
| `setStoppingCostThreshold/get…`, `setHysteresisCostThreshold/get…`, `setVisualizePrimitives/get…` | The three params of the same name. |
| `setPercentageSampledControlTrajectories(perc)` | Multiplier 1. |
| `calculateSampledStateTrajectories()` | Legacy visualisation via `launchStateAndCostTrajectoryKernel`. |

## Gotchas

* Not compilable against the current `Controller` (see the status box).
* `num_primitive_iters_` has no default initialiser; always set it. `frac_add_nominal_traj_` must have two entries and `scale_add_nominal_noise_` two entries or the selection logic reads out of range; `piecewise_linear_noise` copies `control_dim` floats from each of the three vectors to the device, so each must contain at least `CONTROL_DIM` entries.
* The constructor with `PARAMS_T&` sizes only the exponent and piecewise-scale vectors if empty; `frac_add_nominal_traj_` and `scale_add_nominal_noise_` are never defaulted.
* Step 5 copies the `control_noise_d_` row of the best sample into `control_`. By the `piecewise_linear_noise` kernel's own comment that buffer holds $v/\sigma-\bar u$ (noise in the rollout kernel's convention), so `control_` equals the intended target $v$ only if $\sigma=1$ and $\bar u=0$; verify when porting.
* `computeControl` prints "Baseline is too high, issuing stopping trajectory!" to `std::cerr` when the stopping threshold trips.
* `best_idx` stays `-1` if the stopping trajectory was issued in the last primitive iteration, which makes the primitive-class classification fall through to `3`.
