# RobustMPPIController (RMPPI)

Robust MPPI (R-MPPI) keeps a *nominal* system that is controlled by MPPI and a *real* system that tracks it with an ancillary DDP feedback law. At every control step the nominal state is **re-initialised** to the best point on a line segment between the previous nominal state and the new real state, selected by evaluating a free-energy ("cost-to-go") estimate for a set of candidate nominal states against a value-function threshold. Inside the main optimisation both systems are rolled out together; the nominal system's cost is blended with the cost of the real system tracking it with feedback, so that the nominal plan accounts for how well the real system can follow it.

**Source:** `include/mppi/controllers/R-MPPI/robust_mppi_controller.cuh`, `include/mppi/controllers/R-MPPI/robust_mppi_controller.cu` (the GPU kernels live in `include/mppi/core/rmppi_kernels.cuh/.cu`, see [../core/README.md](../core/README.md))

[Back to controllers index](README.md) · base class: [controller.md](controller.md) · compare with [tube_mppi_controller.md](tube_mppi_controller.md)

## Params

```cpp
template <int S_DIM, int C_DIM, int MAX_TIMESTEPS>
struct RobustMPPIParams : public ControllerParams<S_DIM, C_DIM, MAX_TIMESTEPS> {
  float value_function_threshold_   = 1000.0;  // V_th: cost-to-go threshold for accepting a candidate / clamping the real cost
  int   optimization_stride_        = 1;       // stored and getter/setter only; not read by the controller's own algorithm
  int   num_candidate_nominal_states_ = 9;     // M: must be odd and >= 3
  dim3  eval_cost_kernel_dim_;                 // block dims of the candidate-evaluation cost kernel
  dim3  eval_dyn_kernel_dim_;                  // block dims of the candidate-evaluation dynamics kernel; .x = samples per candidate
};
```

`RobustMPPIController::setParams` post-processes the dims:

| Condition | Effect |
|---|---|
| always | `dynamics_rollout_dim_.z` and `cost_rollout_dim_.z` forced to $\ge 2$ (nominal + real). |
| `eval_cost_kernel_dim_.x == 0` | set to `getNumTimesteps()`. `.y`, `.z` clamped to $\ge1$. |
| `eval_dyn_kernel_dim_.x == 0` | set to **32** (samples per candidate). `.y`, `.z` clamped to $\ge1$. |
| sample count changed | candidate memory is reallocated (`updateCandidateMemory`). |
| `num_candidate_nominal_states_` changed | `updateNumCandidates`. |

Hard constraints (the process `std::terminate`s with a message otherwise): $M\cdot N_s \le$ `NUM_ROLLOUTS` ($N_s$ = `getNumEvalSamplesPerCandidate()` = `eval_dyn_kernel_dim_.x`), $M\ge 3$, $M$ odd. `NUM_ROLLOUTS` must be divisible by `dynamics_rollout_dim_.x` (the launcher exits otherwise).

## Template

```cpp
template <class DYN_T, class COST_T, class FB_T, int MAX_TIMESTEPS, int NUM_ROLLOUTS = 2560,
          class SAMPLING_T = mppi::sampling_distributions::GaussianDistribution<typename DYN_T::DYN_PARAMS_T>,
          class PARAMS_T   = RobustMPPIParams<DYN_T::STATE_DIM, DYN_T::CONTROL_DIM, MAX_TIMESTEPS>>
class RobustMPPIController;
```

`FB_T` must be usable *inside the GPU kernels* (`FEEDBACK_GPU = TEMPLATED_FEEDBACK_GPU`, `fb_controller_->getHostPointer()`, `copyToDevice`, device-side `k(x, x_nom, t, theta_fb, fb_control)`) — `DDPFeedback` satisfies this. The sampler needs two distributions (both are set up around the *same* nominal mean, see below).

## System layout

| Quantity | Nominal system | Real system |
|---|---|---|
| Sampler distribution index | 0 | 1 |
| `initial_state_d_` offset | 0 | `STATE_DIM` |
| `trajectory_costs_d_` | `[0, K)` | `[K, 2K)` |
| `getBaselineCost(i)` / `getNormalizerCost(i)` | `i = 0` | `i = 1` |
| Host control | `nominal_control_trajectory_` | `control_` |
| Host state trajectory | `nominal_state_trajectory_` (`getTargetStateSeq()`), start `nominal_state_` | — (base `state_` is **not** filled) |
| Free-energy struct | `nominal_sys` | `real_sys` |
| Feedback applied in rollouts | no | yes |

(Order is reversed w.r.t. [Tube MPPI](tube_mppi_controller.md#system-layout).)

Extra GPU buffers (`resetCandidateCudaMem`, `cudaMallocAsync` on CUDA > 11.2): `importance_sampling_costs_d_` ($MN_s$ floats), `importance_sampling_outputs_d_` ($MN_sT\cdot$`OUTPUT_DIM`), `importance_sampling_states_d_` ($M\cdot$`STATE_DIM`), `importance_sampling_strides_d_` ($M$ ints). Base buffers use `allocateCUDAMemoryHelper(1)` (two systems).

## Algorithm

### 1. Importance-sampler update — `updateImportanceSamplingControl(state, stride)`

Must be called **before** `computeControl` every step, with the newly measured state $x$ and the number of steps `stride` $=s$ elapsed since the last call (this call replaces `slideControlSequence`, which is a no-op in R-MPPI).

First call only: `nominal_state_ = state`, `nominal_stride_ = 0`. Otherwise:

**a. Candidate states.** Let $x^{n}_k$ = `nominal_state_trajectory_.col(0)`, $x^{n}_{k+1}$ = `.col(1)`, and $x$ the measured state. With $M$ candidates, $m=\lfloor M/2\rfloor$ and the $3\times M$ weight matrix $W$ (`line_search_weights_`):

$$
c_i = [x^n_k,\;x^n_{k+1},\;x]\;W_{:,i},\qquad
W_{:,i}=\begin{cases}\big(1-\tfrac im,\ \tfrac im,\ 0\big)^\top & 0\le i\le m\\[1mm]
\big(0,\ 1-\tfrac{i-m}{m},\ \tfrac{i-m}{m}\big)^\top & m< i\le 2m\end{cases}
$$

> **In words:** each candidate start state is a blend of three states (old nominal, next nominal, measured). Candidate 0 is the old nominal state; moving the index first slides to the next nominal state, then toward the real measured state, giving a straight-line search path between them.

so candidate $0$ is $x^n_k$, candidate $m$ is $x^n_{k+1}$ and candidate $M-1$ is the measured state $x$ (a piecewise-linear "line search" from the old nominal state, through the next nominal state, to the real state).

**b. Importance-sampler strides.** `importance_sampler_strides_` $=\mathrm{round}([0,s,s]\,W)$, i.e. $s_i=\mathrm{round}\big(s\,(W_{2,i}+W_{3,i})\big)$: how many steps the nominal control sequence is shifted for candidate $i$ (0 for $x^n_k$, $s$ from $x^n_{k+1}$ onwards).

**c. Evaluation rollouts.** `launchInitEvalKernel` (or the split `launchSplitInitEvalKernel`) simulates $N_s$ sampled trajectories from each candidate $c_i$ with controls $v^{ij}_t=u^{\mathrm{nom}}_{\min(t+s_i,\,T-1)}+\epsilon^{ij}_{\min(t+s_i,T-1)}$ (no feedback) and returns costs

$$
S_{ij}=\frac1T\Big[\sum_{t=0}^{T-1}\big(q(x^{ij}_t,v^{ij}_t)+\ell(v^{ij}_t)\big)+\phi(x^{ij}_T)\Big],
$$

> **In words:** $S_{ij}$ is the average per-step cost of the $j$-th noisy trial started from candidate state $c_i$: task cost $q$ plus noise penalty $\ell$ at every step, plus final cost $\phi$.

where $\ell$ is the sampler's likelihood-ratio control cost. (`candidate_trajectory_costs_`, $MN_s$ entries.)

**d. Free energy (cost-to-go estimate) and selection** (`computeBestIndex`):

$$
\rho=\min_{i,j}S_{ij},\qquad
F_i=-\lambda\log\Big(\frac1{N_s}\sum_{j=1}^{N_s}e^{-(S_{ij}-\rho)/\lambda}\Big)+\rho,
$$

> **In words:** $\rho$ is the cheapest trial overall. $F_i$ is a soft-minimum of candidate $i$'s trial costs: how costly it is, optimistically, to continue from there (low = easy, $\lambda$ sets how optimistic). Each candidate is tested against $V_{\mathrm{th}}$.

$$
i^\star=\text{the largest index } i \text{ with } F_i < V_{\mathrm{th}}.
$$

> **In words:** choose the candidate furthest along the path (closest to the real measured state) whose cost-to-go is still below the threshold $V_{\mathrm{th}}$, so the nominal moves toward reality only as far as it stays good enough.

Because the candidates run from the old nominal state toward the measured state, the largest feasible index is the candidate **closest to the real state** whose cost-to-go is still acceptable. If **no** candidate satisfies $F_i<V_{th}$, `best_index_` keeps its previous value (it is not reset). `getCandidateFreeEnergy()` returns the vector $F_i$ (`candidate_free_energy_`, $M\times1$).

**e.** `nominal_stride_ = importance_sampler_strides_(i*)`, `nominal_state_ = c_{i*}`, `free_energy_statistics_.nominal_state_used = i*`.

**Then** (every call): save control histories (`saveControlHistoryHelper(nominal_stride_, nominal_control_trajectory_, nominal_control_history_)` and `saveControlHistoryHelper(real_stride_, control_, control_history_)`), slide `nominal_control_trajectory_` by `nominal_stride_`, re-simulate `nominal_state_trajectory_` from `nominal_state_`, and compute DDP feedback gains about the nominal trajectory (`computeNominalFeedbackGains` → `computeFeedbackHelper(state, nominal_state_trajectory_, nominal_control_trajectory_)`). The real-system sequence `control_` is **not** slid here; it is an output only (both distributions are re-centred on the nominal control).

### 2. Joint rollout — `computeControl(state, stride)`

Both systems start from `[nominal_state_ | state]`, gains are uploaded (`fb_controller_->copyToDevice`), and for each of `getNumIters()` iterations both sampler distributions are set to the same mean $u^{\mathrm{nom}}$ (`copyImportanceSamplerToDevice(nominal_control_trajectory_, 0)` and `(…, 1)`), samples $v^k_t=u^{\mathrm{nom}}_t+\epsilon^k_t$ are drawn, and the RMPPI rollout kernel (`launchRMPPIRolloutKernel` / `launchSplitRMPPIRolloutKernel`, block `z = 2`) simulates sample $k$ for both systems with the **same** noise (the sampler param `use_same_noise_for_all_distributions` defaults to `true`; the Gaussian and smooth samplers then copy distribution 0's noise to distribution 1):

* nominal: $x^{n}_{t+1}=f(x^n_t,\ v^k_t)$ (no feedback),
* real: $u^k_t=\mathrm{clip}\big(v^k_t+K_t\,(x_t-x^n_t)\big)$, $x_{t+1}=f(x_t,u^k_t)$ (feedback gains from the DDP law; the feedback-augmented control is written back into the sample buffer so the later weighted average uses it).

Cost components (all divided by $T$; $q$ = running cost, $\phi$ = terminal cost, $\ell(\cdot)$ = likelihood-ratio control cost of the sampler, $c_{fb}(u^{fb})=\tfrac{\lambda(1-\alpha)}2\sum_j \kappa_j (u^{fb}_j)^2/\sigma_j^2$ = `computeFeedbackCost`):

$$
J^{n}_k=\tfrac1T\Big[\sum_t q(x^{n}_t,v^k_t)+\phi(x^n_T)\Big],\qquad
L^{n}_k=\tfrac1T\sum_t \ell(v^k_t),
$$

> **In words:** nominal system: $J^n_k$ is the average task cost of sample $k$ following its nominal trajectory $x^n$, and $L^n_k$ is the average noise penalty. These are the nominal system's building blocks.

$$
J^{r}_k=\tfrac1T\Big[\sum_t \big(q(x_t,u^k_t)+\ell(u^k_t)\big)+\phi(x_T)\Big],\qquad
J^{fb}_k=\tfrac1T\Big[\sum_t \big(q(x_t,u^k_t)+c_{fb}(u^{fb}_t)\big)+\phi(x_T)\Big],
$$

> **In words:** real system: $J^r_k$ is the average cost (task plus noise penalty) when the sample is tracked with feedback; $J^{fb}_k$ replaces the noise penalty with the cost $c_{fb}$ of the feedback correction $u^{fb}$, measuring how hard the controller must work to follow the nominal.

with $u^{fb}_t=K_t(x_t-x^n_t)$. The final costs written to `trajectory_costs_d_` are

$$
S^{\mathrm{real}}_k = J^{r}_k,
$$

> **In words:** the real system's sample cost is simply its own average cost with feedback.

$$
S^{\mathrm{nom}}_k=\underbrace{\tfrac12 J^n_k+\tfrac12\max\!\big(\min(J^{fb}_k,\,V_{\mathrm{th}}),\ J^n_k\big)}_{\text{nominal cost blended with tracking cost}}+L^{n}_k .
$$

> **In words:** the nominal cost is half its own cost plus half the tracking cost, where the tracking cost is capped at $V_{\mathrm{th}}$ and never below $J^n_k$. Nominals that are costly to track are penalised, but only up to the cap, plus the noise penalty $L^n_k$.

So the nominal trajectory is penalised when the real system, tracking it with feedback, would incur a higher cost — but that extra penalty is **capped** at $V_{\mathrm{th}}$ (`value_function_threshold_`), and never reduces the nominal cost below $J^n_k$.

**Importance weighting and update** (each system separately; index 0 = nominal, 1 = real):

$$
\rho_s=\min_kS^s_k,\quad w^s_k=\exp\!\big(-\tfrac1\lambda(S^s_k-\rho_s)\big),\quad \eta_s=\sum_kw^s_k,\quad
\bar u^{s}_t=\frac1{\eta_s}\sum_kw^s_k\,\begin{cases}v^k_t & s=\mathrm{nom}\\ u^k_t & s=\mathrm{real}\end{cases}
$$

> **In words:** for each system $s$: subtract the best cost $\rho_s$, turn costs into exponentially decaying weights, sum them to $\eta_s$, and take the weight-averaged control. Good samples dominate; the real system averages the feedback-augmented controls $u^k_t$.

$\bar u^{\mathrm{nom}}\to$ `nominal_control_trajectory_` (distribution 0); $\bar u^{\mathrm{real}}\to$ `control_` (distribution 1). After the iterations both are smoothed (Savitzky–Golay with their own histories `nominal_control_history_` / `control_history_`), and `nominal_state_trajectory_` is recomputed from `nominal_state_` under the new nominal control. Free-energy statistics are filled for both systems (`nominal_sys` from index 0, `real_sys` from index 1); visualisation data are copied back (with multiplier 2).

## Flowcharts

```mermaid
flowchart TD
    A["updateImportanceSamplingControl(x, stride)"] --> B{"first call?"}
    B -- yes --> C["nominal_state = x; nominal_stride = 0"]
    B -- no --> D["build M candidates on segments<br/>x_nom_k -> x_nom_k+1 -> x"]
    D --> E["strides_i = round(stride * w2_i + stride * w3_i)"]
    E --> F["upload states, strides, nominal control;<br/>generateSamples(stride)"]
    F --> G["init eval kernel: Ns rollouts per candidate"]
    G --> H["download costs; F_i = soft-min over Ns samples"]
    H --> I["best = last i with F_i < V_th"]
    I --> J["nominal_state = c_best; nominal_stride = stride_best"]
    C --> K["save control histories"]
    J --> K
    K --> L["slide nominal control by nominal_stride"]
    L --> M["re-simulate nominal_state_trajectory"]
    M --> N["DDP feedback gains about the nominal plan"]
```

```mermaid
flowchart TD
    A["computeControl(x, stride)"] --> B["save previous baselines;<br/>copy gains to GPU;<br/>upload nominal_state, x"]
    B --> L{"opt_iter < num_iters ?"}
    L -- yes --> C["both distributions mean := nominal control"]
    C --> D["generateSamples"]
    D --> E["RMPPI rollout kernel (z = 2):<br/>nominal without feedback,<br/>real with u = v + K(x - x_nom)"]
    E --> F["costs: S_nom blended with min(J_fb, V_th);<br/>S_real = J_r"]
    F --> G["baseline, exp transform, eta per system;<br/>free energy per system"]
    G --> H["update dist 0 -> nominal control,<br/>dist 1 -> control_"]
    H --> L
    L -- no --> I["smooth both;<br/>recompute nominal state trajectory"]
    I --> J["statistics;<br/>copy sampled and top-n trajectories"]
```

```mermaid
sequenceDiagram
    participant P as Plant
    participant R as RobustMPPIController
    loop each control step
        P->>R: updateImportanceSamplingControl(x, stride)
        P->>R: computeControl(x)
        P->>R: getControlSeq().col(0)
        P->>R: getFeedbackControl(x, getTargetStateSeq().col(0), 0)
        Note over P: u = u_ff + K (x - x_nom)
        P->>P: apply u
    end
```

## Public API

| Member | Description |
|---|---|
| Constructor 1 | `(model, cost, fb, sampler, dt, max_iter, lambda, alpha, value_function_threshold, num_timesteps = MAX_TIMESTEPS, init_control_traj = Zero, num_candidate_nominal_states = 9, optimization_stride = 1, stream = nullptr)`. Note the extra `value_function_threshold` right after `alpha`. |
| Constructor 2 | `(model, cost, fb, sampler, PARAMS_T& params, stream = nullptr)`. |
| Both | Set 2 sampler distributions, zero histories, allocate, `fb_controller_->initTrackingController()`, `enable_feedback_ = true`, `chooseAppropriateKernel()` (rollout kernel then eval kernel). |
| `computeControl(state, optimization_stride = 1)` | Joint rollout and update (above). |
| `updateImportanceSamplingControl(state, stride)` | Candidate evaluation (above); **call before `computeControl`**. Non-virtual shadow of the base no-op. |
| `slideControlSequence(steps)` (override) | Empty. Do **not** rely on it; the slide happens in `updateImportanceSamplingControl`. (You may still call it — it is harmless.) |
| `computeFeedback(state)` (override) | Empty; gains are computed in `updateImportanceSamplingControl`. |
| `getControlSeq()` | `control_` — the real-system control sequence (mean of the feedback-augmented samples). |
| `getTargetStateSeq()` | `nominal_state_trajectory_`. |
| `getNominalState()` | `nominal_state_` (the re-initialised nominal start state). |
| `getBestIndex()` | `best_index_` of the last candidate selection. |
| `getCandidateFreeEnergy()` | $F_i$ vector. |
| `computeDF()` | $\lVert x^{fb}_0-x^{fb}_1\rVert+\lVert x^{n}_0-x^{fb}_0\rVert$ using `getFeedbackPropagatedStateSeq()` and `getTargetStateSeq()` — a scalar tracking-deviation metric. Needs `computeFeedbackPropagatedStateSeq()` first, which uses `getActualStateSeq()` (see oddities). |
| `get/setValueFunctionThreshold`, `get/setOptimizationStride`, `get/setNumCandidates` | Param accessors (`setNumCandidates` only changes the param; use `updateNumCandidates(n)` to reallocate and recompute weights). |
| `updateNumCandidates(n)` | Validates ($n\ge3$, odd, $n N_s\le K$), stores, reallocates candidate memory, recomputes $W$. |
| `getNumEvalSamplesPerCandidate()`, `getNumEvalRollouts()` | $N_s$ = `eval_dyn_kernel_dim_.x`; $M N_s$. |
| `setNumSamplesPerCandidate(n)` | Sets `eval_dyn_kernel_dim_.x` and reallocates candidate memory. |
| `getEvalKernelChoiceAsInt/Enum()`, `setEvalKernelChoice(...)`, `chooseAppropriateEvalKernel()` | Eval-kernel analogue of the base kernel selection (fused `launchInitEvalKernel` vs split `launchSplitInitEvalKernel`). |
| `chooseAppropriateKernel()` | Benchmarks RMPPI fused vs split rollout kernels using zero state, nominal control in both distributions and gains from the feedback controller, then calls `chooseAppropriateEvalKernel()`. Throws `std::runtime_error` if neither fits in shared memory. |
| `setParams(p)` | See [Params](#params). |
| `setPercentageSampledControlTrajectories(perc)` | Multiplier 2. |
| `calculateSampledStateTrajectories()` | Visualisation (see oddities). |

## Usage

From `tests/controllers/rmppi_test.cu`:

```cpp
#include <mppi/controllers/R-MPPI/robust_mppi_controller.cuh>
#include <mppi/feedback_controllers/DDP/ddp.cuh>

using FB   = DDPFeedback<DYN, T>;
using RMPPI = RobustMPPIController<DYN, COST, FB, T, /*K=*/1024, SAMPLING>;

FB fb(&model, dt);
auto fbp = fb.getParams();
fbp.Q.diagonal() << 500, 500, 100, 100;
fbp.Q_f = DYN::dfdx::Identity();
fbp.R   = FB::square_control_matrix::Identity();
fb.setParams(fbp);

float value_function_threshold = 10.0f;
RMPPI ctrl(&model, &cost, &fb, &sampler, dt, max_iter, lambda, alpha, value_function_threshold);

auto p = ctrl.getParams();
p.dynamics_rollout_dim_   = dim3(64, 4, 2);
p.cost_rollout_dim_       = dim3(T, 1, 2);
p.eval_dyn_kernel_dim_    = dim3(64, 4, 1);     // 64 samples per candidate; 9 * 64 <= 1024
p.eval_cost_kernel_dim_   = dim3(T, 1, 1);
ctrl.setParams(p);

for (int t = 0; t < steps; ++t) {
  ctrl.updateImportanceSamplingControl(x, 1);   // candidate selection + slide + DDP gains
  ctrl.computeControl(x);
  DYN::control_array u = ctrl.getControlSeq().col(0);
  u += ctrl.getFeedbackControl(x, ctrl.getTargetStateSeq().col(0), 0);
  // apply u -> new x
}
```

## Gotchas / source oddities

* The base `state_`/`output_` are never filled by RMPPI, so `getActualStateSeq()`/`getActualOutputSeq()` return zeros; `computeFeedbackPropagatedStateSeq()` (which starts from `getActualStateSeq().col(0)`) and `computeDF()` are therefore only meaningful if you fill them yourself.
* `best_index_` is not reset when no candidate has $F_i<V_{th}$; in that case the previous choice is reused. `setValueFunctionThreshold` is a pure setter (it does not alter kernels already benchmarked).
* `getControllerName()` has no `const`/`override` (hides the base virtual).
* `optimization_stride_` in the params is not used by the algorithm — the `stride` argument of `updateImportanceSamplingControl` and `computeControl` is.
* `calculateSampledStateTrajectories()` passes `cost_->cost_d_` / `sampler_->sampling_d_` raw pointers on the split path (unlike the fused path) and copies `2 * num_sampled_trajectories` trajectories; treat as less exercised.
* `updateNumCandidates` aborts with `std::terminate` on invalid input rather than throwing.
* The first `updateImportanceSamplingControl` call only initialises `nominal_state_` to the measured state (no candidate evaluation), and does not slide the nominal control (`nominal_stride_ = 0`).
