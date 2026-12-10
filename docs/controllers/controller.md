# Controller (base class)

`Controller<DYN_T, COST_T, FB_T, SAMPLING_T, MAX_TIMESTEPS, NUM_ROLLOUTS, PARAMS_T>` is the abstract base of every MPPI variant. It owns the *host-side* optimisation state (nominal control trajectory, nominal state/output trajectories, rollout costs, baseline/normaliser, free-energy statistics), the GPU buffers shared by all variants, the cuRAND generator, two CUDA streams, the (optional) feedback controller, and the machinery for copying a sample of the rollouts back for visualisation. Concrete controllers only implement `computeControl`, `calculateSampledStateTrajectories` and a few overrides.

**Source:** `include/mppi/controllers/controller.cuh`, `include/mppi/controllers/controller.cu`

[Back to controllers index](README.md) · see also [../architecture.md](../architecture.md)

## Contents

- [Helper structs and enums](#helper-structs-and-enums)
- [`ControllerParams`](#controllerparams)
- [Template parameters](#template-parameters)
- [Typedefs](#typedefs)
- [Construction and ownership](#construction-and-ownership)
- [The `computeControl` contract](#the-computecontrol-contract)
- [Typical control loop](#typical-control-loop)
- [Public API reference](#public-api-reference)
- [Control sequence handling: sliding, history, smoothing](#control-sequence-handling)
- [Feedback](#feedback)
- [Free-energy statistics and health indicators](#free-energy-statistics)
- [GPU memory layout](#gpu-memory-layout)
- [Sampled-trajectory visualisation](#sampled-trajectory-visualisation)
- [Kernel choice](#kernel-choice)
- [Writing a new controller](#writing-a-new-controller)
- [Gotchas](#gotchas)

## Helper structs and enums

```cpp
struct freeEnergyEstimate {
  float increase = -1;                  // baseline(now) - previousBaseline
  float previousBaseline = -1;          // baseline at the start of the previous computeControl
  float freeEnergyMean = -1;            // F  (see formula below)
  float freeEnergyVariance = -1;        // Var[F]
  float freeEnergyModifiedVariance = -1;
  float normalizerPercent = -1;         // eta / NUM_ROLLOUTS
};

struct MPPIFreeEnergyStatistics {
  int nominal_state_used = 0;           // meaning is controller specific (see each controller page)
  freeEnergyEstimate nominal_sys;       // used by Tube / Robust MPPI
  freeEnergyEstimate real_sys;          // always filled
};

enum class kernelType : int {
  USE_SINGLE_KERNEL = 0,  // dynamics + cost in a single fused rollout kernel
  USE_SPLIT_KERNELS       // one kernel for dynamics, one for cost
};
```

## `ControllerParams`

```cpp
template <int S_DIM, int C_DIM, int MAX_TIMESTEPS>
struct ControllerParams;
```

| Field | Type | Default | Meaning |
|---|---|---|---|
| `TEMPLATED_STATE_DIM`, `TEMPLATED_CONTROL_DIM`, `TEMPLATED_MAX_TIMESTEPS` | `static const int` | `S_DIM`, `C_DIM`, `MAX_TIMESTEPS` | Compile-time sizes exposed for generic code. |
| `dt_` | `float` | *uninitialised* | Integration time step $\Delta t$ in seconds. Must be set. |
| `lambda_` | `float` | `1.0` | Temperature $\lambda$ of the soft-min weighting. |
| `alpha_` | `float` | `0.0` | Control-cost mixing term $\alpha \in [0,1]$ (scales the sampler's likelihood-ratio cost by $(1-\alpha)$). |
| `num_timesteps_` | `int` | `MAX_TIMESTEPS` | Active horizon $T \le$ `MAX_TIMESTEPS`. Changing it does **not** reallocate memory. |
| `num_iters_` | `int` | `1` | Number of MPPI optimisation iterations per `computeControl` call. |
| `seed_` | `unsigned` | `system_clock` ticks | Seed for the cuRAND generator `gen_`. |
| `dynamics_rollout_dim_` | `dim3` | `(1,1,1)` (CUDA default) | Thread-block shape of the dynamics (or fused) rollout kernel: `x` = threads over rollouts, `y` = threads over state/control dims, `z` = number of systems (nominal+real = 2 for Tube/RMPPI). |
| `cost_rollout_dim_` | `dim3` | `(1,1,1)` | Thread-block shape of the cost rollout kernel (`x` is typically `num_timesteps`). |
| `visualize_dim_` | `dim3` | `(32,1,1)` | Block shape of the fused visualisation kernel. |
| `norm_exp_kernel_parallelization_` | `int` | `64` | Block size of `launchNormExpKernel` / `launchTsallisKernel` (returned by `getNormExpThreads()`). |
| `init_control_traj_` | `Eigen::Matrix<float,C_DIM,MAX_TIMESTEPS>` | zeros | Initial nominal control sequence (used by the `PARAMS_T&` constructor). |
| `slide_control_scale_` | `Eigen::Matrix<float,C_DIM,1>` | zeros | Per-channel scale applied to controls that "fall off" the end when sliding the sequence (see [sliding](#control-sequence-handling)). With zeros, the freshly exposed tail is filled with `model_->zero_control_`. |

Derived params structs: `ColoredMPPIParams` (adds `r`, `gamma`, `state_leash_dist_`), `TubeMPPIParams` (`nominal_threshold_`), `RobustMPPIParams` (`value_function_threshold_`, `optimization_stride_`, `num_candidate_nominal_states_`, `eval_*_kernel_dim_`), `PrimitivesParams`. Pass them through the `PARAMS_T` template argument.

> The rollout block dims are **not** defaulted to sensible values. Always set `dynamics_rollout_dim_` and `cost_rollout_dim_` (e.g. `dim3(64,4,1)`) via `getParams()` / `setParams()` after construction, as in `examples/cartpole_example.cu`. Note that the constructor already runs `chooseAppropriateKernel()` using the *default* dims; call it again after `setParams` if the dims changed substantially.

## Template parameters

| Parameter | Requirements |
|---|---|
| `DYN_T` | A dynamics class (see [../dynamics/README.md](../dynamics/README.md)). Must provide `STATE_DIM`, `CONTROL_DIM`, `OUTPUT_DIM`, `control_array`, `state_array`, `output_array`, `DYN_PARAMS_T`, `GPUSetup()`, `freeCudaMem()`, `bindToStream()`, `step(...)`, `initializeDynamics(...)`, `enforceConstraints(...)`, `getZeroState()`, `zero_control_`, `interpolateState(...)`, `getDynamicsModelName()`. |
| `COST_T` | A cost class (see [../cost_functions/README.md](../cost_functions/README.md)): `GPUSetup()`, `freeCudaMem()`, `bindToStream()`, `getCostFunctionName()`, host and device `computeRunningCost`/`terminalCost`. |
| `FB_T` | A feedback controller (see [../feedback_controllers/README.md](../feedback_controllers/README.md)), e.g. `DDPFeedback<DYN_T, NUM_TIMESTEPS>`. Must expose `TEMPLATED_FEEDBACK_STATE`, `TEMPLATED_PARAMS`, `TEMPLATED_GPU_FEEDBACK`, `FB_TIMESTEPS`, `k(...)`, `computeFeedback(...)`, `interpolateFeedback_(...)`, `initTrackingController()`, `getFeedbackState()`, `setDt()`. |
| `SAMPLING_T` | A sampling distribution (see [../sampling_distributions/README.md](../sampling_distributions/README.md)) exposing `SAMPLING_PARAMS_T`, `generateSamples`, `updateDistributionParamsFromDevice`, `setHostOptimalControlSequence`, `copyImportanceSamplerToDevice`, `getControlSample`, `getVisControlSample`, `setNumRollouts/Distributions/Timesteps/VisRollouts`, `setVisStream`. |
| `MAX_TIMESTEPS` | Compile-time upper bound on the horizon. Sizes all Eigen trajectories and GPU buffers. |
| `NUM_ROLLOUTS` | Number of sampled trajectories $K$ per distribution. |
| `PARAMS_T` | Defaults to `ControllerParams<DYN_T::STATE_DIM, DYN_T::CONTROL_DIM, MAX_TIMESTEPS>`. Must derive from it. |

Note the ordering: the base class has `SAMPLING_T` **before** `MAX_TIMESTEPS, NUM_ROLLOUTS`, whereas the concrete controllers have `MAX_TIMESTEPS, NUM_ROLLOUTS` **before** the optional `SAMPLING_T`.

## Typedefs

| Name | Definition |
|---|---|
| `TEMPLATED_DYNAMICS`, `TEMPLATED_COSTS`, `TEMPLATED_FEEDBACK`, `TEMPLATED_PARAMS`, `TEMPLATED_SAMPLING` | The template arguments. |
| `TEMPLATED_FEEDBACK_STATE` | `FB_T::TEMPLATED_FEEDBACK_STATE` (feedback gains container). |
| `TEMPLATED_FEEDBACK_PARAMS` | `FB_T::TEMPLATED_PARAMS`. |
| `TEMPLATED_FEEDBACK_GPU` | `FB_T::TEMPLATED_GPU_FEEDBACK`. |
| `TEMPLATED_SAMPLING_PARAMS` | `SAMPLING_T::SAMPLING_PARAMS_T`. |
| `TEMPLATED_FEEDBACK_TIMESTEPS` | `FB_T::FB_TIMESTEPS`. |
| `control_array` / `state_array` / `output_array` | Re-exported from `DYN_T`. |
| `control_trajectory` | `Eigen::Matrix<float, CONTROL_DIM, MAX_TIMESTEPS>` (column $t$ = control at step $t$). |
| `state_trajectory` | `Eigen::Matrix<float, STATE_DIM, MAX_TIMESTEPS>`. |
| `output_trajectory` | `Eigen::Matrix<float, OUTPUT_DIM, MAX_TIMESTEPS>`. |
| `cost_trajectory` | `Eigen::Matrix<float, MAX_TIMESTEPS + 1, 1>` (+1 terminal cost). |
| `sampled_cost_traj` | `Eigen::Matrix<float, NUM_ROLLOUTS, 1>`. |
| `crash_status_trajectory` | `Eigen::Matrix<int, MAX_TIMESTEPS, 1>`. |

## Construction and ownership

Two constructors:

```cpp
Controller(DYN_T* model, COST_T* cost, FB_T* fb_controller, SAMPLING_T* sampler,
           float dt, int max_iter, float lambda, float alpha,
           int num_timesteps = MAX_TIMESTEPS,
           const Eigen::Ref<const control_trajectory>& init_control_traj = control_trajectory::Zero(),
           cudaStream_t stream = nullptr);

Controller(DYN_T* model, COST_T* cost, FB_T* fb_controller, SAMPLING_T* sampler,
           PARAMS_T& params, cudaStream_t stream = nullptr);
```

Both: create + seed the cuRAND generator `gen_` (`CURAND_RNG_PSEUDO_DEFAULT`, seed `params_.seed_`), store the raw pointers, call `sampler_->setNumRollouts(NUM_ROLLOUTS)` and `sampler_->setNumDistributions(1)`, set the initial nominal control, zero `control_history_`, `setCUDAStream(stream)` (binds model, cost, feedback and sampler plus `curandSetStream`), create `vis_stream_` (`cudaStreamCreate`), call `GPUSetup()` (which calls `GPUSetup()` on model, cost, feedback and sampler and gives the sampler `vis_stream_`), and install a default `mppi::util::MPPILogger` into all components.

Ownership: the controller **does not own** `model_`, `cost_`, `fb_controller_`, `sampler_` (the caller allocates/deletes them). The destructor, however, calls `freeCudaMem()` on all four, then `deallocateCUDAMemory()` for its own buffers — so the objects must still be alive when the controller is destroyed, and they must not be reused on the GPU afterwards. `vis_stream_` is created but never destroyed.

A defaulted `Controller() = default;` exists for tests only.

Derived classes call `allocateCUDAMemoryHelper(nominal_size)` in their own constructor (the base's private `allocateCUDAMemory()` is shadowed). `nominal_size = 0` allocates one system (vanilla); `nominal_size = 1` allocates two (real + nominal: Tube, RMPPI).

## The `computeControl` contract

```cpp
virtual void computeControl(const Eigen::Ref<const state_array>& state, int optimization_stride) = 0;
```

* Input: the current (measured) state `state` and `optimization_stride` — the number of time steps the system advanced since the last solve (`1` for pure MPC). It is forwarded to `sampler_->generateSamples(optimization_stride, opt_iter, gen_, ...)` so stateful samplers (colored noise, smooth samplers) can shift their internal buffers.
* Output (side effects): `control_` (nominal control sequence, read with `getControlSeq()`), `state_`/`output_` (predicted trajectory under `control_` from `state`, read with `getTargetStateSeq()` / `getTargetOutputSeq()`), `trajectory_costs_`, baseline / normaliser (`getBaselineCost()`, `getNormalizerCost()`), `free_energy_statistics_`, and (if enabled) the sampled visualisation buffers.
* Blocking: `computeControl` synchronises `stream_` internally; when it returns host data are valid.
* Warm start: the previous `control_` is the importance-sampling mean. Call `slideControlSequence(steps)` between solves.

```cpp
virtual void calculateSampledStateTrajectories() = 0;
```

Evaluates the sampled control sequences (already copied in `computeControl`) on `vis_stream_`/`stream_` and fills `getSampledOutputTrajectories()`, `getSampledCostTrajectories()`, `getSampledCrashStatusTrajectories()`.

## Typical control loop

```mermaid
sequenceDiagram
    participant App as Application
    participant C as Controller
    participant S as Sampler (GPU)
    participant K as Rollout kernels (GPU)
    loop every control step
        App->>C: computeControl(x, stride)
        C->>S: copy nominal to device, generateSamples
        C->>K: launch rollout kernel(s)
        K-->>C: trajectory costs
        C->>C: baseline, exp-transform, normaliser
        C->>S: updateDistributionParamsFromDevice
        S-->>C: new nominal control
        C->>C: smooth, simulate nominal state trajectory
        App->>C: getControlSeq().col(0) / getCurrentControl(...)
        App->>C: slideControlSequence(stride)
    end
```

```cpp
// from examples/cartpole_example.cu (abridged)
controller->computeControl(x, 1);
CartpoleDynamics::control_array u = controller->getControlSeq().col(0);
model->enforceConstraints(x, u);
model->step(x, x_next, xdot, u, output, t, dt);
controller->slideControlSequence(1);
```

## Public API reference

### Naming / introspection

| Method | Description |
|---|---|
| `virtual std::string getControllerName() const` | Default `"name not set"`; overridden (`"Vanilla MPPI"`, `"Colored MPPI"`, …). Note: Tube/Robust/Primitives declare theirs without `const`/`override`, so a call through a `Controller&` returns the base string. |
| `getCostFunctionName()`, `getDynamicsModelName()`, `getSamplingDistributionName()` | Forward to the components. |
| `getFullName()` | `"<controller>(<dynamics>, <cost>, <sampler>)"`. |

### Results

| Method | Returns |
|---|---|
| `getControlSeq()` (virtual) | Nominal control sequence `control_`. Tube returns the *nominal-system* sequence. |
| `getTargetStateSeq()` (virtual) | `state_` — predicted states under `control_`; Tube/RMPPI return the nominal-system trajectory. |
| `getTargetOutputSeq()` (virtual), `getActualOutputSeq()`, `getActualStateSeq()` | `output_` / `state_` as stored in the base. |
| `getSampledCostSeq()` | `trajectory_costs_` ($K$ values; after the exp-transform these are the *weights* $w_k$, not costs). |
| `getSampledOutputTrajectories()`, `getSampledCostTrajectories()`, `getSampledCrashStatusTrajectories()`, `getTopTransformedCosts()` | Visualisation data, see [below](#sampled-trajectory-visualisation). |
| `getBaselineCost(ind=0)` / `getNormalizerCost(ind=0)` | $\rho = \min_k S_k$ and $\eta=\sum_k w_k$ of system `ind` (0 = real for Vanilla/Colored/Tube; for RMPPI index 0 = nominal, 1 = real). `setBaseline/setNormalizer(value, ind)` write them. |
| `getNormalizerPercent()` | $\eta/K$, an algorithm-health indicator (anecdotally 0.01–0.1; near 0 means a single rollout dominates, near 1 means weights are almost uniform). |
| `getFreeEnergyStatistics()` | `MPPIFreeEnergyStatistics`. |
| `getCurrentControl(state, rel_time, target_nominal_state, c_traj, fb_state)` | $u = u_{ff}(t) + u_{fb}$: linear interpolation of `c_traj` at `rel_time` (`interpolateControls`) plus, if `enable_feedback_`, `interpolateFeedback(...)`; result is passed through `model_->enforceConstraints(zero_state, u)`. |
| `interpolateControls(rel_time, c_traj)` | $u(\tau)=(1-a)\,u_{\lfloor\tau/\Delta t\rfloor}+a\,u_{\lfloor\tau/\Delta t\rfloor+1}$, $a=\tau/\Delta t-\lfloor\tau/\Delta t\rfloor$. No bounds check: `rel_time/dt + 1` must be `< MAX_TIMESTEPS`. |
| `interpolateState(s_traj, rel_time)` | Same, but through `model_->interpolateState` (handles e.g. quaternions/angles). |
| `getGenerator()` | The `curandGenerator_t` used for noise. |

### Parameters

| Method | Notes |
|---|---|
| `getParams()` / `setParams(p)` | `setParams` detects changed `seed_` (reseeds and resets cuRAND offset to 0), `num_timesteps_` (`setNumTimesteps`, also forwarded to sampler) and `dt_` (forwarded to the feedback controller). Derived classes may override (`RobustMPPIController::setParams`). Does **not** re-run kernel selection. |
| `getDt/setDt`, `getLambda/setLambda`, `getAlpha/setAlpha`, `getNumIters/setNumIters` | Direct field accessors (`setDt` also calls `fb_controller_->setDt`). |
| `setNumTimesteps(n)` | Clamps to `(0, MAX_TIMESTEPS]`, prints a message and falls back to `MAX_TIMESTEPS` otherwise; informs the sampler. |
| `getNumTimesteps()`, `getNormExpThreads()` | Accessors. |
| `getSamplingParams()` / `setSamplingParams(p, synchronize=true)` | Forward to the sampler. |
| `setSlideControlScale(v)` | Sets `slide_control_scale_`. |
| `setSeedCUDARandomNumberGen(seed)` (protected) | Reseeds and zeroes the generator offset so the same seed reproduces the same samples. |
| `setCUDAStream(stream)` | Rebinds model, cost, feedback, sampler, and cuRAND to `stream`. |
| `setLogger(logger)`, `getLogger()`, `setLogLevel(level)`, `setDebug(bool)` | Distribute a `mppi::util::MPPILogger` to every component. `setDebug(b)` stores `b` and **always** sets the log level to `DEBUG`, even for `false`. |
| `getDebug()` | Returns `debug_` as `float` (sic). |

### Importance sampler

| Method | Description |
|---|---|
| `updateImportanceSampler(nominal_control)` (virtual) | Sets `control_ = nominal_control` (host only; the device copy is refreshed at the next `computeControl`). |
| `updateImportanceSamplingControl(state, stride)` | Empty in the base; **only RMPPI** implements it (it is non-virtual, so call it on the concrete type). It exists so generic plant code can call it for any controller. |
| `copyNominalControlToDevice(sync)` (protected) | `sampler_->copyImportanceSamplerToDevice(control_.data(), 0, sync)`; no-op if `CUDA_mem_init_` is false. |

## Control sequence handling

### Sliding (receding horizon shift)

`slideControlSequence(steps)` first calls `saveControlHistoryHelper`, then `slideControlSequenceHelper(steps, control_)`.

$$
u_i \leftarrow \begin{cases} u_{i+s} & i + s \le T-1 \\ (u_{T-1}-u_0^{\mathrm{zero}}) \odot \sigma_{\mathrm{slide}} + u_0^{\mathrm{zero}} & i + s > T-1 \end{cases}
$$

> **In words:** after applying $s$ steps, the plan is shifted forward by $s$ entries so it starts at the new current time; the $s$ slots freed at the end are filled with the zero control (scale 0) or by repeating the last control (scale 1).

with $s$ = `steps`, $T$ = `getNumTimesteps()`, $u^{\mathrm{zero}}$ = `model_->zero_control_` and $\sigma_{\mathrm{slide}}$ = `params_.slide_control_scale_`. With the default $\sigma=0$ the exposed tail is reset to the zero control; with $\sigma=1$ the last control is held.

`saveControlHistoryHelper(steps, u, history)` keeps the last two applied controls (`control_history_`, a `CONTROL_DIM x 2` matrix, column 1 = most recent): for `steps == 1` it shifts and stores `u.col(0)`; for `steps >= 2` it stores `u.col(steps-2)` and `u.col(steps-1)`; for `steps <= 0` nothing changes.

### Smoothing (Savitzky–Golay)

`smoothControlTrajectoryHelper(u, history)` applies a fixed 5-tap quadratic Savitzky–Golay smoothing filter (window 5, polynomial order 2) independently to every control channel:

$$
h = \tfrac{1}{35}\,[-3,\; 12,\; 17,\; 12,\; -3],\qquad
\tilde u_t = \sum_{j=-2}^{2} h_{j+2}\, \bar u_{t+j}
$$

> **In words:** each control is replaced by a weighted average of itself and its two neighbours on each side (weights $-3,12,17,12,-3$, divided by 35), which removes jitter while preserving the overall trend.

where $\bar u$ is the padded sequence: $\bar u_{-2},\bar u_{-1}$ = the two stored history controls (`control_history_` columns 0 and 1), $\bar u_{0..T-1}=u$, and $\bar u_{T},\bar u_{T+1}=u_{T-1}$ (end value repeated). The filter is applied in place to `u` (`getNumTimesteps()` columns). The filter size is hard-coded (`// TODO generalize to any size filter`). The concrete controllers wrap it as `smoothControlTrajectory()`.

### Trajectory propagation helpers

* `computeStateTrajectoryHelper(result, x0, u)` — `initializeDynamics(x0, u0, output, 0, dt)`, then for each step $x_{t+1}=\text{step}(x_t, \text{clamp}(u_t))$ with `enforceConstraints(state, u_i)` applied to a *copy* of the control.
* `computeOutputTrajectoryHelper(output_result, state_result, x0, u)` — same, additionally stores `output_`. Note that `output_result.col(0)` is the output produced by `initializeDynamics`, and later columns are stored after each step.

Both fill `getNumTimesteps()` columns (not `MAX_TIMESTEPS`).

## Feedback

A feedback controller (`fb_controller_`, e.g. DDP/iLQR-based `DDPFeedback`) is *optional*; `enable_feedback_` is `false` until `initFeedback()` is called (Tube and Robust MPPI set it in their constructors). When enabled the applied control is

$$
u_t = u^{\mathrm{MPPI}}_t + K_t\,(x_t - x^{\mathrm{nom}}_t)
$$

> **In words:** the applied control is the planned control plus a correction proportional to how far the actual state $x_t$ has drifted from the planned state $x^{\mathrm{nom}}_t$; $K_t$ is the feedback gain that pulls the system back on track.

| Method | Description |
|---|---|
| `initFeedback()` | `enable_feedback_ = true; fb_controller_->initTrackingController();`. |
| `disableFeedbackController()` / `getFeedbackEnabled()` | Toggle / query. |
| `computeFeedback(state)` (virtual) | `computeFeedbackHelper(state, getTargetStateSeq(), getControlSeq())` → `fb_controller_->computeFeedback(...)` (no-op if disabled). Call after `computeControl` to compute gains around the nominal trajectory. RMPPI overrides it with an empty body (gains are computed in `updateImportanceSamplingControl`). |
| `getFeedbackControl(state, goal_state, t)` | `fb_controller_->k(state, goal_state, t)`: the gain-times-error term at step `t`. |
| `getFeedbackState()` / `getFeedbackParams()` / `setFeedbackParams(p)` | Access to the gains (returns a default-constructed object when disabled). |
| `computeFeedbackPropagatedStateSeq()` | Rolls the *real* model forward from `getActualStateSeq().col(0)` using `getControlSeq().col(i) + getFeedbackControl(x_i, getTargetStateSeq().col(i), i)`; result in `getFeedbackPropagatedStateSeq()`. Does nothing if feedback is off. |

## Free-energy statistics

After each iteration the CPU computes (`mppi::kernels::computeFreeEnergy`) with baseline $\rho=\min_k S_k$ and weights $w_k = \exp(-(S_k-\rho)/\lambda)$:

$$
\bar w = \tfrac1K\sum_k w_k,\qquad
F = -\lambda \log \bar w + \rho,\qquad
\mathrm{Var}[F] = \lambda\Big(\tfrac1K\sum_k w_k^2 - \bar w^2\Big),
$$

> **In words:** $\bar w$ is the average sample weight; $F$ is the estimated cost-to-go (the soft-minimum of sample costs, lower = better plan); $\mathrm{Var}[F]$ is how much that estimate varies between samples.

$$
\gamma = \frac{\mathrm{Var}[F]}{\bar w\sqrt K},\qquad F_{\mathrm{mod}}=\lambda\left(\gamma + \tfrac12\gamma^2\right).
$$

> **In words:** $\gamma$ is the estimate's relative uncertainty (spread compared with the mean weight, shrinking as more samples $K$ are used), and $F_{\mathrm{mod}}$ turns it into a single scale-aware uncertainty score, so larger means a less trustworthy estimate.

These map to `freeEnergyMean` $=F$, `freeEnergyVariance` $=\mathrm{Var}[F]$, `freeEnergyModifiedVariance` $=F_{\mathrm{mod}}$. `normalizerPercent` $=\eta/K$ with $\eta=\sum_k w_k$; `increase` $=\rho_{\text{now}}-\rho_{\text{prev}}$.

## GPU memory layout

Allocated by `allocateCUDAMemoryHelper(nominal_size)` with $N = \text{nominal\_size}+1$ systems (1 for Vanilla/Colored, 2 for Tube/RMPPI):

| Member | Size (floats unless noted) | Content |
|---|---|---|
| `initial_state_d_` | `STATE_DIM * N` | Initial state per system. |
| `vis_initial_state_d_` | `STATE_DIM * N` | Copy used by the fused visualisation kernel. |
| `control_d_` | `CONTROL_DIM * MAX_TIMESTEPS * N` | Reserved nominal control buffers. (The samplers keep their own device means; `control_d_` is only used for the visualisation copy.) |
| `output_d_` | `OUTPUT_DIM * MAX_TIMESTEPS * NUM_ROLLOUTS * N` | Rollout outputs (split kernels write, cost kernel reads). |
| `trajectory_costs_d_` | `NUM_ROLLOUTS * N` | Costs, then weights. Layout: `[system 0 | system 1]`. |
| `cost_baseline_and_norm_d_` | `N` `float2` | Allocated; host mirror `cost_baseline_and_norm_` (`.x` baseline, `.y` normaliser) is what the controllers use. |

Visualisation buffers (`resizeSampledControlTrajectories`): `sampled_outputs_d_` (`OUTPUT_DIM*MAX_TIMESTEPS*n*mult`), `sampled_costs_d_` (`(MAX_TIMESTEPS+1)*n*mult`), `sampled_crash_status_d_` (`int`, `MAX_TIMESTEPS*n*mult`), where `n = perc*NUM_ROLLOUTS + top_num`.

`deallocateCUDAMemory()` frees all of the above (guarded by `CUDA_mem_init_`/`sampled_states_CUDA_mem_init_`).

### Streams

* `stream_` — all optimisation work (constructor arg; default stream `nullptr`).
* `vis_stream_` — owned stream used for the asynchronous visualisation copies, so sampled-trajectory download can overlap with the user's loop.

## Sampled-trajectory visualisation

A practical walkthrough (enabling, CSV export, plotting, caveats) is in [../tutorial_debugging_visualization.md](../tutorial_debugging_visualization.md).

Disabled by default (`perc_sampled_control_trajectories_ = 0`, `num_top_control_trajectories_ = 0`).

* `setPercentageSampledControlTrajectoriesHelper(perc, multiplier=1)` (public base helper; each concrete class exposes `setPercentageSampledControlTrajectories(perc)` which fixes `multiplier` to 1, or 2 for Tube/RMPPI) and `setTopNSampledControlTrajectoriesHelper(n)` both (re)allocate buffers through `resizeSampledControlTrajectories(perc, mult, top)` and tell the sampler how many visualisation rollouts to keep (`setNumVisRollouts`).
* `getNumberSampledTrajectories()` $=\lfloor \text{perc}\cdot K\rfloor$, `getNumberTopControlTrajectories()`, `getTotalSampledTrajectories()` = sum of both.
* `copySampledControlFromDevice(sync)` — run at the end of `computeControl`: slot 0 receives the optimised nominal (host `output_` is uploaded to `sampled_outputs_d_`, `control_d_` copied into the sampler's vis buffer); slots $1..n-1$ are random rollouts. If `perc > 0.98` all rollouts are taken in order; otherwise indices are drawn without replacement from the first `0.98*K` rollouts (the last ~2 % are the "pure noise" trajectories of some samplers).
* `copyTopControlFromDevice(sync)` — picks the `num_top_control_trajectories_` rollouts with the **largest** transformed weight (= lowest cost) from `trajectory_costs_` (which at that point holds weights), stores their normalised weight $w_k/\eta$ in `top_n_costs_` (`getTopTransformedCosts()`), and copies their outputs/controls after the randomly sampled ones.
* `calculateSampledStateTrajectories()` (concrete) — re-evaluates the cost along each stored control sequence (`launchVisualizeCostKernel` for the split path or `launchVisualizeKernel` for the fused path) and copies outputs, costs (`MAX_TIMESTEPS+1` entries incl. terminal) and crash flags to the host vectors. Only `getNumTimesteps()-1` output columns per trajectory are downloaded in Vanilla/Colored (the initial state is not stored).
* `getSampledNoise()` — debugging helper that downloads the entire device sample buffer (`NUM_ROLLOUTS * T * CONTROL_DIM` floats) from the sampler and synchronises `stream_`.

## Kernel choice

`use_kernel_` (`kernelType`, default `USE_SPLIT_KERNELS`) selects between the fused and split rollout kernels (see [../core/README.md](../core/README.md)). `chooseAppropriateKernel()` is virtual; the base implementation just selects split. The concrete controllers override it with an automatic benchmark (Vanilla/Colored/Tube; Robust has its own rollout and eval variants):

```mermaid
flowchart TD
    A["compute shared-memory bytes:<br/>fused, split-dyn, split-cost, vis"] --> B{"both options exceed<br/>sharedMemPerBlock?"}
    B -- yes --> E["throw std::runtime_error"]
    B -- no --> C{"only one fits?"}
    C -- "only split fits" --> S["USE_SPLIT_KERNELS"]
    C -- "only fused fits" --> F["USE_SINGLE_KERNEL"]
    C -- "both fit" --> T["copy nominal + zero state,<br/>generateSamples,<br/>run each kernel getNumKernelEvaluations() times"]
    T --> D{"split time < single time?"}
    D -- yes --> S
    D -- no --> F
```

The fused path is considered unusable also if the visualisation kernel does not fit. `getKernelChoiceAsInt/Enum()`, `setKernelChoice(int|kernelType)`, `getNumKernelEvaluations()` (default 10) and `setNumKernelEvaluations(n)` give manual control. The choice is logged (info level) with both timings.

## Writing a new controller

Minimal skeleton, mirroring `VanillaMPPIController`:

```cpp
template <class DYN_T, class COST_T, class FB_T, int MAX_TIMESTEPS, int NUM_ROLLOUTS,
          class SAMPLING_T = mppi::sampling_distributions::GaussianDistribution<typename DYN_T::DYN_PARAMS_T>,
          class PARAMS_T = ControllerParams<DYN_T::STATE_DIM, DYN_T::CONTROL_DIM, MAX_TIMESTEPS>>
class MyController : public Controller<DYN_T, COST_T, FB_T, SAMPLING_T, MAX_TIMESTEPS, NUM_ROLLOUTS, PARAMS_T>
{
  using PARENT = Controller<DYN_T, COST_T, FB_T, SAMPLING_T, MAX_TIMESTEPS, NUM_ROLLOUTS, PARAMS_T>;
public:
  using PARENT::PARENT;                                   // or forward both constructors
  void computeControl(const Eigen::Ref<const typename PARENT::state_array>& x, int stride) override;
  void calculateSampledStateTrajectories() override;
  void chooseAppropriateKernel() override;
};
```

In the constructor call `allocateCUDAMemoryHelper(nominal_size)` (and `sampler_->setNumDistributions(n)` if you track more than one system), then `chooseAppropriateKernel()`. In `computeControl` follow the loop shown in [mppi_controller.md](mppi_controller.md). Header files end with `#include "xxx.cu"` under `#ifdef __CUDACC__`, so the implementation is a header-only template.

## Gotchas

* `dt_` has no default; `dynamics_rollout_dim_`/`cost_rollout_dim_` default to `dim3(1,1,1)`.
* `setParams` does not re-allocate GPU memory; `num_timesteps_` may only shrink within `MAX_TIMESTEPS`.
* `getDebug()` returns `float`; `setDebug(false)` still sets the log level to `DEBUG`.
* The destructor frees the model/cost/sampler/feedback GPU memory; do not delete them first, and do not share them between two live controllers.
* `interpolateControls` / `interpolateState` index `lower_idx+1` without checking.
* In the copy-sampled helper `copyTopControlFromDevice`, the top-n search compares `trajectory_costs_` after the weight transform, which is why it keeps the *largest* values.
* The second constructor calls `setNumTimesteps(params_.num_timesteps_)` **before** `setParams(params)`, i.e. with the default-constructed member `params_`; `setParams(params)` then re-applies the correct value because it detects the change.
