# TubeMPPIController

Tube MPPI runs **two** MPPI problems in the same rollout kernels: one starting from the *actual* (measured) state and one starting from a *nominal* state that evolves undisturbed. The nominal plan is what is returned to the user and what an ancillary feedback controller (DDP/iLQR tracking gains) tracks; the actual-state problem is used only to decide when the nominal plan should be re-anchored to the real system. The feedback gains keep the real system within a "tube" around the nominal trajectory.

**Source:** `include/mppi/controllers/Tube-MPPI/tube_mppi_controller.cuh`, `include/mppi/controllers/Tube-MPPI/tube_mppi_controller.cu`

[Back to controllers index](README.md) · base class: [controller.md](controller.md) · compare with [robust_mppi_controller.md](robust_mppi_controller.md)

## Params

```cpp
template <int S_DIM, int C_DIM, int MAX_TIMESTEPS>
struct TubeMPPIParams : public ControllerParams<S_DIM, C_DIM, MAX_TIMESTEPS> {
  float nominal_threshold_ = 20;  // how much worse the actual system may be than the nominal before the nominal is kept
};
```

## Template

```cpp
template <class DYN_T, class COST_T, class FB_T, int MAX_TIMESTEPS, int NUM_ROLLOUTS,
          class SAMPLING_T = mppi::sampling_distributions::GaussianDistribution<typename DYN_T::DYN_PARAMS_T>,
          class PARAMS_T   = TubeMPPIParams<DYN_T::STATE_DIM, DYN_T::CONTROL_DIM, MAX_TIMESTEPS>>
class TubeMPPIController;
```

`FB_T` must be a real tracking controller (`DDPFeedback<DYN_T, MAX_TIMESTEPS>`): the constructor calls `fb_controller_->initTrackingController()` and sets `enable_feedback_ = true`. `SAMPLING_T` must support **two distributions** (`setNumDistributions(2)`): distribution 0 = actual system, distribution 1 = nominal system.

## System layout

| Quantity | Real/actual system | Nominal system |
|---|---|---|
| Sampler distribution index | 0 | 1 |
| Initial state on GPU (`initial_state_d_`) | offset 0 | offset `STATE_DIM` |
| Costs on GPU (`trajectory_costs_d_`) | `[0, K)` | `[K, 2K)` |
| Baseline / normaliser index (`getBaselineCost(i)`, `getNormalizerCost(i)`) | 0 | 1 |
| Nominal control (host) | `control_` | `nominal_control_trajectory_` |
| State trajectory (host) | `state_` (`getActualStateSeq()`) | `nominal_state_trajectory_` (`getTargetStateSeq()`) |
| Free-energy struct | `free_energy_statistics_.real_sys` | `.nominal_sys` |
| Rollout block `z` index | 0 | 1 |

The constructor forces `dynamics_rollout_dim_.z` and `cost_rollout_dim_.z` to be at least 2 (so one thread-block layer per system), and `computeControl` re-applies this every iteration — setting `z = 1` via `setParams` is harmless.

GPU memory: `allocateCUDAMemoryHelper(1)`, i.e. double-sized buffers.

## Algorithm

Let $x_0$ be the measured state and $x^{\mathrm{nom}}_0$ the nominal state (`nominal_state_trajectory_.col(0)`); on the very first call $x^{\mathrm{nom}}_0 \leftarrow x_0$.

Per iteration, with sampled controls $v^{k,\mathrm{real}}_t = u_t + \epsilon^{k}_t$ around `control_` and $v^{k,\mathrm{nom}}_t = u^{\mathrm{nom}}_t + \epsilon'^{k}_t$ around `nominal_control_trajectory_`, the kernels compute the costs $S^{\mathrm{real}}_k, S^{\mathrm{nom}}_k$ (both system types use exactly the vanilla cost incl. the likelihood-ratio term, see [mppi_controller.md](mppi_controller.md#algorithm)). For $s\in\{\mathrm{real},\mathrm{nom}\}$:

$$
\rho_s=\min_k S^s_k,\qquad w^s_k=\exp\!\big(-\tfrac1\lambda (S^s_k-\rho_s)\big),\qquad \eta_s=\sum_k w^s_k,\qquad
u^s_t\leftarrow\frac1{\eta_s}\sum_k w^s_k\, v^{k,s}_t .
$$

> **In words:** for each system (real and nominal): find its best cost $\rho_s$, give each sample an exponentially decaying weight relative to it, sum the weights to $\eta_s$, and set the new control to the weighted average of the sampled controls.

With the default sampler param `use_same_noise_for_all_distributions = true` both systems see the same noise realisation $\epsilon$ (only the means differ). The two sampler distributions are updated independently and each is averaged around its own mean. Afterwards the nominal and actual trajectories are re-simulated (`computeStateTrajectory`):
$x^{\mathrm{nom}}_{t+1}=f(x^{\mathrm{nom}}_t,u^{\mathrm{nom}}_t)$ from $x^{\mathrm{nom}}_0$, and $x_{t+1}=f(x_t,u_t)$ from the measured $x_0$.

### Nominal-state update rule

After each optimisation iteration (inside the `num_iters_` loop):

$$
\text{if}\;\; \rho_{\mathrm{real}} < \rho_{\mathrm{nom}} + \tau_{\mathrm{nom}}:\qquad
x^{\mathrm{nom}}_{0:T-1}\leftarrow x_{0:T-1},\quad u^{\mathrm{nom}}_{0:T-1}\leftarrow u_{0:T-1},\quad \texttt{nominal\_state\_used}=0
$$

> **In words:** if the real system's best cost is not worse than the nominal's by more than the threshold $\tau_{\mathrm{nom}}$, the nominal plan is replaced with the real one (re-centre the tube); otherwise the old nominal is kept and feedback pulls the system back to it.

otherwise the nominal trajectory is kept and `nominal_state_used = 1`. Here $\tau_{\mathrm{nom}}$ = `nominal_threshold_` and $\rho_{\mathrm{real}}$, $\rho_{\mathrm{nom}}$ are the baselines of the two systems. In words: as long as the real system (re-planned from the measured state) is **not worse than the nominal one by more than the threshold**, the tube is re-centred on the real system; if the disturbance has pushed the real system too far into a high-cost region, the nominal plan is preserved and the DDP feedback is relied on to pull the system back to it. A large threshold re-anchors almost always (≈ vanilla MPPI + feedback on the actual plan); a very small threshold keeps the nominal trajectory more often.

### Nominal-state propagation between calls

`slideControlSequence(steps)`:

1. `updateNominalState(nominal_control_trajectory_.col(0))` — one `model_->step` of the nominal state with the first nominal control (always **one** step of `dt`, independent of `steps`, and written in place into `nominal_state_trajectory_.col(0)`),
2. `saveControlHistoryHelper(steps, nominal_control_trajectory_, control_history_)`,
3. `slideControlSequenceHelper` on both `nominal_control_trajectory_` and `control_`.

So call `slideControlSequence(1)` once per control step (as in the tests).

After the iteration loop `smoothControlTrajectory()` smooths the **nominal** control sequence only (Savitzky–Golay, see [controller.md](controller.md#smoothing-savitzkygolay)) and the state trajectories are recomputed again. Statistics (`normalizerPercent`, `increase`) are stored for both systems, then sampled trajectories are copied back.

## `computeControl` flow

```mermaid
flowchart TD
    A["computeControl(x, stride)"] --> B{"nominal state initialised?"}
    B -- no --> B1["nominal_state_.col(0) = x"]
    B -- yes --> C
    B1 --> C["save previous baselines (real, nominal)"]
    C --> L{"opt_iter < num_iters ?"}
    L -- yes --> D["upload x -> initial_state_d_<br/>upload nominal x0 -> initial_state_d_ + STATE_DIM"]
    D --> E["copy control_ to sampler dist 0,<br/>nominal control to dist 1"]
    E --> F["generateSamples(stride, opt_iter)"]
    F --> G["rollout kernels, block z = 2"]
    G --> H["download costs of both systems"]
    H --> I["baselines rho_real, rho_nom;<br/>exp transform each; eta each;<br/>free energy each"]
    I --> J["updateDistributionParamsFromDevice for dist 0 and 1;<br/>control_ and nominal control downloaded"]
    J --> K["computeStateTrajectory(x)"]
    K --> M{"rho_real < rho_nom + threshold ?"}
    M -- yes --> N["nominal state/control := actual;<br/>nominal_state_used = 0"]
    M -- no --> O["keep nominal;<br/>nominal_state_used = 1"]
    N --> L
    O --> L
    L -- no --> P["smooth nominal control;<br/>computeStateTrajectory(x)"]
    P --> Q["fill free-energy stats (real and nominal)"]
    Q --> R["copySampledControlFromDevice;<br/>copyTopControlFromDevice"]
```

Typical application loop (from `tests/controllers/tube_mppi_test.cu`):

```mermaid
sequenceDiagram
    participant P as Plant
    participant T as TubeMPPIController
    participant F as DDPFeedback
    loop each step
        P->>T: computeControl(x, 1)
        P->>T: computeFeedback(x)
        T->>F: computeFeedback(x, nominal states, nominal controls)
        P->>T: getControlSeq().col(0)  (nominal u)
        P->>T: getFeedbackControl(x, getTargetStateSeq().col(0), 0)
        Note over P: u = u_nom + K (x - x_nom)
        P->>P: apply u, get next x
        P->>T: slideControlSequence(1)
    end
```

$$u_0 = u^{\mathrm{nom}}_0 + K_0\,(x - x^{\mathrm{nom}}_0).$$

> **In words:** the applied control is the nominal control plus a correction $K_0$ times how far the measured state $x$ is from the nominal state.

## Public API

| Member | Description |
|---|---|
| Constructors | `(model, cost, fb, sampler, dt, max_iter, lambda, alpha, num_timesteps = MAX_TIMESTEPS, init_control_traj = Zero, stream = nullptr)` and `(model, cost, fb, sampler, PARAMS_T& params, stream = nullptr)`. Both set `nominal_control_trajectory_` to the initial control, enable feedback, allocate, and choose a kernel. |
| `computeControl(state, optimization_stride = 1)` | See above. |
| `getControlSeq()` (override) | `nominal_control_trajectory_`. |
| `getTargetStateSeq()` (override) | `nominal_state_trajectory_`. |
| `getActualControlSeq()` | `control_` (the control sequence planned for the actual state). |
| `getActualStateSeq()` (base) | `state_`: trajectory from the measured state under `control_`. |
| `slideControlSequence(steps)` (override) | See above. |
| `smoothControlTrajectory()`, `updateNominalState(u)` | Public helpers described above. |
| `getNominalThreshold()` / `setNominalThreshold(t)` | `nominal_threshold_`. |
| `setPercentageSampledControlTrajectories(perc)` | Multiplier **2** (real + nominal). |
| `calculateSampledStateTrajectories()` | Uses `launchVisualizeCostKernel` only. |
| `chooseAppropriateKernel()` | Same benchmark as Vanilla but with both systems' initial states set to zero. |
| `getFreeEnergyStatistics()` (base) | `real_sys`, `nominal_sys`, `nominal_state_used` (0 = nominal replaced by real, 1 = nominal kept). |
| `computeFeedback(state)`, `computeFeedbackPropagatedStateSeq()`, `getFeedbackControl(...)`, `getFeedbackPropagatedStateSeq()` (base) | Feedback gains are computed about `getTargetStateSeq()` / `getControlSeq()`, i.e. the nominal plan. |

## Usage

```cpp
#include <mppi/controllers/Tube-MPPI/tube_mppi_controller.cuh>
#include <mppi/feedback_controllers/DDP/ddp.cuh>

using FB   = DDPFeedback<DYN, T>;
using TUBE = TubeMPPIController<DYN, COST, FB, T, K>;      // default Gaussian sampler

FB fb(&model, dt);
auto fbp = fb.getParams();
fbp.Q.diagonal() << 500, 500, 100, 100;
fbp.Q_f = FB::square_state_matrix::Identity();
fbp.R   = FB::square_control_matrix::Identity();
fb.setParams(fbp);

SAMPLING sampler(sampler_params);
TUBE ctrl(&model, &cost, &fb, &sampler, dt, /*max_iter=*/3, /*lambda=*/4.0f, /*alpha=*/0.0f);
auto p = ctrl.getParams();
p.dynamics_rollout_dim_ = dim3(64, 1, 1);   // z is bumped to 2 internally
p.cost_rollout_dim_     = dim3(T, 1, 1);
ctrl.setParams(p);
ctrl.setNominalThreshold(100);

while (running) {
  ctrl.computeControl(x, 1);
  ctrl.computeFeedback(x);
  DYN::control_array u = ctrl.getControlSeq().col(0);
  u += ctrl.getFeedbackControl(x, ctrl.getTargetStateSeq().col(0), 0);
  // apply u, measure x
  ctrl.slideControlSequence(1);
}
```

## Gotchas / source oddities

* `getControllerName()` is declared without `const`/`override`, so it hides rather than overrides the base virtual; `getFullName()` via the base shows `"name not set"`.
* `calculateSampledStateTrajectories()` calls `launchVisualizeCostKernel` with `cost_->cost_d_` and `sampler_->sampling_d_` (raw device pointers) whereas the other controllers pass the host objects; the copy-back loops over `2 * num_sampled_trajectories` entries and copies `MAX_TIMESTEPS`-sized costs/crash arrays with `sizeof(float)` for the int crash status. Treat the visualisation path of Tube (and Robust) MPPI as less exercised than Vanilla's.
* The comment on `nominal_threshold_` and the code agree only loosely: the **actual** is accepted when its baseline is lower than `nominal + threshold`.
* `computeFeedback` is **not** called inside `computeControl`; call it yourself after each solve.
* `smoothControlTrajectory()` does not smooth `control_` (actual system) — only the nominal sequence that the user receives.
* Visualisation multiplier must stay 2 — use the controller's `setPercentageSampledControlTrajectories` (not the base helper with the default multiplier).
