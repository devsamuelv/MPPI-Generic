# VanillaMPPIController

`VanillaMPPIController` is the reference implementation of Model Predictive Path Integral control: sample $K$ perturbed control sequences around the current nominal sequence, roll them out on the GPU, weight them with a soft-min of their cost, and average them into the new nominal sequence. All other variants in this folder are modifications of this loop.

**Source:** `include/mppi/controllers/MPPI/mppi_controller.cuh`, `include/mppi/controllers/MPPI/mppi_controller.cu`

[Back to controllers index](README.md) · base class: [controller.md](controller.md)

## Template

```cpp
template <class DYN_T, class COST_T, class FB_T, int MAX_TIMESTEPS, int NUM_ROLLOUTS,
          class SAMPLING_T = mppi::sampling_distributions::GaussianDistribution<typename DYN_T::DYN_PARAMS_T>,
          class PARAMS_T   = ControllerParams<DYN_T::STATE_DIM, DYN_T::CONTROL_DIM, MAX_TIMESTEPS>>
class VanillaMPPIController : public Controller<DYN_T, COST_T, FB_T, SAMPLING_T, MAX_TIMESTEPS, NUM_ROLLOUTS, PARAMS_T>;
```

Any `SAMPLING_T` compatible with a single distribution works (Gaussian, colored noise, smooth/NLN, piecewise-linear…); see [../sampling_distributions/README.md](../sampling_distributions/README.md). Params struct: plain [`ControllerParams`](controller.md#controllerparams) (no extra fields).

## Algorithm

State $x_0$, nominal sequence $U=(u_0,\dots,u_{T-1})$ (`control_`), $K$ = `NUM_ROLLOUTS`, $\Delta t$ = `dt_`, temperature $\lambda$ = `lambda_`, $\alpha$ = `alpha_`.

1. **Sample.** The sampler draws $\epsilon^k_t\sim\mathcal N(0,\Sigma_t)$ and builds $v^k_t=u_t+\epsilon^k_t$ (`sampler_->generateSamples`).
2. **Rollout.** For every $k$: $x^k_{t+1}=f(x^k_t,\,\mathrm{clip}(v^k_t))$ and

$$
S_k=\phi(x^k_T)+\sum_{t=0}^{T-1}\Big[q(x^k_t,v^k_t)+\tfrac{\lambda(1-\alpha)}{2}\sum_j \frac{\kappa_j\,u_{t,j}\,(u_{t,j}-2v^k_{t,j})}{\sigma_j^2}\Big]
$$

> **In words:** the cost of rollout $k$ is its final-state cost $\phi$, plus at every step the task cost $q$ and a penalty for how unlikely the injected noise was (the $\kappa_j/\sigma_j^2$ term). Bad outcomes and extreme noise both raise $S_k$.

(the bracketed second term is the sampler's *likelihood-ratio* control cost `computeLikelihoodRatioCost`; $\kappa_j$ = `control_cost_coeff`, $\sigma_j$ = `std_dev`; the mean $u_t$ is replaced by 0 for the "pure noise" trajectories). `q` = `computeRunningCost`, $\phi$ = `terminalCost`. The kernel result is divided by the horizon length in the controller's kernels (see [../core/README.md](../core/README.md)).

3. **Baseline and weights** (host):

$$
\rho=\min_k S_k,\qquad w_k=\exp\!\Big(-\tfrac1\lambda\,(S_k-\rho)\Big),\qquad \eta=\sum_{k=1}^K w_k
$$

> **In words:** $\rho$ is the best rollout cost; each weight $w_k$ decays exponentially with how much worse its rollout is than the best (e.g. $2\lambda$ worse gives about 0.14); $\eta$ is the sum of weights, used to normalise.

(`computeBaselineCost`, `launchNormExpKernel(..., 1/lambda, baseline)`, `computeNormalizer`).

4. **Update.** The sampler's weighted reduction computes the new nominal sequence

$$
u_t^{\text{new}}=\frac1\eta\sum_{k=1}^K w_k\,v^k_t
$$

> **In words:** the new control at each step is the weighted average of all sampled controls, so rollouts that did well pull the plan toward them and poor rollouts barely contribute.

(`sampler_->updateDistributionParamsFromDevice(trajectory_costs_d_, normalizer, 0)` followed by `setHostOptimalControlSequence(control_.data(), 0, true)`). Since $\sum_k w_k/\eta=1$ this is the same as $u_t+\sum_k \frac{w_k}{\eta}\epsilon^k_t$.
5. Repeat steps 1–4 `getNumIters()` times (the new `control_` is re-uploaded as mean each iteration).
6. **Post-process:** Savitzky–Golay smoothing of `control_` ([details](controller.md#smoothing-savitzkygolay)), simulate the nominal trajectory (`computeOutputTrajectoryHelper` → `state_`, `output_`), clip each control with `model_->enforceConstraints(zero_state, control_.col(i))`.

## `computeControl` flow

```mermaid
flowchart TD
    A["computeControl(x, stride)"] --> B["save previousBaseline;<br/>upload x to initial_state_d_"]
    B --> L{"opt_iter < num_iters ?"}
    L -- yes --> C["copyNominalControlToDevice"]
    C --> D["sampler.generateSamples(stride, opt_iter, gen)"]
    D --> E{"use_kernel_"}
    E -- SPLIT --> F["launchSplitRolloutKernel<br/>dynamics then cost"]
    E -- SINGLE --> G["launchRolloutKernel<br/>fused"]
    F --> H["download costs; sync stream"]
    G --> H
    H --> I["baseline = min cost"]
    I --> J["launchNormExpKernel;<br/>download weights"]
    J --> K["eta = sum(weights);<br/>computeFreeEnergy"]
    K --> M["sampler.updateDistributionParamsFromDevice<br/>setHostOptimalControlSequence -> control_"]
    M --> L
    L -- no --> N["stats: normalizerPercent, increase"]
    N --> O["smoothControlTrajectory"]
    O --> P["computeStateTrajectory(x) -> state_, output_"]
    P --> Q["enforceConstraints on each control"]
    Q --> R["copySampledControlFromDevice;<br/>if SINGLE copy x to vis_initial_state_d_;<br/>copyTopControlFromDevice"]
```

Notes:

* The raw rollout costs are downloaded, then the exp-transform is done **on the GPU** and the weights are downloaded again; the normaliser and free-energy statistics are computed on the CPU.
* The initial state is uploaded once before the iteration loop (all iterations start from the same $x_0$).
* `free_energy_statistics_.real_sys` is filled; `nominal_sys` is not used.
* A debug message is logged if the baseline rises by more than 1 between iterations.

## Public API

| Member | Description |
|---|---|
| `VanillaMPPIController(model, cost, fb_controller, sampler, dt, max_iter, lambda, alpha, num_timesteps = MAX_TIMESTEPS, init_control_traj = Zero, stream = nullptr)` | Allocates GPU memory (`allocateCUDAMemoryHelper()` with one system) and calls `chooseAppropriateKernel()`. |
| `VanillaMPPIController(model, cost, fb_controller, sampler, PARAMS_T& params, stream = nullptr)` | Same, from a params struct. |
| `getControllerName()` | `"Vanilla MPPI"`. |
| `computeControl(state, optimization_stride = 1)` | As above. |
| `setPercentageSampledControlTrajectories(perc)` | Enable visualisation of `perc*NUM_ROLLOUTS` rollouts (`multiplier = 1`). |
| `calculateSampledStateTrajectories()` | Fused path: `launchVisualizeKernel` from `vis_initial_state_d_`; split path: `launchVisualizeCostKernel` on the stored outputs. Copies `getNumTimesteps()-1` output columns, `T+1` costs and `T` crash flags per trajectory. |
| `chooseAppropriateKernel()` | Shared-memory check + timing benchmark (see [controller.md](controller.md#kernel-choice)). The benchmark uses the zero state and `sampler_->generateSamples(1, 0, gen_, true)`. |

Protected: `computeStateTrajectory(x0)`, `smoothControlTrajectory()`.

All other API (getters, slide, feedback, sampled trajectories) is inherited — see [controller.md](controller.md).

## Usage

```cpp
#include <mppi/controllers/MPPI/mppi_controller.cuh>
#include <mppi/feedback_controllers/DDP/ddp.cuh>

using DYN  = CartpoleDynamics;
using COST = CartpoleQuadraticCost;
constexpr int T = 100, K = 2048;
using FB   = DDPFeedback<DYN, T>;
using SAMPLER = mppi::sampling_distributions::GaussianDistribution<DYN::DYN_PARAMS_T>;

auto model = new DYN(1.0, 1.0, 1.0);
auto cost  = new COST;
float dt = 0.02f;

SAMPLER::SAMPLING_PARAMS_T sp;
for (int i = 0; i < DYN::CONTROL_DIM; ++i) sp.std_dev[i] = 5.0f;
auto sampler = new SAMPLER(sp);
auto fb      = new FB(model, dt);

auto ctrl = new VanillaMPPIController<DYN, COST, FB, T, K>(model, cost, fb, sampler,
                                                           dt, /*max_iter=*/1, /*lambda=*/0.25f, /*alpha=*/0.0f);
auto p = ctrl->getParams();
p.dynamics_rollout_dim_ = dim3(64, 4, 1);
p.cost_rollout_dim_     = dim3(64, 4, 1);
ctrl->setParams(p);

DYN::state_array x = model->getZeroState();
for (int t = 0; t < steps; ++t) {
  ctrl->computeControl(x, 1);
  DYN::control_array u = ctrl->getControlSeq().col(0);
  // ... apply u to the real system, update x ...
  ctrl->slideControlSequence(1);
}
delete ctrl;   // frees GPU memory of model/cost/fb/sampler too; delete the host objects afterwards
```

From `examples/cartpole_example.cu` and `tests/controllers/vanilla_mppi_test.cu`. The params constructor:

```cpp
VanillaMPPIController<DYN, COST, FB, T, K>::TEMPLATED_PARAMS params;
params.dt_ = 0.02f; params.lambda_ = 0.25f; params.alpha_ = 0.0f; params.num_iters_ = 1;
params.dynamics_rollout_dim_ = dim3(64, 4, 1); params.cost_rollout_dim_ = dim3(64, 4, 1);
VanillaMPPIController<DYN, COST, FB, T, K> ctrl(model, cost, fb, sampler, params);
```

## Gotchas

* Feedback is disabled by default (`enable_feedback_ = false`); call `initFeedback()` if you want `getCurrentControl` to add the DDP term.
* After `setParams` with new rollout dims, re-run `chooseAppropriateKernel()` if the old kernel choice may no longer fit in shared memory.
* The visualisation buffers are only filled if `setPercentageSampledControlTrajectories` / `setTopNSampledControlTrajectoriesHelper` was called with a positive value.
