# ColoredMPPIController

`ColoredMPPIController` is the vanilla MPPI loop with three additions: it is intended to be used with a temporally-correlated (colored-noise) sampling distribution, it can replace the exponential weighting by a Tsallis/CEM-style *shaping* function, and it supports a "state leash" that pulls the planning start state back towards the previously planned trajectory.

**Source:** `include/mppi/controllers/ColoredMPPI/colored_mppi_controller.cuh`, `include/mppi/controllers/ColoredMPPI/colored_mppi_controller.cu`

[Back to controllers index](README.md) · base class: [controller.md](controller.md) · see [mppi_controller.md](mppi_controller.md) for the shared loop

## Params

```cpp
template <int S_DIM, int C_DIM, int MAX_TIMESTEPS>
struct ColoredMPPIParams : public ControllerParams<S_DIM, C_DIM, MAX_TIMESTEPS> {
  float r     = 2.0;   // Tsallis exponent
  float gamma = 0;     // Tsallis cost threshold ("temperature" window); 0 disables Tsallis weighting
  Eigen::Matrix<float, S_DIM, 1> state_leash_dist_ = Zero();  // per-state-dimension leash distance
};
```

The user-defined copy constructors copy only the `ControllerParams` base: the derived members `r`, `gamma`, `state_leash_dist_` are **not** copied. Consequently any copy-constructed params object (including the one returned *by value* from `getParams()`) has `r=2`, `gamma=0`, `state_leash_dist_=0`. A `getParams()` → modify → `setParams()` round trip therefore **resets** them; set Tsallis/leash values with the controller setters (`setGamma`, `setRExp`, `setStateLeashLength`) *after* the last `setParams`. Copy *assignment* (used by `setParams(const PARAMS_T&)`) is implicitly generated and copies everything.

## Template

```cpp
template <class DYN_T, class COST_T, class FB_T, int MAX_TIMESTEPS, int NUM_ROLLOUTS,
          class SAMPLING_T = mppi::sampling_distributions::ColoredNoiseDistribution<typename DYN_T::DYN_PARAMS_T>,
          class PARAMS_T   = ColoredMPPIParams<DYN_T::STATE_DIM, DYN_T::CONTROL_DIM, MAX_TIMESTEPS>>
class ColoredMPPIController;
```

The colored-noise setters (`setColoredNoiseExponents`, `setNoiseDecay`, `setOffsetDecayRate`, …) require `SAMPLING_T` to be (or look like) `ColoredNoiseDistribution`, whose params have `exponents[]` and `std_dev_decay` and which has `setOffsetDecayRate`. With another sampler they will not compile *if instantiated* (member functions of a class template are only compiled when used). See [../sampling_distributions/README.md](../sampling_distributions/README.md).

## Algorithm

Identical to [VanillaMPPI](mppi_controller.md#algorithm) except for the weight transform in step 3 and the start state.

### Weight transform

Let $\rho=\min_k S_k$ and $\Delta_k=S_k-\rho$.

* If `gamma == 0 || r == 0` (default): exponential weights

$$
w_k=\exp\!\big(-\Delta_k/\lambda\big)\qquad(\texttt{launchNormExpKernel})
$$

> **In words:** a rollout costing $\Delta_k$ more than the best gets weight $e^{-\Delta_k/\lambda}$; with $\Delta_k=2\lambda$ that is about 0.14, and the best rollout always gets 1.

* Otherwise: Tsallis weights ($\gamma$ = `getGamma()`, $r$ = `getRExp()`; `launchTsallisKernel`)

$$
w_k=\begin{cases}\exp\!\Big(\dfrac{\log(1-\Delta_k/\gamma)}{r-1}\Big)=\Big(1-\dfrac{\Delta_k}{\gamma}\Big)^{\frac1{r-1}} & \Delta_k<\gamma\\[2mm] 0 & \Delta_k\ge\gamma\end{cases}
$$

> **In words:** weights fall off as a power law and reach exactly zero once a rollout is $\gamma$ or more worse than the best. $r$ controls the shape (larger $r$ = sharper cut-off), so poor rollouts are discarded entirely rather than just down-weighted.

In the Tsallis case $\lambda$ does not enter the weights (only the free-energy statistics). $\gamma\to\infty$ with $r\to1$ recovers the exponential; $r=2$ gives linear weights $1-\Delta_k/\gamma$; larger $r$ approaches a hard cut at $\gamma$ (cross-entropy-method style elite selection). Normalisation $\eta=\sum_k w_k$ and the update $u_t=\frac1\eta\sum_k w_k v^k_t$ are unchanged.

### State leash

If `getLeashActive()` is true, before uploading the start state the controller calls

```cpp
model_->enforceLeash(state, state_.col(leash_jump_), params_.state_leash_dist_, local_state);
```

`state_.col(leash_jump_)` is the previous plan advanced by `leash_jump_` steps (set to `steps` in `slideControlSequence`). The dynamics' `enforceLeash` projects the true state to within `state_leash_dist_` of that planned state (the exact semantics are defined by the dynamics class). The rollouts and the final nominal trajectory start from `local_state`, **not** from the measured state. Default: inactive.

## `computeControl` flow

```mermaid
flowchart TD
    A["computeControl(x, stride)"] --> B{"leash active?"}
    B -- yes --> C["local_state = enforceLeash(x, state_ col leash_jump_)"]
    B -- no --> D["local_state = x"]
    C --> E["upload local_state"]
    D --> E
    E --> L{"opt_iter < num_iters ?"}
    L -- yes --> F["copy nominal; generateSamples (colored)"]
    F --> G["rollout kernel (split or fused)"]
    G --> H["download costs; baseline = min"]
    H --> I{"gamma == 0 or r == 0 ?"}
    I -- yes --> J["launchNormExpKernel: exp(-(S-rho)/lambda)"]
    I -- no --> K["launchTsallisKernel: (1-(S-rho)/gamma)^(1/(r-1))"]
    J --> M["download weights; eta; free energy"]
    K --> M
    M --> N["updateDistributionParamsFromDevice;<br/>setHostOptimalControlSequence -> control_"]
    N --> L
    L -- no --> O["smooth control_;<br/>computeStateTrajectory(local_state)"]
    O --> P["clamp control channel 1 to control_rngs_ [1]"]
    P --> Q["copy sampled + top-n trajectories"]
```

## Public API (additions to the base)

| Member | Description |
|---|---|
| Constructors | Same shape as [VanillaMPPIController](mppi_controller.md#public-api) (both the `(dt, max_iter, lambda, alpha, …)` and the `PARAMS_T&` form); allocate with `allocateCUDAMemoryHelper()` and run `chooseAppropriateKernel()`. |
| `getControllerName()` | `"Colored MPPI"`. |
| `computeControl(state, optimization_stride = 1)` | As above. |
| `slideControlSequence(steps)` (override) | Sets `leash_jump_ = steps`, saves control history, slides `control_`. |
| `setGamma/getGamma`, `setRExp/getRExp` | Tsallis parameters `params_.gamma`, `params_.r`. |
| `setOffsetDecayRate/getOffsetDecayRate` | Forwarded to `sampler_`. |
| `setColoredNoiseExponents(std::vector<float>&)`, `getColoredNoiseExponent(i)`, `getColoredNoiseExponents()` | Read/write the sampler params' `exponents[i]` (one exponent $\beta$ per control channel; PSD $\propto f^{-\beta}$: 0 = white, 1 = pink, 2 = red/Brownian). The setter writes `new_exponents.size()` entries and then `sampler_->setParams`. |
| `setNoiseDecay(decay)` | Sets sampler params `std_dev_decay`. |
| `setStateLeashLength(dist, index = 0)` / `getStateLeashLength(index)` | `params_.state_leash_dist_[index]`. |
| `getLeashActive()` / `setLeashActive(bool)` | Enable the leash (member `leash_active_`, not part of params). |
| `setPercentageSampledControlTrajectories(perc)` | multiplier 1. |
| `calculateSampledStateTrajectories()`, `chooseAppropriateKernel()` | Same as Vanilla. |

Protected members: `leash_jump_ = 1`, `leash_active_ = false`, `control_std_dev_decay_ = 1.0` (unused), `computeStateTrajectory`, `smoothControlTrajectory`. A protected `getColoredNoiseExponentsLValue()` refers to `params_.colored_noise_exponents_`, which no longer exists in `ColoredMPPIParams`; it is dead code and only compiles because it is never instantiated.

## Usage

```cpp
#include <mppi/controllers/ColoredMPPI/colored_mppi_controller.cuh>

using SAMPLER = mppi::sampling_distributions::ColoredNoiseDistribution<DYN::DYN_PARAMS_T>;
SAMPLER::SAMPLING_PARAMS_T sp;
for (int i = 0; i < DYN::CONTROL_DIM; ++i) { sp.std_dev[i] = 1.0f; sp.exponents[i] = 1.0f; }  // pink noise
auto sampler = new SAMPLER(sp);

auto ctrl = new ColoredMPPIController<DYN, COST, FB, T, K, SAMPLER>(model, cost, fb, sampler,
                                                                    dt, 1, 1.0f, 0.0f);
auto p = ctrl->getParams();
p.dynamics_rollout_dim_ = dim3(64, 4, 1);
p.cost_rollout_dim_     = dim3(T, 1, 1);
ctrl->setParams(p);
ctrl->setGamma(10.0f);   // AFTER setParams: switch from exp weights to Tsallis weights...
ctrl->setRExp(2.0f);     // ...with r = 2 (linear)
```

`examples/double_integrator_example.cu` selects the sampler with `#ifdef USE_COLORED_NOISE` (`ColoredNoiseDistribution` vs `GaussianDistribution`). See also `tests/sampling_distributions/colored_noise_tests.cu`.

## Gotchas / source oddities

* After smoothing, **only control channel index 1** is clamped to `model_->control_rngs_[1]` (hard-coded; the generic `enforceConstraints` loop is commented out). With a 1-D control (`CONTROL_DIM == 1`) this indexes past the end of `control_rngs_` and `Eigen` columns; use this controller only with `CONTROL_DIM >= 2` or fix the loop.
* Copy constructors of `ColoredMPPIParams` drop `r`, `gamma`, `state_leash_dist_`, so `getParams()`/`setParams()` round trips reset them (see above).
* `Tsallis` weights ignore $\lambda$; remember to tune `gamma` in cost units.
* `setColoredNoiseExponents` takes a non-const reference to a `std::vector<float>` (pass an lvalue).
