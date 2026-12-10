# Examples

Three standalone programs in `examples/`, each built as its own executable (target name = file stem) when `-DMPPI_BUILD_EXAMPLES=ON`. They run closed-loop simulations where the "real system" is the same dynamics model used by the controller.

**Source:** `examples/CMakeLists.txt`, `examples/cartpole_example.cu`, `examples/double_integrator_example.cu`, `examples/double_integrator_CORL2020.cu`

`examples/CMakeLists.txt` globs `*.cu`, and for each file creates an executable linked to `mppi_header_only_lib` (`MPPI::MPPI`). A new `.cu` dropped into `examples/` is picked up on re-running CMake. Build: `cmake -DMPPI_BUILD_EXAMPLES=ON .. && make cartpole_example`. Executables are written to `<build>/examples/`; the CORL experiment writes its `.npy` files to its **working directory**.

## The generic closed-loop pattern

All examples follow the same receding-horizon loop:

```mermaid
flowchart TD
  A["construct dynamics, cost, sampler, feedback"] --> B["construct controller(model, cost, fb, sampler, dt, max_iter, lambda, alpha)"]
  B --> C["optionally setParams: dynamics_rollout_dim_, cost_rollout_dim_"]
  C --> D{"t < horizon?"}
  D -- yes --> E["computeControl(x, optimization_stride=1)"]
  E --> F["u0 = getControlSeq().col(0)"]
  F --> G["optional: computeFeedback, getFeedbackControl"]
  G --> H["model.step / computeDynamics + updateState"]
  H --> I["controller.slideControlSequence(1)"]
  I --> D
  D -- no --> J["report / save, free memory"]
```

Common constructor arguments for controllers: `dt` (s), `max_iter` (MPPI iterations per `computeControl`), `lambda` ($\lambda$, inverse temperature in $w_k \propto \exp(-\tfrac{1}{\lambda}(S_k-\min S))$), `alpha` (see [controllers](../controllers/README.md) for its exact role).

## `cartpole_example.cu`

Includes `<mppi/instantiations/cartpole_mppi/cartpole_mppi.cuh>`; `SAMPLER_T = GaussianDistribution<CartpoleDynamics::DYN_PARAMS_T>`. Swings a cart-pole up while driving the cart to $x=20$ using 2048 rollouts, 100 timesteps, 5000 control steps at $dt=0.02$ s.

1. **Model and cost** (heap allocated):
   ```cpp
   auto model = new CartpoleDynamics(1.0, 1.0, 1.0);   // cart mass, pole mass, pole length
   auto cost  = new CartpoleQuadraticCost;
   model->control_rngs_->x = -5;  model->control_rngs_->y = 5;   // force limits [-5, 5]
   ```
2. **Cost parameters** — weights on cart position/velocity, pole angle/angular velocity (`50, 10, 200, 1`), zero control cost and terminal cost, goal `desired_terminal_state = (20, 0, π, 0)`; applied via `cost->setParams(new_params)`.
3. **Hyper-parameters**: `dt=0.02`, `max_iter=1`, `lambda=0.25`, `alpha=0.0`, `num_timesteps=100`.
4. **Sampler**: `SAMPLING_PARAMS_T` with `std_dev[i]=5.0` for each control dim, `new SAMPLER_T(sampler_params)`.
5. **Feedback**: `new DDPFeedback<CartpoleDynamics, num_timesteps>(model, dt)`.
6. **Controller**: `VanillaMPPIController<CartpoleDynamics, CartpoleQuadraticCost, DDPFeedback<...>, 100, 2048>(model, cost, fb_controller, sampler, dt, max_iter, lambda, alpha)`. Note the default 6th template parameter (sampler) is used for the type; the sampler instance is the one passed. Then rollout block sizes are overridden:
   ```cpp
   auto p = CartpoleController->getParams();
   p.dynamics_rollout_dim_ = dim3(64, 4, 1);
   p.cost_rollout_dim_     = dim3(64, 4, 1);
   CartpoleController->setParams(p);
   ```
7. **Loop** (5000 iterations): `computeControl(current_state, 1)`; take `getControlSeq().block(0,0,CONTROL_DIM,1)`; `model->enforceConstraints(state, control)`; `model->step(current_state, next_state, xdot, control, output, i, dt)`; every 50 steps print time, `getBaselineCost()` and the state; `slideControlSequence(1)`.
8. **Timing & cleanup**: prints wall-clock ms for the whole loop (includes printing) and deletes the objects (the feedback controller and sampler are deleted manually, after the controller).

Note that no feedback is applied (`computeFeedback` is never called); DDPFeedback is only required by the controller's template signature.

## `double_integrator_example.cu`

Minimal example with the generic `QuadraticCost<DYN>`, optional colored noise, and `Gaussian` fallback.

| Constant | Value |
|---|---|
| `TIMESTEPS` | 65 |
| `NUM_ROLLOUTS` | 128 |
| `dt` | 0.015 |
| `lambda`, `alpha`, `max_iter` | 1, 1.0, 1 |
| `total_time_horizon` | 300 steps |
| Initial state | $x_0=(-9,-9,0.1,0.1)$ (positions then velocities) |
| Goal | $x_g=(-4,-4,0,0)$ |

1. `#define USE_COLORED_NOISE` selects `ColoredNoiseDistribution<DYN::DYN_PARAMS_T>` (parameter `exponents[i] = 1.0`, i.e. $1/f$ "pink" noise) instead of `GaussianDistribution`; `std_dev[i] = 0.5`.
2. Cost: `QuadraticCost<DYN>` params `s_coeffs` $=(5,5,0.5,0.5)$ and `s_goal` $=x_g$, giving a running cost $\sum_i q_i (x_i-x_{g,i})^2$ (see [cost functions](../cost_functions/README.md)).
3. Objects are stack-allocated: `DYN model; COST cost; FB_CONTROLLER fb_controller(&model, dt);` then `VanillaMPPIController<DYN, COST, FB_CONTROLLER, TIMESTEPS, NUM_ROLLOUTS, SAMPLER> controller(&model,&cost,&fb_controller,&sampler,dt,max_iter,lambda,alpha)`; block dims `dim3(64,1,1)` for dynamics and cost kernels.
4. Loop: `computeControl(x,1)`, `getControlSeq()`, `getFreeEnergyStatistics()` (fetched but unused), `model.step(x, x_next, xdot, u, y, t, dt)`, print every 10 steps, `slideControlSequence(1)`, accumulate `cost.computeRunningCost(y, u, t, &crash)`.
5. Prints `Total Cost`.

## `double_integrator_CORL2020.cu`

Reproduces the double-integrator-on-a-circular-track comparison from the Robust MPPI paper (CoRL 2020): Vanilla MPPI, Tube-MPPI and Robust MPPI (R-MPPI) with a "standard" and a "robust" cost, under identical random disturbances. It is a single `main` that calls seven `run*` functions in sequence; each writes `.npy` files via `cnpy::npy_save(name, data, shape, "w")`.

### Common configuration

| Item | Value |
|---|---|
| Dynamics | `DoubleIntegratorDynamics` (`Dyn`); state $(x,y,v_x,v_y)$; `Dyn model(100)` sets `system_noise=100` (all runs except the first, which uses the default `system_noise=1`) |
| Standard cost `SCost` | `DoubleIntegratorCircleCost` (annulus radii $1.875$–$2.125$, desired speed 2, crash cost 1000 by default) |
| Robust cost `RCost` | `DoubleIntegratorRobustCost`, `crash_cost = 100`; `getLipshitzConstantCost()` returns `crash_cost` |
| Horizon | `num_timesteps = 50`; `total_time_horizon = 5000` steps; `dt = 0.02` s |
| `max_iter`, `lambda`, `alpha` | 1, 2, 0.0 |
| Rollouts | 1024; `dynamics_rollout_dim_ = cost_rollout_dim_ = dim3(64,1,1)` |
| Sampler | `GaussianDistribution<Dyn::DYN_PARAMS_T>`, `std_dev = 1` per control dim |
| Feedback | `DDPFeedback<Dyn, 50>` with `fb_params.Q.diagonal() << 500, 500, 100, 100` (`R` left at default identity) |
| Initial state | $x_0 = (2, 0, 0, 1)$ |
| Disturbance | `std::mt19937` seeded with 7, `N(0,1)`; `universal_noise` is a `STATE_DIM x 5000` matrix where only rows 2,3 (velocities) are non-zero. Applied as $x \leftarrow x + \xi_t \sqrt{\sigma_{sys}}\, dt$ with `sigma_sys = model.getParams().system_noise` |

Because `main` generates the noise once, all seven runs see the same $\xi_t$ sequence.

### Per-step procedure (shared by all runs)

```mermaid
flowchart TD
  A["(R-MPPI only) updateImportanceSamplingControl(x, 1)"] --> B["computeControl(x, 1)"]
  B --> C["computeFeedback(x)"]
  C --> D["computeFeedbackPropagatedStateSeq()"]
  D --> E["nominal_trajectory = getTargetStateSeq(); nominal_control = getControlSeq(); fe_stat = getFreeEnergyStatistics()"]
  E --> F["save state, nominal trajectory, free energy"]
  F --> G["u = nominal_control.col(0) + getFeedbackControl(x, nominal_trajectory.col(0), 0)"]
  G --> H["computeDynamics(x, u, xdot); updateState(x, xdot, dt)"]
  H --> I["(Tube only) updateNominalState(u)"]
  I --> J["x += noise.col(t) * sqrt(system_noise) * dt"]
  J --> K["slideControlSequence(1)"]
```

The applied control is the open-loop MPPI control plus the DDP ancillary (tracking) feedback relative to the controller's target state sequence: $u_t = u^*_{t} + K_t (x_t - \bar x_t)$. Vanilla runs call `controller.initFeedback()` before the loop.

### The seven runs

| Function | Controller | Cost | `system_noise` | Specifics | Output prefix |
|---|---|---|---|---|---|
| `runVanilla` | `VanillaMPPIController<Dyn,SCost,Feedback,50,1024,Sampler>` | `SCost` | default (1) | | `vanilla_` |
| `runVanillaLarge` | same | `SCost` | 100 | | `vanilla_large_` |
| `runVanillaLargeRC` | same with `RCost` | `RCost` | 100 | | `vanilla_large_robust_` |
| `runTube` | `TubeMPPIController<...,Sampler>` | `SCost` | 100 | `setNominalThreshold(20)` | `tube_` |
| `runTubeRC` | `TubeMPPIController<Dyn,RCost,Feedback,50,1024>` (default sampler type, though a `Sampler` instance is passed) | `RCost` | 100 | `setNominalThreshold(2)` | `tube_robust_` |
| `runRobustSc` | `RobustMPPIController<...,Sampler>(..., value_function_threshold=20)` | `SCost` | 100 | | `robust_sc_` |
| `runRobustRc` | `RobustMPPIController` | `RCost` | 100 | `value_function_threshold = 20` | `robust_rc_` |

Tube runs additionally call `controller.updateNominalState(current_control)` after propagating the real system. R-MPPI runs call `updateImportanceSamplingControl(x, 1)` before `computeControl`.

### Metrics recorded per time step $t$

`fe_stat` is a `freeEnergyEstimate` pair (`nominal_sys`, `real_sys`, plus `nominal_state_used`), with fields `freeEnergyMean`, `freeEnergyVariance`, `freeEnergyModifiedVariance`, `increase`.

| Quantity | Definition in code |
|---|---|
| State trajectory | `x` before propagation, shape `(5000, 4)` |
| Nominal trajectory | `getTargetStateSeq()` (`4 x 50`), saved as `(5000, 50, 4)` |
| Real free energy | `fe_stat.real_sys.freeEnergyMean` |
| Nominal free energy | `fe_stat.nominal_sys.freeEnergyMean` (tube/robust only) |
| `nominal_state_used` | `fe_stat.nominal_state_used` (0/1-like flag for whether the nominal-state candidate was used) |
| Nominal FE bound (R-MPPI) | $\text{threshold} + 2\,\mathrm{Var}_{mod}$, i.e. `value_function_threshold + 2 * nominal_sys.freeEnergyModifiedVariance` |
| Real FE bound (`robust_rc` only) | $\bar F_{nom} + L_c \,\lVert x - \bar x_0\rVert$, with $L_c$ = `cost.getLipshitzConstantCost()` |
| Real FE growth bound (`robust_rc` only) | $(\text{threshold} - \bar F_{nom}) + L_c \cdot 8 \cdot 20 \cdot \text{computeDF()} + 2\,\mathrm{Var}_{mod}$ |
| FE growth (`robust_rc`) | `nominal_sys.increase`, `real_sys.increase` |

Files written to the working directory (all `float32`, shapes in parentheses):

- `{prefix}state_trajectory.npy` $(5000,4)$, `{prefix}nominal_trajectory.npy` $(5000,50,4)$
- `vanilla*_free_energy.npy` $(5000)$ for vanilla runs; `tube*`/`robust_*` write `{prefix}nominal_free_energy.npy`, `{prefix}real_free_energy.npy`, `{prefix}nominal_state_used.npy`
- `robust_sc_*` and `robust_rc_*` additionally write `*_real_free_energy_bound.npy`, `*_nominal_free_energy_bound.npy`, `*_real_free_energy_growth_bound.npy`; `robust_rc_*` also `*_real_free_energy_growth.npy`, `*_nominal_free_energy_growth.npy`.

These are consumed by `scripts/double_integrator/plot_stuff.py` and the video generators, see [scripts.md](scripts.md).

### Source oddities in the CORL example

- In `runRobustSc` the files named `robust_sc_real_free_energy_bound.npy` and `robust_sc_nominal_free_energy_bound.npy` are written from the *swapped* vectors (the "real" file contains the nominal bound, the "nominal" file contains the zero-filled real bound). In `runRobustSc` the real bounds are never computed (stay 0).
- `tubeFailure(float*)` (annulus check with radii $1.675$/$2.325$) is defined but never called.
- The track used by the cost (radii $1.875$–$2.125$, centre radius 2) matches the plotting scripts (`2 ± 0.125`).
- `runVanilla` uses the default `system_noise = 1`; the other runs use 100, so the "vanilla" vs "vanilla_large" naming refers to disturbance magnitude.
