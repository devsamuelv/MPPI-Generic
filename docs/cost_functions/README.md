# Cost Functions and Shaping Functions

Everything MPPI needs to *score* a rollout lives here: the `Cost` base class and its concrete implementations (cartpole, quadratic, AutoRally, quadrotor, double integrator), the cost-to-weight "shaping" functions, and the risk measures in `risk_utils`.

**Source:** `include/mppi/cost_functions/**`, `include/mppi/shaping_functions/**`, `include/mppi/utils/risk_utils.cu`, `include/mppi/utils/risk_utils.cuh`

## Pages

| Page | Covers |
|---|---|
| [cost_base.md](cost_base.md) | `CostParams`, `Cost<CLASS_T, PARAMS_T, DYN_PARAMS_T>` interface, kernel/shared-memory contract, **how to write a new cost** |
| [quadratic_cost.md](quadratic_cost.md) | Generic diagonal quadratic tracking cost (`QuadraticCost`, `QuadraticCostTrajectory`) |
| [cartpole_quadratic_cost.md](cartpole_quadratic_cost.md) | `CartpoleQuadraticCost` |
| [autorally_costs.md](autorally_costs.md) | `ARStandardCost`, `ARRobustCost` (costmap texture, slip/speed/crash terms) |
| [quadrotor_costs.md](quadrotor_costs.md) | `QuadrotorQuadraticCost`, `QuadrotorMapCost` (gate racing) |
| [double_integrator_costs.md](double_integrator_costs.md) | `DoubleIntegratorCircleCost`, `DoubleIntegratorRobustCost` |
| [shaping_functions.md](shaping_functions.md) | `ShapingFunction`, `CEMShapingFunction` and the cost-to-weight maps used by the controllers |
| [risk_utils.md](risk_utils.md) | `mppi::RiskMeasure` (mean/min/max/VaR/CVaR over a cost sample set) |

## Role in the MPPI pipeline

```mermaid
flowchart LR
  D["dynamics step: x, u -> x_next, y"] --> C["Cost::computeRunningCost(y, u, t, theta_c, crash)"]
  S["sampler: computeLikelihoodRatioCost"] --> SUM
  C --> SUM["running_cost += state cost + control-likelihood cost"]
  SUM --> R["reduction over threadIdx.y"]
  R --> T["+ terminalCost(y_T) / num_timesteps"]
  T --> J["trajectory_costs_d[i] = S_i"]
  J --> W["shaping: w_i = f(S_i - baseline)"]
  W --> U["weighted update of u"]
```

Every cost is divided by `num_timesteps` (running sum and terminal cost), so trajectory costs are *time-averaged*. The control-effort term is **not** inside `Cost::computeControlCost` (it returns 0); it comes from the sampler's likelihood ratio. `CostParams::control_cost_coeff` is used only by `computeFeedbackCost` (R-MPPI).

## Class hierarchy

```mermaid
classDiagram
  class Managed
  class Cost~CLASS_T, PARAMS_T, DYN_PARAMS_T~
  Managed <|-- Cost
  Cost <|-- QuadraticCostImpl
  QuadraticCostImpl <|-- QuadraticCost
  QuadraticCostImpl <|-- QuadraticCostTrajectory
  Cost <|-- CartpoleQuadraticCost
  Cost <|-- ARStandardCostImpl
  ARStandardCostImpl <|-- ARStandardCost
  ARStandardCostImpl <|-- ARRobustCostImpl
  ARRobustCostImpl <|-- ARRobustCost
  Cost <|-- QuadrotorQuadraticCost
  Cost <|-- QuadrotorMapCostImpl
  QuadrotorMapCostImpl <|-- QuadrotorMapCost
  Cost <|-- DoubleIntegratorCircleCost
  Cost <|-- DoubleIntegratorRobustCost
  Managed <|-- ShapingFunctionImpl
  ShapingFunctionImpl <|-- CEMShapingFunctionImpl
```

## Conventions

- Cost classes are in the global namespace (not `mppi::`), headers are `.cuh` with the `.cu` implementation `#include`d at the bottom when compiled by `nvcc`.
- Costs are **non-negative penalties to be minimised** except where noted (`QuadrotorMapCostParams::gate_pass_cost` is a negative reward).
- The state passed to a cost is the dynamics **output** vector `y` (`OUTPUT_DIM`), not the internal state `x`.
- Texture/map helpers (`TwoDTextureHelper`) are documented in [../nn_and_textures/README.md](../nn_and_textures/README.md); dynamics in [../dynamics/README.md](../dynamics/README.md); the kernels that call costs in [../core/README.md](../core/README.md).
