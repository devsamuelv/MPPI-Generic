# Cartpole quadratic cost (`cartpole_quadratic_cost.cuh/.cu`)

`CartpoleQuadraticCost` is the weighted squared error of the 4-dimensional cartpole output to a desired state, with an optional scaled terminal term.

**Source:** `include/mppi/cost_functions/cartpole/cartpole_quadratic_cost.cuh`, `include/mppi/cost_functions/cartpole/cartpole_quadratic_cost.cu`

## Params: `CartpoleQuadraticCostParams : CostParams<1>`

| Field | Default | Symbol | Meaning |
|---|---|---|---|
| `cart_position_coeff` | `1000` | $w_x$ | weight on $x$ |
| `cart_velocity_coeff` | `100` | $w_v$ | weight on $\dot x$ |
| `pole_angle_coeff` | `2000` | $w_\theta$ | weight on $\theta$ |
| `pole_angular_velocity_coeff` | `100` | $w_\omega$ | weight on $\dot\theta$ |
| `terminal_cost_coeff` | `0` | $w_T$ | multiplier for terminal cost |
| `desired_terminal_state[4]` | `{0, 0, M_PI, 0}` | $y^*$ | target $(x, \dot x, \theta, \dot\theta)$; $\theta=\pi$ is pole upright in the repo convention |
| `control_cost_coeff[0]` | `10.0` | | used only by `computeFeedbackCost` |

## Math

$$
c(y) = w_x (y_0-y^*_0)^2 + w_v (y_1-y^*_1)^2 + w_\theta (y_2-y^*_2)^2 + w_\omega (y_3-y^*_3)^2,
\qquad
\phi(y) = w_T\, c(y)
$$

> **In words:** $c$ is a weighted squared distance between the cart-pole's current output $y$ (cart position, cart velocity, pole angle, pole angular velocity) and the target $y^*$; bigger weights mean that quantity matters more. $\phi$ is the same error at the final step, scaled by $w_T$.


The angle difference is **not wrapped**: $\theta$ must be in the same branch as `desired_terminal_state[2]` (the cartpole dynamics keep $\theta$ unwrapped). The same `desired_terminal_state` is used for running and terminal costs (running cost ignores `timestep`, `crash_status`, `theta_c`).

## API

`CartpoleQuadraticCost(cudaStream_t stream = 0)`; derives from `Cost<CartpoleQuadraticCost, CartpoleQuadraticCostParams, CartpoleDynamicsParams>` (no `getCostFunctionName` override, so the base string is returned). Host: `computeStateCost(s, timestep=0, crash=nullptr)`, `terminalCost(s)`. Device: `computeStateCost(s, timestep=0, theta_c=nullptr, crash=nullptr)`, `terminalCost(s, theta_c)`.

```cpp
CartpoleQuadraticCost cost;
auto p = cost.getParams();
p.terminal_cost_coeff = 1.0f;
cost.setParams(p);
```
