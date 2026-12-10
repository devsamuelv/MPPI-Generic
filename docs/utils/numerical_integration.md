# Numerical integration and activation functions

Two small math files: a host-side RK4 integrator template and scalar NN activation functions.

**Source:** `include/mppi/utils/numerical_integration.h`, `include/mppi/utils/activation_functions.cuh`

## `rk4integrate` (global namespace, host)
```cpp
template <class DYN>
void rk4integrate(DYN* dynamics, float dt,
                  const Eigen::Ref<typename DYN::state_array>& x_k,
                  const Eigen::Ref<typename DYN::control_array>& u_k,
                  Eigen::Ref<typename DYN::state_array> x_kp1);
```
Classical 4th-order Runge–Kutta with a zero-order hold on $u_k$:

$$
\begin{aligned}
k_1&=f(x_k,u),\; k_2=f(x_k+\tfrac{dt}{2}k_1,u),\; k_3=f(x_k+\tfrac{dt}{2}k_2,u),\; k_4=f(x_k+dt\,k_3,u)\\
x_{k+1}&=x_k+\tfrac{dt}{6}(k_1+2k_2+2k_3+k_4)
\end{aligned}
$$

> **In words:** Runge–Kutta 4 advances the state by $dt$ using four slope estimates $k_1\ldots k_4$ of the dynamics $f$ (at the start, twice at the midpoint, and at the end) and a weighted average of them, which is far more accurate than a single Euler step. $u$ is held constant over the step.

Instead of calling `computeStateDeriv` directly, the implementation calls `dynamics->step(x, x_next, k, u, output, t=0, dt_i)` four times with step sizes $dt/2,dt/2,dt,dt/2$, each time taking the *output state derivative* `k_i` from `step` and the intermediate `x_next_i` as the next evaluation point (the commented-out lines show the direct formulation). Requirements on `DYN`: typedefs `state_array`, `control_array`, `output_array`, and a `step(const state&, state& next, state& deriv, const control&, output&, float t, float dt)` method that returns the state derivative in `deriv`. Note that `step` may itself apply dynamics-specific post-processing (e.g. angle wrapping, clamping) to `x_next_i`; `x_kp1` is not post-processed. Dynamics other than `rk4integrate`-based ones usually just use Euler (`x + dt*xdot`) inside `Dynamics::step`.

## Activation functions (`mppi::nn`, `activation_functions.cuh`)
All `__host__ __device__` `float` functions (includes `math_utils.h` for `SQ`).

| Function | Definition |
|---|---|
| `tanh(x)` | `tanhf(x)` (hardware-accelerated on newer GPUs; hand-rolled exp version commented out as slower) |
| `tanh_accurate(x)` | `tanhf(x)` |
| `tanh_deriv(x)` | $1-\tanh^2 x$ (takes the *pre-activation* input, not the output) |
| `relu(x)` | $\max(0,x)$ |
| `sigmoid(x)` | device: $\tfrac12\big(1+\tanh(x/2)\big)$; host: $1/(1+e^{-x})$ (mathematically identical) |
| `sigmoid_accurate(x)` | $1/(1+e^{-x})$ on both |
| `tanh_vel_scale(state, vel, c[2])` | $\text{state}\cdot c_1\tanh(\text{vel}\cdot c_0)$ |
| `tanh_scale(state, c[2])` | $c_1\tanh(\text{state}\cdot c_0)$ |
| `tanhshrink(x)` | $x-\tanh x$ |
| `tanhshrink_scale(x, scale)` | $s\,\operatorname{tanhshrink}(x/s)$ |

These are used by the neural-network helpers ([`../nn_and_textures/README.md`](../nn_and_textures/README.md)) and by learned dynamics.
