# Double Integrator Dynamics

Planar point mass whose controls are accelerations. Includes an optional host-side stochastic state disturbance used to emulate system noise in simulation. Explicit Euler integration (base class).

**Source:** `include/mppi/dynamics/double_integrator/di_dynamics.cuh`, `include/mppi/dynamics/double_integrator/di_dynamics.cu`

## Vectors

| Index | State (`StateIndex`) | Control (`ControlIndex`) | Output (`OutputIndex`) |
|---|---|---|---|
| 0 | `POS_X` (m) | `ACCEL_X` (m/s²) | `POS_X` |
| 1 | `POS_Y` (m) | `ACCEL_Y` (m/s²) | `POS_Y` |
| 2 | `VEL_X` (m/s) | – | `VEL_X` |
| 3 | `VEL_Y` (m/s) | – | `VEL_Y` |

## Parameters: `DoubleIntegratorParams`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `system_noise` | `float` | `1` | variance $\sigma^2$ of the velocity disturbance (see below) |

## Equations of motion

$$
\dot p_x = v_x,\quad \dot p_y = v_y,\quad \dot v_x = a_x,\quad \dot v_y = a_y
$$

> **In words:** A point mass on a plane: state is position $(p_x,p_y)$ and velocity $(v_x,v_y)$, the controls are accelerations $(a_x,a_y)$. Position changes at the velocity and velocity changes at the commanded acceleration; no friction or inertia.

i.e. $\dot x = A x + B u$ with $A=\begin{bmatrix}0&I\\0&0\end{bmatrix}$, $B=\begin{bmatrix}0\\I\end{bmatrix}$. `computeGrad` writes `A(0,2)=A(1,3)=1`, `B(2,0)=B(3,1)=1` and returns `true`; `B(state)` returns the (state-independent) $B$ as a new `dfdu`.

Host and device `computeDynamics` use hard-coded indices 0..3. No state constraints; control clamping from the base class.

## Simulated system noise (host only)

`computeStateDisturbance(dt, state)` adds

$$
x \leftarrow x + [0,\,0,\,\eta_x,\,\eta_y]^\top \Delta t,\qquad \eta\sim\mathcal N(0,\sigma^2)
$$

> **In words:** Simulated disturbance: each step, the velocities get a random kick of size $\eta\,\Delta t$, where $\eta$ is Gaussian noise with standard deviation $\sigma$. Positions are not disturbed directly.

using an `std::mt19937 gen` seeded from `std::random_device` in the constructor. `setStateVariance(system_variance = 1.0)` sets $\sigma=\sqrt{\text{system\_variance}}$ (the constructor calls it with `system_noise`). Not used by the device rollout.

## API

| Member | Notes |
|---|---|
| `DoubleIntegratorDynamics(float system_noise = 1, cudaStream_t stream = nullptr)` | |
| `computeDynamics` (host/device), `computeGrad`, `B(state)` | above |
| `computeStateDisturbance`, `setStateVariance` | above |
| `printState(float*)`, `printState(const float*)` | |
| `stateFromMap` | keys `"POS_X","POS_Y","VEL_X","VEL_Y"` |

## Usage

```cpp
DoubleIntegratorDynamics model(0.1f);   // system noise variance
std::array<float2, 2> rng{{ make_float2(-5, 5), make_float2(-5, 5) }};
model.setControlRanges(rng);
DoubleIntegratorDynamics::state_array x = model.getZeroState(), xn, xd;
DoubleIntegratorDynamics::control_array u; u << 1.f, 0.f;
DoubleIntegratorDynamics::output_array y;
model.step(x, xn, xd, u, y, 0.f, 0.02f);
model.computeStateDisturbance(0.02f, xn);  // optional simulated noise
```
