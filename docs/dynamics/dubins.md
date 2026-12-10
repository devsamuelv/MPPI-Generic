# Dubins Dynamics

Kinematic unicycle / Dubins car: the controls are forward speed and yaw rate, so the model has no dynamic states. Yaw is wrapped to $[-\pi,\pi]$ after each step and interpolation of yaw is angle-aware.

**Source:** `include/mppi/dynamics/dubins/dubins.cuh`, `include/mppi/dynamics/dubins/dubins.cu`

## Vectors

| Index | State | Control | Output |
|---|---|---|---|
| 0 | `POS_X` (m) | `VEL` (m/s, forward speed $v$) | `POS_X` |
| 1 | `POS_Y` (m) | `YAW_RATE` (rad/s, $\omega$) | `POS_Y` |
| 2 | `YAW` (rad, $\psi$) | – | `YAW` |

`DubinsParams` has no parameters (only the index enums).

## Equations of motion

$$
\dot x = v\cos\psi,\qquad \dot y = v\sin\psi,\qquad \dot\psi = \omega
$$

> **In words:** A car-like point driving forward: state is position $(x,y)$ and heading $\psi$. It moves at speed $v$ in the direction it faces, and turns at the yaw rate $\omega$; both $v$ and $\omega$ are the controls.

Integration (`updateState`, host and device):

$$
x_{t+1} = x_t + \dot x\,\Delta t,\qquad \psi_{t+1} = \operatorname{normalizeAngle}(\psi_t + \omega\,\Delta t)
$$

> **In words:** One Euler step: advance each quantity by its rate times the time step $\Delta t$; heading is then wrapped back into $[-\pi,\pi]$ so $359^\circ$ and $-1^\circ$ are treated as the same angle.

(`angle_utils::normalizeAngle`; device version wraps only the element `S_INDEX(YAW)`, parallelised over `threadIdx.y`.)

## Jacobians

`computeGrad` returns `true` and writes (for zeroed `A`,`B`):
$A_{0,2}=-v\sin\psi,\ A_{1,2}=v\cos\psi$; $B_{0,0}=\cos\psi,\ B_{1,0}=\sin\psi,\ B_{2,1}=1$.

## API

| Member | Notes |
|---|---|
| `DubinsDynamics(cudaStream_t = nullptr)` | |
| `computeDynamics` host/device | above |
| `updateState` host/device | Euler + yaw wrap; `using PARENT_CLASS::updateState` re-exposes the parent overloads |
| `interpolateState(s1, s2, alpha)` | linear for position, `angle_utils::interpolateEulerAngleLinear` for yaw (takes `Eigen::Ref<state_array>` non-const) |
| `computeGrad` | above |
| `stateFromMap` | keys `"POS_X","POS_Y","YAW"` |

Note `computeStateDeriv` is inherited: `computeKinematics` is empty; everything is in `computeDynamics`.

## Usage

```cpp
DubinsDynamics model;
std::array<float2, 2> rng{{ make_float2(0.f, 5.f), make_float2(-2.f, 2.f) }};  // v, omega limits
model.setControlRanges(rng);
DubinsDynamics::state_array x = DubinsDynamics::state_array::Zero(), xn, xd;
DubinsDynamics::control_array u; u << 1.f, 0.3f;
DubinsDynamics::output_array y;
model.step(x, xn, xd, u, y, 0.f, 0.05f);
```
