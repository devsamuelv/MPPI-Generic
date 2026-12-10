# Quadrotor Dynamics

Point-mass quadrotor with quaternion attitude. The commanded inputs are body angular rates and collective thrust; the (unmodelled) low-level rate controller is approximated as a first-order lag per axis. The quaternion is renormalised after each Euler step.

**Source:** `include/mppi/dynamics/quadrotor/quadrotor_dynamics.cuh`, `include/mppi/dynamics/quadrotor/quadrotor_dynamics.cu`

Coordinate frame: NWU (z up). Quaternion order in the state is $(w,x,y,z)$.

## Vectors

| Index | State (`StateIndex`) | Unit |
|---|---|---|
| 0–2 | `POS_X, POS_Y, POS_Z` | m |
| 3–5 | `VEL_X, VEL_Y, VEL_Z` | m/s |
| 6–9 | `QUAT_W, QUAT_X, QUAT_Y, QUAT_Z` | – |
| 10–12 | `ANG_VEL_X, ANG_VEL_Y, ANG_VEL_Z` | rad/s |

| Index | Control (`ControlIndex`) | Unit |
|---|---|---|
| 0 | `ANG_RATE_X` (commanded roll rate) | rad/s |
| 1 | `ANG_RATE_Y` | rad/s |
| 2 | `ANG_RATE_Z` | rad/s |
| 3 | `THRUST` | N |

Output (`OutputIndex`): 13 entries with the same names/order as the state (identity via default `stateToOutput`).

## Parameters: `QuadrotorDynamicsParams`

| Field | Default | Symbol |
|---|---|---|
| `tau_roll` | `0.25` s | $\tau_p$ |
| `tau_pitch` | `0.25` s | $\tau_q$ |
| `tau_yaw` | `0.25` s | $\tau_r$ |
| `mass` | `1` kg | $m$ |

Constructor `QuadrotorDynamicsParams(float mass)` also exists.

## Equations of motion

With $p$ position, $v$ velocity, $q$ unit quaternion, $\omega=(\omega_x,\omega_y,\omega_z)$ body rates, $u_\omega$ commanded rates, $T$ thrust, $R(q)$ the body-to-world DCM (`mppi::math::Quat2DCM`, third column $R_{:,3}$), $g=$ `mppi::math::GRAVITY` $=9.81$:

$$
\dot p = v,\qquad
\dot v = \frac{T}{m} R(q)\,e_3 - g\,e_3,
$$

> **In words:** Position changes at the velocity. Velocity changes by thrust $T/m$ along the rotor axis (body $z$ axis rotated into the world by $R(q)$, $e_3$ being the unit vertical) minus gravity $g$ pulling down.

$$
\dot q = \tfrac12 \begin{bmatrix}
-\omega_x q_x - \omega_y q_y - \omega_z q_z\\
\omega_x q_w - \omega_y q_z + \omega_z q_y\\
\omega_x q_z + \omega_y q_w - \omega_z q_x\\
-\omega_x q_y + \omega_y q_x + \omega_z q_w
\end{bmatrix}\ (\texttt{omega2edot}),\qquad
\dot\omega_i = \frac{u_{\omega,i} - \omega_i}{\tau_i}.
$$

> **In words:** The first part turns body rotation rates $\omega$ into the rate of change of the attitude quaternion $q=(q_w,q_x,q_y,q_z)$. The second says each actual rate $\omega_i$ lags the commanded rate $u_{\omega,i}$ with time constant $\tau_i$ (smaller $\tau$ = faster response).

Integration (`updateState`, host and device): Euler step from the base class, then

$$
q_{t+1} \leftarrow \frac{q_{t+1}}{\lVert q_{t+1}\rVert\,\operatorname{sign}(q_w)}
$$

> **In words:** After each Euler step the quaternion is rescaled to length 1 (so it stays a valid rotation) and its sign is chosen so $q_w\ge 0$, since $q$ and $-q$ describe the same attitude.

(`copysign(1, q_w)` — forces $q_w \ge 0$, i.e. a canonical hemisphere, as well as unit norm).

## Constraints and defaults

- `QuadrotorDynamics(cudaStream_t = 0)`: sets `control_rngs_[THRUST] = [0, 36]` N (comment in source: reasonable value still to be determined); the three rate controls stay unbounded.
- `QuadrotorDynamics(std::array<float2,4> control_rngs, stream)`: user ranges.
- Both set `zero_control_[3] = GRAVITY` (note: that is the **hover thrust for 1 kg**; with `mass != 1` hover thrust is $m g$ and `zero_control_` should be updated via `setZeroControl`). The deadband logic in `enforceConstraints` uses `zero_control_`.
- `getZeroState()` (host) and `getZeroState(float*)` (host/device) return zeros with `QUAT_W = 1` (identity attitude).

## Jacobians

`computeGrad` fills only a partial Jacobian (velocity/quaternion state derivatives are marked TODO in the source): $A_{0:3,3:6}=I$, $A_{10:13,10:13}=-\mathrm{diag}(1/\tau)$; $B_{3:6,3}=R_{:,3}/m$, the $B_{6:10,0:3}$ quaternion-rate block, and $B_{10:13,0:3}=\mathrm{diag}(1/\tau)$. It returns **`false`**, signalling that the Jacobian is incomplete; DDP then ignores it and falls back to finite differences.

## Device implementation notes

`computeDynamics(float*, ...)` works on sub-arrays `v=state+3`, `q=state+6`, `w=state+10`; rows of `x_dot`/`v_dot` are strided over `threadIdx.y`, there is a `__syncthreads()` before the gravity subtraction (done by `threadIdx.y == 0`) and one at the end. `omega2edot` and the $\dot\omega$ lines run on every y-lane redundantly. `updateState` renormalises $q$ with a y-strided loop.

## API

| Member | Notes |
|---|---|
| `computeDynamics` host / device, `updateState` host / device, `computeGrad`, `printState(float*)` | above |
| `getZeroState()` / `getZeroState(float*)` | identity quaternion |
| `stateFromMap(map)` | reads keys `POS_X/Y/Z`, `VEL_X/Y/Z`, `Q_X/Y/Z/W`, `OMEGA_X/Y/Z` |

## Usage

```cpp
std::array<float2, 4> rng;
rng[0] = rng[1] = rng[2] = make_float2(-3.f, 3.f);   // rad/s
rng[3] = make_float2(0.f, 20.f);                     // N
QuadrotorDynamics model(rng);
QuadrotorDynamics::state_array x = model.getZeroState(), xn, xd;
QuadrotorDynamics::control_array u = model.getZeroControl();   // hover (1 kg)
QuadrotorDynamics::output_array y;
model.step(x, xn, xd, u, y, 0.f, 0.01f);
```

## Source oddities

- `stateFromMap` fills a local array `s` but returns a **default-constructed** `state_array()`; the filled values are discarded (bug).
- `computeGrad` returns `false` and contains unfinished blocks.
- Host `computeDynamics` contains a no-op statement `state_der.block<3,1>(0,0);`.
