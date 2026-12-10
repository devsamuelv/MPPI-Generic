# RacerSuspension

A full rigid-body model of a four-wheeled vehicle: 3-D position, quaternion attitude, inertial linear velocity and body angular velocity of the centre of gravity, a spring-damper at each wheel, Stribeck lateral friction, a clipped longitudinal wheel force from a linear engine model, and a first-order steering actuator. Roll/pitch/heave emerge from the wheel forces instead of from a kinematic assumption.

**Source:** `include/mppi/dynamics/racer_suspension/racer_suspension.cuh`, `include/mppi/dynamics/racer_suspension/racer_suspension.cu`

Base interface: [dynamics_base.md](dynamics_base.md). Texture helper: [../nn_and_textures/README.md](../nn_and_textures/README.md). Sibling models: [racer_dubins.md](racer_dubins.md), [README.md](README.md).

`class RacerSuspension : public Dynamics<RacerSuspension, RacerSuspensionParams>` — not a template; `STATE_DIM = 14`, `CONTROL_DIM = 2`, `OUTPUT_DIM = 26`.

## 1. State, control, output

### State (`RacerSuspensionParams::StateIndex`)

| Index | Name | Frame / unit | Meaning |
|---|---|---|---|
| 0–2 | `P_I_X`, `P_I_Y`, `P_I_Z` | inertial, m | Position of the **centre of gravity** (not base link) |
| 3–6 | `ATTITUDE_QW`, `QX`, `QY`, `QZ` | – | Unit quaternion body→inertial (re-normalised after each step) |
| 7–9 | `V_I_X`, `V_I_Y`, `V_I_Z` | inertial, m/s | CG velocity |
| 10–12 | `OMEGA_B_X`, `OMEGA_B_Y`, `OMEGA_B_Z` | body, rad/s | Angular velocity |
| 13 | `STEER_ANGLE` | rad | Road-wheel (bicycle) steering angle $\delta$ |

### Control (`ControlIndex`)

| Index | Name | Meaning |
|---|---|---|
| 0 | `THROTTLE_BRAKE` | $\ge0$ throttle, $<0$ brake of magnitude $-u$ |
| 1 | `STEER_CMD` | steering command; target angle is `STEER_CMD / steer_command_angle_scale` |

### Output (`OutputIndex`, 26 entries)

| Index | Name |
|---|---|
| 0–2 | `BASELINK_VEL_B_X`, `_Y`, `_Z` |
| 3–5 | `BASELINK_POS_I_X`, `_Y`, `_Z` |
| 6–8 | `YAW`, `ROLL`, `PITCH` |
| 9–10 | `STEER_ANGLE`, `STEER_ANGLE_RATE` |
| 11–18 | `WHEEL_POS_I_FL_X`, `_FL_Y`, `_FR_X`, `_FR_Y`, `_RL_X`, `_RL_Y`, `_RR_X`, `_RR_Y` |
| 19–22 | `WHEEL_FORCE_B_FL`, `_FR`, `_RL`, `_RR` (force magnitudes, N) |
| 23–25 | `ACCEL_X`, `ACCEL_Y`, `OMEGA_Z` |

`NUM_OUTPUTS = 26`.

## 2. `RacerSuspensionParams`

All fields are plain members of the struct (extends `DynamicsParams`). **Call `recalcParams()` after changing `wheel_radius`, `mass`, `wheel_base`, `width`, `height`, `gravity` or `k_s`**; the constructor calls it, but the derived quantities (`l_0`, `cg_pos_wrt_base_link`, `wheel_pos_wrt_base_link`, `Jxx/Jyy/Jzz`) are cached members.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `wheel_radius` | `float` | `0.32` | $r$ [m] |
| `mass` | `float` | `1447` | $m$ [kg] |
| `wheel_base` | `float` | `2.981` | $L$ [m] |
| `width` | `float` | `1.5` | Track $w$ [m] |
| `height` | `float` | `1.5` | Body height used for inertia [m] |
| `gravity` | `float` | `-9.81` | $g$ (negative) |
| `k_s[4]` | `float[4]` | `14000` each | Spring rate per wheel [N/m] (order FL, FR, RL, RR) |
| `c_s[4]` | `float[4]` | `2000` each | Damping per wheel [N·s/m] |
| `l_0[4]` | `float[4]` | `r + m/4·(-g)/k_s[i]` | Spring rest length (static equilibrium) — derived |
| `cg_pos_wrt_base_link` | `float3` | `(L/2, 0, 0.2)` | CG offset from base link — derived |
| `wheel_pos_wrt_base_link[4]` | `float3[4]` | FL $(L,w/2,0)$, FR $(L,-w/2,0)$, RL $(0,w/2,0)$, RR $(0,-w/2,0)$ | Wheel nominal positions — derived |
| `Jxx`, `Jyy`, `Jzz` | `float` | $\tfrac{m}{12}(h^2+w^2)$, $\tfrac{m}{12}(h^2+L^2)$, $\tfrac{m}{12}(L^2+w^2)$ | Principal inertias — derived |
| `mu` | `float` | `0.65` | Friction coefficient $\mu$ |
| `v_slip` | `float` | `0.1` | Stribeck saturation velocity [m/s] |
| `c_t` | `float` | `3.0` | Throttle gain |
| `c_b` | `float` | `10.0` | Brake gain |
| `c_v` | `float` | `0.2` | Linear drag |
| `c_0` | `float` | `0` | Constant acceleration |
| `steering_constant` | `float` | `0.6` | Steering first-order gain $k_s$ |
| `steer_command_angle_scale` | `float` | `-2.45` | Command scale (**divides** the command) |
| `gear_sign` | `int` | `1` | Declared; **not used** by the dynamics |
| `WHEEL_FRONT_LEFT/FRONT_RIGHT/REAR_LEFT/REAR_RIGHT` | `static const int` | `0,1,2,3` | Wheel indices |

## 3. Equations

Notation: $p$ = `P_I_*` position, $v$ = `V_I_*`, $R=R(q)$ body→inertial, $\omega$ = `OMEGA_B_*` (body frame), $\delta$ = `STEER_ANGLE`.

**Engine.** $v_x = (R^\top v)_x$, $u_{th}=\max(0,u_t)$, $u_{br}=\max(0,-u_t)$:

$$
a = c_t\,u_{th} - \operatorname{copysign}(c_b\,u_{br},\, v_x) - c_v\,v_x + c_0,\qquad F_{prop} = m\,a
$$

> **In words:** Forward acceleration $a$ is throttle ($c_t u_{th}$) minus braking (opposing the current motion, $c_b u_{br}$) minus linear drag ($c_v v_x$) plus a constant offset; multiplying by mass $m$ gives the propulsion force. $v_x$ is forward speed.

(`c_t, c_b, c_v, c_0` of the params; `acc`, `propulsion_force` in code.)

**Per wheel $i\in\{FL,FR,RL,RR\}$:**

1. Nominal wheel position relative to the CG in the body frame, $r_i = p^{w}_{i} - p^{cg}$ (`p_w_nom_B_i`), and in the world $p^{w,I}_i = p + R r_i$.
2. Ground height $h_i$ and normal $n_i$ at $p^{w,I}_i$. **The elevation-map query is currently commented out** (`TODO: Enable elevation map querying`): $h_i=0$ and $n_i=(0,0,1)$ always. The class still owns a `TwoDTextureHelper<float>` (`TEXTURE_ELEVATION_MAP = 0`, with the doc comment "texture 0 is elevation map (normal x, normal y, normal z, height)" suggesting an intended `float4` map), but the dynamics ignore it.
3. Compression and rate:

$$
l_i = p^{w,I}_{i,z} - h_i,\qquad
\dot p^{w,I}_i = v + R\,[\omega]_\times r_i,\qquad
\dot h_i = -\frac{n_x}{n_z}\dot p^{w,I}_{i,x} - \frac{n_y}{n_z}\dot p^{w,I}_{i,y},\qquad
\dot l_i = \dot p^{w,I}_{i,z} - \dot h_i
$$

> **In words:** Per wheel: $l_i$ is how far the wheel sits above ground (spring compression), $\dot p^{w,I}_i$ is the wheel-point velocity from body motion plus rotation, and $\dot h_i$, $\dot l_i$ are how fast the ground height and compression change (for sloped ground).

4. Spring force (cannot pull): $f_n^i = \max\!\big(0,\; -k_s^i (l_i - l_0^i) - c_s^i\,\dot l_i\big)$.
5. Steering of the front wheels (Ackermann): with $\tan\delta$ from the state,

$$
\delta_{FL} = \arctan\frac{L\tan\delta}{L - \tfrac{w}{2}\tan\delta},\qquad
\delta_{FR} = \arctan\frac{L\tan\delta}{L + \tfrac{w}{2}\tan\delta},\qquad
\delta_{RL}=\delta_{RR}=0.
$$

> **In words:** Ackermann steering: the inner and outer front wheels turn by slightly different angles ($L$ wheelbase, $w$ track width) so both roll around the same turn centre. Rear wheels do not steer.

6. Contact frame: $n^B = R^\top n$, wheel direction $d = (\cos\delta_i,\sin\delta_i,0)$, $s = \operatorname{normalize}(n^B\times d)$, $t = s\times n^B$, $R_{C\to B} = [t\;s\;n^B]$. Contact velocity $\dot p^{c,B} = R^\top(\dot p^{w,I}_x,\dot p^{w,I}_y,\dot h_i)$, $v_t = t\cdot\dot p^{c,B}$, $v_s = s\cdot\dot p^{c,B}$.
7. Friction forces (Stribeck, `stribeck_friction(v, mu_s, v_slip, &dmu/dv)`):

$$
\mu_s = \operatorname{clamp}\!\Big(\mu\,\frac{v_s}{v_{slip}},\,-\mu,\,\mu\Big),\qquad f_s = -\mu_s f_n,\qquad f_t = \operatorname{clamp}\!\Big(\frac{F_{prop}}{4},\,-\mu f_n,\,\mu f_n\Big)
$$

> **In words:** Sideways friction is proportional to sideways slip speed $v_s$ until it saturates at the friction coefficient $\mu$ (Stribeck), then scaled by the wheel's normal load $f_n$. The forward force is a quarter of the propulsion, limited by what grip $\mu f_n$ allows.

8. Force and torque: $F^B_i = R_{C\to B}(f_t, f_s, f_n)^\top$, contact point in body frame $c_i = R^\top(p^c_I - p)$ with $p^c_I = (p^{w,I}_{i,x}, p^{w,I}_{i,y}, h_i)$; accumulate $F^B = \sum F^B_i$, $\tau^B = \sum c_i\times F^B_i$.

**Rigid body.**

$$
\dot p = v,\qquad
\dot v = \tfrac1m R\,F^B + (0,0,g)^\top,\qquad
\dot q = \tfrac12\, q\otimes(0,\omega),
$$

> **In words:** Newton's laws for the whole car: position changes at velocity; acceleration is the summed wheel forces (rotated to world) over mass plus gravity; the quaternion $q$ evolves with the body rotation rate $\omega$.

$$
\dot\omega = J^{-1}\big(J\omega\times\omega + \tau^B\big),\qquad J=\operatorname{diag}(J_{xx},J_{yy},J_{zz}).
$$

> **In words:** Euler's rotation equation: the spin rate $\omega$ changes due to the wheel-force torques $\tau^B$ and the gyroscopic term $J\omega\times\omega$, divided by the inertia $J$ (resistance to rotation about each axis).

**Steering actuator.**

$$
\dot\delta = k_s\Big(\frac{u_s}{c_u} - \delta\Big),
$$

> **In words:** The steering angle $\delta$ moves toward the commanded angle $u_s/c_u$ at a rate set by the gain $k_s$ (a first-order lag: it never jumps instantly).

with $k_s$ = `steering_constant`, $c_u$ = `steer_command_angle_scale` (there is **no** clamp on $\delta$ or $\dot\delta$).

**Omega Jacobian.** When `omegaJacobian != nullptr`, `computeStateDeriv` returns the $3\times3$ matrix $\partial\dot\omega/\partial\omega = J^{-1}\big(\mathrm{Jwxw\_jac} + \partial\tau/\partial\omega\big)$, where $\mathrm{Jwxw\_jac} = [\,J\,]\!\times\!\omega$-terms as coded and $\partial\tau/\partial\omega$ is accumulated from per-wheel Jacobians of $f_k$, $f_t$, $f_s$ (tests compare it with finite differences within a loose tolerance of 2).

### Integration

```mermaid
flowchart TD
    A["state, control"] --> B["computeStateDeriv<br/>wheel loop, forces, torques"]
    B --> C["state_der + omegaJac"]
    C --> D["delta_omega = (I - dt*J_omega)^-1 * dt * omega_dot<br/>approximate implicit Euler"]
    C --> E["delta_x = state_der * dt for other states"]
    D --> F["next_state = state + delta_x"]
    E --> F
    F --> G["normalise quaternion"]
```

- **Host `step`**: computes `state_der` and the omega Jacobian, replaces the angular-rate increment by $(I-\Delta t J_\omega)^{-1}\Delta t\,\dot\omega$ (linearised implicit Euler for the stiff rotational dynamics), explicit Euler for all other states, then normalises the quaternion. The argument `t` is unused.
- **Device `step`** / `updateState(float*…)`: `computeStateDeriv(state, control, state_der, theta_s, output)` (Eigen maps over the raw pointers; **no** omega Jacobian — plain explicit Euler), `__syncthreads()`, then Euler update `next = state + der*dt` across `y` threads and quaternion normalisation by thread `y == 0`.
- `updateState(host)`: explicit Euler + quaternion normalisation (used by non-`step` callers).

So host `step` and device `step` are **not numerically identical** (implicit vs explicit for $\omega$); this is why the CPU-vs-GPU test in the repository is `GTEST_SKIP`ped.

## 4. Textures and device setup

- `TwoDTextureHelper<float>* tex_helper_` created with `new TwoDTextureHelper<float>(1, stream)` in the constructors (`RacerSuspension(cudaStream_t = nullptr)`, `RacerSuspension(RacerSuspensionParams&, cudaStream_t)`); `getTextureHelper()` accesses it. Configure with the texture-helper API of [../nn_and_textures/README.md](../nn_and_textures/README.md).
- `GPUSetup()` calls `tex_helper_->GPUSetup()` and then `static_cast<PARENT_CLASS*>(this)->GPUSetup()`.
- `paramsToDevice()`: if `GPUMemStatus_`, `tex_helper_->copyToDevice()` and copies `tex_helper_->ptr_d_` into `model_d_->tex_helper_` (async on `stream_`); then `PARENT_CLASS::paramsToDevice()`.
- `freeCudaMem()` frees only `tex_helper_` (it does **not** chain to the parent's `freeCudaMem`); the destructor only does `delete tex_helper_`.
- `static const int SHARED_MEM_REQUEST_BLK_BYTES = 0` (hides the base-class constant): no per-thread shared block is requested; `theta_s` is not used.

## 5. Other API

| Member | Description |
|---|---|
| `computeStateDeriv(state, control, state_der, output, Matrix3f* omegaJac = nullptr)` (`__host__ __device__`, Eigen refs) | Core derivative; `output` is filled when `output.data() != nullptr` |
| `computeStateDeriv(float* state, float* control, float* state_der, float* theta_s, float* output = nullptr)` (`__device__`) | Raw-pointer adapter that wraps the arrays in `Eigen::Map` |
| `step(...)` host/device, `updateState(...)` host/device | §3 |
| `attitudeFromState(state)` | `Quaternionf(qw,qx,qy,qz)` |
| `positionFromState(state)` | **Base-link** position $p - q\,p^{cg}$ |
| `velocityFromState(state)` | Base-link velocity in the body frame $R^\top v + \omega\times(-p^{cg})$ |
| `angularRateFromState(state)` | `OMEGA_B_*` |
| `stateFromOdometry(q_B_to_I, pos_base_link_I, vel_base_link_B, omega_B)` | Builds a state: $p = p_{bl} + q\,p^{cg}$, $v = q(v_{bl} + \omega\times p^{cg})$; steering angle stays 0 |
| `enforceLeash(true, nominal, leash, out)` | $x,y$ leashed in the yaw frame of the true state; quaternion components skipped (TODO in source); the rest clamped component-wise. `state_output` is not initialised from `state_true` for the skipped states |
| `stateFromMap(map)` | **Unimplemented**: returns an uninitialised array (`// TODO`) |

Outputs written by `computeStateDeriv`:

| Output | Value |
|---|---|
| `WHEEL_POS_I_*_X/Y` | nominal wheel $x,y$ in the inertial frame (`p_w_nom_I_i`) |
| `WHEEL_FORCE_B_*` | $\lVert F^B_i\rVert$ |
| `BASELINK_VEL_B_*` | base-link velocity in body frame $R^\top v + \omega\times(-p^{cg})$ |
| `BASELINK_POS_I_*` | $p + R(-p^{cg})$ |
| `YAW`, `PITCH`, `ROLL` | `mppi::math::Quat2EulerNWU` |
| `STEER_ANGLE`, `STEER_ANGLE_RATE` | $\delta$, $\dot\delta$ |
| `ACCEL_X` | `0` (TODO in source) |

## 6. Usage

```cpp
#include <mppi/dynamics/racer_suspension/racer_suspension.cuh>

RacerSuspension dynamics(stream);
auto ranges = dynamics.getControlRanges();
ranges[0] = make_float2(-1, 1);   // throttle/brake
ranges[1] = make_float2(-1, 1);   // steering
dynamics.setControlRanges(ranges);
dynamics.GPUSetup();

RacerSuspension::state_array x = RacerSuspension::state_array::Zero();
x[S_IND_CLASS(RacerSuspensionParams, P_I_Z)] = 0.5f;
x[S_IND_CLASS(RacerSuspensionParams, ATTITUDE_QW)] = 1.0f;   // identity attitude
RacerSuspension::state_array x_dot, x_next;
RacerSuspension::control_array u; u << 0.3f, 0.1f;
RacerSuspension::output_array y;
dynamics.step(x, x_next, x_dot, u, y, 0.0f, 0.02f);
```

Tests: `tests/dynamics/racer_suspension_model_test.cu` (template dims, stream binding, omega-Jacobian finite-difference check, skipped CPU/GPU comparison).

## 7. Source oddities

- `output[O_INDEX(BASELINK_VEL_B_X)]` is assigned three times (with the $x$, $y$, $z$ components); the final value is the $z$ component and `BASELINK_VEL_B_Y/Z` are never written.
- The line `Eigen::Matrix3f f_r_B_i_Jac = R_C_i_to_B = f_r_C_i_Jac;` is a chained assignment: it also overwrites `R_C_i_to_B` and does not rotate the Jacobian into the body frame (the Jacobian is only used for the omega-implicit correction).
- Elevation/normal queries are disabled; the model currently sees flat ground at $z=0$.
- `gear_sign` is declared but unused, and the three-regime `c_t/c_b/c_v` arrays of the Dubins family do not exist here (scalars only).
