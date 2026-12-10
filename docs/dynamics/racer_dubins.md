# RACER Dubins Family

A family of car-like models ("RACER" off-road vehicle) built on a kinematic Dubins/bicycle core with first-order actuator models for throttle, brake and steering. Variants stack additional features through inheritance: terrain-aware roll/pitch from an elevation map, propagated state uncertainty, an LSTM steering actuator, a spring-damper suspension for vertical motion, and (for the final variant) LSTM mean-compensation and LSTM uncertainty networks.

**Source:** `include/mppi/dynamics/racer_dubins/racer_dubins.cuh`, `include/mppi/dynamics/racer_dubins/racer_dubins.cu`, `include/mppi/dynamics/racer_dubins/racer_dubins_elevation.cuh`, `include/mppi/dynamics/racer_dubins/racer_dubins_elevation.cu`, `include/mppi/dynamics/racer_dubins/racer_dubins_elevation_lstm_steering.cuh`, `include/mppi/dynamics/racer_dubins/racer_dubins_elevation_lstm_steering.cu`, `include/mppi/dynamics/racer_dubins/racer_dubins_elevation_suspension_lstm.cuh`, `include/mppi/dynamics/racer_dubins/racer_dubins_elevation_suspension_lstm.cu`, `include/mppi/dynamics/racer_dubins/racer_dubins_elevation_lstm_unc.cuh`, `include/mppi/dynamics/racer_dubins/racer_dubins_elevation_lstm_unc.cu`

Base interface (`Dynamics<CLASS_T, PARAMS_T>`, `S_INDEX`/`C_INDEX`/`O_INDEX` macros, `step`, `enforceConstraints`, `GPUSetup`, …): see [dynamics_base.md](dynamics_base.md). Texture and LSTM helper classes: see [../nn_and_textures/README.md](../nn_and_textures/README.md). Other dynamics: [README.md](README.md).

## 1. Class hierarchy

Every class is a CRTP template `XImpl<CLASS_T, PARAMS_T>`; the concrete leaf classes (`RacerDubins`, `RacerDubinsElevation`, `RacerDubinsElevationSuspension`, `RacerDubinsElevationLSTMUncertainty`) bind `CLASS_T` to themselves. `RacerDubinsElevationLSTMSteeringImpl` has a concrete leaf `RacerDubinsElevationLSTMSteering`. The params structs form a parallel chain (each re-declares `StateIndex`, hiding the parent's).

```mermaid
classDiagram
    class Dynamics~CLASS_T, PARAMS_T~
    class RacerDubinsImpl~CLASS_T, PARAMS_T~
    class RacerDubinsElevationImpl~CLASS_T, PARAMS_T~
    class RacerDubinsElevationLSTMSteeringImpl~CLASS_T, PARAMS_T~
    class RacerDubinsElevationSuspensionImpl~CLASS_T, PARAMS_T~
    class RacerDubins
    class RacerDubinsElevation
    class RacerDubinsElevationLSTMSteering
    class RacerDubinsElevationSuspension
    class RacerDubinsElevationLSTMUncertainty
    Dynamics <|-- RacerDubinsImpl
    RacerDubinsImpl <|-- RacerDubinsElevationImpl
    RacerDubinsElevationImpl <|-- RacerDubinsElevationLSTMSteeringImpl
    RacerDubinsElevationLSTMSteeringImpl <|-- RacerDubinsElevationSuspensionImpl
    RacerDubinsImpl <|-- RacerDubins
    RacerDubinsElevationImpl <|-- RacerDubinsElevation
    RacerDubinsElevationLSTMSteeringImpl <|-- RacerDubinsElevationLSTMSteering
    RacerDubinsElevationSuspensionImpl <|-- RacerDubinsElevationSuspension
    RacerDubinsElevationSuspensionImpl <|-- RacerDubinsElevationLSTMUncertainty
```

```mermaid
classDiagram
    class DynamicsParams
    class RacerDubinsParams
    class RacerDubinsElevationParams
    class RacerDubinsElevationSuspensionParams
    class RacerDubinsElevationUncertaintyParams
    DynamicsParams <|-- RacerDubinsParams
    RacerDubinsParams <|-- RacerDubinsElevationParams
    RacerDubinsElevationParams <|-- RacerDubinsElevationSuspensionParams
    RacerDubinsElevationSuspensionParams <|-- RacerDubinsElevationUncertaintyParams
```

| Class | `PARAMS_T` | `STATE_DIM` | `CONTROL_DIM` | `OUTPUT_DIM` | Needs buffer / network |
|---|---|---|---|---|---|
| `RacerDubins` | `RacerDubinsParams` | 7 | 2 | 28 | no |
| `RacerDubinsElevation` | `RacerDubinsElevationParams` | 19 | 2 | 28 | no |
| `RacerDubinsElevationLSTMSteering` | `RacerDubinsElevationParams` | 19 | 2 | 28 | steering LSTM |
| `RacerDubinsElevationSuspension` | `RacerDubinsElevationSuspensionParams` | 24 | 2 | 28 | steering LSTM |
| `RacerDubinsElevationLSTMUncertainty` | `RacerDubinsElevationUncertaintyParams` | 26 | 2 | 28 | steering + mean + uncertainty LSTMs |

The dimensions follow from the `NUM_STATES`/`NUM_CONTROLS`/`NUM_OUTPUTS` enumerators of the params struct (see [dynamics_base.md](dynamics_base.md)); tests confirm 19, 24 and 26 for the three upper variants. `OUTPUT_DIM` is 28 because every variant inherits `RacerDubinsParams::OutputIndex` (counted from the enum).

## 2. Shared definitions

### 2.1 Controls (`ControlIndex`, all variants)

| Index | Name | Meaning |
|---|---|---|
| 0 | `THROTTLE_BRAKE` | Signed pedal command. `>= 0` throttle, `< 0` brake demand of magnitude `-u`. Control range is set by the user via `setControlRanges`; `RacerDubinsImpl::updateState` (host) clamps the brake state to `[0, -control_rngs_[THROTTLE_BRAKE].x]`. |
| 1 | `STEER_CMD` | Normalised steering command, multiplied by `steer_command_angle_scale` to give a target steering-wheel (shaft) angle. |

### 2.2 Outputs (`RacerDubinsParams::OutputIndex`, inherited by all variants)

| Index | Name | Content |
|---|---|---|
| 0 | `BASELINK_VEL_B_X` | Body-frame longitudinal velocity $v_x$ (next state) |
| 1 | `BASELINK_VEL_B_Y` | `0` (overwritten by the bicycle-slip model) |
| 2–3 | `BASELINK_POS_I_X/Y` | Inertial position |
| 4 | `BASELINK_POS_I_Z` | Height: `computeStaticSettling` (elevation, LSTM steering) or $z_{cg} + \theta c_{g,x}$ (suspension variants) |
| 5–7 | `YAW`, `ROLL`, `PITCH` | Attitude (rad) |
| 8–9 | `STEER_ANGLE`, `STEER_ANGLE_RATE` | Steering shaft state |
| 10–12 | `WHEEL_FORCE_UP_MAX`, `WHEEL_FORCE_FWD_MAX`, `WHEEL_FORCE_SIDE_MAX` | Maximum over the four wheels of the up/forward/side force (N). `NAN` in the non-suspension variants. |
| 13–15 | `ACCEL_X`, `ACCEL_Y`, `OMEGA_Z` | $\dot v_x$, `0`, $\dot\psi$ |
| 16 | `TOTAL_VELOCITY` | $\lvert v_x\rvert$ |
| 17–26 | `UNCERTAINTY_*` | The ten unique entries of the $4\times4$ covariance (see §4.4) |
| 27 | `FILLER_1` | Padding, never written |

Plain `RacerDubins::setOutputs` references `BASELINK_VEL_B_Z`, `ROLL`, `PITCH`, `WHEEL_FORCE_B_FL…` which do **not** exist in `RacerDubinsParams::OutputIndex`/`StateIndex`; it is a template member that is only compilable for params that provide them. The elevation family overrides `setOutputs` and is the supported path.

### 2.3 `RacerDubinsParams` (base parameters, used by every variant)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `c_t[3]` | `float[3]` | `{1.3, 2.6, 3.9}` | Throttle gain for the three speed regimes ($k$ = 0,1,2). Base `computeDynamics` uses `c_t[0]` only. |
| `c_b[3]` | `float[3]` | `{2.5, 3.5, 4.5}` | Brake gain per speed regime |
| `c_v[3]` | `float[3]` | `{3.7, 4.7, 5.7}` | Linear velocity drag per speed regime |
| `c_0` | `float` | `4.9` | Constant acceleration bias |
| `steering_constant` | `float` | `0.6` | First-order steering gain $k_s$ [1/s] |
| `steer_command_angle_scale` | `float` | `5` | Command to shaft-angle target scale |
| `steer_angle_scale` | `float` | `-9.1` | Shaft angle / road-wheel angle ratio ($\delta = \text{shaft}/s$) |
| `max_steer_angle` | `float` | `0.5` | Shaft angle clamp |
| `max_steer_rate` | `float` | `5` | Shaft rate clamp |
| `steer_accel_constant` | `float` | `12.1` | Gain of the 2nd-order steering model (LSTM variants) |
| `steer_accel_drag_constant` | `float` | `1.0` | Damping of the 2nd-order steering model (LSTM variants) |
| `brake_delay_constant` | `float` | `6.6` | Brake state gain when moving toward larger brake ($e>0$) |
| `brake_delay_constant_neg` | `float` | `8.2` | Brake state gain when releasing ($e<0$) |
| `max_brake_rate_neg` | `float` | `0.9` | Lower clamp magnitude of $\dot b$ |
| `max_brake_rate_pos` | `float` | `0.33` | Upper clamp of $\dot b$ |
| `wheel_base` | `float` | `0.3` | $L$ [m] |
| `low_min_throttle` | `float` | `0.13` | Throttle dead-zone at $\lvert v_x\rvert \le 0.2$ (elevation family) |
| `gravity` | `float` | `-9.81` | Gravity (negative, [m/s²]) |
| `gear_sign` | `int` | `1` | `+1` forward, `-1` reverse; multiplies throttle thrust. In `RacerDubinsElevationLSTMUncertainty`, the mean LSTM is only applied when `gear_sign == 1`. |

### 2.4 Speed regime index

All elevation-family code selects a regime

$$
k(v_x) = \mathbb{1}\big[0.2 < \lvert v_x\rvert \le 3\big] + 2\cdot\mathbb{1}\big[\lvert v_x\rvert > 3\big], \qquad k\in\{0,1,2\},
$$

> **In words:** Picks a speed bracket: 0 for crawling ($\le 0.2$ m/s), 1 for moderate speeds (up to 3 m/s), 2 for fast driving. Each bracket has its own throttle, brake and drag gains, since real vehicles respond differently at different speeds.

and indexes `c_t[k]`, `c_b[k]`, `c_v[k]` (and `Q_x_v[k]`) with it. The `0.2` constant is the local variable `linear_brake_slope`.

## 3. `RacerDubins` (kinematic base)

### 3.1 State (`RacerDubinsParams::StateIndex`, 7 states)

| Index | Name | Unit | Meaning |
|---|---|---|---|
| 0 | `VEL_X` | m/s | Longitudinal body velocity $v$ |
| 1 | `YAW` | rad | Heading $\psi$ (normalised to $[-\pi,\pi]$) |
| 2 | `POS_X` | m | Inertial $x$ |
| 3 | `POS_Y` | m | Inertial $y$ |
| 4 | `STEER_ANGLE` | – | Shaft angle $\sigma$ |
| 5 | `BRAKE_STATE` | – | Brake actuator state $b$ (in $[0,1]$) |
| 6 | `STEER_ANGLE_RATE` | – | Shaft rate (bookkeeping copy of $\dot\sigma$) |

### 3.2 Equations of motion

With $u_t$ = `control[THROTTLE_BRAKE]`, $u_s$ = `control[STEER_CMD]`, $e = [u_t<0](-u_t) - b$ (the gap between the brake demanded by the pedal and the current brake state):

$$
\dot b = \operatorname{clamp}\!\big(k_b^{\pm}\, e,\; -\texttt{max\_brake\_rate\_neg},\; \texttt{max\_brake\_rate\_pos}\big)
$$

> **In words:** The brake actuator lags the pedal: the brake state $b$ chases the commanded brake $-u_t$ at a rate proportional to the gap $e$ (gain $k_b^{\pm}$), with the rate capped so it cannot jump instantly.

$$
\dot v = [u_t \ge 0]\, c_{t,0}\, u_t\, g_s + c_{b,0}\, b\,\big(-\operatorname{sgn}(v)\big) - c_{v,0}\, v + c_0
$$

> **In words:** Acceleration (rate of change of speed $v$) is throttle thrust, plus brake deceleration opposing the motion direction, minus linear drag, plus a constant offset $c_0$. $[\cdot]$ is 1 if true, else 0.

$$
\dot\psi = \frac{v}{L}\tan\!\left(\frac{\sigma}{s}\right),\quad
\dot x = v\cos\psi,\quad \dot y = v\sin\psi
$$

> **In words:** Bicycle-model kinematics: the heading $\psi$ turns faster with speed and with the front wheel angle $\delta=\sigma/s$ (shaft angle over steering ratio), and shrinks for a longer wheelbase $L$. The car moves along its heading: $\dot x=v\cos\psi$, $\dot y=v\sin\psi$.

$$
\dot\sigma = \operatorname{clamp}\big(k_s (c_u u_s - \sigma),\; -\dot\sigma_{\max},\; \dot\sigma_{\max}\big)
$$

> **In words:** Steering is a first-order lag: the shaft angle $\sigma$ moves toward the target $c_u u_s$ (command times scale) at a speed proportional to the remaining error, limited to $\pm\dot\sigma_{\max}$.

| Symbol | Member |
|---|---|
| $k_b^{\pm}$ | `computeDynamics`: `brake_delay_constant` for both signs (clamped $e$ uses a single gain); `computeParametricDelayDeriv`: `brake_delay_constant` if $e>0$, `brake_delay_constant_neg` if $e<0$ |
| $g_s$ | `gear_sign` |
| $c_{t,0},c_{b,0},c_{v,0}$ | `c_t[0]`, `c_b[0]`, `c_v[0]` |
| $L$, $s$ | `wheel_base`, `steer_angle_scale` |
| $k_s$, $c_u$, $\dot\sigma_{\max}$ | `steering_constant`, `steer_command_angle_scale`, `max_steer_rate` |

`computeDynamics` (host with `Eigen::Ref`, and `__device__` with raw pointers) fills `BRAKE_STATE`, `VEL_X`, `YAW`, `POS_X`, `POS_Y` and `STEER_ANGLE` derivatives only; `STEER_ANGLE_RATE` is untouched.

### 3.3 API (`RacerDubinsImpl`)

| Member | Notes |
|---|---|
| `RacerDubinsImpl(cudaStream_t = nullptr)`, `RacerDubinsImpl(PARAMS_T&, cudaStream_t = nullptr)` | |
| `computeDynamics(state, control, state_der)` (host) / `__device__ computeDynamics(float*, float*, float*, float* theta = nullptr)` | See above |
| `computeParametricDelayDeriv(...)`, `computeParametricSteerDeriv(...)` | Host (`Eigen::Ref`) and `__device__` (takes `PARAMS_T* params_p`) pieces: brake derivative with asymmetric gains, and the clamped steering derivative. Reused by every subclass. |
| `updateState(...)` host / `__device__` | Euler integration of states `0..5` ($v$, $\psi$, $x$, $y$, $\sigma$, $b$): `next = state + der*dt`; yaw wrapped with `angle_utils::normalizeAngle`; $\sigma$ clamped to $\pm$`max_steer_angle`; `STEER_ANGLE_RATE` set to `state_der[STEER_ANGLE]`; brake clamped to `[0, -control_rngs_[THROTTLE_BRAKE].x]` on the host and to `[0,1]` on the device. Indices above 5 (roll, pitch, …) are **not** overwritten. |
| `interpolateState(s1, s2, alpha)` | Linear blend; yaw uses `angle_utils::interpolateEulerAngleLinear` |
| `computeGrad(...)` | Returns `false` (no linearisation) |
| `getStoppingControl(state, u)` | `u = [-1, 0]` (full brake, no steer) |
| `attitudeFromState`, `positionFromState`, `velocityFromState`, `angularRateFromState`, `stateFromOdometry` | Odometry conversions; z, roll, pitch and angular rate are zero |
| `enforceLeash(true, nominal, leash, out)` | Position leash applied in the body frame of the true state ($x,y$ separately), yaw leash on the shortest angular distance, all other states clamped component-wise |
| `stateFromMap(map)` | Reads `POS_X`, `POS_Y`, `VEL_X`, `YAW` (and requires `VEL_Y` to be present, though unused), optional `STEER_ANGLE`/`STEER_ANGLE_RATE`, optional `BRAKE_STATE`/`BRAKE_CMD`. Returns zeros if mandatory keys are missing. |
| `setOutputs(state_der, next_state, output)` | See §2.2 remark |

### 3.4 `RACER::computeStaticSettling`

`template <class OUTPUT_T, class TEX_T> __device__ __host__ void RACER::computeStaticSettling(TEX_T* tex_helper, float yaw, float x, float y, float& roll, float& pitch, float* output)` (declared in `racer_dubins.cuh`, defined in `racer_dubins.cu`) estimates roll, pitch and height by sampling the elevation texture `0` of `tex_helper` (a `TwoDTextureHelper<float>`, see [../nn_and_textures/README.md](../nn_and_textures/README.md)) at the four wheel contact points.

Body-frame wheel points (hard-coded): front $(2.981, \pm0.737, 0)$, rear $(0, \pm0.737, 0)$. Each is mapped to the world with `mppi::math::bodyOffsetToWorldPoseEuler` using the *incoming* `roll`, `pitch` and the given `yaw`; then, with $h_{FL},h_{FR},h_{RL},h_{RR}$ the sampled heights (`queryTextureAtWorldPose(0, p)`):

$$
\phi = \tfrac12\Big[\arcsin\tfrac{\operatorname{clip}(h_{FL}-h_{FR})}{2\cdot0.737} + \arcsin\tfrac{\operatorname{clip}(h_{RL}-h_{RR})}{2\cdot0.737}\Big],\quad
\theta = \tfrac12\Big[\arcsin\tfrac{\operatorname{clip}(h_{RL}-h_{FL})}{2.981} + \arcsin\tfrac{\operatorname{clip}(h_{RR}-h_{FR})}{2.981}\Big]
$$

> **In words:** Roll $\phi$ (sideways tilt) comes from the left/right height differences of the four wheel contact points divided by the track width ($2\cdot0.737$ m); pitch $\theta$ (nose up/down) comes from rear-minus-front height differences over the wheelbase (2.981 m). Left and right (or front and rear) estimates are averaged.

$$
z = \tfrac12 (h_{RL}+h_{RR})
$$

> **In words:** The reported body height is the mean ground height under the two rear wheels.

The roll difference is clipped to $\pm1.472$ and the pitch difference to $\pm2.98$. If a result is non-finite or $\lvert\cdot\rvert>\pi$, roll/pitch are set to $2\pi$ (an identity-rotation sentinel) and a non-finite $z$ to `0`. If `tex_helper->checkTextureUse(0)` is false, roll = pitch = height = 0. The height is written to `output[E_INDEX(OUTPUT_T, BASELINK_POS_I_Z)]`; roll and pitch are returned through the references (callers store them into the next state).

## 4. `RacerDubinsElevation`

**Idea:** the same Dubins model augmented with (i) a speed-regime-dependent engine/brake model with a gravity term from pitch, (ii) terrain roll/pitch from the elevation map via `computeStaticSettling`, and (iii) a $4\times4$ covariance propagated alongside the state.

### 4.1 State (`RacerDubinsElevationParams::StateIndex`, 19 states)

| Index | Name | Meaning |
|---|---|---|
| 0 | `VEL_X` | $v$ |
| 1 | `YAW` | $\psi$ |
| 2–3 | `POS_X`, `POS_Y` | position |
| 4 | `STEER_ANGLE` | $\sigma$ |
| 5 | `BRAKE_STATE` | $b$ |
| 6 | `ROLL` | $\phi$ (written by static settling, not integrated) |
| 7 | `PITCH` | $\theta$ (written by static settling) |
| 8 | `STEER_ANGLE_RATE` | $\dot\sigma$ bookkeeping |
| 9–18 | `UNCERTAINTY_POS_X`, `_POS_Y`, `_YAW`, `_VEL_X`, `_POS_X_Y`, `_POS_X_YAW`, `_POS_X_VEL_X`, `_POS_Y_YAW`, `_POS_Y_VEL_X`, `_YAW_VEL_X` | Unique entries of the symmetric covariance $\Sigma$ |

`UncertaintyIndex` (`VEL_X=0, YAW=1, POS_X=2, POS_Y=3`, `NUM_UNCERTAINTIES=4`) orders the rows/columns of $\Sigma$ (macro `U_INDEX(name)`).

### 4.2 `RacerDubinsElevationParams` (extends `RacerDubinsParams`)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `clamp_ax` | `float` | `5.5` | $\dot v$ clamp (before gravity term) |
| `K_x`, `K_y`, `K_yaw`, `K_vel_x` | `float` | `1.0` each | Implicit tracking-feedback gains used in $A$ (Jacobian of the closed-loop error) |
| `Q_x_acc` | `float` | `1.0` | Process noise on $v$ proportional to $\lvert\dot v\rvert$ |
| `Q_x_v[3]` | `float[3]` | `{41.74219, -0.8187027, -2.2131343}` | Process noise on $v$ proportional to $\lvert v\rvert$ per regime |
| `Q_y_f` | `float` | `0.1` | Lateral position noise scale from side force |
| `Q_omega_v` | `float` | `0.001` | Yaw noise per $\lvert v\rvert$ |
| `Q_omega_steering` | `float` | `0.0` | Yaw noise per $\lvert v\rvert\lvert\delta\rvert$ |

### 4.3 Dynamics

Throttle/brake (`computeParametricAccelDeriv`), with $b_c = \operatorname{clamp}(b, 0, 0.25)$ and regime $k$ (§2.4):

$$
\text{if } \lvert v\rvert>0.2:\;
T = c_{t,k}\,u_t,\;\; B = -c_{b,k}\,b_c\operatorname{sgn}(v)
$$

> **In words:** While moving ($|v|>0.2$), thrust $T$ is the throttle times its gain, and braking $B$ is the (limited) brake state times its gain, always pushing against the direction of travel.

$$
\text{if } \lvert v\rvert\le0.2:\;
T = c_{t,k}\max(u_t - u_{\min}, 0),\;\; B = -c_{b,k}\,b_c\, v
$$

> **In words:** At near-standstill, throttle below the dead-zone $u_{\min}$ does nothing, and braking acts as a damper proportional to $v$ instead, avoiding chatter around zero speed.

$$
\dot v = \operatorname{clamp}\!\big([u_t\ge0]\,g_s\,T + B - c_{v,k} v + c_0,\; \pm a_{\max}\big) \;-\; g\sin\theta \quad(\text{only if } \lvert\theta\rvert<\pi/2)
$$

> **In words:** Net acceleration is thrust plus brake minus drag plus offset, clamped to $\pm a_{\max}$, then corrected for slope: driving uphill ($\theta>0$) slows the car by $|g|\sin\theta$.

where $u_{\min}$ = `low_min_throttle`, $a_{\max}$ = `clamp_ax`, $g$ = `gravity` (negative, so the code `state_der[VEL_X] -= gravity * sin(pitch)` adds $\lvert g\rvert\sin\theta$). Yaw rate and position kinematics are identical to §3.2 (`tanf` on host; `__tanf` of `normalizeAngle(σ/s)` and `__sinf/__cosf` of the normalised yaw on the device). Brake delay: `computeParametricDelayDeriv` (asymmetric gains); steering: `computeParametricSteerDeriv` (first order, §3.2).

**Integration (`step`, host and device):**

```mermaid
flowchart TD
    A["state, control"] --> B["computeParametricDelayDeriv<br/>(brake state derivative)"]
    B --> C["computeParametricSteerDeriv<br/>(steer angle derivative)"]
    C --> D["computeParametricAccelDeriv<br/>(vel, yaw, x, y derivatives)"]
    D --> E["updateState<br/>Euler, clamps, yaw wrap<br/>states 0..5 only"]
    E --> F["computeUncertaintyPropagation<br/>covariance states 9..18"]
    F --> G["computeStaticSettling<br/>texture 0 -> roll, pitch, z"]
    G --> H["setOutputs"]
```

`step` uses the roll/pitch of the *previous* state to compute $\dot v$ (pitch gravity term), and then overwrites `next_state[ROLL/PITCH]` with the settled values at the new pose. On the device the grid-shared parameter copy (`SHARED_MEM_REQUEST_GRD_BYTES != 0`) and the per-thread `SharedBlock` are located inside `theta_s`; threads along `y` split the loops (`mppi::p1::getParallel1DIndex<THREAD_Y>`).

### 4.4 Uncertainty propagation

State $\xi = (v,\psi,x,y)$ (`UncertaintyIndex` order). The covariance $\Sigma\in\mathbb{R}^{4\times4}$ is stored in the last ten states (§4.1) and mapped to a column-major matrix by `uncertaintyStateToMatrix`; the update implemented in `computeUncertaintyPropagation` is

$$
\Sigma_{k+1} = (I + A\,\Delta t)\,\Sigma_k\,(I + A\,\Delta t)^{\top} + Q\,\Delta t,
$$

> **In words:** The $4\times4$ uncertainty matrix $\Sigma$ (spread of the errors in $v,\psi,x,y$) is pushed one step forward: $A$ describes how existing errors grow or shrink, and $Q$ adds fresh process noise each step.

with `A` computed by `computeUncertaintyJacobian` (closed-loop Jacobian of the error dynamics with feedback gains) and `Q` by `computeQ`. Results are written back to the next state by `uncertaintyMatrixToState`, and to the output by `uncertaintyMatrixToOutput`. Entries (with $\delta=\sigma/s$, $c_\psi=\cos\psi$, $s_\psi=\sin\psi$, rows/columns ordered $v,\psi,x,y$):

$$
A=\begin{bmatrix}
-c_{v,k}-K_{v}-\mathbb{1}_{k=0}\,c_{b,0}\,b_c & 0 & -K_x c_\psi & -K_x s_\psi\\
\tan\delta/L & -\lvert v\rvert K_\psi/(L\cos^2\delta) & v K_y s_\psi/(L\cos^2\delta) & -v K_y c_\psi/(L\cos^2\delta)\\
c_\psi & -s_\psi v & 0 & 0\\
s_\psi & c_\psi v & 0 & 0
\end{bmatrix}
$$

> **In words:** $A$ is the linearised error dynamics, row by row for $v,\psi,x,y$. Speed error decays through drag, brake and feedback gain; yaw error depends on speed and steering angle; position errors are driven by yaw error (via $v\sin\psi$, $v\cos\psi$) and the speed error.

Here $K_v,K_x,K_y,K_\psi$ = `K_vel_x`, `K_x`, `K_y`, `K_yaw` (feedback gains that model a tracking controller pulling errors back, so uncertainty does not grow without bound). The diagonal-heavy process-noise matrix `Q` is

$$
Q_{vv} = Q_{acc}\lvert\dot v\rvert + Q_{v,k}\lvert v\rvert,\qquad
Q_{\psi\psi} = \lvert v\rvert\big(Q_{\omega s}\lvert\delta\rvert + Q_{\omega v}\big),
$$

> **In words:** $Q$ is fresh noise per step. Speed noise grows with acceleration magnitude and speed; yaw noise grows with speed and steering angle (all gains are tunable parameters).

$$
Q_{xx} = Q_{11}\sin^2\psi,\quad Q_{yy}=Q_{11}\cos^2\psi,\quad Q_{xy}=Q_{yx}=-Q_{11}\sin\psi\cos\psi,
$$

> **In words:** The lateral noise $Q_{11}$ is spread into $x,y$ by rotating it with the heading: noise acts sideways to the direction of travel, so it projects onto $x$ with $\sin\psi$ and onto $y$ with $\cos\psi$.

$$
Q_{11} = \Big\lvert Q_{y}\,\lvert a_y\rvert\,\max(\lvert v\rvert - 2, 0)\Big\rvert,\qquad a_y = v^2\tan\delta / L + g\sin\phi.
$$

> **In words:** Sideways noise grows with the lateral acceleration $a_y$ (centripetal term $v^2\tan\delta/L$ plus gravity on a banked slope) and with speed beyond 2 m/s; slow driving adds none.

(symbols: $Q_{acc}$=`Q_x_acc`, $Q_{v,k}$=`Q_x_v[k]`, $Q_{\omega s}$=`Q_omega_steering`, $Q_{\omega v}$=`Q_omega_v`, $Q_y$=`Q_y_f`, $\phi$=`state[ROLL]`; `state_der[VEL_X]` is used for $\dot v$.) All other entries are zero.

`SharedBlock` (declared in `RacerDubinsElevationImpl`) holds three `UNCERTAINTY_DIM²` float arrays (`A`, `Sigma_a`, `Sigma_b`, 16-byte aligned, 192 bytes); `SHARED_MEM_REQUEST_BLK_BYTES` is set to `sizeof(SharedBlock)` so each thread (x, z) owns one. On the device, the two matrix products use `mppi::matrix_multiplication::gemm1<4,4,4,THREAD_Y>`; on the host Eigen maps are used.

**Gotchas.**
- In `computeQ` the **host** branch (`#else`) never assigns `sin_roll`, so the host value of $Q_{11}$ uses an uninitialised variable; the device branch sets it to $\sin(\text{normalizeAngle}(\phi))$.
- `computeUncertaintyPropagation` on the host is `Sigma_a = A Sigma_a Aᵀ` (the `gemm` in-place on device uses `Sigma_b` as scratch, and `Sigma_b` is then overwritten by `Q`).
- `stateFromMap` imposes a floor of `1e-6` on the diagonal uncertainty states `UNCERTAINTY_POS_X/POS_Y/YAW/VEL_X`, so $\Sigma$ never starts singular.

### 4.5 Terrain / texture usage

- Member `TwoDTextureHelper<float>* tex_helper_` (one texture, id `0`, constructed with `TwoDTextureHelper<float>(1, stream)`), accessible with `getTextureHelper()`. Texture `0` is the **elevation (height) map**; configure it as in the examples in [../nn_and_textures/README.md](../nn_and_textures/README.md) (`setExtent`, `updateOrigin`, `updateRotation`, `updateResolution`, `updateTexture`, `enableTexture`, `copyToDevice`).
- `updateRotation(std::array<float3,3>&)` forwards to `tex_helper_->updateRotation(0, …)`.
- `GPUSetup()` calls the parent's `GPUSetup` and `tex_helper_->GPUSetup()`, then copies `tex_helper_->ptr_d_` into `model_d_->tex_helper_` on the device object (async on `stream_`). `paramsToDevice()` first calls `tex_helper_->copyToDevice()`. `bindToStream` re-binds both. `freeCudaMem` frees texture then parent. The destructor does `freeCudaMem(); delete tex_helper_;`.
- `computeStaticSettling` is invoked each step with the **next** pose; only thread `y == 0` runs it on the device.

### 4.6 Other API

| Member | Notes |
|---|---|
| `computeGrad(state, control, A, B)` | Analytic $19\times19$ / $19\times2$ Jacobians for $v$, $\psi$, $x$, $y$, $\sigma$, $b$ (with saturation checks); returns `true`. Note it indexes columns `5` (brake) and `7` (pitch) for $\partial\dot v/\partial b$, $\partial\dot v/\partial\theta$. |
| `computeStateError(pred, true)` | Difference with yaw, roll, pitch wrapped via `angle_utils::shortestAngularDistance` |
| `step(...)`, `initializeDynamics(...)` | `initializeDynamics` on device copies the parameters into shared memory when `SHARED_MEM_REQUEST_GRD_BYTES != 0` |
| `attitudeFromState` | quaternion from (roll, pitch, yaw) via `mppi::math::Euler2QuatNWU` |
| `positionFromState` | $(x, y, 0)$ |
| `stateFromMap(map)` | Needs `VEL_X, VEL_Y, POS_X, POS_Y, ROLL, PITCH, STEER_ANGLE, STEER_ANGLE_RATE, BRAKE_STATE` (and `YAW` read unconditionally); returns `NaN`-filled state if any key (other than `YAW`) is missing. Uncertainty keys are not read (`look_for_uncertainty` is hard-coded `false`). |
| `computeStateDeriv(...)` | Empty stub (present in header, does nothing) |

### 4.7 Usage

```cpp
#include <mppi/dynamics/racer_dubins/racer_dubins_elevation.cuh>

RacerDubinsElevation dynamics(stream);
auto ranges = dynamics.getControlRanges();
ranges[0] = make_float2(-1.0f, 1.0f);   // throttle/brake
ranges[1] = make_float2(-1.0f, 1.0f);   // steering
dynamics.setControlRanges(ranges);

auto* tex = dynamics.getTextureHelper();
tex->setExtent(0, make_cudaExtent(width, height, 0));
tex->updateResolution(0, 0.1f);                 // m / px
tex->updateOrigin(0, make_float3(ox, oy, 0));
tex->updateTexture(0, height_data);             // std::vector<float>
tex->enableTexture(0);
tex->copyToDevice(true);
dynamics.GPUSetup();                            // required before use in a controller
```

## 5. `RacerDubinsElevationLSTMSteering`

**Idea:** replaces the first-order steering model of §3.2 by a second-order parametric model plus a learned LSTM correction; the LSTM is warmed up from a buffer of recent past data.

**Template:** `RacerDubinsElevationLSTMSteeringImpl<CLASS_T, PARAMS_T = RacerDubinsElevationParams>` (static-asserts `PARAMS_T` derives from `RacerDubinsElevationParams`); leaf `RacerDubinsElevationLSTMSteering`. State, controls, outputs and `PARAMS_T` are identical to §4 (19 states); `STEER_ANGLE_RATE` is now a *true integrated state*.

### 5.1 Constructors

| Constructor | Notes |
|---|---|
| `(int init_input_dim, int init_hidden_dim, std::vector<int>& init_output_layers, int input_dim, int hidden_dim, std::vector<int>& output_layers, int init_len, cudaStream_t = nullptr)` | Builds a `LSTMLSTMHelper<>` (init LSTM that encodes `init_len` past steps into a hidden/cell state, then a predictive LSTM). |
| `(LSTMLSTMConfig config, cudaStream_t = nullptr)` | Same, from the config struct (`init_config`, `pred_config`, `init_len`) — available on the Impl class. |
| `(std::string path, cudaStream_t = nullptr)` | Loads an `.npz` with `cnpy`; `exit(-1)` if the file is missing. Reads `parameters/max_rate_pos` → `max_steer_rate`, `parameters/constant` → `steering_constant`, `parameters/accel_constant` → `steer_accel_constant`, `parameters/accel_drag_constant` → `steer_accel_drag_constant`, then loads the LSTMs from the same file. |

All constructors set `requires_buffer_ = true`, `SHARED_MEM_REQUEST_GRD_BYTES` to the LSTM's grid-shared size, and `SHARED_MEM_REQUEST_BLK_BYTES = sizeof(SharedBlock) + LSTM block-shared size`. The default constructor is protected, so a model cannot be built without a network.

### 5.2 Steering model

With $\sigma$ = `STEER_ANGLE`, $\omega_\sigma$ = `STEER_ANGLE_RATE`:

$$
a_p = k_s\,(c_u u_s - \sigma),\qquad
\dot\omega_{p} = \operatorname{clamp}\!\big((a_p - \omega_\sigma)\,k_a - \omega_\sigma\,k_d,\;\pm\dot\sigma_{\max}\big)
$$

> **In words:** Parametric steering: $a_p$ is the first-order target rate (as in §3.2). The shaft rate $\omega_\sigma$ is then pulled toward it with gain $k_a$ and damped by $k_d$, giving a second-order response (acceleration $\dot\omega_p$, clamped).

$$
x_{nn} = \big[0.2\,\sigma,\;\; 0.2\,\omega_\sigma,\;\; u_s,\;\; 0.2\,\dot\omega_p\big],\qquad
\dot\omega_\sigma = \dot\omega_p + 5\,\mathrm{LSTM}(x_{nn})_0,\qquad \dot\sigma = \omega_\sigma
$$

> **In words:** The LSTM sees scaled steering angle, rate, command and parametric acceleration, and adds a learned correction (scaled by 5) to the parametric steering acceleration; the angle then follows the rate: $\dot\sigma=\omega_\sigma$.

($k_a$=`steer_accel_constant`, $k_d$=`steer_accel_drag_constant`.) Implemented by `computeLSTMSteering` (host: `lstm_lstm_helper_->forward(input, output)`; device: input written to `network_d_->getInputLocation(...)`, then `network_d_->forward(...)`). The LSTM carries a hidden/cell state across calls, i.e. it is **stateful along the rollout**; `initializeDynamics` resets it.

```mermaid
flowchart LR
    S["state sigma, sigma_dot"] --> P["parametric 2nd-order<br/>steering"]
    U["u_s"] --> P
    P --> X["NN input vector<br/>0.2 sigma, 0.2 sigma_dot, u_s, 0.2 p"]
    S --> X
    U --> X
    X --> L["LSTM (hidden, cell kept per thread)"]
    L --> R["x5 residual"]
    P --> A["sigma_ddot = p + 5 * out"]
    R --> A
    A --> I["Euler update"]
```

### 5.3 Integration

Host `step`: `computeParametricDelayDeriv`, `computeParametricAccelDeriv`, `computeLSTMSteering`, `updateState` (states 0–5; $\omega_\sigma$ updated as `state[RATE] + der[RATE]*dt`), `computeUncertaintyPropagation`, `computeStaticSettling`, `setOutputs`. The device `step` follows the same order with explicit `__syncthreads()`. Note the device overload always uses `&this->params_` (not the shared-memory copy) for parameters.

Device shared memory layout per `(x,z)` thread entry: `[ SharedBlock | LSTM block data ]`; grid-shared LSTM weights occupy the first `SHARED_MEM_REQUEST_GRD_BYTES`. Offsets are `grd_shift`, `blk_shift`, `sb_shift = sizeof(SharedBlock)/sizeof(float)`.

### 5.4 Buffer-based warm-up

`bool updateFromBuffer(const buffer_trajectory& buffer)` (`buffer_trajectory = std::map<std::string, Eigen::VectorXf>`, see [dynamics_base.md](dynamics_base.md)) requires keys `STEER_ANGLE`, `STEER_ANGLE_RATE`, `CAN_STEER_CMD`; builds an `init_buffer` with rows `0.2*STEER_ANGLE`, `0.2*STEER_ANGLE_RATE`, `CAN_STEER_CMD` and calls `lstm_lstm_helper_->initializeLSTM(init_buffer)`. Returns `false` if any key is missing. Host `initializeDynamics(...)` resets the CPU hidden/cell state; device `initializeDynamics` calls `network_d_->initialize(...)` and `setOutputs(state, state, output)`.

### 5.5 Other

`getHelper()` returns the `std::shared_ptr<LSTMLSTMHelper<>>`; `network_d_` is the device `LSTMHelper<>*` (set in `GPUSetup`). `GPUSetup`, `bindToStream`, `freeCudaMem` extend the parent's to the LSTM helper. Host `updateState` clamps brake to `[0, -control_rngs_[THROTTLE_BRAKE].x]`.

## 6. `RacerDubinsElevationSuspension`

**Idea:** adds a heave/roll/pitch spring-damper model so the model predicts **wheel normal forces** (used by costs to penalise large impacts) and a vertical CG state, instead of using `computeStaticSettling` for attitude.

Leaf: `RacerDubinsElevationSuspension` (ctor args as in §5.1 plus `std::string path`). Impl: `RacerDubinsElevationSuspensionImpl<CLASS_T, PARAMS_T = RacerDubinsElevationSuspensionParams>` derives from `RacerDubinsElevationLSTMSteeringImpl`.

### 6.1 State (`RacerDubinsElevationSuspensionParams::StateIndex`, 24 states)

| Index | Name | Unit | Meaning |
|---|---|---|---|
| 0–5 | `VEL_X`, `YAW`, `POS_X`, `POS_Y`, `STEER_ANGLE`, `BRAKE_STATE` | | as in §4.1 |
| 6 | `ROLL` | rad | $\phi$, now integrated from `ROLL_RATE` |
| 7 | `PITCH` | rad | $\theta$ |
| 8 | `CG_POS_Z` | m | Centre-of-gravity height |
| 9 | `CG_VEL_I_Z` | m/s | CG vertical velocity |
| 10 | `ROLL_RATE` | rad/s | |
| 11 | `PITCH_RATE` | rad/s | |
| 12 | `STEER_ANGLE_RATE` | | $\omega_\sigma$ |
| 13–22 | `UNCERTAINTY_*` | | as §4.1 |
| 23 | `FILLER_1` | | padding |

Also `WheelIndex { FL=0, FR, BL, BR, NUM_WHEELS }` (macro `W_INDEX`, defined only for this header and `#undef`ed at its end).

### 6.2 `RacerDubinsElevationSuspensionParams` (extends `RacerDubinsElevationParams`)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `spring_k` | `float` | `14000` | Spring stiffness $k$ [N/m] |
| `drag_c` | `float` | `1000` | Damping $c$ [N·s/m] |
| `mass` | `float` | `1447` | $m$ [kg] |
| `I_xx` | `float` | `mass/12 * 2 * 1.5²` | Roll inertia [kg·m²] |
| `I_yy` | `float` | `mass/12 * (1.5² + 3²)` | Pitch inertia [kg·m²] |
| `wheel_radius` | `float` | `0.32` | $r$ [m] |
| `c_g` | `float3` | `(2.981*0.5, 0, 0)` | CG in the base-link frame |

(Defaults of `I_xx`/`I_yy` are evaluated from the default `mass` at construction; changing `mass` later does **not** update them.)

### 6.3 Suspension equations (`computeSimpleSuspensionStep`)

Fixed body-frame wheel contact points $p_i^B$: FR $(2.981,-0.737,0)$, FL $(2.981,0.737,0)$, BR $(0,0.737,0)$, BL $(0,-0.737,0)$ (note: the `BR`/`BL` y-signs are as in the source). For wheel $i$ let $(x_i,y_i) = (p_i^B - c_g)_{x,y}$. The world position of each contact is `p_i^W = bodyOffsetToWorldPoseDCM(p_i^B, (x,y,0), R(\phi,\theta,\psi))`. From the elevation map (`tex_helper_`, `float`) and a **normals map** (`normals_tex_helper_`, `TwoDTextureHelper<float4>`) at that point: ground height $h_i$ and surface normal $n_i = (n_x,n_y,n_z)$ (if a sample is non-finite: $h_i = z_{cg}-r$, $n_i=(0,0,1)$; if the texture is disabled $h_i=0$, $n=(0,0,1)$):

$$
\begin{aligned}
z_i &= z_{cg} + \phi\, y_i - \theta\, x_i - r, \qquad
\dot z_i = \dot z_{cg} + \dot\phi\, y_i - \dot\theta\, x_i,\\
\dot h_i &= -v\,(\cos\psi_i\, n_x + \sin\psi_i\, n_y),\\
F_i &= -k\,(z_i - h_i) - c\,(\dot z_i - \dot h_i),\\
\ddot z_{cg} &= \tfrac1m\sum_i F_i,\quad
\ddot\phi = \tfrac1{I_{xx}}\sum_i F_i\, y_i,\quad
\ddot\theta = -\tfrac1{I_{yy}}\sum_i F_i\, x_i,
\end{aligned}
$$

> **In words:** Each wheel is a spring-damper. $z_i$ and $\dot z_i$ are the wheel's height and vertical speed from body heave and tilt; $h_i$ is ground height; the force $F_i$ pushes back in proportion to compression ($k$) and compression speed ($c$). Summed forces drive heave, roll and pitch accelerations ($m$, $I_{xx}$, $I_{yy}$).

with $\dot\phi$, $\dot\theta$, $\dot z_{cg}$ coming from the state (`ROLL_RATE`, `PITCH_RATE`, `CG_VEL_I_Z`). The wheel heading is $\psi_i=\psi$ (rear) or $\psi + \sigma/(-9.1)$ (front; see the bug note below). Output force components:

$$
F^{up}_i = F_i,\quad
F^{fwd}_i = \frac{F_i}{n_z}\big(n_x\cos\psi_i + n_y\sin\psi_i - n_z\theta\big),\quad
F^{side}_i = \frac{F_i}{n_z}\big(-n_x\sin\psi_i + n_y\cos\psi_i + n_z\phi\big)
$$

> **In words:** Splits each wheel force into reported parts: vertical (up), along the heading (forward) and sideways, accounting for the ground-normal tilt $(n_x,n_y,n_z)$ and body roll/pitch. Costs use their maxima to penalise hard impacts.

and `WHEEL_FORCE_UP_MAX = max_i F^up_i`, `WHEEL_FORCE_FWD_MAX = max_i |F^fwd_i|`, `WHEEL_FORCE_SIDE_MAX = max_i |F^side_i|`. The up force deliberately excludes the static weight offset (commented `+ mass * 9.81/4`), so it is a *deviation from static equilibrium*.

Note that (as derived from the code) wheel forces are not clamped to be non-negative, so the spring can "pull" the chassis; there is no contact-loss logic.

**Device implementation.** Threads along `y` each handle wheels `i = pi; i < 4; i += step`; the four per-wheel force results are staged at `theta_s + grd_shift + blk_shift + {0,4,8}` (up, fwd, side; this reuses the start of the per-thread `SharedBlock`, which is free at that point) and the derivatives accumulated with `atomicAdd_block` (CC > 6.0) / `atomicAdd`. After a `__syncthreads()` the three outputs are the max over the four staged values. The host version loops serially, accumulating directly.

### 6.4 Step / integration

```mermaid
flowchart TD
    A["computeParametricDelayDeriv"] --> B["computeParametricAccelDeriv<br/>(vel, yaw, x, y)"]
    B --> C["computeLSTMSteering<br/>(steering LSTM)"]
    C --> D["computeSimpleSuspensionStep<br/>(z, roll, pitch, forces)"]
    D --> E["updateState<br/>Euler states 0..11"]
    E --> F["computeUncertaintyPropagation"]
    F --> G["setOutputs"]
```

`updateState` (host and device) integrates indices `0 .. STEER_ANGLE_RATE-1` (i.e. 0–11, including `ROLL`, `PITCH`, `CG_POS_Z`, `CG_VEL_I_Z`, `ROLL_RATE`, `PITCH_RATE`), wraps yaw, clamps $\sigma$ to `±max_steer_angle`, sets `next[STEER_ANGLE_RATE] = state[…] + der[…]*dt`, and clamps brake (device: `[0,1]`; host: `[0, -control_rngs_[THROTTLE_BRAKE].x]`). `RACER::computeStaticSettling` is **disabled** (commented out) here; roll/pitch are dynamic states. Euler integration of a stiff spring ($k/m\approx 9.7\,\mathrm{s^{-2}}$, $c/m\approx0.7\,\mathrm{s^{-1}}$ per wheel) is explicit, so choose $\Delta t$ accordingly.

`setOutputs` (overridden): `BASELINK_POS_I_Z = CG_POS_Z - PITCH * (-c_g.x)` (i.e. $z_{cg}+\theta c_{g,x}$), `ROLL`, `PITCH`, `YAW`, `STEER_*`, accel, `OMEGA_Z = state_der[YAW]`, uncertainty entries and `TOTAL_VELOCITY`. The three `WHEEL_FORCE_*_MAX` outputs are produced by `computeSimpleSuspensionStep`.

### 6.5 Textures

Two helpers: `getTextureHelper()` (elevation, `float`) and `getTextureHelperNormals()` (`TwoDTextureHelper<float4>`, xyz = unit normal). Both must be configured with the same extent/origin/resolution; `updateRotation(std::array<float3,3>&)` updates both. `paramsToDevice`, `GPUSetup`, `bindToStream`, `freeCudaMem` extend the parent chain and copy `normals_tex_helper_->ptr_d_` into `model_d_->normals_tex_helper_`.

### 6.6 `stateFromMap`

Requires keys `VEL_X, VEL_Z, POS_X, POS_Y, POS_Z, OMEGA_X, OMEGA_Y, ROLL, PITCH, YAW, STEER_ANGLE, STEER_ANGLE_RATE, BRAKE_STATE`; if any is missing returns a `NaN` state and prints the missing keys. Mapping:

$$
v_z^I = V_Z\cos\theta - V_X\sin\theta,\qquad
\dot z_{cg} = v_z^I - \Omega_Y\, c_{g,x},\qquad
z_{cg} = \big(\text{bodyOffsetToWorldPoseEuler}(c_g,\,(x,y,Z),\,(\phi,\theta,\psi))\big)_z
$$

> **In words:** Converts measured body-frame velocity and rates into the model state: vertical world velocity $v_z^I$ of the origin, then of the centre of gravity (correcting for pitch rate times the CG offset), and the CG height $z_{cg}$ from the pose.

`ROLL_RATE = OMEGA_X`, `PITCH_RATE = OMEGA_Y`; diagonal uncertainty states are floored to `1e-6`.

### 6.7 Bugs / oddities (documented from source)

- Front wheel heading is computed as `yaw + S_INDEX(STEER_ANGLE) / -9.1f`, i.e. it divides the compile-time **index constant** (`4`) rather than the state value, so the front-wheel heading offset is a constant $\approx -0.44$ rad and the literal `-9.1` is not `steer_angle_scale`. This affects $\dot h_i$, $F^{fwd}_i$, $F^{side}_i$.
- On the host, `computeSimpleSuspensionStep` prints `"got state: …"` to `std::cout` if `WHEEL_FORCE_UP_MAX == 0`.
- `computeSimpleSuspensionStep` writes `ROLL`, `PITCH`, `CG_POS_Z` derivatives itself, overwriting nothing set by the parents (the parents never set indices 8–11).

## 7. `RacerDubinsElevationLSTMUncertainty`

**Idea:** the suspension model plus (a) an LSTM that learns a *mean correction* of $\dot v$ and $\dot\psi$, (b) an LSTM that predicts the *process-noise terms* of $Q$, and (c) a quadratic brake model. Three networks in total: steering (parent `lstm_lstm_helper_`), mean (`mean_helper_`), uncertainty (`uncertainty_helper_`).

### 7.1 State (`RacerDubinsElevationUncertaintyParams::StateIndex`, 26 states)

| Index | Name | Meaning |
|---|---|---|
| 0–7 | `VEL_X, YAW, POS_X, POS_Y, STEER_ANGLE, BRAKE_STATE, ROLL, PITCH` | as §6.1 |
| 8–11 | `CG_POS_Z, CG_VEL_I_Z, ROLL_RATE, PITCH_RATE` | as §6.1 |
| 12 | `STEER_ANGLE_RATE` | |
| 13 | `OMEGA_Z` | Yaw rate (measured/predicted, fed to the networks) |
| 14–15 | `STATIC_ROLL`, `STATIC_PITCH` | Roll/pitch from `computeStaticSettling` (network inputs and Q), separate from the dynamic `ROLL`/`PITCH` |
| 16–25 | `UNCERTAINTY_*` | covariance entries |

### 7.2 `RacerDubinsElevationUncertaintyParams` (extends `...SuspensionParams`)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `unc_scale[7]` | `float[7]` | all `1.0` | Output scaling of the uncertainty network (first `getOutputDim()` values used) |
| `pos_quad_brake_c[3]` | `float[3]` | `{2.0, 0.5, 0.3}` | Brake-up quadratic coefficients |
| `neg_quad_brake_c[3]` | `float[3]` | `{5.84, 0.15, 1.7}` | Brake-release quadratic coefficients |
| `use_static_settling` | `bool` | `true` | Declared; not read by this class's code |

### 7.3 Constructors

| Constructor | Notes |
|---|---|
| `(LSTMLSTMConfig& steer_config, LSTMLSTMConfig& mean_config, LSTMLSTMConfig& unc_config, cudaStream_t = nullptr)` | Builds the three `LSTMLSTMHelper<>`; grid/block shared bytes are the sums over the three networks (+ `sizeof(SharedBlock)`). |
| `(std::string path, cudaStream_t = nullptr)` | Loads one `.npz`: LSTMs at sub-prefixes `steering/model/`, `terra/uncertainty_network/`, `terra/mean_network/`; parameters (stored as `double`): `steering/parameters/{max_rate_pos, constant, accel_constant, accel_drag_constant}`, `brake/parameters/{max_rate_pos, max_rate_neg, constant, negative_constant}`, `terra/parameters/{c_t, c_b, c_v, gravity, steer_angle_scale, uncertainty_scale}`. It also **overrides** `clamp_ax=1000`, `wheel_base=3.0`, `c_0=0`, `max_steer_angle=5.0`, `low_min_throttle=0`. `exit(-1)` if file missing. |

`requires_buffer_ = true`; `getUncertaintyHelper()`, `getMeanHelper()`, and inherited `getHelper()` return the helpers; `uncertainty_d_` / `mean_d_` are the device `LSTMHelper<>*` (set in `GPUSetup`).

### 7.4 Brake model

With $e=[u_t<0](-u_t)-b$:

$$
\dot b = \operatorname{clamp}\!\Big([e>0]\,(p_0 e + p_1 e\lvert e\rvert) + [e<0]\,(n_0 e + n_1 e\lvert e\rvert),\;-\texttt{max\_brake\_rate\_neg},\;\texttt{max\_brake\_rate\_pos}\Big)
$$

> **In words:** Brake lag as in §3.2, but the response is quadratic in the gap $e$ (stronger for big commands), with separate coefficients for pressing ($p$) and releasing ($n$); the result is clamped to the maximum brake rates.

($p$ = `pos_quad_brake_c`, $n$ = `neg_quad_brake_c`; the third coefficient is unused by the step.) The rest of the longitudinal model is §4.3.

### 7.5 Mean-compensation LSTM

Only when `gear_sign == 1`. Input (11 values; host builds a `VectorXf`, device writes to `mean_d_->getInputLocation`):

| i | value |
|---|---|
| 0 | `VEL_X` |
| 1 | `OMEGA_Z` |
| 2 | `BRAKE_STATE` |
| 3 | `STEER_ANGLE` |
| 4 | `STEER_ANGLE_RATE` |
| 5 | $\max(u_t,0)$ (throttle command) |
| 6 | $\max(-u_t,0)$ (brake command) |
| 7 | `STEER_CMD` |
| 8 | $\sin(\text{STATIC\_PITCH})$ |
| 9 | $\dot v$ (parametric) |
| 10 | $\dot\psi$ (parametric) |

The network sees the vehicle's current speed, yaw rate, actuator states and commands, the terrain pitch, and the physics model's own predicted accelerations, and learns the residual error of that prediction.

and

$$
\dot v \mathrel{+}= \mathrm{LSTM}_{mean}(\cdot)_0,\qquad \dot\psi \mathrel{+}= \mathrm{LSTM}_{mean}(\cdot)_1,\qquad \texttt{OMEGA\_Z}_{k+1} = \dot\psi.
$$

> **In words:** A learned network corrects the physics: its two outputs are added to the predicted acceleration and yaw rate, capturing effects the parametric model misses. The corrected yaw rate is also stored as the next yaw-rate state.

### 7.6 Uncertainty LSTM and `computeQ`

Inputs (12 values; same idea as the mean network plus roll and the physics accelerations): rows 0–7 as above, 8 = $\sin(\text{STATIC\_ROLL})$, 9 = $\sin(\text{STATIC\_PITCH})$, 10 = $\dot v$, 11 = $\dot\psi$. The raw outputs are transformed per element $q_j = \lvert\operatorname{sigmoid}(o_j)\,\text{unc\_scale}_j\rvert$ (the host comment says "TODO need to sigmoid and scale", but the code does it in the shared tail), then

$$
Q_{vv} = q_0 + \big(c_{b,k}\,(k{=}0 ? v : 1)\big)^2 q_4 \;[+\,q_5 \text{ if output dim}=7]
$$

> **In words:** Speed noise is a learned base term $q_0$ plus the brake gain's effect scaled by learned $q_4$ (and optional $q_5$). The $q_j$ are network outputs squashed to $(0,1)$ and scaled.

$$
Q_{\psi\psi} = q_1 + \Big(\frac{v}{L}\cdot\frac{1}{s\cos^2(\sigma/s)}\Big)^2 q_3 \;[+\,q_6\text{ if output dim}=7]
$$

> **In words:** Yaw noise is a learned base $q_1$ plus learned $q_3$ times the squared sensitivity of yaw rate to steering angle (how much a steering error turns the car at this speed).

$$
Q_{xx}=q_2\sin^2\psi,\quad Q_{yy}=q_2\cos^2\psi,\quad Q_{xy}=Q_{yx}=-q_2\sin\psi\cos\psi
$$

> **In words:** Position noise is a learned magnitude $q_2$ rotated by the heading, exactly as in §4.4 but with $q_2$ replacing $Q_{11}$.

All other entries are zero. In the **reverse gear** (`gear_sign == -1`) the code first calls the parent `computeQ` (§4.4) but then continues (no early return), so the network result overwrites it. `A` (the Jacobian) is inherited from §4.4.

`updateFromBuffer(buffer)` first calls the parent (steering keys, §5.4), then requires `STEER_ANGLE, STEER_ANGLE_RATE, CAN_STEER_CMD, ROLL, PITCH, CAN_THROTTLE_CMD, VEL_X, BRAKE_STATE, CAN_BRAKE_CMD, OMEGA_Z` and initialises the mean network (rows: `VEL_X, OMEGA_Z, BRAKE_STATE, STEER_ANGLE, STEER_ANGLE_RATE, CAN_THROTTLE_CMD, CAN_BRAKE_CMD, CAN_STEER_CMD, sin(PITCH)`) and the uncertainty network (same rows plus `sin(ROLL)` as row 9). Returns `false` if anything is missing.

### 7.7 Step

```mermaid
flowchart TD
    A["quadratic brake derivative"] --> B["computeParametricAccelDeriv"]
    B --> C["computeLSTMSteering (steering LSTM)"]
    C --> D["computeSimpleSuspensionStep"]
    D --> E{"gear_sign == 1 ?"}
    E -- yes --> F["mean LSTM: dv, dyaw corrections"]
    E -- no --> G["parametric only"]
    F --> H["next OMEGA_Z = dyaw"]
    G --> H
    H --> I["updateState"]
    I --> J["computeUncertaintyPropagation<br/>(computeQ runs uncertainty LSTM)"]
    J --> K["computeStaticSettling<br/>-> STATIC_ROLL, STATIC_PITCH"]
    K --> L["setOutputs"]
```

Device shared-memory layout: grid region `[steering weights | mean weights | uncertainty weights]`; per-thread block region `[SharedBlock | steering blk | mean blk | uncertainty blk]`. `initializeDynamics` (device) initialises each LSTM at the corresponding offsets; host `initializeDynamics` resets all three hidden/cell states.

`stateFromMap`: as §6.6 plus required key `OMEGA_Z` (stored in state `OMEGA_Z`); `STATIC_ROLL/PITCH` are left at `0` and are set by the first step.

Source `TODO`s note that `computeQ` and the mean LSTM should use the settled static roll/pitch consistently; as implemented the mean and uncertainty networks read `STATIC_PITCH`/`STATIC_ROLL` from the previous state.

## 8. Usage with a controller

```cpp
#include <mppi/dynamics/racer_dubins/racer_dubins_elevation_suspension_lstm.cuh>
#include <mppi/utils/nn_helpers/lstm_lstm_helper.cuh>

using DYN = RacerDubinsElevationSuspension;
DYN dynamics("path/to/model.npz", stream);          // or the explicit LSTM dims constructor
auto* elev = dynamics.getTextureHelper();
auto* nrm  = dynamics.getTextureHelperNormals();
// configure both helpers (same extent/origin/resolution), then:
elev->enableTexture(0); nrm->enableTexture(0);
elev->copyToDevice(true); nrm->copyToDevice(true);
dynamics.GPUSetup();

DYN::buffer_trajectory buffer;                      // map<string, VectorXf>, init_len+1 samples
buffer["STEER_ANGLE"] = ...; buffer["STEER_ANGLE_RATE"] = ...; buffer["CAN_STEER_CMD"] = ...;
if (dynamics.checkRequiresBuffer()) dynamics.updateFromBuffer(buffer);
```

Each of these models is a drop-in `DYN_T` for any controller template (see [../controllers/README.md](../controllers/README.md)); the cost function must read the relevant output indices (`BASELINK_POS_I_X/Y`, `WHEEL_FORCE_*_MAX`, uncertainty outputs, …).
