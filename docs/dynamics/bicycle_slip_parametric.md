# BicycleSlipParametric

A planar bicycle model with lateral slip: the state carries body-frame longitudinal **and lateral** velocity, yaw rate and an engine-RPM filler, and the parameter struct holds the coefficients of a parametric slip/drag/engine model. It derives from the elevation Dubins model ([racer_dubins.md](racer_dubins.md), §4) and re-uses its texture helper, static settling and uncertainty propagation.

**Source:** `include/mppi/dynamics/bicycle_slip/bicycle_slip_parametric.cuh`, `include/mppi/dynamics/bicycle_slip/bicycle_slip_parametric.cu`

Base interface: [dynamics_base.md](dynamics_base.md). Texture helpers: [../nn_and_textures/README.md](../nn_and_textures/README.md). Index of models: [README.md](README.md).

> **Status of the implementation (read before use).** In the current sources the slip dynamics themselves are **commented out**. What actually executes is:
> - device `computeDynamics`: only the parametric **brake-state** and **steering** derivatives (`computeParametricDelayDeriv`, `computeParametricSteerDeriv`) are written; **all other entries of `state_der` are not written** (uninitialised/stale);
> - host `computeDynamics`: `state_der = state_array::Zero()` and nothing else (the brake/steering derivatives are *not* computed on the host).
>
> Position, yaw, velocity and yaw-rate states therefore do not currently evolve. The commented-out equations are reproduced in §4 as the intended design because the parameters (`c_rpm`, `c_brake`, `c_sliding`, …) belong to them. The unit test (`tests/dynamics/bicycle_slip_parametric_model_test.cu`, `ComputeDynamics`) still expects the full model (e.g. `x_dot[POS_X] = v_x`, `x_dot[VEL_Y] = -6.5`) and `STATE_DIM == 12`, i.e. the test is out of sync with the sources (the enumeration below has 22 states).

## 1. Class structure

```mermaid
classDiagram
    class RacerDubinsElevationImpl~CLASS_T, PARAMS_T~
    class BicycleSlipParametricImpl~CLASS_T, PARAMS_T~ {
        +computeDynamics()
        +step()
        +updateState()
        +computeUncertaintyJacobian()
        +getTextureHelperNormals()
        -normals_tex_helper_ : TwoDTextureHelper~float4~
    }
    class BicycleSlipParametric
    class RacerDubinsElevationParams
    class BicycleSlipParametricParams
    RacerDubinsElevationImpl <|-- BicycleSlipParametricImpl
    BicycleSlipParametricImpl <|-- BicycleSlipParametric
    RacerDubinsElevationParams <|-- BicycleSlipParametricParams
```

`BicycleSlipParametric` = `BicycleSlipParametricImpl<BicycleSlipParametric, BicycleSlipParametricParams>`. Constructors: `BicycleSlipParametric(cudaStream_t = nullptr)` (defined) and `BicycleSlipParametric(const std::string& model_path, cudaStream_t = nullptr)` (**declared in the header but never defined** — using it is a link error). `getDynamicsModelName()` returns `"Bicycle Slip Parametric Model"`.

`#define BICYCLE_UNCERTAINTY` at the top of the header enables the uncertainty propagation code (`SharedBlock`, `computeUncertaintyJacobian`).

## 2. State, control, output

### State (`BicycleSlipParametricParams::StateIndex`, 22 states)

| Index | Name | Unit | Meaning |
|---|---|---|---|
| 0 | `POS_X` | m | inertial $x$ |
| 1 | `POS_Y` | m | inertial $y$ |
| 2 | `YAW` | rad | heading $\psi$ |
| 3 | `STEER_ANGLE` | – | steering shaft angle $\sigma$ |
| 4 | `BRAKE_STATE` | – | brake actuator state $b$ |
| 5 | `VEL_X` | m/s | body-frame longitudinal velocity $v_x$ |
| 6 | `VEL_Y` | m/s | body-frame lateral velocity $v_y$ |
| 7 | `OMEGA_Z` | rad/s | yaw rate $\omega$ |
| 8 | `ROLL` | rad | from static settling |
| 9 | `PITCH` | rad | from static settling |
| 10 | `STEER_ANGLE_RATE` | – | $\dot\sigma$ bookkeeping |
| 11 | `ENGINE_RPM` | rpm | engine speed (used only by the disabled engine model) |
| 12–21 | `UNCERTAINTY_POS_X`, `_POS_Y`, `_YAW`, `_VEL_X`, `_POS_X_Y`, `_POS_X_YAW`, `_POS_X_VEL_X`, `_POS_Y_YAW`, `_POS_Y_VEL_X`, `_YAW_VEL_X` | | covariance entries (§5) |

`UncertaintyIndex` and `OutputIndex` are inherited from `RacerDubinsElevationParams` / `RacerDubinsParams` (see [racer_dubins.md](racer_dubins.md) §2.2, §4.1). Controls are `THROTTLE_BRAKE`, `STEER_CMD` (`CONTROL_DIM = 2`).

Note the reordered state layout versus the Dubins family: `POS_X, POS_Y, YAW, …` instead of `VEL_X, YAW, POS_X, …`. Always index through `S_INDEX(...)` / `S_IND_CLASS(BicycleSlipParametricParams, …)`.

## 3. `BicycleSlipParametricParams`

Extends `RacerDubinsElevationParams` (all its fields — `c_t[3]`, `c_b[3]`, `c_v[3]`, `c_0`, steering/brake constants, `wheel_base`, `clamp_ax`, `K_*`, `Q_*`, … — are inherited with the defaults listed in [racer_dubins.md](racer_dubins.md) §2.3/§4.2, except those overridden in the constructor).

| Field | Type | Default | Meaning (in the intended model, §4) |
|---|---|---|---|
| `gravity_x` | `float` | `-3.9` | Longitudinal gravity scale on terrain slope |
| `gravity_y` | `float` | `-7.2` | Lateral gravity scale |
| `mass` | `float` | `0.61` | Mass $m$ (scaled units) |
| `min_rpm` | `float` | `1.1` | RPM offset (thousands of rpm) |
| `rpm_scale` | `float` | `1.3` | Scale on the throttle tanh |
| `c_rolling[2]` | `float[2]` | `{0.3, 0.4}` | Rolling resistance `(gain, saturation)` for `tanh_scale` |
| `c_rpm[3]` | `float[3]` | `{0.01, 0.066, 0.02}` | Polynomial coefficients of throttle vs scaled rpm |
| `c_vx` | `float` | `0.12` | Longitudinal viscous drag |
| `c_brake[2]` | `float[2]` | `{0.4, 4.23}` | Brake `(velocity gain, force scale)` for `tanh_vel_scale` |
| `c_vy` | `float` | `0.12` | Lateral viscous drag |
| `y_f_c[2]` | `float[2]` | `{0.9, 0.8}` | Cornering force `(gain, saturation)` |
| `c_sliding[2]` | `float[2]` | `{1.5, 1.7}` | Sliding friction `(gain, saturation)` for `tanh_scale` |
| `c_omega` | `float` | `2.2` | Yaw-rate tracking gain |
| `c_v_omega` | `float` | `4.2` | Yaw-rate damping |

Constructor overrides of inherited fields: `c_t[0]=2.73`, `c_t[1]=0.15`, `c_t[2]=-0.0145`, `c_b[0]=30.0`, `c_v[0]=0.079` (used as the `c_vx` drag in the uncertainty Jacobian).

## 4. Dynamics

### 4.1 Parts that execute

Brake state (asymmetric first-order, clamped) and steering (first order, clamped) — identical to [racer_dubins.md](racer_dubins.md) §3.2 (`computeParametricDelayDeriv`, `computeParametricSteerDeriv`); only the device path calls them:

$$
e = [u_t<0](-u_t)-b,\quad \dot b = \operatorname{clamp}\!\big(k_b^\pm e,\,-b^{-}_{\max},\,b^{+}_{\max}\big),\quad
\dot\sigma = \operatorname{clamp}\!\big(k_s(c_u u_s-\sigma),\pm\dot\sigma_{\max}\big)
$$

> **In words:** Brake state $b$ chases the pressed brake pedal $-u_t$ (when $u_t<0$) at a limited rate, and the steering angle $\sigma$ chases the commanded angle $c_u u_s$ at gain $k_s$ with limited speed: both are slow actuators with rate clamps.

### 4.2 Intended model (code is present only as comments)

With $F_{th} = \tanh\!\big(c_{rpm,2}\hat n^2 + c_{rpm,1}\hat n + c_{rpm,0}\big)\,s_{rpm}$ where $\hat n = \text{ENGINE\_RPM}/1000 - n_{\min}$, and the helper functions of `utils/activation_functions.cuh`:

$$
\text{tanh\_scale}(x;c)=c_1\tanh(c_0 x),\qquad \text{tanh\_vel\_scale}(x,v;c)=x\,c_1\tanh(c_0 v).
$$

> **In words:** Two shaping functions: $\text{tanh\_scale}$ is a smooth saturating curve (slope $c_0$ near zero, ceiling $c_1$); $\text{tanh\_vel\_scale}$ scales a quantity $x$ by a saturating function of speed $v$, so it fades out at standstill.

(`act_func::tanhshrink_scale` etc. are referred to by the device comment variant; they are not active.) The host-comment variant reads:

| Quantity | Formula |
|---|---|
| brake force | $F_{br} = \text{tanh\_vel\_scale}(b, v_x; c_{brake})$ |
| rolling drag | $F_{roll} = \text{tanh\_scale}(v_x; c_{rolling})$ |
| longitudinal force | $F_x = F_{th} - F_{br} - F_{roll}$ |
| steer wheel angle | $\beta = \tan(\sigma/s)$, parametric yaw rate $\omega_p = \tfrac{v_x}{L}\beta$ |
| lateral force | $F_y = \tanh(v_x\,\omega\,c_{y,0})\,c_{y,1} - \text{tanh\_scale}(v_y; c_{sliding})$ |

$$
\dot\omega = (\omega_p - \omega)\,c_\omega - \omega\,c_{v\omega},\qquad
\dot\psi = \omega,
$$

> **In words:** Yaw rate $\omega$ chases the geometric turn rate $\omega_p$ (from steering and speed) with gain $c_\omega$ and is damped by $c_{v\omega}$; heading $\psi$ changes at $\omega$.

$$
\dot v_x = \frac{F_x + F_x\cos\beta - F_y\sin\beta}{m} - c_{vx} v_x - n_x g_x + v_y\omega,\qquad
\dot v_y = \frac{F_y + F_y\cos\beta + F_x\sin\beta}{m} - c_{vy} v_y - n_y g_y - v_x\omega,
$$

> **In words:** Body-frame accelerations: tyre and engine forces (rotated by steer angle $\beta$) over mass $m$, minus drag and slope gravity, plus the $v_y\omega$ and $-v_x\omega$ terms that arise because the body axes rotate.

$$
\dot x = v_x\cos\psi - v_y\sin\psi,\qquad \dot y = v_x\sin\psi + v_y\cos\psi,
$$

> **In words:** Body-frame velocities $(v_x,v_y)$ are rotated by heading $\psi$ into world-frame position rates.

where $(n_x,n_y,n_z)$ is the mean body-frame surface normal from `RACER::computeBodyFrameNormals` (§6) and $g_x,g_y$ = `gravity_x`, `gravity_y`. The device comment variant uses a different, more elaborate parametrisation (clamped velocity terms with names such as `min_normal_x`, `max_slide_vel`, `mu_env` that **do not exist** in the current params struct). Treat §4.2 as design intent, not behaviour.

## 5. Integration and step

```mermaid
flowchart TD
    A["computeDynamics<br/>(currently: brake + steer derivs on device,<br/>zero on host)"] --> B["updateState"]
    B --> C["computeUncertaintyPropagation<br/>(parent, uses this class's Jacobian)"]
    C --> D["computeStaticSettling<br/>texture 0 -> roll, pitch, z"]
    D --> E["setOutputs (parent)"]
    E --> F["overwrite: BASELINK_VEL_B_Y, ACCEL_Y,<br/>OMEGA_Z, TOTAL_VELOCITY"]
```

**Host `updateState`**: `next = state + der*dt` for all states; `YAW` wrapped; `STEER_ANGLE` clamped to `±max_steer_angle`; `STEER_ANGLE_RATE = der[STEER_ANGLE]`; `BRAKE_STATE` clamped to `[0, -control_rngs_[THROTTLE_BRAKE].x]`; `ROLL`/`PITCH` copied from the previous state.

**Device `updateState(state, next, der, dt, params_p)`**: loops `i = 0..7` over `y` threads: Euler update, wrap yaw, clamp steering (updating the rate), clamp brake to `[0, -control_rngs_[THROTTLE_BRAKE].x]`; `__syncthreads()`. The overload `updateState(float*, float*, float*, const float)` without `params_p` is an empty stub. Entries `8..11` of `next_state` are not written here (roll/pitch come from settling; `ENGINE_RPM` is not propagated).

**Host `step`**: `computeDynamics`, `updateState`, zero `output`, `computeUncertaintyPropagation` (parent), `computeStaticSettling` on texture 0 (roll/pitch from the previous state, height written to `BASELINK_POS_I_Z`), parent `setOutputs`, then overrides

$$
\text{BASELINK\_VEL\_B\_Y} = v_y,\quad \text{ACCEL\_Y} = \dot v_y,\quad \text{OMEGA\_Z} = \omega,\quad
\text{TOTAL\_VELOCITY} = \operatorname{sign}(v_x)\sqrt{v_x^2+v_y^2}.
$$

> **In words:** The reported outputs are overwritten with sideways speed, sideways acceleration, yaw rate, and a signed total speed $\operatorname{sign}(v_x)\sqrt{v_x^2+v_y^2}$, so total speed is negative when reversing.

**Device `step`**: same order using `params_p` from shared memory (`SHARED_MEM_REQUEST_GRD_BYTES != 0`) or `this->params_`; the per-thread `SharedBlock` array (`sb_mem[threadIdx.x + blockDim.x*threadIdx.z]`) is located after the 16-byte-aligned grid region. The four output overrides are distributed by `tdy == O_INDEX(...) % blockIdx.y` — a source oddity (`blockIdx.y` is typically 0/1, so this expression is suspect; it divides by `blockIdx.y`); treat device outputs `BASELINK_VEL_B_Y`, `ACCEL_Y`, `OMEGA_Z`, `TOTAL_VELOCITY` with caution.

### Uncertainty Jacobian

Uses the parent's covariance machinery ([racer_dubins.md](racer_dubins.md) §4.4) with the **parent's `computeQ`** and this class's `computeUncertaintyJacobian` (compiled in under `BICYCLE_UNCERTAINTY`). Rows/columns ordered $(v_x,\psi,x,y)$, $\delta=\sigma/s$:

$$
A=\begin{bmatrix}
-c_{v,0}-K_v & 0 & -K_x\cos\psi & -K_x\sin\psi\\
0 & -\lvert v_x\rvert K_\psi/(L\cos^2\delta) & v_x K_y\sin\psi/(L\cos^2\delta) & -v_x K_y\cos\psi/(L\cos^2\delta)\\
\cos\psi & -v_x\sin\psi - v_y\cos\psi & 0 & 0\\
\sin\psi & v_x\cos\psi - v_y\sin\psi & 0 & 0
\end{bmatrix}
$$

> **In words:** The linearised error dynamics: each row says how fast the error in speed, heading, $x$ and $y$ changes in response to the others (e.g. heading changes position via $\cos\psi$, $\sin\psi$). The controller feedback gains $K$ enter through the first two rows.

(`K_vel_x`, `K_x`, `K_y`, `K_yaw` from the parent params.) Compared with the Dubins version, $A_{\psi v}=0$ and the position rows include the lateral-velocity terms.

## 6. Textures and `RACER::computeBodyFrameNormals`

- Two helpers: `getTextureHelper()` (inherited `TwoDTextureHelper<float>`, elevation, id `0`) and `getTextureHelperNormals()` (`TwoDTextureHelper<float4>`, constructed with `(1, stream)`). `updateRotation(std::array<float3,3>&)` updates texture `0` of the elevation helper and textures `0`, `1`, `2` of the normals helper.
- `paramsToDevice`: `normals_tex_helper_->copyToDevice()` then parent. `GPUSetup`: parent, then `normals_tex_helper_->GPUSetup()` and copy of `ptr_d_` into `model_d_->normals_tex_helper_`. `freeCudaMem`: normals helper then parent.
- `template <class TEX_T> __device__ __host__ void RACER::computeBodyFrameNormals(TEX_T* tex_helper, yaw, x, y, roll, pitch, float& mean_normals_x, float& mean_normals_y, float& mean_normals_z)` queries the normals texture `0` with `queryTextureAtWorldOffsetPose` at the four wheel offsets ($(2.981,\pm0.737,0)$, $(0,\pm0.737,0)$), rotates each normal's $(x,y)$ by the yaw
$$
\begin{bmatrix} n_x' \\ n_y' \end{bmatrix} = \begin{bmatrix}\cos\psi & -\sin\psi\\ \sin\psi & \cos\psi\end{bmatrix}\begin{bmatrix} n_x \\ n_y \end{bmatrix}
$$
 and averages the four: $\bar n = \tfrac14\sum_j n'_j$ (the rotation turns each wheel's surface normal from the map frame into the car's body frame, and the average gives the slope under the car). If the texture is disabled, or the average is non-finite, it returns $(0,0,1)$. It is only referenced by the commented-out dynamics; `step` never calls it today.

## 7. Other API

| Member | Notes |
|---|---|
| `computeDynamics(...)` | host (`Eigen::Ref`) and `__device__ (float*, float*, float*, float* theta = nullptr)` |
| `velocityFromState(state)` | $(v_x, v_y, 0)$ |
| `angularRateFromState(state)` | $(0,0,\omega)$ |
| `stateFromMap(map)` | Requires `VEL_X, VEL_Y, POS_X, POS_Y, ROLL, PITCH` (else warns, prints all keys, returns zeros); also reads `OMEGA_Z`, `YAW` unconditionally (`std::map::at` throws if absent); `STEER_ANGLE`+`STEER_ANGLE_RATE` optional (default 0); `BRAKE_STATE`, falling back to `BRAKE_CMD`, else 0 |
| `computeGrad`, `interpolateState`, `enforceLeash` | commented out in this class; the inherited parent versions apply and assume the Dubins state layout (not valid here — avoid) |

## 8. Usage

```cpp
#include <mppi/dynamics/bicycle_slip/bicycle_slip_parametric.cuh>

BicycleSlipParametric dynamics(stream);
auto* elev    = dynamics.getTextureHelper();          // float height map, id 0
auto* normals = dynamics.getTextureHelperNormals();   // float4 normal map, id 0
// configure extents / origin / resolution / rotation for both, enableTexture(0), copyToDevice()
dynamics.GPUSetup();

BicycleSlipParametric::state_array x = BicycleSlipParametric::state_array::Zero();
x(S_IND_CLASS(BicycleSlipParametricParams, VEL_X)) = 2.0f;
```

Because `STATE_DIM` is 22 (not the 12 asserted by the existing test), size your Eigen state arrays with `BicycleSlipParametric::STATE_DIM` rather than literals.

## 9. Source oddities

- Slip dynamics commented out (see the status note); host `computeDynamics` does not even compute brake/steer derivatives.
- `BicycleSlipParametric(const std::string&, cudaStream_t)` is declared but undefined.
- Device `computeDynamics` leaves non-brake/non-steer entries of `state_der` unwritten, but `updateState` and the `step` outputs (`ACCEL_Y`, `OMEGA_Z`) read them.
- Device output overrides use `% blockIdx.y` as the thread selector.
- Inherited parent `setOutputs`/`computeStaticSettling` index states through `PARENT_CLASS::DYN_PARAMS_T`, so they resolve to this class's layout (they are macros over the `PARAMS_T` of the Impl), which is why `POS_X` is index 0 here.
- Device `step` assigns an unused `const float vel_x_sign` (the value written to `TOTAL_VELOCITY`).
