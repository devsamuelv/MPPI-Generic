# Dynamics Base Class

`MPPI_internal::Dynamics<CLASS_T, PARAMS_T>` is the CRTP base for every system model. It fixes the dimensions (from the params struct), the Eigen array types, default implementations of the stepping pipeline (explicit Euler), control constraint handling (clamping + deadband), GPU lifetime management and a handful of virtual hooks. Models override only what differs (usually `computeDynamics` and `computeKinematics` in both host and device form).

**Source:** `include/mppi/dynamics/dynamics.cuh`, `include/mppi/dynamics/dynamics.cu`

## Params struct and index enums

Every model defines a `PARAMS_T` deriving from `DynamicsParams` (enforced with `static_assert(paramsInheritsFrom<PARAMS_T>::value)`). It must contain three scoped enums, each terminated by a `NUM_*` entry:

```cpp
struct MyParams : public DynamicsParams {
  enum class StateIndex   : int { POS_X = 0, VEL_X, NUM_STATES };
  enum class ControlIndex : int { FORCE = 0, NUM_CONTROLS };
  enum class OutputIndex  : int { POS_X = 0, VEL_X, NUM_OUTPUTS };
  float mass = 1.0f;          // model parameters follow as plain data members
};
```

The base `DynamicsParams` itself defines a trivial 1-state/1-control/1-output set.

Dimensions are derived from the enums:

| Constant | Definition |
|---|---|
| `STATE_DIM` | `static_cast<int>(PARAMS_T::StateIndex::NUM_STATES)` |
| `CONTROL_DIM` | `static_cast<int>(PARAMS_T::ControlIndex::NUM_CONTROLS)` |
| `OUTPUT_DIM` | `static_cast<int>(PARAMS_T::OutputIndex::NUM_OUTPUTS)` |

`PARAMS_T` is copied byte-wise to the device (`cudaMemcpyAsync`), so it must be trivially copyable (no pointers to host memory, no `std::vector`).

### Index macros

| Macro | Expands to | Notes |
|---|---|---|
| `E_INDEX(ENUM, v)` | `static_cast<int>(ENUM::v)` | |
| `S_IND_CLASS(CLASS, v)` / `C_IND_CLASS` / `O_IND_CLASS` | index of `v` in `CLASS::StateIndex` / `ControlIndex` / `OutputIndex` | |
| `S_INDEX(v)` / `C_INDEX(v)` / `O_INDEX(v)` | same, using `PARENT_CLASS::DYN_PARAMS_T` | Requires a `PARENT_CLASS` typedef (or `using`) in scope. |

Other components (costs, samplers) reuse the same enums, e.g. `DYN_T::DYN_PARAMS_T::StateIndex`.

## Typedefs (all `Eigen::Matrix<float, ...>`, column vectors / fixed-size)

| Name | Shape | Meaning |
|---|---|---|
| `state_array` | `STATE_DIM x 1` | $x_t$ |
| `control_array` | `CONTROL_DIM x 1` | $u_t$ |
| `output_array` | `OUTPUT_DIM x 1` | $y_t$, what the cost function observes |
| `dfdx` | `STATE_DIM x STATE_DIM` | $A = \partial f/\partial x$ |
| `dfdu` | `STATE_DIM x CONTROL_DIM` | $B = \partial f/\partial u$ |
| `feedback_matrix` | `CONTROL_DIM x STATE_DIM` | $K$ for feedback controllers |
| `Jacobian` | `STATE_DIM x (STATE_DIM+CONTROL_DIM)` | $[A\ B]$ |
| `buffer_trajectory` | `std::map<std::string, Eigen::VectorXf>` | history buffers (used by learned/recurrent models) |
| `DYN_T`, `DYN_PARAMS_T` | `CLASS_T`, `PARAMS_T` | |

Fixed-size Eigen members may be vectorised; a derived class holding fixed-size Eigen members should declare `EIGEN_MAKE_ALIGNED_OPERATOR_NEW` (`CartpoleDynamics`, `NeuralNetModel` do). Device code never uses Eigen: states/controls are plain `float*` pointing into shared memory.

## Public data members

| Member | Type / default | Meaning |
|---|---|---|
| `control_rngs_` | `float2[CONTROL_DIM]`, default $(-\text{FLT\_MAX}, \text{FLT\_MAX})$ | `.x` = min, `.y` = max of each control |
| `control_deadband_` | `float[CONTROL_DIM]`, default 0 | deadband width per control |
| `zero_control_` | `control_array`, default zero | what "zero control" means (e.g. hover thrust for a quadrotor) |
| `model_d_` | `CLASS_T*` | device copy; `nullptr` until `GPUSetup()` and `nullptr` on device |
| `params_` (protected) | `PARAMS_T` | model parameters |
| `requires_buffer_` (protected) | `bool = false` | model needs a history buffer |

## Constructors

All constructors are `protected` (the base cannot be instantiated). Forms: `(cudaStream_t)`, `(control_rngs, stream)`, `(params, stream)`, `(params, control_rngs, stream)`. Without ranges, `setDefaultControlRanges()` sets unbounded limits. The destructor is virtual and calls `freeCudaMem()`.

## Lifecycle and GPU memory

| Method | Behaviour |
|---|---|
| `GPUSetup()` | If not already allocated: `model_d_ = Managed::GPUSetup(derived)` (allocates and copies the whole object to the device), then `derived->paramsToDevice()`. Otherwise logs a debug message. |
| `paramsToDevice(bool synchronize = true)` | Async-copies `params_` and `control_rngs_` into `model_d_` on `stream_`; syncs the stream if `synchronize`. No-op without GPU memory. |
| `setParams(const PARAMS_T&)` | Stores params; if GPU memory exists calls `derived.paramsToDevice()`. |
| `getParams()` | `__host__ __device__`, returns a copy. |
| `setControlRanges(array<float2,C>&, bool synchronize = true)` | Updates host and (if allocated) device ranges. |
| `setControlDeadbands(array<float,C>&, bool synchronize = true)` | Same for deadbands. |
| `getControlRanges()` / `getControlRangesRaw()` | copy as `std::array` / raw pointer (`__host__ __device__`). |
| `setZeroControl(...)` / `getZeroControl()` | |
| `freeCudaMem()` | `cudaFree(model_d_)`, resets status. |
| `bindToStream` (from `Managed`) | Sets `stream_` used by all async copies. |
| `getDynamicsModelName()` | virtual; override to return a name used in log messages. |

Models that own more GPU memory (e.g. `NeuralNetModel`) hide `GPUSetup`, `paramsToDevice`, `freeCudaMem` and chain to the parent versions.

## Host interface (Eigen)

| Method | Default behaviour |
|---|---|
| `computeDynamics(state, control, state_der)` | declared only; **model must provide** (non-kinematic part of $\dot x$). |
| `computeKinematics(state, state_der)` | empty; override for the kinematic part of $\dot x$. |
| `computeStateDeriv(state, control, state_der)` | `computeKinematics` then `computeDynamics` (via the derived class). |
| `updateState(state, next_state, state_der, dt)` | $x_{t+1} = x_t + \dot x\,\Delta t$ (explicit Euler). |
| `step(state, next_state, state_der, control, output, t, dt)` | `computeStateDeriv` → `updateState` → `stateToOutput`. |
| `stateToOutput(state, output)` | copies the first $\min(\text{OUTPUT\_DIM},\text{STATE\_DIM})$ entries. |
| `computeGrad(state, control, A, B)` | returns `false` (no Jacobians). Models that implement it return `true` and fill `A`, `B`; several (cartpole, double integrator, Dubins) write only the nonzero entries, so the caller must pass zero-initialised matrices. |
| `enforceConstraints(state, control)` | per-control deadband and clamp (below). |
| `interpolateState(s1, s2, alpha)` | $(1-\alpha)s_1 + \alpha s_2$. Models with angles override. |
| `computeStateError(pred, true)` | `pred - true`. |
| `initializeDynamics(state, control, output, t_0, dt)` | copy state into output; override to initialise recurrent state. |
| `getZeroState()` | zeros. |
| `getStoppingControl(state, u)` | virtual; default `u = 0`. |
| `enforceLeash(state_true, state_nominal, leash, out)` | virtual; per-element: clamp `state_nominal` to within `leash[i]` of `state_true`. |
| `checkRequiresBuffer()`, `updateFromBuffer(buffer)`, `checkIfKeysInBuffer`, `checkIfKeysInMap` | buffer helpers; `updateFromBuffer` returns `true` by default; the `checkIf...` helpers return `true` when a key is **missing**. |
| `stateFromMap(map)` | **pure virtual**; builds a `state_array` from named values (e.g. from ROS-like messages). |
| `printState`, `printParams`, `loadParams(path)`, `updateModel(desc, data)` | declared in the base (some without a definition for the base; only call those a model provides). |

A deprecated 3-argument `updateState(state, state_der, dt)` forwards to the 4-argument form.

### Control constraints

For each control component $i$ with deadband $d_i$, range $[l_i, h_i]$ and zero control $z_i$:

$$
u_i \leftarrow \begin{cases} z_i & |u_i| < d_i \\ u_i - d_i\,\operatorname{sign}(u_i) & \text{otherwise}\end{cases},
\qquad
u_i \leftarrow \min(\max(l_i, u_i), h_i)
$$

> **In words:** Each control passes through two filters: values smaller than the deadband $d_i$ are treated as the neutral value $z_i$, larger ones are shifted toward zero by $d_i$, and the result is clamped to the allowed range $[l_i,h_i]$ (actuator limits).

Code: `control_deadband_[i]` $=d_i$, `control_rngs_[i].x` $=l_i$, `.y` $=h_i$, `zero_control_[i]` $=z_i$. The device version parallelises over `threadIdx.y`.

## Device interface (`float*`, inside the rollout kernel)

All device methods are executed by every thread of the block; `threadIdx.x`/`z` index independent samples (each has its own `state`, `control`, `state_der`, `output` arrays in shared memory), `threadIdx.y` splits work *within* one sample. The helper `mppi::p1::getParallel1DIndex<THREAD_Y>(index, step)` yields the loop start/stride.

| Method | Default behaviour |
|---|---|
| `__device__ computeDynamics(state, control, state_der, theta_s = nullptr)` | declared; model must provide. `theta_s` is the block's dynamics shared-memory scratch. |
| `__device__ computeKinematics(state, state_der)` | empty. Called only by `threadIdx.y == 0`. |
| `__device__ computeStateDeriv(state, control, state_der, theta_s)` | `if (threadIdx.y == 0) computeKinematics; computeDynamics`. |
| `__device__ updateState(state, next_state, state_der, dt)` | Euler update, strided over `threadIdx.y`. |
| `__device__ step(state, next_state, state_der, control, output, theta_s, t, dt)` | `computeStateDeriv; __syncthreads(); updateState; __syncthreads(); stateToOutput`. |
| `__device__ enforceConstraints(state, control)` | constraint rule above, strided over `threadIdx.y`. |
| `__host__ __device__ stateToOutput(state, output)` / `outputToState` | copy first $\min(O,S)$ entries, strided over `threadIdx.y`. |
| `__host__ __device__ getZeroState(float*)` | zero fill. |
| `__device__ initializeDynamics(state, control, output, theta_s, t_0, dt)` | copies state to output; override to load params/weights into shared memory. |

Note `computeDynamics` on the device does not synchronise; models that read results written by other `threadIdx.y` lanes must call `__syncthreads()` themselves (see `QuadrotorDynamics`).

### Shared-memory contract

`Managed` exposes two sizes (bytes), set in a model's constructor:

- `SHARED_MEM_REQUEST_GRD_BYTES` (`getGrdSharedSizeBytes()`): allocated **once per block**; this is `theta_s_shared` in the rollout kernel and is the `theta_s` argument of `computeDynamics`/`step`/`initializeDynamics`. Typically params or NN weights copied in by `initializeDynamics`.
- `SHARED_MEM_REQUEST_BLK_BYTES` (`getBlkSharedSizeBytes()`): scratch per rollout (sample) (used e.g. by NN activations / LSTM hidden state).

Default for both is 0. The controller sums these with the cost/sampler requests when launching the kernels. Per-sample `x`, `x_next`, `xdot`, `u`, `y` arrays are laid out by the kernel (each sized by `STATE_DIM`, `CONTROL_DIM`, `OUTPUT_DIM`, rounded to multiples of 4 floats per block-region) — the dynamics never allocates them.

## How `step` is called

```mermaid
sequenceDiagram
  participant K as rolloutKernel
  participant D as dynamics (device copy model_d_)
  K->>D: initializeDynamics(x, u, y, theta_s, 0, dt)
  loop each time step t
    K->>D: enforceConstraints(x, u)
    K->>D: step(x, x_next, xdot, u, y, theta_s, t, dt)
    D->>D: computeStateDeriv -> computeKinematics, computeDynamics
    D->>D: updateState (Euler + model fix-ups)
    D->>D: stateToOutput(x_next, y)
    K->>K: cost(y, u, t) and swap x / x_next
  end
```

On the host the same sequence is available through `step(Eigen...)` and is used for the nominal-state propagation (`computeStateTrajectory`), feedback and tests.

## How to write a new dynamics class

1. **Params struct** deriving from `DynamicsParams` with `StateIndex`, `ControlIndex`, `OutputIndex` enums (each ending in `NUM_...`) and plain-data parameters with defaults. Keep it trivially copyable.
2. **Class** `class MyDyn : public Dynamics<MyDyn, MyParams>`; add `using PARENT_CLASS = Dynamics<MyDyn, MyParams>;` (needed by `S_INDEX/C_INDEX`) and `using namespace MPPI_internal;`. Pass a `cudaStream_t` to the parent constructor. Add `EIGEN_MAKE_ALIGNED_OPERATOR_NEW` if you hold fixed-size Eigen members.
3. **Override** `getDynamicsModelName()`.
4. **Implement both** (identical math):
   - host `void computeDynamics(const Eigen::Ref<const state_array>&, const Eigen::Ref<const control_array>&, Eigen::Ref<state_array> state_der)`
   - device `__device__ void computeDynamics(float* state, float* control, float* state_der, float* theta_s = nullptr)`
   - optionally `computeKinematics` (host + device), `computeGrad` (return `true`), `updateState` (host + device, e.g. angle wrap / quaternion renormalise), `stateToOutput` if outputs differ from states, `getZeroState`.
   If you override `updateState` (or any overloaded base function), add `using PARENT_CLASS::updateState;` or the other overloads are hidden.
5. **Implement** `stateFromMap` (pure virtual).
6. **Shared memory**: if you need per-block params/weights, set `SHARED_MEM_REQUEST_GRD_BYTES` (and `..._BLK_BYTES`) in the constructor and populate `theta_s` in the device `initializeDynamics`.
7. **Extra GPU resources**: hide `GPUSetup`/`paramsToDevice`/`freeCudaMem`, call the parent versions, and copy your device pointers into `model_d_`.
8. **Header tail**: `#if __CUDACC__ #include "my_dyn.cu" #endif` (header-only pattern used by all models); the `.cu` includes the `.cuh`.
9. Parallelise device loops over `threadIdx.y` with `mppi::p1::getParallel1DIndex<mppi::p1::Parallel1Dir::THREAD_Y>` and add `__syncthreads()` between dependent phases.

Skeleton:

```cpp
struct MyParams : public DynamicsParams {
  enum class StateIndex : int { POS = 0, VEL, NUM_STATES };
  enum class ControlIndex : int { ACC = 0, NUM_CONTROLS };
  enum class OutputIndex : int { POS = 0, VEL, NUM_OUTPUTS };
  float drag = 0.1f;
};
class MyDyn : public Dynamics<MyDyn, MyParams> {
public:
  using PARENT_CLASS = Dynamics<MyDyn, MyParams>;
  MyDyn(cudaStream_t stream = 0) : PARENT_CLASS(stream) {}
  std::string getDynamicsModelName() const override { return "My"; }
  void computeDynamics(const Eigen::Ref<const state_array>& x, const Eigen::Ref<const control_array>& u,
                       Eigen::Ref<state_array> xd) {
    xd(S_INDEX(POS)) = x(S_INDEX(VEL));
    xd(S_INDEX(VEL)) = u(C_INDEX(ACC)) - params_.drag * x(S_INDEX(VEL));
  }
  __device__ void computeDynamics(float* x, float* u, float* xd, float* theta_s = nullptr) {
    xd[S_INDEX(POS)] = x[S_INDEX(VEL)];
    xd[S_INDEX(VEL)] = u[C_INDEX(ACC)] - params_.drag * x[S_INDEX(VEL)];
  }
  state_array stateFromMap(const std::map<std::string, float>& m) override {
    state_array s; s(S_INDEX(POS)) = m.at("POS"); s(S_INDEX(VEL)) = m.at("VEL"); return s;
  }
};
```

## Gotchas

- Host and device `computeDynamics` are separate code paths; keep them in sync (the library's tests compare them).
- The controller calls `GPUSetup()` for you; call `bindToStream` / `setParams` before or after, both are handled.
- The cost function receives `output_array`, so choose `OutputIndex` to expose what the cost needs (e.g. extra derived quantities); the default `stateToOutput` only copies the first states.
- `computeGrad` default returns `false`; the DDP feedback controller then falls back to central finite differences of the dynamics (slower and less precise than an analytic Jacobian). Provide an analytic `computeGrad` when you can.
