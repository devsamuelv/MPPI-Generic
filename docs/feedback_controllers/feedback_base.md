# Feedback Controller Base Classes

`feedback.cuh` defines the two-halves abstraction of a feedback controller: a device-resident class (`GPUFeedbackController`) that evaluates the feedback law inside CUDA kernels, and a host class (`FeedbackController`) that owns parameters, (re)computes the feedback data on the CPU and uploads it. `feedback.cu` holds the out-of-line implementations of `GPUFeedbackController::GPUSetup/freeCudaMem/copyToDevice`, included automatically when compiled by nvcc (`__CUDACC__`).

**Source:** `include/mppi/feedback_controllers/feedback.cuh`, `include/mppi/feedback_controllers/feedback.cu` (supersedes `doc/feedback.md`, whose content is incorporated and verified here)

## Feedback law

Given actual state $x$, goal (nominal) state $x_{goal}=x_{nom,t}$ and timestep $t$, a feedback controller returns a *correction*, not a full control:

$$u = u_{nom,t} + \underbrace{K_t\,(x - x_{nom,t})}_{\texttt{k(x\_act, x\_goal, t)}}$$

> **In words:** the applied control is the nominal MPPI control plus a correction proportional to how far the actual state $x$ is from the nominal $x_{nom,t}$; $K_t$ sets how strongly each state error is countered.

For DDP, $K_t\in\mathbb{R}^{n_u\times n_x}$ is the gain at step $t$ (`fb_gain_traj_`). The library adds the nominal part itself.

## `struct GPUState`
Empty base for all feedback states. Derived states hold the data copied host<->device (e.g. `DDPFeedbackState`). `doc/feedback.md` mentions a `SHARED_MEM_SIZE` member of `GPUState`; **this does not exist** in the current source — shared memory is requested through the `Managed` members `SHARED_MEM_REQUEST_GRD_BYTES` / `SHARED_MEM_REQUEST_BLK_BYTES` (both set to 0 by `GPUFeedbackController(cudaStream_t)`).

## `GPUFeedbackController<GPU_FB_T, TEMPLATED_DYNAMICS, GPU_STATE_T>` : `Managed`
CRTP device class.

| Template arg | Meaning |
|---|---|
| `GPU_FB_T` | The most-derived class (CRTP); used to `static_cast` for `copyToDevice`, `allocateCUDAMemory`, `deallocateCUDAMemory`. |
| `TEMPLATED_DYNAMICS` | Dynamics class; exposed as `DYN_T` (needs `STATE_DIM`, `CONTROL_DIM`). |
| `GPU_STATE_T` | Feedback state type, exposed as `FEEDBACK_STATE_T`. Stored by value in `state_`; **must be trivially copyable** (copied with `cudaMemcpyAsync` of `sizeof`). |

Members and methods:

| Member | Semantics |
|---|---|
| `GPU_FB_T* feedback_d_` | Device copy of the object (null until `GPUSetup()`). |
| `GPUFeedbackController(cudaStream_t stream = 0)` | Binds the stream via `Managed`; zeros shared-memory requests. (A defaulted no-arg constructor also exists, ambiguous with the defaulted-argument one.) |
| `void GPUSetup()` | If no device memory yet: `feedback_d_ = Managed::GPUSetup(derived)` and `derived->allocateCUDAMemory()`; otherwise logs a debug message. Always ends with `derived->copyToDevice()`. |
| `void freeCudaMem()` | If allocated: `deallocateCUDAMemory()`, `cudaFree(feedback_d_)`, resets pointer and `GPUMemStatus_`. Called by the destructor. |
| `void copyToDevice(bool synchronize = true)` | `cudaMemcpyAsync(&feedback_d_->state_, &state_, sizeof(FEEDBACK_STATE_T), H2D, stream_)`; synchronises the stream if requested. No-op without device memory. Override in derived class if the state is not a flat POD. |
| `void copyFromDevice(bool synchronize = true)` | Empty hook for diagnostics. |
| `void setFeedbackState(const FEEDBACK_STATE_T&)` | Stores `state_`; if GPU memory exists, calls `derived.copyToDevice()` (synchronous). |
| `__host__ __device__ FEEDBACK_STATE_T getFeedbackState()` / `getFeedbackStatePointer()` | By-value copy / pointer to `state_`. |
| `__device__ void k(const float* x_act, const float* x_goal, int t, float* theta, float* control_output)` | **Must be shadowed in the derived class.** Writes the feedback correction to `control_output` (length `CONTROL_DIM`). `theta` is per-sample scratch (shared memory); base implementation is empty. Note the base version is *not* `virtual`; kernels call it on the concrete `GPU_FB_T*`. |
| `__device__ void initializeFeedback(x, u, theta, t, dt)` | Optional per-sample initialisation hook (e.g. zero PID integrators in `theta`); default empty. |
| `allocateCUDAMemory()` / `deallocateCUDAMemory()` | Optional hooks for extra device buffers beyond `state_`. |

## `FeedbackController<GPU_FB_T, PARAMS_T, NUM_TIMESTEPS>`
Host class. `GPU_FB_T` is the device class above; `PARAMS_T` is the host-only parameter struct (may contain Eigen types; never copied to GPU); `NUM_TIMESTEPS` is the compile-time feedback horizon `FB_TIMESTEPS`.

Typedefs: `DYN_T`, `TEMPLATED_PARAMS`, `TEMPLATED_GPU_FEEDBACK`, `TEMPLATED_FEEDBACK_STATE`, `state_array`, `control_array`, `control_trajectory` (`CONTROL_DIM x NUM_TIMESTEPS`), `state_trajectory` (`STATE_DIM x NUM_TIMESTEPS`).

Constructor `FeedbackController(float dt = 0.01, int num_timesteps = NUM_TIMESTEPS, cudaStream_t stream = 0)` creates `gpu_controller_ = std::make_shared<GPU_FB_T>(stream)` and a default `MPPILogger`.

| Method | Semantics |
|---|---|
| `virtual void initTrackingController() = 0` | One-time setup that needs params (called by the controller constructors / `chooseAppropriateKernel` paths, `Controller::setEnableFeedback`-style init, Tube/R-MPPI constructors). DDP builds its optimiser here. |
| `virtual void setParams(const PARAMS_T&)` / `getParams()` | Store/return `params_`. |
| `virtual control_array k_(x_act, x_goal, t, TEMPLATED_FEEDBACK_STATE& fb_state) = 0` | Host version of the law with an explicit state (so callers can evaluate with a snapshot while `computeFeedback` is updating the internal one). Must equal the device `k()` for the same state. |
| `virtual control_array k(x_act, x_goal, t)` | Calls `k_` with the internal state pointer. |
| `virtual void computeFeedback(init_state, goal_traj, control_traj) = 0` | (Re)compute the feedback data about the nominal trajectory (`goal_traj`: `STATE_DIM x NUM_TIMESTEPS`, `control_traj`: `CONTROL_DIM x NUM_TIMESTEPS`). Writes the state to host `state_`; does **not** necessarily upload (DDP leaves `copyToDevice` commented out; controllers call `fb_controller_->copyToDevice(false)` before rollouts). |
| `virtual interpolateFeedback_(state, goal_state, rel_time, fb_state)` | Linear interpolation between `k_` at `lower_idx=int(rel_time/dt_)` and `lower_idx+1`: $u=(1-\alpha)k(t_l)+\alpha k(t_l+1)$, $\alpha=(\text{rel\_time}-t_l\,dt)/dt$. Index `lower_idx+1` must be a valid timestep. |
| `interpolateFeedback(state, goal_state, rel_time)` | Same using the internal state. |
| `GPUSetup()`, `freeCudaMem()`, `bindToStream(stream)`, `copyToDevice(bool)` | Forward to `gpu_controller_`. |
| `getDevicePointer()` | `gpu_controller_->feedback_d_` (pass to kernels). |
| `getHostPointer()` | `shared_ptr<GPU_FB_T>` (host-side copy; R-MPPI passes `.get()` to kernel launchers). |
| `getFeedbackState()`, `getFeedbackStatePointer()`, `setFeedbackState()` | Access the state held in the GPU class. |
| `getDt()/setDt()`, `setLogger()/setLogLevel()/getLogger()` | Time step and logging (logger is propagated to `gpu_controller_`). |

## Lifecycle

```mermaid
sequenceDiagram
    participant C as Controller
    participant F as FeedbackController
    participant G as GPUFeedbackController
    C->>F: setParams(params)
    C->>F: initTrackingController()
    C->>F: GPUSetup()
    F->>G: GPUSetup() (cudaMalloc + copyToDevice)
    loop each control step
        C->>F: computeFeedback(x0, x_nom, u_nom)
        Note over F: updates state_ (host)
        C->>F: copyToDevice(false)
        F->>G: cudaMemcpyAsync(state_)
        C->>G: kernels call k() via feedback_d_
    end
```

## Writing a new feedback controller

1. **Params struct** `MyParams`: host-only config (Eigen allowed), e.g. weights or desired poles.
2. **State struct** `MyState : GPUState`: flat, trivially-copyable data used on both host and GPU (gains, arrays of known size). Add `MPPI_ALIGN(16)` when using `float4` loads.
3. **Device class**: either derive directly `class MyGPU : public GPUFeedbackController<MyGPU, DYN_T, MyState>` (as `ccm::LinearCCMGPU`), or use the Impl/alias pattern of DDP (`DeviceDDPImpl<GPU_FB_T,...>` + `DeviceDDP` deriving with itself as CRTP argument). Implement `__device__ void k(...)`; optionally `initializeFeedback`, `allocateCUDAMemory`, `deallocateCUDAMemory`, `copyToDevice` (if state is not POD). Constructor must accept `cudaStream_t`.
4. **Host class** `MyFB : public FeedbackController<MyGPU, MyParams, N>`: implement `initTrackingController()`, `computeFeedback(...)`, `k_(...)`. If the device class needs the horizon, replace `gpu_controller_` in the constructor as `DDPFeedback` does.
5. Use as the `FB_T` template argument of Tube/R-MPPI/other controllers; keep `k_` numerically identical to the device `k` (tests compare them).

Gotchas:
- `k()` outputs the correction only, relative to the nominal; do not add the nominal control.
- Re-copy the state to the device after `computeFeedback` (via `copyToDevice` or `setFeedbackState`).
- `NUM_TIMESTEPS` is compile-time and sizes `DDPFeedbackState`; the runtime `num_timesteps` argument can only enlarge the used horizon on the host side (see [ddp_feedback.md](ddp_feedback.md)).
