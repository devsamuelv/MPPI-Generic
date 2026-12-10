# DDP Feedback

`DDPFeedback<DYN_T, NUM_TIMESTEPS>` is the library's time-varying LQR-style feedback controller: given the nominal state/control trajectory it runs a (constrained) DDP/iLQR optimisation about it using [`DDP`](ddp_library.md) and stores the resulting gain trajectory $K_0,\dots,K_{T-1}$ in `DDPFeedbackState::fb_gain_traj_`, which `DeviceDDP::k` applies on the GPU.

**Source:** `include/mppi/feedback_controllers/DDP/ddp.cuh`, `include/mppi/feedback_controllers/DDP/ddp.cu`

## `DDPParams<DYN_T>`
| Field | Type | Default | Meaning |
|---|---|---|---|
| `Q` | `StateCostWeight` = `Eigen::Matrix<float, STATE_DIM, STATE_DIM>` | Identity | Running state tracking weight $Q$ |
| `Q_f` | `Hessian` = `Matrix<float, STATE_DIM, STATE_DIM>` | Identity | Terminal weight $Q_f$ |
| `R` | `ControlCostWeight` = `Matrix<float, CONTROL_DIM, CONTROL_DIM>` | Identity | Control weight $R$ |
| `num_iterations` | `int` | `1` | DDP iterations per `computeFeedback` |

## `DDPFeedbackState<DYN_T, N_TIMESTEPS> : GPUState`
- `FEEDBACK_SIZE = CONTROL_DIM * STATE_DIM * N_TIMESTEPS`, `NUM_TIMESTEPS = N_TIMESTEPS`.
- `float fb_gain_traj_[FEEDBACK_SIZE]` (16-byte aligned, zero initialised). Layout: gain for step $t$ starts at `t * STATE_DIM * CONTROL_DIM` and is a `CONTROL_DIM x STATE_DIM` **column-major** Eigen matrix (this is also how `Eigen::Map<feedback_gain_matrix>` reads it); i.e. element $(i,j)$ at `t*S*C + j*C + i`.
- `isEqual(other)` / `operator==`: exact element-wise equality (used by tests).

## Device side: `DeviceDDPImpl<GPU_FB_T, DYN_T, NUM_TIMESTEPS>` and `DeviceDDP<DYN_T, NUM_TIMESTEPS>`
`DeviceDDP` is the concrete class (CRTP alias around `DeviceDDPImpl`). Constructors: `(int num_timesteps, cudaStream_t = 0)` and `(cudaStream_t = 0)`. `allocateCUDAMemory/deallocateCUDAMemory` are empty (the state is inlined in the object).

`__device__ void k(x_act, x_goal, t, theta, control_output)` computes

$$u_{fb} = K_t\,(x_{act}-x_{goal}),\qquad u_{fb,j}=\sum_{i=0}^{n_x-1} K_t[j,i]\,e_i,\quad e=x_{act}-x_{goal}$$

> **In words:** the correction is the gain matrix $K_t$ times the state error $e$; control component $j$ adds up each state error $e_i$ weighted by gain entry $K_t[j,i]$.

by first zeroing `control_output`, then accumulating column `i` of $K_t$ (contiguous `CONTROL_DIM` floats) times $e_i$. It vectorises loads with `float4` when `CONTROL_DIM % 4 == 0`, `float2` when `% 2 == 0`, scalar otherwise — hence the 16-byte alignment of `fb_gain_traj_` and requirement that `control_output` is suitably aligned. `theta` is unused; no shared memory requested. `t` is not bounds-checked.

## Host side: `DDPFeedback<DYN_T, NUM_TIMESTEPS>`
`FeedbackController<DeviceDDP<DYN_T,NUM_TIMESTEPS>, DDPParams<DYN_T>, NUM_TIMESTEPS>`; `DYN_T` must provide `STATE_DIM`, `CONTROL_DIM`, `feedback_matrix`, `output_array`, `control_rngs_` (`.x` min, `.y` max), and `step(...)` (and optionally `computeGrad`; see [`ModelWrapperDDP`](ddp_library.md)).

Public members: `ddp_model_` (`ModelWrapperDDP`), `run_cost_` (`TrackingCostDDP`), `terminal_cost_` (`TrackingTerminalCost`), `ddp_solver_` (`DDP`), `result_` (`OptimizerResult`), `control_min_`, `control_max_`, `model_` (`DYN_T*`).

| Method | Behaviour |
|---|---|
| `DDPFeedback(DYN_T* model, float dt, int num_timesteps = NUM_TIMESTEPS, cudaStream_t stream = 0)` | Stores `model_`, `dt_`; `num_timesteps_ = max(num_timesteps, NUM_TIMESTEPS)`; replaces `gpu_controller_` with `DeviceDDP(num_timesteps_, stream)`. |
| `initTrackingController()` | Creates `ModelWrapperDDP`, a `DDP` solver (`dt_`, `num_timesteps_`, `params_.num_iterations`, local `DefaultLogger`, non-verbose), zero-initialised `result_.feedback_gain`, and the tracking costs from `params_`. **Must be called after `setParams` and before `computeFeedback`.** The solver captures `&logger` of a local variable (dangling pointer after return; only used on error/verbose paths). |
| `setParams(params)` | Stores params and rebuilds `run_cost_`/`terminal_cost_` (does *not* rebuild the solver, so a changed `num_iterations` needs `initTrackingController()` again). |
| `computeFeedback(init_state, goal_traj, control_traj)` | `run_cost_->setTargets(goal_traj, control_traj)` (so the cost penalises $u-u_{nom}$); terminal target = last column of `goal_traj`; reads control limits from `model_->control_rngs_`; runs `ddp_solver_->run(init_state, control_traj, ...)`; copies each `result_.feedback_gain[i]` into `fb_gain_traj_`. The upload to GPU is **not** done here (commented out); callers invoke `copyToDevice`. |
| `k_(x_act, x_goal, t, fb_state)` | CPU law $K_t (x_{act}-x_{goal})$ via `Eigen::Map<feedback_gain_matrix>` on `fb_state.fb_gain_traj_`. |
| `getFeedbackGainsEigen()` | `result_.feedback_gain` (vector of `feedback_matrix`, one per step). |

Only the gains $K$ are used; the feed-forward `result_.feedforward_gain` and optimised trajectories are discarded — the MPPI nominal trajectory stays authoritative.

### DDP problem solved
Linearised about the nominal $(x_{nom},u_{nom})$ with tracking cost

$$\ell(x_t,u_t)=\tfrac12 (x_t-x_{d,t})^\top Q (x_t-x_{d,t})+\tfrac12 (u_t-u_{d,t})^\top R (u_t-u_{d,t}),\quad \ell_f=\tfrac12 (x_T-x_{d,T})^\top Q_f (x_T-x_{d,T})$$

> **In words:** the cost penalises, at each step, squared deviation of the state from its target (weight $Q$) and of the control from its nominal (weight $R$), plus terminal state error (weight $Q_f$). Larger $Q$ means tighter tracking; larger $R$ means cheaper control.

with $x_d=$`goal_traj`, $u_d=$`control_traj`, $u\in[u_{min},u_{max}]$. See [ddp_library.md](ddp_library.md) for the exact scaling used in code.

```mermaid
flowchart LR
    P["MPPI nominal x_nom, u_nom"] --> CF["DDPFeedback::computeFeedback"]
    CF --> T["setTargets on TrackingCostDDP"]
    T --> S["DDP::run: backward pass, line-search forward pass"]
    S --> R["OptimizerResult::feedback_gain K_t"]
    R --> FS["fb_gain_traj_ in DDPFeedbackState"]
    FS -->|"copyToDevice"| GPU["DeviceDDP::k: u_fb = K_t (x - x_nom)"]
    FS --> CPU["DDPFeedback::k_ on host"]
```

### Usage
```cpp
using FB_T = DDPFeedback<DYN_T, NUM_TIMESTEPS>;
auto fb = std::make_shared<FB_T>(&model, dt);
DDPParams<DYN_T> p;
p.Q.diagonal() << 1, 1, 1, 1;  p.Q_f = p.Q;  p.R = 0.01f * decltype(p.R)::Identity();
p.num_iterations = 3;
fb->setParams(p);
// then pass fb to e.g. TubeMPPIController / RobustMPPIController as the feedback controller
```
The controller calls `initTrackingController()`, `GPUSetup()`, `computeFeedback(...)` and `copyToDevice(...)` itself.
