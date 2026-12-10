# Feedback Controllers

Feedback controllers add a state-error correction $u_{fb}=K_t(x-x_{nom,t})$ on top of the sampled/nominal MPPI control. They are used by Tube-MPPI and Robust-MPPI (R-MPPI) to keep rollouts and the real system near a nominal trajectory, and may be plugged into any controller through the `FB_T` template argument. This folder documents the feedback abstraction, its DDP and CCM implementations, and the DDP/iLQR optimiser library that DDP feedback is built on.

**Source:** `include/mppi/feedback_controllers/feedback.cuh`, `include/mppi/feedback_controllers/feedback.cu`, `include/mppi/feedback_controllers/DDP/ddp.cuh`, `include/mppi/feedback_controllers/DDP/ddp.cu`, `include/mppi/feedback_controllers/CCM/ccm.h`, `include/mppi/ddp/*.h`

## Pages

| Page | Contents |
|---|---|
| [feedback_base.md](feedback_base.md) | `GPUState`, `GPUFeedbackController`, `FeedbackController`, how to write a new feedback controller |
| [ddp_feedback.md](ddp_feedback.md) | `DDPParams`, `DDPFeedbackState`, `DeviceDDP`, `DDPFeedback` |
| [ccm_feedback.md](ccm_feedback.md) | `ccm::LinearCCM`, Chebyshev helpers (experimental) |
| [ddp_library.md](ddp_library.md) | `DDP` solver, `ModelWrapperDDP`, cost/dynamics interfaces, tracking costs, `OptimizerResult`, `util.h` |
| [boxqp.md](boxqp.md) | `util::BoxQP` box-constrained QP solver |

## Class structure

```mermaid
classDiagram
    class Managed
    class GPUFeedbackController~GPU_FB_T, DYN_T, GPU_STATE_T~ {
      +feedback_d_
      +setFeedbackState()
      +k() device
      +copyToDevice()
      #state_
    }
    class FeedbackController~GPU_FB_T, PARAMS_T, NUM_TIMESTEPS~ {
      +initTrackingController()*
      +computeFeedback()*
      +k_()*
      +k()
      +interpolateFeedback()
      #gpu_controller_
      #params_
    }
    class DeviceDDPImpl
    class DeviceDDP
    class DDPFeedback
    class LinearCCMGPU
    class LinearCCM
    class DDP
    Managed <|-- GPUFeedbackController
    GPUFeedbackController <|-- DeviceDDPImpl
    DeviceDDPImpl <|-- DeviceDDP
    GPUFeedbackController <|-- LinearCCMGPU
    FeedbackController <|-- DDPFeedback
    FeedbackController <|-- LinearCCM
    FeedbackController o-- GPUFeedbackController : gpu_controller_
    DDPFeedback o-- DDP : ddp_solver_
    DDPFeedback ..> DeviceDDP : GPU_FB_T
    LinearCCM ..> LinearCCMGPU : GPU_FB_T
```

## Where feedback is applied

Controllers store `FB_T* fb_controller_`. `Controller::computeFeedback` -> `fb_controller_->computeFeedback(state, state_traj, control_traj)` (only if `enable_feedback_`). During rollouts the device `k()` is called per timestep per sample (R-MPPI kernels in `core/rmppi_kernels.cu`); on the host `Controller::getCurrentControl` adds `interpolateFeedback` to the interpolated feed-forward controls and enforces constraints.

```mermaid
flowchart TD
    A["Real state x_0 and nominal trajectory x_nom, u_nom"] --> B["fb_controller_->computeFeedback(x_0, x_nom, u_nom)"]
    B --> C["new FeedbackState (gains K_t) copied to device"]
    C --> D["rollout kernel, per sample and timestep t"]
    D --> E["sample control u = u_nom,t + noise"]
    E --> F{"nominal-state thread?"}
    F -- "yes" --> H["no feedback"]
    F -- "no" --> G["fb_controller->k(x, x_nom, t, theta, fb_control)<br/>u += fb_control"]
    G --> I["enforce constraints, step dynamics"]
    H --> I
    I --> D
    B --> J["host: getCurrentControl = u_ff + interpolateFeedback(x_real, x_nom, rel_time)"]
```

(Feedback is skipped for the nominal-state rollout, `thread_idz == NOMINAL_STATE_IDX` in `rmppi_kernels.cu`.)
