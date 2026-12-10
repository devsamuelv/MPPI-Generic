# Architecture

MPPI-Generic is a **header-only C++/CUDA library**. A controller is assembled at compile time by plugging four
user-replaceable components into a controller template, and the whole optimisation (sampling, rollouts, weighting,
reduction) runs on the GPU. This page explains how those pieces fit together; each component has its own section of
the documentation.

**Source (primarily):** `include/mppi/controllers/controller.cuh`, `include/mppi/core/mppi_common.cu`,
`include/mppi/utils/managed.cuh`, `include/mppi/dynamics/dynamics.cuh`, `include/mppi/cost_functions/cost.cuh`,
`include/mppi/sampling_distributions/sampling_distribution.cuh`, `include/mppi/feedback_controllers/feedback.cuh`,
`include/mppi/core/base_plant.hpp`.

## 1. Component model

```mermaid
flowchart LR
    subgraph User["User-supplied / selected at compile time"]
        DYN["DYN_T<br/>Dynamics"]
        COST["COST_T<br/>Cost"]
        SAMP["SAMPLING_T<br/>SamplingDistribution"]
        FB["FB_T<br/>FeedbackController"]
    end
    CTRL["Controller<br/>(VanillaMPPI, ColoredMPPI, Tube, RMPPI, Primitives)"]
    KERN["mppi::kernels<br/>rollout / normExp / weighted reduction"]
    PLANT["BasePlant / BufferedPlant<br/>(optional real-time wrapper)"]
    DYN --> CTRL
    COST --> CTRL
    SAMP --> CTRL
    FB --> CTRL
    CTRL --> KERN
    CTRL --> PLANT
```

| Component | Template arg | Base class | Role | Docs |
|---|---|---|---|---|
| Dynamics | `DYN_T` | `Dynamics<CLASS_T, PARAMS_T>` (CRTP) | $\dot x=f(x,u)$, constraints, state→output map, defines `STATE_DIM`, `CONTROL_DIM`, `OUTPUT_DIM` | [dynamics](dynamics/README.md) |
| Cost | `COST_T` | `Cost<CLASS_T, PARAMS_T, DYN_PARAMS_T>` (CRTP) | running and terminal cost on the dynamics *output* | [cost_functions](cost_functions/README.md) |
| Sampling distribution | `SAMPLING_T` | `SamplingDistribution<CLASS_T, PARAMS_TEMPLATE, DYN_PARAMS_T>` (`PARAMS_TEMPLATE` is a `template <int>` params type) | draws control perturbations, likelihood-ratio cost, owns the nominal/mean control on device | [sampling_distributions](sampling_distributions/README.md) |
| Feedback controller | `FB_T` | host: `FeedbackController<GPU_FB_T, PARAMS_T, NUM_TIMESTEPS>`; device: `GPUFeedbackController<GPU_FB_T, DYN_T, GPU_STATE_T>` | ancillary tracking law $K(x-x_\text{nom})$ (DDP, CCM) | [feedback_controllers](feedback_controllers/README.md) |
| Controller | – | `Controller<DYN_T, COST_T, FB_T, SAMPLING_T, MAX_TIMESTEPS, NUM_ROLLOUTS, PARAMS_T>` | orchestrates the optimisation loop | [controllers](controllers/README.md) |
| Kernels | – | `mppi::kernels::*` | CUDA kernels and launchers | [core](core/README.md) |

> Concrete controllers are declared as
> `XController<DYN_T, COST_T, FB_T, MAX_TIMESTEPS, NUM_ROLLOUTS, SAMPLING_T, PARAMS_T>`: the argument order differs
> from the abstract `Controller` base (which has `SAMPLING_T` before `MAX_TIMESTEPS`). See
> [controllers](controllers/README.md) for the exact signature of each.

### Compile-time vs run-time

- **Compile time** (template parameters): dimensions of state/control/output, the maximum horizon `MAX_TIMESTEPS`, number
  of rollouts `NUM_ROLLOUTS`, and all component types. Dimensions are `static const int`s so Eigen and the kernels use
  fixed-size storage.
- **Run time** (parameters structs, set via `setParams()`): `dt_`, `lambda_`, `alpha_`, `num_timesteps_`
  ($\le$ `MAX_TIMESTEPS`), `num_iters_`, thread-block shapes and component-specific parameters. Changing
  `num_timesteps_` does not reallocate GPU memory.

## 2. Class hierarchy

```mermaid
classDiagram
    class Managed {
      +cudaStream_t stream_
      +bool GPUMemStatus_
      +bindToStream(stream)
      +setLogger(logger)
      #SHARED_MEM_REQUEST_GRD_BYTES
      #SHARED_MEM_REQUEST_BLK_BYTES
    }
    class Dynamics~CLASS_T,PARAMS_T~
    class Cost~CLASS_T,PARAMS_T,DYN_PARAMS_T~
    class SamplingDistribution~CLASS_T,PARAMS_TEMPLATE,DYN_PARAMS_T~
    class GPUFeedbackController
    Managed <|-- Dynamics
    Managed <|-- Cost
    Managed <|-- SamplingDistribution
    Managed <|-- GPUFeedbackController
    class Controller
    Controller <|-- VanillaMPPIController
    Controller <|-- ColoredMPPIController
    Controller <|-- TubeMPPIController
    Controller <|-- RobustMPPIController
    Controller <|-- PrimitivesController
    class BasePlant~CONTROLLER_T~
    BasePlant <|-- BufferedPlant
```

Every class that is copied to the GPU derives from `Managed`. `Managed` holds the CUDA stream the object is
bound to (`bindToStream`), a `GPUMemStatus_` flag, a logger, and two shared-memory requests used by the kernels:

- `SHARED_MEM_REQUEST_GRD_BYTES`: shared memory needed once per **thread block**;
- `SHARED_MEM_REQUEST_BLK_BYTES`: shared memory needed per **sample (rollout)** in the block.

(The member names are historical; check the source comment on each when in doubt.)
`Managed::GPUSetup(host_ptr)` allocates `sizeof(T)` bytes on the device and `cudaMemcpyAsync`s the *host object by
value*. Consequently **device-side component classes must be trivially copyable** apart from pointers that are
explicitly re-allocated: Eigen matrices inside params structs are fine, `std::vector` is not, and any device pointer
member (e.g. a texture object or `control_means_d_`) must be re-pushed after every reallocation.

## 3. Host / device duality

Each component exists twice: the object you construct on the host and a byte-for-byte copy on the device
(`model_d_`, `cost_d_`, `sampling_d_`, `fb_controller_->getDevicePointer()`). The class exposes:

| Method | Meaning |
|---|---|
| `GPUSetup()` | allocate device copy, push parameters |
| `freeCudaMem()` | release device memory (called by the controller destructor, which therefore **owns** the models passed in) |
| `paramsToDevice()` / `setParams()` | refresh the device copy after a host-side parameter change |
| `bindToStream(stream)` | choose the stream used for all copies/kernels |

Methods tagged `__host__ __device__` are written once and run on both sides, so the CPU "reference" implementation and
the GPU implementation cannot diverge. The Eigen-typed overloads (`Eigen::Ref<...>`) are host-only conveniences; the
`float*` overloads are what the kernels call. Most device functions take a `theta_*` pointer to a shared-memory
scratch region sized from the `SHARED_MEM_REQUEST_*` values.

## 4. One `computeControl()` call

```mermaid
sequenceDiagram
    participant U as User code
    participant C as Controller (host)
    participant S as SamplingDistribution
    participant G as GPU kernels
    U->>C: computeControl(x0, stride)
    C->>G: cudaMemcpyAsync(x0 to initial_state_d_)
    loop num_iters_
        C->>S: generateSamples(stride, iter, curand gen)
        C->>G: rollout kernel(s) -> trajectory_costs_d_
        C->>C: copy costs to host, baseline = min
        C->>G: normExpKernel (or Tsallis) -> weights
        C->>C: normalizer eta, free-energy stats
        C->>S: updateDistributionParamsFromDevice(weights, eta)
        S->>G: weightedReductionKernel -> new mean
        C->>C: copy optimal control sequence to host
    end
    C->>C: smooth, forward-simulate state trajectory, enforce constraints
    C->>G: copy sampled / top-N controls (visualisation)
    C-->>U: control sequence available via getControlSeq()
```

The exact steps differ per controller (e.g. Tube-MPPI and RMPPI run two importance samplers and choose a nominal
state); see [controllers](controllers/README.md).

### Kernel choice

The rollout can run as **one fused kernel** (`rolloutKernel`: dynamics+cost in the same loop, trajectories stay in
shared memory) or as **two split kernels** (`rolloutDynamicsKernel` writes outputs $y_t$ to global memory, then
`rolloutCostKernel` evaluates costs with coalesced loads). `VanillaMPPIController::chooseAppropriateKernel()` checks the
shared-memory footprint against `sharedMemPerBlock` and, if both fit, times each `getNumKernelEvaluations()` times
and selects the faster; the choice is stored as `kernelType` (`USE_SINGLE_KERNEL`/`USE_SPLIT_KERNELS`). Block shapes
come from `dynamics_rollout_dim_`, `cost_rollout_dim_` and `visualize_dim_` in the controller params.

```mermaid
flowchart TD
    subgraph Single["Fused: rolloutKernel"]
        direction TB
        s1["load x0, u"] --> s2["for t: readControlSample -> enforceConstraints -> step -> cost + likelihood"]
        s2 --> s3["reduce over blockDim.y, terminal cost"]
    end
    subgraph Split["Split"]
        direction TB
        d1["rolloutDynamicsKernel<br/>for t: sample, constrain, step"] --> d2["y_d in global memory"]
        d2 --> d3["rolloutCostKernel<br/>cost over time in parallel"]
    end
```

Thread layout (verified in `mppi_common.cu`): in the fused kernel `threadIdx.x` indexes the sample in a block,
`threadIdx.y` splits the *state/control dimension* work of one sample across threads (via
`mppi::p1::getParallel1DIndex`), and `threadIdx.z` indexes the sampling distribution (used by RMPPI / multi-distribution
samplers). In the cost kernel `blockIdx.x` is the sample and `threadIdx.x` strides over time. Details:
[core/mppi_common.md](core/mppi_common.md).

## 5. Memory and streams

- `initial_state_d_`, `trajectory_costs_d_`, `output_d_` (split kernel outputs, size
  $K\times T\times$ `OUTPUT_DIM`) are allocated once by the controller (`allocateCUDAMemoryHelper`).
- Controller `stream_` runs the optimisation; a second `vis_stream_` is created for sampled-trajectory visualisation so
  that `calculateSampledStateTrajectories()` can overlap with the next optimisation.
- Random numbers come from a cuRAND generator (`gen_`, seeded with `ControllerParams::seed_`) owned by the controller
  and passed to `sampler->generateSamples()`.
- All component `stream_`s are set to the controller's via `setCUDAStream`.

## 6. Real-time wrappers

`BasePlant<CONTROLLER_T>` (`include/mppi/core/base_plant.hpp`) wraps a controller in a real-time loop
(`runControlLoop`) that:

1. reads the latest state estimate (`updateState(state, time)`);
2. calls `computeControl`, then `slideControlSequence`;
3. publishes the control (`pubControl`, pure virtual) and diagnostics (`pubNominalState`, `pubFreeEnergyStatistics`);
4. applies parameter updates for dynamics/cost/controller/sampler asynchronously through mutex-guarded setters
   (`setDynamicsParams`, …, `updateParameters`).

`BufferedPlant` adds a time-indexed buffer (`buffer.hpp`) for state estimates, so the plant can interpolate or
extrapolate to the optimisation start time. See [core](core/README.md).

## 7. Feedback

`FB_T` provides $u_\text{fb}=K_t(x-x_\text{nom})$ on both host (`FeedbackController::k_`) and device
(`GPUFeedbackController::k`). `RobustMPPIController` evaluates the feedback inside its rollout kernels
(`rmppi::launchRMPPIRolloutKernel`, which takes the `FEEDBACK_GPU` type and uses a `theta_fb` shared-memory region).
`TubeMPPIController` and `VanillaMPPIController` use the ordinary rollout kernels; Tube-MPPI calls the feedback
controller on the host (`initTrackingController`, then feedback gains for tracking the nominal trajectory), and the
user applies it via `getFeedbackControl`/`getCurrentControl`. Every controller template still requires an `FB_T`
argument. See [feedback_controllers](feedback_controllers/README.md).

## 8. Repository layout

```
include/mppi/
  controllers/            VanillaMPPI, ColoredMPPI, Tube-MPPI, R-MPPI, Primitives, Controller base
  core/                   CUDA kernels, plant wrappers, buffers
  dynamics/               Dynamics base + models
  cost_functions/         Cost base + costs
  sampling_distributions/ Gaussian, colored, smooth-MPPI, NLN, piecewise-linear
  feedback_controllers/   Feedback base, DDP, CCM
  ddp/                    standalone iLQR/DDP + box-QP solver
  shaping_functions/      cost-to-weight shaping (CEM)
  utils/                  math, CUDA utils, NN helpers, texture helpers, logging
  instantiations/         headers that pull in pre-compiled controllers
src/controllers/          explicit instantiations (cartpole, quadrotor, autorally, double_integrator)
examples/                 runnable examples
tests/                    gtest suite
scripts/                  python tooling
resources/                .npz network weights and maps
```

See [project](project/README.md) for build system, examples, scripts and tests.
