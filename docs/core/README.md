# Core: rollout kernels and real-time plant

The `include/mppi/core/` folder contains the CUDA kernels that evaluate the MPPI sampled rollouts (`mppi_common.*`, `rmppi_kernels.*`) and the host-side "plant" classes that wrap a controller in a real-time loop (`base_plant.hpp`, `buffered_plant.hpp`, `buffer.hpp`). Controllers (see [`../controllers/README.md`](../controllers/README.md)) call the launchers from this folder every optimisation iteration; plants call the controllers.

**Source:** `include/mppi/core/mppi_common.cuh`, `include/mppi/core/mppi_common.cu`, `include/mppi/core/rmppi_kernels.cuh`, `include/mppi/core/rmppi_kernels.cu`, `include/mppi/core/base_plant.hpp`, `include/mppi/core/buffered_plant.hpp`, `include/mppi/core/buffer.hpp`

## Pages

| Page | Contents |
|------|----------|
| [mppi_common.md](mppi_common.md) | Rollout / cost / visualize kernels, thread-block layout, shared-memory layout and calculators, cost reductions, exponential / Tsallis weight transforms, weighted reduction, free energy, CUDA barrier macros, launchers |
| [rmppi_kernels.md](rmppi_kernels.md) | Robust-MPPI kernels (`mppi::kernels::rmppi`): `initEval*` kernels for candidate nominal states, nominal+real feedback rollouts, split variants, `multiCostArrayReduction` |
| [base_plant.md](base_plant.md) | `BasePlant<CONTROLLER_T>`: control loop, timing, parameter hand-off, solution publishing |
| [buffered_plant.md](buffered_plant.md) | `BufferedPlant<CONTROLLER_T>`: plant that builds the state from asynchronous odometry/control/extra streams |
| [buffer.md](buffer.md) | `Buffer<DYN_T>` and `BufferMessage<T>`: time-sorted sensor buffers with interpolation |

## How the pieces fit

```mermaid
flowchart LR
    subgraph Host
        P["BasePlant::runControlIteration"] --> C["Controller::computeControl"]
        C --> L["launchRolloutKernel / launchSplitRolloutKernel<br/>launchRMPPIRolloutKernel / launchSplitRMPPIRolloutKernel"]
        C --> N["launchNormExpKernel / launchTsallisKernel"]
        C --> H["computeBaselineCost, computeNormalizer, computeFreeEnergy (host)"]
    end
    subgraph Device
        L --> K1["rolloutKernel (single)"]
        L --> K2["rolloutDynamicsKernel + rolloutCostKernel (split)"]
        N --> K3["normExpKernel / TsallisKernel"]
        C --> K4["sampler: update from weights<br/>(or weightedReductionKernel)"]
    end
    BP["BufferedPlant / Buffer"] --> P
```

One MPPI iteration (as in `VanillaMPPIController::computeControl`):

```mermaid
sequenceDiagram
    participant H as Host
    participant G as GPU stream
    H->>G: copy initial state x0
    H->>G: sampler.generateSamples
    H->>G: rollout kernel(s) -> trajectory_costs_d (S_k)
    G-->>H: copy S_k to host
    H->>H: baseline = min S_k
    H->>G: normExpKernel: S_k -> exp(-(S_k - baseline)/lambda)
    G-->>H: copy weights to host
    H->>H: normalizer = sum weights, free energy statistics
    H->>G: sampler.updateDistributionParamsFromDevice(weights, normalizer)
    G-->>H: optimal control sequence
```

## Conventions shared by all kernels

* Namespaces: `mppi::kernels` (`mppi_common`), `mppi::kernels::rmppi` (`rmppi_kernels`). Plants are in the global namespace.
* Thread block is 3D: `x` = sample (rollout) within the block, `y` = threads that cooperate on one sample (parallelise state/control element loops and the final reduction), `z` = parallel "systems"/distributions (1 for vanilla MPPI; 2+ for RMPPI nominal/real systems, or several sampling distributions). See [mppi_common.md](mppi_common.md#thread-block-layout).
* Dynamic shared memory holds all per-thread states, controls, outputs, costs, and the `theta` blocks of dynamics / cost / sampler / feedback (`getGrdSharedSizeBytes()` once per block, `getBlkSharedSizeBytes()` once per `x*z` sample slot). Host-side `calc*SharedMemSize` helpers compute the exact size.
* Rollout outputs `y` (dimension `OUTPUT_DIM`) are what costs consume; states `x` are only used inside the dynamics.
