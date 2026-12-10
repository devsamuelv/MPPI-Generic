# Dynamics

Every system model in MPPI-Generic derives from the CRTP base `MPPI_internal::Dynamics<CLASS_T, PARAMS_T>`. A dynamics class provides a host (Eigen) implementation and a device (raw `float*`, executed inside the rollout kernel) implementation of the same equations, plus a copy of itself in GPU memory.

**Source:** `include/mppi/dynamics/` (this index); see each page for exact files.

## Pages

| Page | Model | State / Control / Output dims |
|---|---|---|
| [dynamics_base.md](dynamics_base.md) | `Dynamics`, `DynamicsParams`, index macros, how to write a new model | – |
| [cartpole.md](cartpole.md) | `CartpoleDynamics` | 4 / 1 / 4 |
| [double_integrator.md](double_integrator.md) | `DoubleIntegratorDynamics` | 4 / 2 / 4 |
| [dubins.md](dubins.md) | `DubinsDynamics` | 3 / 2 / 3 |
| [linear.md](linear.md) | `LinearDynamics<S,C>` / `LinearDynamicsImpl` | S / C / S |
| [quadrotor.md](quadrotor.md) | `QuadrotorDynamics` | 13 / 4 / 13 |
| [autorally_nn_model.md](autorally_nn_model.md) | `NeuralNetModel<S,C,K>` (AutoRally FNN) | 7 / 2 / 8 |
| [racer_dubins.md](racer_dubins.md) | racer Dubins family (elevation, LSTM variants) | see page |
| [racer_suspension.md](racer_suspension.md) | `RacerSuspension` | see page |
| [bicycle_slip_parametric.md](bicycle_slip_parametric.md) | parametric bicycle model with slip | see page |

## Class hierarchy

```mermaid
classDiagram
  class Managed {
    +stream_
    +GPUMemStatus_
    +SHARED_MEM_REQUEST_GRD_BYTES
    +SHARED_MEM_REQUEST_BLK_BYTES
    +bindToStream()
  }
  class Dynamics~CLASS_T, PARAMS_T~ {
    +STATE_DIM
    +CONTROL_DIM
    +OUTPUT_DIM
    +control_rngs_
    +zero_control_
    +model_d_
    +GPUSetup()
    +step()
    +computeStateDeriv()
    +computeDynamics()
    +updateState()
    +enforceConstraints()
    +stateFromMap()*
  }
  Managed <|-- Dynamics
  Dynamics <|-- CartpoleDynamics
  Dynamics <|-- DoubleIntegratorDynamics
  Dynamics <|-- DubinsDynamics
  Dynamics <|-- LinearDynamicsImpl
  LinearDynamicsImpl <|-- LinearDynamics
  Dynamics <|-- QuadrotorDynamics
  Dynamics <|-- NeuralNetModel
  Dynamics <|-- RacerDubinsImpl
  Dynamics <|-- RacerSuspension
  Dynamics <|-- BicycleSlipParametric
```

(The racer / bicycle classes are documented in their own pages; names above are for orientation.)

## How a step is invoked in the rollout kernel

`mppi::kernels::rolloutKernel` (`include/mppi/core/mppi_common.cu`) calls the device interface of the dynamics once per time step, per sample (`threadIdx.x` = sample, `threadIdx.y` = parallel lanes inside one sample).

```mermaid
flowchart TD
  A["loadGlobalToShared: x, u"] --> B["dynamics->initializeDynamics(x, u, y, theta_s, 0, dt)"]
  B --> C{"t < num_timesteps"}
  C -->|yes| D["sampling->readControlSample(...) into u"]
  D --> E["syncthreads"]
  E --> F["dynamics->enforceConstraints(x, u)"]
  F --> G["syncthreads"]
  G --> H["sampling->writeControlSample(...)"]
  H --> I["dynamics->step(x, x_next, xdot, u, y, theta_s, t, dt)"]
  I --> I1["computeStateDeriv: computeKinematics (ty==0) then computeDynamics"]
  I1 --> I2["syncthreads, updateState"]
  I2 --> I3["syncthreads, stateToOutput(x_next, y)"]
  I3 --> J["syncthreads"]
  J --> K["costs->computeRunningCost(y, u, t, ...)"]
  K --> L["swap x and x_next"]
  L --> C
  C -->|no| M["terminal cost, write trajectory cost"]
```

The cost function sees the **output** `y`, not the state `x`. See [dynamics_base.md](dynamics_base.md) for the shared-memory contract and [../architecture.md](../architecture.md) for the overall design.

## Related

- Neural-network helpers (`FNNHelper`, LSTM helpers): [../nn_and_textures/README.md](../nn_and_textures/README.md)
- Feedback controllers using `computeGrad` Jacobians: [../feedback_controllers/README.md](../feedback_controllers/README.md)
- Cost functions consuming the output vector: [../cost_functions/README.md](../cost_functions/README.md)
