# MPPI-Generic Documentation

MPPI-Generic is a header-only C++/CUDA library for Model Predictive Path Integral (MPPI) control and its variants
(Tube-MPPI, Robust MPPI, colored-noise MPPI, …). A controller is assembled at compile time from a **dynamics model**, a
**cost function**, a **sampling distribution** and a **feedback controller**, and runs thousands of rollouts in
parallel on an NVIDIA GPU. This folder documents every part of the code base.

Conventions: math is LaTeX (`$…$`, `$$…$$`), flow charts and diagrams are Mermaid; each page lists the exact source
files it documents under **Source:**.

## Start here

| Page | Contents |
|---|---|
| [getting-started.md](getting-started.md) | requirements, build options, using the library from CMake, a complete minimal controller |
| [tutorial_custom_system.md](tutorial_custom_system.md) | step-by-step: write your own dynamics and cost, then run a controller |
| [tutorial_tuning.md](tutorial_tuning.md) | tuning the temperature, noise std-dev and number of rollouts, with diagnostics |
| [tutorial_choosing_controller.md](tutorial_choosing_controller.md) | choosing between Vanilla, Colored, Tube and RMPPI, and what each requires of you |
| [tutorial_real_time_plant.md](tutorial_real_time_plant.md) | running a controller in real time with `BasePlant`: threads, timing, simulated robot, real-robot mapping |
| [tutorial_debugging_visualization.md](tutorial_debugging_visualization.md) | diagnosing a controller: scalar diagnostics, CPU replay, plotting sampled trajectories |
| [glossary.md](glossary.md) | plain-language definitions of MPPI, control and CUDA terms |
| [theory.md](theory.md) | MPPI derivation (free energy, importance sampling), the exact formulas the code evaluates, Tsallis weights, smoothing |
| [architecture.md](architecture.md) | component model, host/device duality, class hierarchy, one `computeControl()` call, kernel choice, streams |
| [known_issues.md](known_issues.md) | bugs, stale code and sharp edges found while documenting (verify before relying) |

## Reference by component

```mermaid
flowchart TD
    subgraph User components
        D["dynamics/"]
        C["cost_functions/"]
        S["sampling_distributions/"]
        F["feedback_controllers/"]
    end
    CT["controllers/"]
    K["core/<br/>kernels, plants"]
    U["utils/"]
    N["nn_and_textures/"]
    P["project/<br/>build, examples, tests"]
    D --> CT
    C --> CT
    S --> CT
    F --> CT
    CT --> K
    K --> U
    D --> N
    C --> N
    P -.-> CT
```

| Folder | Source | What is documented |
|---|---|---|
| [controllers/](controllers/README.md) | `include/mppi/controllers/` | `Controller` base, `VanillaMPPIController`, `ColoredMPPIController`, `TubeMPPIController`, `RobustMPPIController`, legacy `PrimitivesController`; guidance on choosing one |
| [core/](core/README.md) | `include/mppi/core/` | CUDA kernels (`mppi_common`, `rmppi_kernels`), shared-memory layouts, `BasePlant`, `BufferedPlant`, `Buffer` |
| [dynamics/](dynamics/README.md) | `include/mppi/dynamics/` | `Dynamics` base + how to write one; cart-pole, double integrator, Dubins, linear, quadrotor, AutoRally NN, racer Dubins family, racer suspension, parametric bicycle-slip |
| [cost_functions/](cost_functions/README.md) | `include/mppi/cost_functions/`, `shaping_functions/`, `utils/risk_utils.*` | `Cost` base + how to write one; quadratic, cart-pole, AutoRally, quadrotor, double-integrator costs; shaping functions; risk measures |
| [sampling_distributions/](sampling_distributions/README.md) | `include/mppi/sampling_distributions/` | base interface, Gaussian, colored noise, smooth-MPPI, NLN, piecewise-linear noise |
| [feedback_controllers/](feedback_controllers/README.md) | `include/mppi/feedback_controllers/`, `include/mppi/ddp/` | feedback base + how to write one, DDP feedback, CCM, the iLQR/DDP and box-QP solver library |
| [utils/](utils/README.md) | `include/mppi/utils/` (general) | math/quaternion helpers, CUDA vector math, parallel-thread utilities, GEMM, `Managed`, error checking, logger, angles, numerical integration |
| [nn_and_textures/](nn_and_textures/README.md) | `include/mppi/utils/nn_helpers/`, `texture_helpers/`, `activation_functions.cuh` | feed-forward / LSTM / LSTM-LSTM network helpers, 2-D and 3-D CUDA texture map helpers |
| [project/](project/README.md) | `src/`, `examples/`, `scripts/`, `cmake/`, `tests/`, `resources/`, root `CMakeLists.txt` | pre-instantiated controllers, examples walk-through, Python scripts, build system, test suite |

## Typical reading paths

- **I want to run MPPI on my own system.** [getting-started](getting-started.md) → [tutorial](tutorial_custom_system.md) → [tuning](tutorial_tuning.md) → [choosing a controller](tutorial_choosing_controller.md) →
  [dynamics_base](dynamics/dynamics_base.md) ("How to write a new dynamics class") →
  [cost_base](cost_functions/cost_base.md) → [sampling distributions](sampling_distributions/README.md) →
  [controllers](controllers/README.md).
- **I want to understand the algorithm and its GPU implementation.** [theory](theory.md) →
  [architecture](architecture.md) → [core/mppi_common](core/mppi_common.md).
- **I want robust control with tracking feedback.** [feedback_controllers](feedback_controllers/README.md) →
  [tube_mppi_controller](controllers/tube_mppi_controller.md) / [robust_mppi_controller](controllers/robust_mppi_controller.md).
- **I want to run on a robot in real time.** [real-time tutorial](tutorial_real_time_plant.md), [base_plant](core/base_plant.md), [buffered_plant](core/buffered_plant.md).
- **Something misbehaves and I need to see why.** [debugging and visualisation tutorial](tutorial_debugging_visualization.md), [tuning](tutorial_tuning.md), [known issues](known_issues.md).
- **I want to learn from examples and tests.** [project/examples](project/examples.md), [project/testing](project/testing.md).

## Citation

If you use the library for research, cite
B. Vlahov, J. Gibson, M. Gandhi, E. A. Theodorou, *MPPI-Generic: A CUDA Library for Stochastic Trajectory Optimization*,
[arXiv:2409.07563](https://arxiv.org/abs/2409.07563).

The older `doc/feedback.md` (singular folder) is superseded by
[feedback_controllers/feedback_base.md](feedback_controllers/feedback_base.md).
