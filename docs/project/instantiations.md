# Pre-instantiated Controllers (`src/` and `include/mppi/instantiations/`)

MPPI-Generic is header-only and heavily templated; compiling a full controller (kernels, Eigen, DDP) in every translation unit is slow. The `src/controllers/*` directories hold small `.cu` files containing **explicit template instantiations** (`template class X<...>;`) built into shared libraries. Translation units that include the matching header from `include/mppi/instantiations/` can link against those libraries. The headers themselves are pure include bundles (plus a few typedefs for autorally).

**Source:** `src/CMakeLists.txt`, `src/controllers/CMakeLists.txt`, `src/controllers/{cartpole,double_integrator,quadrotor,autorally}/{CMakeLists.txt,*.cu}`, `include/mppi/instantiations/{cartpole_mppi,double_integrator_mppi,quadrotor_mppi,autorally_mppi}/*.cuh`

## Why

- **Compile time / link time**: explicit instantiation compiles a specific controller once into a `.so`; tests and projects that link it reuse that code instead of re-instantiating. [INFERENCE: the repo contains no comment stating this motive, but it is the standard purpose of explicit instantiation; note the headers still contain the full template definitions, so any includer that is not covered by an instantiation will still instantiate implicitly.]
- **Convenient include bundles**: e.g. `#include <mppi/instantiations/cartpole_mppi/cartpole_mppi.cuh>` pulls in `MPPI/mppi_controller.cuh`, the cartpole cost, dynamics and `DDP/ddp.cuh` in one line (this is what the cartpole example and many tests do).

## Build wiring

`src/CMakeLists.txt` is just `add_subdirectory(controllers)`; `src/controllers/CMakeLists.txt` adds the four subdirectories. It is only added when `MPPI_BUILD_TESTS` or `MPPI_BUILD_EXAMPLES` is ON (see [build_system.md](build_system.md)). Each subdirectory defines one `SHARED` library:

| Library target | Source | Links |
|---|---|---|
| `cartpole_mppi` | `src/controllers/cartpole/cartpole_mppi.cu` | `${YAML_CPP_LIBRARIES}`, `mppi_header_only_lib` |
| `double_integrator_mppi` | `src/controllers/double_integrator/double_integrator_mppi.cu` | same |
| `quadrotor_mppi` | `src/controllers/quadrotor/quadrotor_mppi.cu` | same |
| `autorally_mppi` | `src/controllers/autorally/autorally_mppi.cu` | same |

Each is installed with `install(TARGETS ... EXPORT MPPI-Generic-targets, LIBRARY DESTINATION lib/${CMAKE_PROJECT_NAME})`. The `LIB_MAJOR/MINOR/RELEASE` / `_soversion` variables are set but never applied to the target (no `SOVERSION` property). `${YAML_CPP_LIBRARIES}` comes from `find_package(yaml-cpp)`, which the root file only performs when tests or examples are built.

The tests link them directly: `tests/feedback_controllers/CMakeLists.txt` links `cartpole_mppi`, `tests/misc/CMakeLists.txt` links `double_integrator_mppi`. Examples link only `mppi_header_only_lib`.

## What is instantiated

Notation: `VanillaMPPIController<DYN, COST, FB, TIMESTEPS, ROLLOUTS, SAMPLER>`. `Gauss<DYN>` = `mppi::sampling_distributions::GaussianDistribution<DYN::DYN_PARAMS_T>`.

### Cartpole (`cartpole_mppi.cu`)

Local constant `NUMBER_TIMESTEPS = 100`; `SAMPLER_T` macro = `Gauss<CartpoleDynamics>` (undefined at end of file).

| Instantiated class | Args |
|---|---|
| `DDPFeedback` | `<CartpoleDynamics, 150>`, `<CartpoleDynamics, 100>` |
| `GaussianDistribution` / `GaussianDistributionImpl<SAMPLER_T, GaussianParams, DYN_PARAMS_T>` / `SamplingDistribution<SAMPLER_T, GaussianParams, DYN_PARAMS_T>` | for `CartpoleDynamics::DYN_PARAMS_T` |
| `Controller` (base) | `<CartpoleDynamics, CartpoleQuadraticCost, DDPFeedback<.,100>, SAMPLER_T, 100, 2048>`, `..., 100, 256>`, `<..., DDPFeedback<.,150>, SAMPLER_T, 150, 512>` |
| `VanillaMPPIController` | `<CartpoleDynamics, CartpoleQuadraticCost, DDPFeedback<CartpoleDynamics,100>, 100, 2048>`, `..., 100, 256>`, `<..., DDPFeedback<.,150>, 150, 512>` (sampler = default template arg) |

The header `cartpole_mppi.cuh` includes `mppi_controller.cuh`, `cartpole_quadratic_cost.cuh`, `cartpole_dynamics.cuh`, `ddp.cuh` (Tube controller include commented out).

### Double integrator (`double_integrator_mppi.cu`)

`Sampler = Gauss<DoubleIntegratorDynamics>`, cost `DoubleIntegratorCircleCost`.

| Class | Args (timesteps, rollouts) |
|---|---|
| `VanillaMPPIController` | `(100, 512)`, `(50, 1024)` with `DDPFeedback<DYN, timesteps>` |
| `TubeMPPIController` | `(100, 512)`, `(50, 1024)`, `(100, 1024)` |

Header `double_integrator_mppi.cuh` bundles MPPI, Tube-MPPI, R-MPPI controllers, `DoubleIntegratorCircleCost`, `DoubleIntegratorRobustCost`, `DoubleIntegratorDynamics`, `DDPFeedback`. (No RMPPI instantiation exists in the `.cu`, although the header includes it.)

### Quadrotor (`quadrotor_mppi.cu`)

`VanillaMPPIController<QuadrotorDynamics, {QuadrotorQuadraticCost | QuadrotorMapCost}, DDPFeedback<QuadrotorDynamics,100>, 100, 512, Gauss<QuadrotorDynamics>>`. Header bundles MPPI controller, `quadrotor_map_cost.cuh`, `quadrotor_quadratic_cost.cuh`, `quadrotor_dynamics.cuh`, `ddp.cuh`.

### Autorally (`autorally_mppi.cu`)

Instantiates `VanillaMPPIController<DynamicsModel, CostFunctionClass, FEEDBACK_T, NUM_TIMESTEPS, MPPI_NUM_ROLLOUTS__, Sampler>`. The **header defines** the configuration (not just includes):

| Identifier | Value |
|---|---|
| `MPPI_NUM_ROLLOUTS__` | `1920` |
| `BLOCKSIZE_X` / `BLOCKSIZE_Y` | `8` / `16` |
| `NUM_TIMESTEPS` | `150` |
| `DynamicsModel` | `NeuralNetModel<7, 2, 3>` (`dynamics/autorally/ar_nn_model.cuh`) |
| `CostFunctionClass` | `ARStandardCost` |
| `FEEDBACK_T` | `DDPFeedback<DynamicsModel, NUM_TIMESTEPS>` |
| `Sampler` | `GaussianDistribution<DynamicsModel::DYN_PARAMS_T>` |

These are global (non-namespaced) names; do not include this header together with others defining `NUM_TIMESTEPS` (the test mock header `tests/include/mppi_test/mock_classes/mock_classes.h` also defines a global `NUM_TIMESTEPS`). A commented-out block shows an alternative basis-function model configuration. The comment at the top of `autorally_mppi.cu`, and in `double_integrator_mppi.cu`, is copy-pasted from the cartpole file and mentions "cart pole".

## Using the libraries

```cmake
add_executable(my_app my_app.cu)
target_link_libraries(my_app PRIVATE cartpole_mppi)   # in-tree build; brings MPPI::MPPI transitively
```

```cpp
#include <mppi/instantiations/cartpole_mppi/cartpole_mppi.cuh>
using Ctrl = VanillaMPPIController<CartpoleDynamics, CartpoleQuadraticCost,
                                   DDPFeedback<CartpoleDynamics, 100>, 100, 2048>;  // matches an instantiation
```

Only the exact template argument combinations above are precompiled. To add one, append a `template class ...;` line to the relevant `.cu` (or create a new directory with a `CMakeLists.txt` modelled on the others and add it to `src/controllers/CMakeLists.txt`).

```mermaid
flowchart TD
  subgraph header["include/mppi/instantiations/X/X.cuh"]
    I["#includes: controller, cost, dynamics, ddp"]
  end
  subgraph lib["src/controllers/X/X.cu"]
    E["template class VanillaMPPIController of chosen args"]
  end
  header --> lib
  lib --> SO["libX_mppi.so"]
  SO --> T["tests / user code"]
  header --> T
```
