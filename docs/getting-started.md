# Getting Started

**Source:** `README.md`, `CMakeLists.txt`, `cmake/Config.cmake.in`, `cmake/MPPIGenericToolsConfig.cmake`,
`examples/cartpole_example.cu`, `include/mppi/instantiations/`. Build-system details are in
[project/build_system.md](project/build_system.md).

## 1. Requirements

| Requirement | Notes |
|---|---|
| NVIDIA GPU + CUDA | CUDA 10+; 11.7+ recommended. CUDA barriers (`<cuda/barrier>`) need CUDA > 11.0 and a GPU of the 20-series or newer |
| C++ compiler | GCC/G++ |
| [Eigen3](https://eigen.tuxfamily.org) | required (`find_package(Eigen3 REQUIRED)`) |
| CMake | 3.8+ in the project file (3.10+ per the README) |
| git + git-lfs | the `.npz` resources under `resources/` are stored with LFS |
| cnpy | vendored as a git submodule (`submodules/cnpy`) |
| yaml-cpp, python3-pil | only for tests/examples (`MPPI_BUILD_TESTS` / `MPPI_BUILD_EXAMPLES`) |

```bash
sudo apt-get install libeigen3-dev git git-lfs cmake gcc
git lfs install
git clone https://github.com/ACDSLab/MPPI-Generic.git
cd MPPI-Generic
git submodule update --init --recursive
```

## 2. Build

The library itself is an `INTERFACE` CMake target (`mppi_header_only_lib`, alias `MPPI::MPPI`): nothing is compiled
until a target includes it. Useful options (all `option()`/cache variables in the root `CMakeLists.txt`):

| Option | Default | Effect |
|---|---|---|
| `MPPI_BUILD_TESTS` | `OFF` | build the gtest suite under `tests/` |
| `MPPI_BUILD_EXAMPLES` | `OFF` | build `examples/*.cu` |
| `MPPI_USE_CCACHE` | `ON` | use ccache when available (the logic in `MPPIGenericToolsConfig.cmake` looks inverted, see [known_issues](known_issues.md)) |
| `MPPI_USE_CUDA_BARRIERS` | `ON` | define `CMAKE_USE_CUDA_BARRIERS` (turn **off** for pre-Turing GPUs) |
| `MPPI_USE_CUDA_BARRIERS_DYN` / `_ROLLOUT` / `_COST` | `ON` / `ON` / `OFF` | per-kernel-family barrier switches (only effective if the master switch is on) |
| `MPPI_EXPORT_PACKAGE` | `OFF` | register the build tree in the CMake user package registry |
| `MPPI_CUDA_ARCH_LIST` | empty | CUDA architectures to build for; empty = automatic/native |

```bash
mkdir build && cd build
cmake -DMPPI_BUILD_EXAMPLES=ON -DMPPI_BUILD_TESTS=ON ..
make -j
make test        # runs the gtest suite
./examples/cartpole_example
```

## 3. Use it from another CMake project

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_robot LANGUAGES CXX CUDA)

find_package(MPPI-Generic REQUIRED)

add_executable(my_controller main.cu)
target_link_libraries(my_controller PRIVATE MPPI::MPPI)
```

`Config.cmake.in` defines `MPPI_LIBRARIES` (`MPPI::MPPI`) and `MPPI_INCLUDE_DIRS`, and finds `cnpy` and `Eigen3` for you.
Controller code includes `.cuh` headers that in turn `#include` the `.cu` implementation (guarded by `#if __CUDACC__`),
so the translation unit that instantiates a controller **must be compiled by `nvcc`** (a `.cu` file).

## 4. Minimal controller

The pre-instantiated headers under `include/mppi/instantiations/` pull in everything needed for a given system
(and `src/controllers/**` contains the explicit instantiations that are linked in; see
[project/instantiations.md](project/instantiations.md)). The cart-pole example (`examples/cartpole_example.cu`) is the
shortest complete program:

```cpp
#include <mppi/instantiations/cartpole_mppi/cartpole_mppi.cuh>

using SAMPLER_T = mppi::sampling_distributions::GaussianDistribution<CartpoleDynamics::DYN_PARAMS_T>;

int main()
{
  // 1. Components
  auto model = new CartpoleDynamics(1.0, 1.0, 1.0);          // m_cart, m_pole, l
  auto cost  = new CartpoleQuadraticCost;
  model->control_rngs_->x = -5;                              // control limits
  model->control_rngs_->y = 5;

  CartpoleQuadraticCostParams cost_params;                   // tune the cost
  cost_params.cart_position_coeff = 50;
  cost_params.pole_angle_coeff = 200;
  cost_params.desired_terminal_state[0] = 20;
  cost_params.desired_terminal_state[2] = M_PI;
  cost->setParams(cost_params);

  auto sampler_params = SAMPLER_T::SAMPLING_PARAMS_T();      // exploration noise
  for (int i = 0; i < CartpoleDynamics::CONTROL_DIM; i++) sampler_params.std_dev[i] = 5.0;
  auto sampler = new SAMPLER_T(sampler_params);

  const float dt = 0.02f, lambda = 0.25f, alpha = 0.0f;
  const int max_iter = 1, num_timesteps = 100;
  auto fb = new DDPFeedback<CartpoleDynamics, num_timesteps>(model, dt);

  // 2. Controller: 100-step horizon, 2048 rollouts
  auto controller = new VanillaMPPIController<CartpoleDynamics, CartpoleQuadraticCost,
      DDPFeedback<CartpoleDynamics, num_timesteps>, num_timesteps, 2048>(
      model, cost, fb, sampler, dt, max_iter, lambda, alpha);

  // 3. GPU block shapes
  auto params = controller->getParams();
  params.dynamics_rollout_dim_ = dim3(64, 4, 1);
  params.cost_rollout_dim_ = dim3(64, 4, 1);
  controller->setParams(params);

  // 4. Control loop
  CartpoleDynamics::state_array x = model->getZeroState(), x_next = model->getZeroState(), xdot = model->getZeroState();
  CartpoleDynamics::output_array y = CartpoleDynamics::output_array::Zero();
  for (int t = 0; t < 5000; ++t)
  {
    controller->computeControl(x, 1);                                   // optimise
    CartpoleDynamics::control_array u = controller->getControlSeq().col(0);
    model->enforceConstraints(x, u);
    model->step(x, x_next, xdot, u, y, t, dt);                           // "real" system (here: the model)
    x = x_next;
    controller->slideControlSequence(1);                                // receding horizon shift
  }
  delete controller; delete cost; delete model; delete fb; delete sampler;   // controller frees GPU copies
}
```

Points to note:

- **Ownership/lifetime.** The controller stores raw pointers to the model/cost/sampler/feedback objects and calls
  `freeCudaMem()` on all of them in its destructor; delete the controller *before* (or at least not after) the pieces, and
  never reuse a component in two controllers without care.
- **`lambda` and `alpha`.** $\lambda$ is the MPPI temperature and $\alpha$ the control-cost mixing weight; see
  [theory](theory.md). Costs are horizon-averaged, so $\lambda$ is on the scale of the *average* per-step cost.
- **Block shapes.** `dynamics_rollout_dim_` / `cost_rollout_dim_` are `dim3(samples_per_block, threads_per_sample, num_distributions)`
  (see [core/mppi_common.md](core/mppi_common.md) for the exact meaning and shared-memory limits); the controller
  chooses fused vs. split kernels automatically.
- **Outputs.** `getControlSeq()` (`control_trajectory`, `CONTROL_DIM × MAX_TIMESTEPS`), `getTargetStateSeq()`,
  `getBaselineCost()`, `getFreeEnergyStatistics()`, sampled trajectories via `calculateSampledStateTrajectories()`.

```mermaid
flowchart LR
    A["construct dynamics, cost,<br/>sampler, feedback"] --> B["construct controller<br/>(allocates GPU memory,<br/>benchmarks kernels)"]
    B --> C["setParams (block dims, ...)"]
    C --> D["computeControl(x, stride)"]
    D --> E["apply u_0 (+ optional feedback)"]
    E --> F["slideControlSequence"]
    F --> D
```

## 5. Where to go next

- Implementing a new system: follow the [custom dynamics and cost tutorial](tutorial_custom_system.md), then see [dynamics_base.md](dynamics/dynamics_base.md) → [cost_base.md](cost_functions/cost_base.md).
- Choosing a controller/sampler: [controllers](controllers/README.md), [sampling distributions](sampling_distributions/README.md).
- Running at fixed rate with a robot middleware: [`BasePlant`](core/base_plant.md).
- Understanding performance and kernel layout: [core](core/README.md), [architecture](architecture.md).
