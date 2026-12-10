# Test Suite

GoogleTest/GoogleMock based tests, one executable per `.cu` file (mostly), compiled with `nvcc`. Most tests are *GPU-vs-CPU* comparisons: a kernel harness launches a device function on random inputs, and the result is compared to the host implementation. A GPU is required to run them.

**Source:** `tests/CMakeLists.txt`, `tests/test_main.cpp`, `tests/*/CMakeLists.txt`, `tests/*/*.cu`, `tests/misc/di_dynamics_kernel_tests.cuh`, `tests/include/**`, `tests/templated_headers/*.h.in`, `scripts/autorally/test/*.py`

## Building and running

```bash
cmake -DMPPI_BUILD_TESTS=ON ..
make -j                    # builds all test executables
ctest --output-on-failure  # or: ctest -R VanillaMPPI
./tests/dynamics/cartpole_dynamics_tests --gtest_filter='*Step*'   # a single executable
```

- Tests are only configured when `MPPI_BUILD_TESTS=ON` and `CMAKE_TOOLCHAIN_FILE` is *not* defined. GoogleTest `release-1.12.1` is fetched at configure time via `ExternalProject` (`cmake/Modules/CMakeLists.txt.gtest.in`) unless a `gtest_main` target already exists.
- `tests/test_main.cpp` is the shared `main` (`InitGoogleTest` + `RUN_ALL_TESTS`), compiled into every executable together with the test `.cu` and linked with `gtest gmock gtest_main` and `mppi_header_only_lib`.
- Test registration: `gtest_discover_tests` (queries the built executable) in `dynamics`, `feedback_controllers`, `mppi_core`, `sampling_distributions`, `shaping_functions`, `nn_helpers`, `texture_helpers`; `gtest_add_tests` (parses the source) in `controllers`, `cost_functions`, `math_utils`, `integration`, `misc`.
- Working directory matters: tests in `controllers/` write `.npy` trajectories (`cnpy::npy_save`) to the process working directory (e.g. `vanilla_nominal.npy`, `tube_large_actual.npy`, `robust_sc_large_actual.npy`); `scripts/double_integrator/plot_DI_test_trajectories*.py` read them from `<build>/tests/controllers/`.
- `tests/include` is added globally (`include_directories(include)`), so test headers are included as `<mppi_test/...>` and `<kernel_tests/...>`; `<build>/include` is also added for generated headers.

### Configure-time generation

`tests/CMakeLists.txt`:

1. Runs `scripts/autorally/test/generateTestNetwork.py -o <build>` → `neuralNetLoadTest.npz`, `neuralNetComputeTest.npz`.
2. Runs `scripts/autorally/test/generateTestMaps.py -o <build>/` → `track_map.npz`, `track_map_standard.npz`, `track_map_robust.npz` (see [scripts.md](scripts.md)).
3. For every `tests/templated_headers/*.h.in` runs `configure_file` to `<build>/include/<name>.h`, substituting `@TEST_MAP_FOLDER@`, `@TEST_NETWORK_FOLDER@` (both `${PROJECT_BINARY_DIR}`) and `@PROJECT_SOURCE_DIR@`. Note `get_filename_component(... NAME_WE)` is used so `autorally_test_map.h.in` → `autorally_test_map.h`.

| Generated header | Namespace constants (`mppi::tests::`) |
|---|---|
| `autorally_test_map.h` | `test_map_file`, `standard_test_map_file`, `robust_test_map_file` (generated maps in the build dir); `ccrf_map` → `resources/ccrf_track.npz` |
| `autorally_test_network.h` | `test_load_nn_file`, `test_compute_nn_file` (generated), `old_autorally_network_file` (`resources/autorally_nnet_09_12_2018.npz`), `autorally_lstm_network_file` (`lstm.npz`), `autorally_hidden_network_file`, `autorally_cell_network_file`, `autorally_output_network_file` (`hidden_init/cell_init/output.npz`) |
| `racer_test_networks.h` | `steering_lstm` (`lstm_lstm_steering_accel.npz`), `brake_delay_lstm` (missing file), `ackerman_lstm`, `ackerman_test`, `bicycle_slip_hybrid_test`, `bicycle_slip_hybrid_true`, `bicycle_slip_kinematic_test`, `bicycle_slip_kinematic_true`, `racer_dubins_elevation_uncertainty_test` |
| `test_networks.h` | `test_load_nn_file`, `test_lstm_lstm` (`lstm_lstm_test.npz`) |

Gotcha: all three network headers use the **same include guard** `TESTS_COST_FUNCTIONS_AUTORALLY_TEST_NETWORK_H_` (`autorally_test_network.h`, `racer_test_networks.h`, `test_networks.h`), so including more than one in the same translation unit silently drops the later ones. They also each define `test_load_nn_file`.

## Test directory map

| Directory | Component under test (library path) | Notes |
|---|---|---|
| `tests/dynamics/` | `include/mppi/dynamics/**` ([dynamics](../dynamics/README.md)): `dynamics_generic_tests.cu` (base `Dynamics` API via mocks), `cartpole_dynamics_tests`, `linear_dynamics_tests`, `dubins_dynamics_tests`, `quadrotor_dynamics_tests`, `ar_dynamics_nn_test` (AutoRally NN), `bicycle_slip_parametric_model_test`, `racer_dubins_*` (racer dubins, elevation, LSTM steering/uncertainty, suspension), `racer_suspension_model_test`, `angle_utils_test` | One executable per file; many use `dynamics_generic_kernel_tests` |
| `tests/cost_functions/` | `include/mppi/cost_functions/**` ([cost functions](../cost_functions/README.md)): `general_cost_test`, `general_quadratic_costs`, `cartpole_quadratic_cost_test`, `quadrotor_*_test`, `autorally_standard_cost_test`, `autorally_robust_cost_test` | AutoRally tests load generated maps |
| `tests/feedback_controllers/` | `include/mppi/feedback_controllers/**` ([feedback](../feedback_controllers/README.md)): `ddp_test` (target `ddp_tests`), `generic_feedback_controller_test` | Explicit targets linking `cartpole_mppi` |
| `tests/mppi_core/` | `include/mppi/core/**` ([core](../core/README.md)): kernels (`normexp_kernel_tests`, `rollout_kernel_tests`, `weightedreduction_kernel_tests`, `rmppi_kernel_tests`, `viz_kernels_test`), `base_plant_tester`, `buffered_plant_tester` (plants), `CCM_tests` | `CCM_tests.cu` is removed from the build with `list(REMOVE_ITEM ...)` |
| `tests/controllers/` | `include/mppi/controllers/**` ([controllers](../controllers/README.md)): `controller_generic_tests` (base `Controller` with mocks), `controller_kernel_testing` (typed over kernel-choice), `vanilla_mppi_test` (cartpole/quadrotor), `tube_mppi_test`, `rmppi_test` (double integrator) | Long-running; write `.npy` files |
| `tests/sampling_distributions/` | `include/mppi/sampling_distributions/**` ([samplers](../sampling_distributions/README.md)): `generic_sampling_distribution_tests`, `gaussian_noise_tests`, `colored_noise_tests` (includes cuFFT tests) | Typed tests over sampler classes |
| `tests/shaping_functions/` | `include/mppi/shaping_functions/**` ([cost functions & shaping](../cost_functions/README.md)): `shaping_function_test`, `cem_shaping_function_test` | Two explicit targets `shaping_function_tests`, `cem_shaping_function_tests` |
| `tests/math_utils/` | `include/mppi/utils/math_utils.h`, `cuda_math_utils.cuh` ([utils](../utils/README.md)) | `math_utils_test`, `cuda_math_utils_tests` |
| `tests/integration/` | `include/mppi/utils/numerical_integration.h` ([utils](../utils/README.md)) | `integrator_tests`; this directory forces `CMAKE_CXX_STANDARD 17` |
| `tests/nn_helpers/` | `include/mppi/utils/nn_helpers/**` ([nn and textures](../nn_and_textures/README.md)): `fnn_helper_test`, `lstm_helper_test`, `lstm_lstm_helper_test`, `activation_functions_tests` | Use `network_helper_kernel_test.cuh` |
| `tests/texture_helpers/` | `include/mppi/utils/texture_helpers/**` ([nn and textures](../nn_and_textures/README.md)): `texture_helper_test`, `two_d_texture_helper_test`, `three_d_texture_helper_test` | Use `texture_test_kernels.cuh` |
| `tests/misc/` | `miscellaneous_tests.cu`: model-size check (`CompareModelSize` on `DoubleIntegratorDynamics` via `di_dynamics_kernel_tests.cuh`), Eigen random vectors, control smoothing | Single target `miscellaneous_tests`, links `double_integrator_mppi` |
| `tests/templated_headers/` | Path-injection headers described above | Not tests |

## Executable naming

For globbed directories the executable name is the `.cu` file stem (`NAME_WE`), so two test files in different directories must not share a stem (executables share the build tree namespace).

## Helpers in `tests/include/`

Two trees, both added to the include path.

### `mppi_test/mock_classes/` – GoogleMock stand-ins

Used to test base classes without a real model.

| File | Defines | Notes |
|---|---|---|
| `mock_classes.h` | global `const int NUM_TIMESTEPS = 100;` and includes the four mocks below | Aggregator header |
| `mock_dynamics.h` | `mockDynamicsParams : DynamicsParams` (`int test = 2`, `bool copy_everything`, `float buffer[20]`, empty `updateBuffer`), `MockDynamics : MPPI_internal::Dynamics<MockDynamics, mockDynamicsParams>` | `MOCK_METHOD`s for `bindToStream`, `setParams`, `getParams`, `GPUSetup`, `paramsToDevice`, `computeDynamics`, `computeKinematics`, `computeStateDeriv`, both `updateState` overloads, `step`, `enforceConstraints`, `computeGrad`, `updateFromBuffer`, `stateFromMap`, `getControlRanges`, `freeCudaMem`; defines Eigen typedefs (`control_array`, `state_array`, `output_array`, `dfdx`, `dfdu`, `feedback_matrix`, `Jacobian`, `buffer_trajectory`) |
| `mock_costs.h` | `mockCostParams` (`int test = 1`), `MockCost : Cost<MockCost, mockCostParams, DynamicsParams>` | mocks `bindToStream`, `setParams`, `getParams`, `GPUSetup`, `freeCudaMem` |
| `mock_sampler.h` | `MockSamplingDistribution : SamplingDistribution<MockSamplingDistribution, SamplingParams, mockDynamicsParams>` | mocks `bindToStream`, `GPUSetup`, `resizeVisualizationCotnrolTrajectories` (sic), `allocateCUDAMemory`, `allocateCUDAMemoryHelper`, `freeCudaMem`, `generateSamples`, `setHostOptimalControlSequence`, `updateDistributionParamsFromDevice` |
| `mock_feedback.h` | `mockGPUFeedbackParams`, `MockGPUFeedback : GPUFeedbackController<MockGPUFeedback, MockDynamics, GPUState>`, `MockFeedback : FeedbackController<MockGPUFeedback, mockGPUFeedbackParams, NUM_TIMESTEPS>` | mocks `initTrackingController`, `k_`, `computeFeedback`, `freeCudaMem` |
| `mock_controller.h` | `MockController : Controller<MockDynamics, MockCost, MockFeedback, MockSamplingDistribution, NUM_TIMESTEPS, 512>` | mocks `calculateSampledStateTrajectories`, `resetControls`, `computeFeedback`, `slideControlSequence`, `getCurrentControl`, `computeControl`, `getControlSeq`, `getTargetStateSeq`, `getFeedbackState`, `getFeedbackControl`, `updateImportanceSampler`, `allocateCUDAMemory`, `computeFeedbackPropagatedStateSeq`, `smoothControlTrajectory`, `computeStateTrajectory`, `setPercentageSampledControlTrajectories`, `getSampledNoise`, `getDt` |

Mocks only mock host-side calls; kernels that dereference the device copy of a mock would not behave meaningfully. Because `mock_classes.h` defines a global `NUM_TIMESTEPS`, do not include it together with `instantiations/autorally_mppi.cuh` which defines one too.

### `kernel_tests/` – device harnesses

Header (`.cuh`) declares kernels and `launch*` host wrappers (allocate device buffers, copy in, launch, copy out, free); each `.cuh` includes its `.cu` under `#if __CUDACC__` so the harness is compiled into the test's translation unit (templated).

| Path | Harness |
|---|---|
| `core/rollout_kernel_test.{cuh,cu}` | `loadGlobalToShared_KernelTest`, `launchGlobalToShared_KernelTest[_nom_act]`, `launchRolloutKernel_nom_act`, `computeAndSaveCostAllRollouts_KernelTest` + launcher, and the legacy AutoRally rollout kernel `autorallyRolloutKernel` / `launchAutorallyRolloutKernelTest` used as a reference for the generic rollout kernel |
| `core/normexp_kernel_test.{cuh,cu}` | `launchNormExp_KernelTest`, `launchGenericNormExpKernelTest<NUM_ROLLOUTS, BLOCKSIZE_X>`, `launchAutorallyNormExpKernelTest` (reference exponentiation/normalization, see $w_k=\exp(-\gamma(S_k-\beta))$) |
| `core/weightedreduction_kernel_test.{cuh,cu}` | `setInitialControlToZero_KernelTest`, `strideControlWeightReduction_KernelTest`, `rolloutWeightReductionAndSaveControl_KernelTest`, `autorallyWeightedReductionKernel`, `launchWeightedReductionKernelTest` |
| `core/rmppi_kernel_test.{cuh,cu}` | CPU reference versions of R-MPPI kernels: `launchCPURMPPIRolloutKernel`, `launchCPUInitEvalKernel` (despite the "launch" name, they run on the host with Eigen types) |
| `cost_functions/cost_generic_kernel_tests.{cuh,cu}` | `computeRunningCostTestKernel`, `computeTerminalCostTestKernel`, `launchRunningCostTestKernel`, `launchRolloutCostKernel`, `launchTerminalCostTestKernel`, `checkGPURolloutCost` (generic CPU/GPU cost comparison used by most cost tests); defines `USE_ROLLOUT_COST_KERNEL` |
| `cost_functions/autorally/ar_standard_cost_kernel_test.{cuh,cu}` | parameter, cuda-array, transform, texture, track-cost and full-cost kernels for `ARStandardCost` (`launchParameterTestKernel`, `launchCheckCudaArray`, `launchTransformTestKernel`, `launchTextureTestKernel`, `launchTextureTransformTestKernel`, `launchTrackCostTestKernel`, `launchComputeCostTestKernel`) |
| `cost_functions/autorally/ar_robust_cost_kernel_test.{cuh,cu}` | `getCostmapCostTestKernel` / `launchGetCostmapCostTestKernel` for `ARRobustCost` (includes the standard harness) |
| `cost_functions/cartpole/cartpole_quadratic_cost_kernel_test.{cuh,cu}` | `parameterTestKernel` / `launchParameterTestKernel` for `CartpoleQuadraticCost` |
| `dynamics/dynamics_generic_kernel_tests.{cuh,cu}` | templated kernels & launchers for any dynamics: `parameterTestKernel`, `controlRangesTestKernel`, `enforceConstraintTestKernel`, `computeKinematicsTestKernel`, `computeDynamicsTestKernel`, `updateStateTestKernel`, `computeStateDerivTestKernel`, `getSharedMemorySizesKernel`, and `checkGPUComputationStep(dynamics, dt, max_y_dim, x_dim, buffer, tol=1e-5)` that compares GPU `step` against the CPU one |
| `dynamics/autorally/ar_nn_dynamics_kernel_test.{cuh,cu}` | `parameterCheckTestKernel`, `fullARNNTestKernel` for `NeuralNetModel` |
| `dynamics/cartpole/cartpole_dynamics_kernel_test.{cuh,cu}` | `CartMassTestKernel`, `PoleMassTestKernel`, `PoleLengthTestKernel`, `GravityTestKernel`, `DynamicsTestKernel` and `launch*` wrappers |
| `shaping_functions/shaping_function_kernels_tests.{cuh,cu}` | `launchShapingFunction_KernelTest<CLASS_T, NUM_ROLLOUTS[, BDIM_X]>` launches `weightKernel<CLASS_T, NUM_ROLLOUTS>` (defined in `include/mppi/shaping_functions/shaping_function.cu`; the harness refers to it as `mppi_common::weightKernel`) on the given costs with `shape_function.shaping_function_d_` |
| `utils/network_helper_kernel_test.cuh` | (header only, templated definitions) `parameterCheckTestKernel` for FNN and LSTM helpers, `forwardTestKernel`, `forwardTestKernelPreload`, and `launch*` wrappers |
| `utils/texture_test_kernels.cuh` | `textureTestKernel`, `textureAtMapPoseTestKernel`, `textureAtWorldPoseTestKernel` and `getTextureAtPointsKernel` / `getTextureAtMapPointsKernel` / `getTextureAtWorldPointsKernel` that sample a texture helper at given query points |

Also in `tests/misc/`: `di_dynamics_kernel_tests.{cuh,cu}` defines kernel `CheckModelSize` comparing `sizeof(DoubleIntegratorDynamics)` on host and device.

## Writing a new test

1. Create `tests/<area>/my_feature_test.cu`:
   ```cpp
   #include <gtest/gtest.h>
   #include <mppi/dynamics/cartpole/cartpole_dynamics.cuh>
   #include <kernel_tests/dynamics/dynamics_generic_kernel_tests.cuh>

   TEST(MyFeature, GpuMatchesCpu)
   {
     CartpoleDynamics dyn(1.0, 1.0, 1.0);
     // ... launch a kernel via a launch* helper and EXPECT_NEAR vs the host result
   }
   ```
2. In directories using a `file(GLOB *.cu)` loop (`dynamics`, `cost_functions`, `controllers`, `mppi_core`, `sampling_distributions`, `math_utils`, `integration`, `texture_helpers`, `nn_helpers`) re-run CMake; the executable is created automatically. Directories with explicit targets (`feedback_controllers`, `misc`, `shaping_functions`) need a new `add_executable` block.
3. Need resources? Add the path to an existing `.h.in` in `tests/templated_headers/` (use `@PROJECT_SOURCE_DIR@/resources/...`), or generate data from a Python script run in `tests/CMakeLists.txt`.
4. For testing base-class behaviour without real models, use the mocks via `#include <mppi_test/mock_classes/mock_classes.h>`; for GPU-vs-CPU checks, prefer the generic harnesses (`checkGPUComputationStep`, `checkGPURolloutCost`) over writing new kernels.
5. Tests that need `cartpole_mppi`, `double_integrator_mppi` must link them in an explicit CMake block (see `tests/feedback_controllers/CMakeLists.txt`).
