# Known Issues and Sharp Edges

Observations collected while reading the source for this documentation, at commit `abcd1ab` (version 0.9.0). They
were found by code reading, **not** by running the code; confirm before depending on any of them. No source file was
changed. Each item says where it lives so the corresponding component page can be consulted.

## Build and project

| Where | Observation |
|---|---|
| `cmake/MPPIGenericToolsConfig.cmake` | The `MPPI_USE_CCACHE` logic appears inverted: ccache is enabled only when the option is `OFF` ([build_system](project/build_system.md)). |
| `submodules/cnpy` | Empty unless the repo is cloned with `--recursive` / `git submodule update --init --recursive`; configuration fails otherwise. |
| `src/controllers/*/CMakeLists.txt` | `_soversion` variables are set but never applied to the targets. |
| `include/mppi/instantiations/double_integrator_mppi/` | The header includes the R-MPPI controller but nothing instantiates it. Comment headers in `autorally_mppi.cu` / `double_integrator_mppi.cu` are copied from cart-pole. |
| autorally instantiation header vs. `tests/include/mppi_test/mock_classes/mock_classes.h` | Both define a global `NUM_TIMESTEPS`; including both clashes. |
| `tests/templated_headers/*.h.in` | The three network headers share one include guard and each defines `test_load_nn_file`; `racer_test_networks.h.in` references a non-existent `lstm_lstm_brake_delay.npz`. |
| `tests/mppi_core/CCM_tests.cu`, `viz_kernels_test.cu` | The first is removed from the build; the second contains no `TEST` macros. |
| `scripts/` | Several scripts hard-code paths (`lstm_converter.py` uses another user's absolute paths; `scripts/autorally/test/*.py` default to a non-existent output directory). See [scripts](project/scripts.md). |
| `examples/double_integrator_CORL2020.cu` | `robust_sc_real_free_energy_bound.npy` and `robust_sc_nominal_free_energy_bound.npy` are written from swapped vectors; `tubeFailure()` is unused. |

## Core kernels (`include/mppi/core/`)

- `launchVisualizeKernel` sets `cudaFuncSetAttribute` on `rolloutKernel` rather than `visualizeKernel`.
- `visualizeKernel` / `visualizeCostKernel` write running costs with stride $T$ but the terminal cost with stride $T+1$.
- `mppi_common.cuh` declares `launchWeightedReductionKernel<DYN_T, NUM_ROLLOUTS, SUM_STRIDE>`, but the `.cu` defines `launchweightedReductionKernel` (lower-case `w`) with a different signature; `normExpKernel` is declared with `gamma` and defined with `lambda_inv`.
- `fullGPUcomputeWeights` and `launchWeightTransformKernel` are dead code.
- `calcRMPPICombinedKernelSharedMemSize` adds barrier storage under `USE_CUDA_BARRIERS_DYN`, while `rolloutRMPPIKernel` uses `USE_CUDA_BARRIERS_ROLLOUT`; `calcEvalCostKernelSharedMemSize` reserves unused memory.
- The RMPPI launchers contain `if (synchronize || true)`; several launchers never call `cudaFuncSetAttribute` and are limited to the default shared-memory size.
- In the RMPPI kernels with more than two systems each non-nominal system overwrites the nominal cost slot (well defined only for one real system); `initEval*` kernels read controls with `candidate_sample_idx` but compute the likelihood-ratio cost with `global_idx`.
- `computeFreeEnergy` scales variance by $\lambda$ (not $\lambda^2$); the "modified" term is marked `TODO` in source.
- `BasePlant::updateState` writes `state_` without holding `access_guard_`; `Buffer::getSmoothedBuffer` dereferences `prev_position_.rbegin()` without an emptiness check; several `Buffer` accessors are unlocked; `BufferedPlant`'s constructor parameter is spelled `opt_stide`.
- `BasePlant::updateState` treats a time as inside the plan when $r<\Delta t\,T$ ($r$ = time since the solution's state), but `Controller::interpolateControls`/`interpolateState` read columns `floor(r/dt)` and `floor(r/dt)+1`; for $r\in[\Delta t\,(T-1),\Delta t\,T)$ the upper index is $T$, which is out of range when `num_timesteps == MAX_TIMESTEPS`. Keep the latency below $\Delta t\,(T-1)$ ([tutorial_real_time_plant.md](tutorial_real_time_plant.md)).

## Controllers (`include/mppi/controllers/`)

- `PrimitivesController` uses the old `Controller<..., BDIM_X, BDIM_Y, ...>` signature and APIs that no longer exist (`control_noise_d_`, `mppi_common::`, `launchFastRolloutKernel`); nothing instantiates it and it does not compile with the current base class.
- `ColoredMPPIController` clamps only `control_.col(i)[1]` against `control_rngs_[1]` (out of range for 1-D controls); `getColoredNoiseExponentsLValue()` refers to a removed member; the `ColoredMPPIParams` copy constructors drop `r`, `gamma`, `state_leash_dist_`, so `getParams()` followed by `setParams()` resets them.
- Tube/Robust/Primitives declare `getControllerName()` without `const`/`override`, hiding the base virtual.
- Tube and Robust `calculateSampledStateTrajectories()` pass `cost_->cost_d_` / `sampler_->sampling_d_` (device copies) where host objects are expected, copy `2*n` trajectories and use `sizeof(float)` for `int` crash status; the path looks stale.
- Robust MPPI never fills the base `state_`/`output_` (`getActualStateSeq()` is zeros); `best_index_` keeps its old value when no candidate passes; `optimization_stride_` is stored but unused; its `slide`/feedback overrides are empty (call `updateImportanceSamplingControl` before `computeControl`).
- `setDebug(b)` always sets the log level to `DEBUG`; `getDebug()` returns `float`; `dt_` has no default and rollout block dims default to `dim3(1,1,1)`.
- `Controller::copySampledControlFromDevice` copies `control_d_` into visualisation slot 0 ("the optimized control sequence"), but `control_d_` is allocated in `allocateCUDAMemoryHelper` and, in the live controllers, never written (only the legacy Primitives code and a disabled test reference it); slot 0 of `getSampledOutputTrajectories()` can therefore contain uninitialised data. Use `getTargetOutputSeq()` for the nominal plan ([tutorial_debugging_visualization.md](tutorial_debugging_visualization.md)). The only visualisation test checks the vector length.

## Dynamics (`include/mppi/dynamics/`)

- Base `Dynamics` declares `printState`, `printParams`, `loadParams`, `updateModel` without definitions.
- `QuadrotorDynamics::stateFromMap` returns a default-constructed array; `computeGrad` is partial and returns `false` (DDP therefore uses finite differences instead); `zero_control_[3] = GRAVITY` is hover thrust only for 1 kg; the 0–36 N thrust range carries a `TODO`.
- `NeuralNetModel` (AutoRally): destructor calls `free()` on a `new`-allocated pointer; `printState`/`printParams` are declared but not defined; `FILLER_1` output is never set.
- `linear.cu` includes `racer_dubins.cuh` unnecessarily; cart-pole device code uses `__sinf/__cosf` and wraps $\theta$ while host code uses `sinf/cosf`; `DoubleIntegratorDynamics::computeStateDisturbance` is host-only.
- **`BicycleSlipParametric`**: the slip dynamics are commented out (device `computeDynamics` writes only brake/steer derivatives; host zeros `state_der`); its test still expects `STATE_DIM == 12` (enum gives 22); the `(const std::string&, cudaStream_t)` constructor is declared but undefined; the device `step` selects output threads with `tdy == O_INDEX(...) % blockIdx.y`.
- `RacerDubins::setOutputs` references enumerators missing from `RacerDubinsParams`. In `RacerDubinsElevationLSTMUncertainty::computeQ` the reverse-gear branch does not `return`, and the host branch uses an unassigned `sin_roll`. In `racer_dubins_elevation_suspension_lstm.cu` the front-wheel heading uses `S_INDEX(STEER_ANGLE) / -9.1f` (index constant, not state value).
- **`RacerSuspension`**: elevation/normal query is commented out (flat ground at $z=0$); `BASELINK_VEL_B_X` is assigned three times so `_Y`/`_Z` are never written; `f_r_B_i_Jac = R_C_i_to_B = f_r_C_i_Jac` is a chained assignment; `freeCudaMem` does not chain to the parent; `stateFromMap` returns an uninitialised array; host `step` uses implicit Euler for $\omega$ whereas the device uses explicit Euler (likely why the CPU/GPU test is skipped); inertias are computed from the default `mass` and not updated.

## Cost functions and shaping (`include/mppi/cost_functions/`, `shaping_functions/`)

- Controllers do not use the `ShapingFunction` classes; weights come from `normExpKernel`/`TsallisKernel`. `RiskMeasure` (`risk_utils`) is used nowhere beyond being included by `math_utils.h`.
- `CEMShapingFunction` weights the highest-cost samples (opposite of elite selection); `gamma` has no default; `gamma == 0` updates only the host copy; `gamma == 1` yields index `K` (out of range). `ShapingFunctionImpl::launchWeightKernel` ignores its `stream` and `BDIM_X` arguments.
- `Cost::computeControlCost` returns 0; `control_cost_coeff` is used only by `computeFeedbackCost` (the R-MPPI path). `crash_status` is never reset inside a rollout, so crash penalties repeat on every later step.
- `ARRobustCostImpl::getCostFunctionName()` lacks `const`/`override`; the robust AutoRally cost never sets `crash_status`; `ARStandardCost` has no host `computeStateCost`.
- `DoubleIntegratorRobustCost` uses different barrier knees on host (0.75, $0.1\,$`crash_cost`) and device (0.5, $0.5\,$`crash_cost`).
- `QuadrotorQuadraticCost`: host `use_euler=false` branch assigns a 4-vector to a `Vector3f`; the device quaternion branch does not square its terms. `QuadrotorMapCost`: device `computeStateCost` omits the waypoint-distance term the host has; host lacks costmap and crash terms; dead `height_diff < 0` branch; `printf` debug calls remain in device code.
- `QuadraticCostImpl::MAX_COST_VALUE` is declared but never applied.

## Sampling distributions (`include/mppi/sampling_distributions/`)

- The base class declares `generateSamples`, `computeLikelihoodRatioCost`, `computeFeedbackCost` etc. without bodies; every derived sampler must define them.
- `GaussianParamsImpl::control_cost_coeff` defaults to 0 (likelihood term off until set; `alpha = 1` also removes it). The likelihood cost uses the undecayed `std_dev` whereas sampling applies `std_dev_decay^iter`.
- `copyStdDevToDistribution` / `copyExponentToDistribution` assign a `float` to a `float*` (would not compile if instantiated). `GaussianTimeVaryingStdDevParams` shadows `std_dev` and its `MAX_TIMESTEPS` parameter does not fit `PARAMS_TEMPLATE<int>` without an alias.
- Smooth-MPPI computes $u=\mu_t+v\,dt$ per step (not cumulative); `deriv_action_mean_d_` is not zero-initialised; `shift_trajectory_block` is unused and uses `cudaMallocAsync` unconditionally.
- NLN: `log_noise_mean_`/`log_noise_std_dev_` are computed but unused; it uses distribution 0's `std_dev` for all distributions and ignores `use_same_noise_for_all_distributions`.
- `colored_noise.cuh` / `piecewise_linear_noise.cuh` define non-inline functions in headers (duplicate symbols if included from multiple translation units); `piecewise_linear_noise` leaks `switch_num_d`, `frac_add_nominal_traj_d`, `scale_add_nominal_noise_d` and over-allocates its `frac`/`scale` buffers. `ColoredNoise` generates $2T$ steps and keeps $T$, applies the first `C_DIM` exponents to every distribution, and re-uploads frequency tables on every `generateSamples`.

## Feedback controllers and DDP (`include/mppi/feedback_controllers/`, `include/mppi/ddp/`)

- `doc/feedback.md` mentions `GPUState::SHARED_MEM_SIZE`, but `GPUState` is empty; shared memory is requested through the `Managed` members. The base `GPUFeedbackController::k` is empty and non-virtual (derived classes shadow it).
- `DDP::run` has no Levenberg–Marquardt regularisation and calls `std::exit(-3)` if the $Q_{uu}$ LDLT fails; it never calls `BoxQP` (only constructs it); limits are only clamped in the forward pass; `iterations == 0` would index `cost_.row(-1)`.
- `DDPFeedback::initTrackingController` passes the address of a local `DefaultLogger` to `DDP` (dangles); `setParams` does not rebuild the solver; `computeFeedback` has its `copyToDevice` call commented out.
- `TrackingCostDDP::c` lacks the $\tfrac12$ factor that `dc`/`d2c` assume; `ModelWrapperDDP::f` hard-codes `t=0, dt=0.01` in `model_->step`; copying `DDP_structures::Dynamics` keeps the old `this` in the numerical-diff functor.
- `BoxQP`: result code `0` means both "still running" and `NO_DESCENT_DIRECTION`; `NO_BOUNDS` is never returned; `MAX_ITERATIONS_EXCEEDED` can overwrite an earlier stop code.
- `ccm::LinearCCM` is a stub (`LinearCCMGPU` has no `k()`, `computeFeedback` empty, `M(x)` hard-coded for 4 states, constructor prints `CALLED CONSTRUCTOR`).

## Utilities (`include/mppi/utils/`)

- `calculateCk` (`math_utils.h`) resizes its cache to `steps` entries then writes `c_vec[steps]` (one past the end); the cache is a function-local `static` (not thread-safe).
- `mppi::math::sign` exists twice: the template returns 0 for 0, the `float` overload returns +1.
- `cudaToEigen`/`EigenToCuda` (`eigen_type_conversions.h`) are non-`inline` header definitions (duplicate symbols across translation units).
- `QuatInv` divides by the norm, not the squared norm (exact inverse only for unit quaternions). `GaussJordanElimination` uses an exact `== 0` pivot test without partial pivoting.
- `gemm2` always reads `C`, so `beta = 0` with NaN/uninitialised `C` yields NaN (`gemm1` special-cases `beta == 0`).
- `Managed::GPUSetup` does not check `cudaMalloc` and copies the host object bitwise (including a meaningless `logger_` pointer).
- `eigen_assert_float_near` scales its tolerance by `known` (relative; negative when `known < 0`). `sample_without_replacement` takes the engine by value so the caller's engine never advances.
- `MPPILogger` does not append a newline; `GLOBAL_LOG_LEVEL` is `static` in a header, so each translation unit has its own copy.

## Neural-network and texture helpers (`include/mppi/utils/nn_helpers/`, `texture_helpers/`)

- `FNNHelper::setupMemory` never resets `NUM_PARAMS` before `+=`, so reloading weights accumulates the count (`LSTMHelper::loadParams` does this for its output head). `FNNHelper` destructor (and `LSTMHelper::setupMemory`) `delete` buffers allocated with `::operator new`.
- `LSTMHelper::initialize` mixes units (`blk_offset` in floats, `blk_size`/`grd_size` divided by `sizeof(float)`); `setAllValues(float)` does not push LSTM weights to the device.
- `LSTMLSTMHelper` constructor takes `(path, prefix)` but `loadParams` takes `(prefix, path)`; its `init_length` branch also adds 1.
- `TextureHelper::copyToDevice` copies the `use` flag only when `update_data` is set, so `enableTexture`/`disableTexture` alone do not reach `textures_`; `addNewTexture` does not resize device `params_d_` (TODO); `TwoDTextureHelper::updateTexture` moves the caller's row-major vector. CPU texture queries are stricter than GPU ones in `Border` mode (treat $q\le0$ as outside) and throw for `Wrap`/`Mirror` on x/y; 3-D supports `Wrap` only on z.
