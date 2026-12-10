# Build System

The library is header-only, exposed as the CMake `INTERFACE` target `mppi_header_only_lib` (alias and exported name `MPPI::MPPI`). The root `CMakeLists.txt` configures the target, optionally builds the shared instantiation libraries ([instantiations.md](instantiations.md)), examples ([examples.md](examples.md)) and tests ([testing.md](testing.md)), and generates install/export packages.

**Source:** `CMakeLists.txt`, `cmake/MPPIGenericToolsConfig.cmake`, `cmake/Config.cmake.in`, `cmake/Modules/CMakeLists.txt.gtest.in`, `cmake/Modules/cmake_uninstall.cmake.in`, `src/CMakeLists.txt`, `examples/CMakeLists.txt`, `tests/CMakeLists.txt`, `submodules/cnpy`, `.gitmodules`, `.clang-format`, `VERSION`, `include/mppi/version.h.in`, `resources/*.npz`

## Quick start

```bash
git clone --recursive <repo> && cd MPPI-Generic      # cnpy is a submodule!
mkdir build && cd build
cmake -DMPPI_BUILD_EXAMPLES=ON -DMPPI_BUILD_TESTS=ON ..
make -j
ctest            # when tests are on
sudo make install   # optional
```

Requirements: CUDA toolkit (languages `C CXX CUDA` are enabled by `project()`), Eigen3 (`find_package(Eigen3 REQUIRED)`), cuRAND and cuFFT, the `cnpy` submodule (`submodules/cnpy`, from `https://github.com/ACDSLab/cnpy.git`; in a checkout without `--recursive` the directory is empty and configuration fails at `add_subdirectory`), and `yaml-cpp` when tests or examples are enabled. Tests additionally need Python with numpy and Pillow at configure time and network access to fetch GoogleTest (release-1.12.1) unless a `gtest_main` target already exists.

## Options and cache variables

| Name | Type | Default | Effect |
|---|---|---|---|
| `MPPI_BUILD_TESTS` | option | `OFF` | Adds `src/` libs and `tests/` (only if `CMAKE_TOOLCHAIN_FILE` is not defined), downloads GoogleTest, generates test data/headers, requires yaml-cpp |
| `MPPI_BUILD_EXAMPLES` | option | `OFF` | Adds `src/` libs and `examples/`; requires yaml-cpp |
| `MPPI_USE_CCACHE` | option | `ON` | See ccache note below |
| `MPPI_USE_CUDA_BARRIERS` | option | `ON` | Master switch for `cuda::barrier` use in kernels; defines `CMAKE_USE_CUDA_BARRIERS` on the interface target. Turn off for GPUs older than the 20 series |
| `MPPI_USE_CUDA_BARRIERS_DYN` | option | `ON` | (needs master ON) defines `CMAKE_USE_CUDA_BARRIERS_DYN` – dynamics-only kernels |
| `MPPI_USE_CUDA_BARRIERS_ROLLOUT` | option | `ON` | defines `CMAKE_USE_CUDA_BARRIERS_ROLLOUT` – combined rollout kernels |
| `MPPI_USE_CUDA_BARRIERS_COST` | option | `OFF` | defines `CMAKE_USE_CUDA_BARRIERS_COST` – cost-only kernels |
| `MPPI_EXPORT_PACKAGE` | option | `OFF` | Runs `export(PACKAGE MPPI-Generic)`: registers the *build tree* in the user CMake package registry (`~/.cmake`) so `find_package(MPPI-Generic)` works without installing |
| `MPPI_CUDA_ARCH_LIST` | cache STRING | `""` | CUDA architectures to build for; empty = autodetect (see below) |
| `CMAKE_BUILD_TYPE` | standard | forced to `Release` if unset | `Debug` adds `-G --keep` to CUDA flags; `RelWithDebInfo` adds `--generate-line-info` |
| `CMAKE_CXX_STANDARD` / `CMAKE_CUDA_STANDARD` | standard | `11`, or `17` if the CUDA compiler is >= 13; CUDA standard follows C++ | Required (not extension-optional) |
| `CMAKE_LIBRARY_OUTPUT_DIRECTORY` | standard | `<build>/lib` if unset | Shared libs output location |
| `MPPI_ARCH_FLAGS` | internal | set by autodetection | If already defined (e.g. by a parent project using this repo as a submodule), detection is skipped |

Defined in `MPPIGenericToolsConfig.cmake` (also shipped to consumers): `MPPI_HEADER_LIBRARY_NAME` (`mppi_header_only_lib`), `MPPI_GENERIC_CUDA_EXTRA_LIBS` (cuRAND + cuFFT: `CUDA::curand CUDA::cufft` for CMake >= 3.24, else the `find_package(CUDA)` variables), `CMAKE_EXPORT_COMPILE_COMMANDS=ON`, `CUDA_PROPAGATE_HOST_FLAGS=OFF`.

Compile flags: C++ gets `-Wuninitialized -Wall`; CUDA gets `-w` (warnings off); interface option `--display-error-number` for CUDA >= 11.2. Version comes from `VERSION` (`0.9.0`) → `project(MPPI-Generic VERSION ...)` and `configure_file(include/mppi/version.h.in -> <build>/include/mppi/version.h)` defining `MPPI_GENERIC_VERSION`, `MPPI_GENERIC_VERSION_STRING`, `_MAJOR`, `_MINOR`, `_PATCH`.

The minimum CMake version is 3.8 (policy range up to 3.24); CMP0104 is set to OLD for CMake < 3.24.

### ccache gotcha

In `MPPIGenericToolsConfig.cmake` the conditions are `if (CCACHE_PROGRAM AND NOT MPPI_USE_CCACHE)` → *use* ccache. As written the launcher is enabled only when `MPPI_USE_CCACHE` is `OFF`, and the message "ccache not found" is shown when it is OFF and ccache is missing (the option's logic appears inverted relative to its documentation).

## CUDA architecture selection

- **CMake >= 3.24**: `CMAKE_CUDA_ARCHITECTURES` is set to `native` when `MPPI_CUDA_ARCH_LIST` is empty, else to the given list (e.g. `-DMPPI_CUDA_ARCH_LIST="75;86"`). The chosen value is stored in `MPPI_ARCH_FLAGS` and printed.
- **CMake < 3.24**: uses `CUDA_SELECT_NVCC_ARCH_FLAGS(MPPI_ARCH_FLAGS ${MPPI_CUDA_ARCH_LIST})` (accepts names such as `Auto`, `Common`, `Turing` or numeric versions); the result is rewritten to `-gencode=arch=...` flags appended to `CMAKE_CUDA_FLAGS`. If nothing is found falls back to `-maxrregcount=32 -arch=sm_35`.
- If your project already defined `MPPI_ARCH_FLAGS`, detection is not rerun.

## CUDA barriers

`include/mppi/core/mppi_common.cu` reads the definitions: barriers are active only if `CMAKE_USE_CUDA_BARRIERS` is defined **and** `CUDART_VERSION > 11000`; it then includes `<cuda/barrier>`, defines `using barrier = cuda::barrier<cuda::thread_scope_block>` and maps `CMAKE_USE_CUDA_BARRIERS_{DYN,COST,ROLLOUT}` to `USE_CUDA_BARRIERS_{DYN,COST,ROLLOUT}`, which gate code paths in the rollout kernels (see [core docs](../core/README.md)). Because these are `INTERFACE` compile definitions, they propagate to every consumer of `MPPI::MPPI`, so consumer and library are always compiled consistently.

## Targets

```mermaid
flowchart TD
  ROOT["root CMakeLists.txt"] --> CNPY["cnpy (submodule)"]
  ROOT --> IFACE["mppi_header_only_lib / MPPI::MPPI<br/>INTERFACE: includes, CUDA libs, cnpy, Eigen3::Eigen, barrier defines"]
  ROOT -->|"tests or examples"| SRC["src/controllers: cartpole_mppi, double_integrator_mppi, quadrotor_mppi, autorally_mppi"]
  ROOT -->|"MPPI_BUILD_EXAMPLES"| EXS["examples: one executable per .cu"]
  ROOT -->|"MPPI_BUILD_TESTS"| GT["googletest download + tests/*"]
  ROOT --> INST["install + export + Config files + uninstall target"]
```

The interface target exposes include directories `include/` (build) / `include` (install), `<build>/include` (for `mppi/version.h`), CUDA toolkit includes, `submodules/cnpy`, and links `cnpy`, `Eigen3::Eigen`, cuRAND and cuFFT.

## Install, export and consuming from another project

`make install` installs all headers under `include/mppi` (excluding `*.in`), the generated `version.h`, the exported targets (`MPPI-GenericTargets.cmake` with namespace `MPPI::`, and `MPPI-GenericTargetsNoNamespace.cmake`), `MPPI-GenericConfig.cmake`, `MPPI-GenericConfigVersion.cmake` (`SameMinorVersion` compatibility) and `MPPIGenericToolsConfig.cmake` to `lib/cmake/MPPI-Generic`. A `uninstall` target (from `cmake_uninstall.cmake.in`) is also created.

`Config.cmake.in` sets `MPPI_LIBRARIES=MPPI::MPPI`, `MPPI_INCLUDE_DIRS` / `MPPI_INCLUDE_DIR`, calls `find_dependency(cnpy)` and `find_dependency(Eigen3)` and includes the tools config so consumers get the same C++ standard / architecture autodetection (and the build type default).

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_controller LANGUAGES CXX CUDA)
find_package(MPPI-Generic REQUIRED)            # installed or via MPPI_EXPORT_PACKAGE
add_executable(my_controller main.cu)
target_link_libraries(my_controller PRIVATE MPPI::MPPI)
```

As a subdirectory/submodule: `add_subdirectory(submodules/MPPI-Generic)` then link `MPPI::MPPI` (alias) or `mppi_header_only_lib`. Cache options (`MPPI_USE_CUDA_BARRIERS*`, `MPPI_CUDA_ARCH_LIST`) may be set before `add_subdirectory`. Install-tree consumers also need cnpy installed in a location `find_dependency(cnpy HINTS ${PACKAGE_PREFIX_DIR})` can find (cnpy's own export is installed with the project's package-registry export disabled).

## Submodule `submodules/cnpy`

Fork `ACDSLab/cnpy` of the `.npy`/`.npz` C++ library; provides `cnpy.h` (used in examples and tests: `cnpy::npy_save`, `cnpy::npz_load`) and the `cnpy` target; also needed to load neural-network weights and maps. Its `CMAKE_EXPORT_NO_PACKAGE_REGISTRY` is temporarily forced ON so it does not register itself in the user registry.

## `.clang-format`

Google-based style derived from the ROS C++ style: 2-space indent, 120 column limit, Allman braces for classes/functions/control statements/namespaces (`BreakBeforeBraces: Custom`), `PointerBindsToType: true` (`T* p`), `AlwaysBreakTemplateDeclarations`, `SortIncludes: false`, no short functions on one line, `IndentCaseLabels: true`. Applied with `scripts/run_autoformatter.sh` ([scripts.md](scripts.md)).

## `resources/`

All `.npz` files hold weights/maps loaded with `cnpy`. Descriptions are based on file names and on where (if anywhere) they are referenced in this repo; contents were not inspected.

| File(s) | Where referenced | Purpose (as far as verifiable) |
|---|---|---|
| `autorally_nnet_09_12_2018.npz` | `old_autorally_network_file` (`autorally_test_network.h`), used by `tests/dynamics/ar_dynamics_nn_test.cu` | Original AutoRally feed-forward dynamics network |
| `lstm.npz`, `hidden_init.npz`, `cell_init.npz`, `output.npz` | `autorally_{lstm,hidden,cell,output}_network_file` in `autorally_test_network.h` | Four parts (LSTM weights, initial hidden/cell networks, output network) of an AutoRally LSTM model; same split `lstm_converter.py` produces |
| `PF_1000_{lstm,hidden_init,cell_init,output}.npz`, `sim_PF_200_{...}.npz` | only `PF_1000_hidden_init` is mentioned (in `lstm_converter.py`); not referenced by tests | LSTM model sets (names suggest particle-filter-trained 1000/200 variants; unverified) |
| `ccrf_track.npz` | `ccrf_map` in `autorally_test_map.h`; `autorally_standard_cost_test.cu` | Real track cost map (CCRF track) loaded with `loadTrackData` |
| `lstm_lstm_test.npz` | `test_lstm_lstm` in `test_networks.h`; `tests/nn_helpers/lstm_lstm_helper_test.cu` | Test LSTM→LSTM network |
| `lstm_lstm_steering.npz`, `lstm_lstm_steering_accel.npz` | `steering_lstm` in `racer_test_networks.h` (currently points to the `_accel` file; the plain `_steering` line is commented out) | Steering-model networks used by the racer-dubins tests |
| `lstm_lstm_ackerman.npz`, `ackerman_test.npz` | `ackerman_lstm`, `ackerman_test` | Ackerman-model network and its test reference |
| `lstm_lstm_bicycle_slip_kinematic.npz`, `bicycle_slip_kinematic_test.npz`, `bicycle_slip_hybrid.npz`, `bicycle_slip_hybrid_test.npz` | `bicycle_slip_*` constants in `racer_test_networks.h` | Bicycle-slip model networks and test references |
| `network_rde_test.npz` | `racer_dubins_elevation_uncertainty_test` | Racer-dubins-elevation uncertainty network test file |
| `bicycle_slip_test.npz`, `body_loss_bicycle_slip_kinematic_2023_03_10-12_54_39.npz`, `network_rde_2024_03_22-19_00_26.npz` | no reference found | Unreferenced (probably trained-model snapshots; dates in names) |

`racer_test_networks.h.in` also defines `brake_delay_lstm` pointing at `resources/lstm_lstm_brake_delay.npz`, which does **not** exist in `resources/` (only a problem if a test uses it).

## Generated files at configure time (tests)

`tests/CMakeLists.txt` writes into `${PROJECT_BINARY_DIR}`: `neuralNetLoadTest.npz`, `neuralNetComputeTest.npz`, `track_map.npz`, `track_map_standard.npz`, `track_map_robust.npz` (via the Python generators, [scripts.md](scripts.md)) and `include/<name>.h` from each `tests/templated_headers/*.h.in` ([testing.md](testing.md)).
