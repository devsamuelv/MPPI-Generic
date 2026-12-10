# Project Infrastructure: Instantiations, Examples, Scripts, Build and Tests

Everything in the repository that is **not** under `include/mppi/` (apart from the pre-instantiation headers): the explicitly instantiated controller libraries, runnable examples, helper Python scripts, the CMake build system, bundled resources and the GoogleTest suite.

**Source:** `src/`, `include/mppi/instantiations/`, `examples/`, `scripts/`, `CMakeLists.txt`, `cmake/`, `tests/`, `resources/`, `submodules/cnpy`, `.clang-format`, `VERSION`

| Page | Contents |
|------|----------|
| [instantiations.md](instantiations.md) | `src/controllers/*` shared libraries (`cartpole_mppi`, `double_integrator_mppi`, `quadrotor_mppi`, `autorally_mppi`) and the headers in `include/mppi/instantiations/` |
| [examples.md](examples.md) | Step-by-step walk-through of `cartpole_example.cu`, `double_integrator_example.cu`, `double_integrator_CORL2020.cu` |
| [scripts.md](scripts.md) | Python/bash helpers: plotting, videos, colored-noise reference, LSTM converter, test-data generators, autoformatter |
| [build_system.md](build_system.md) | CMake options, CUDA architecture selection, CUDA barriers, installing / consuming via `find_package(MPPI-Generic)`, resources, `.clang-format` |
| [testing.md](testing.md) | Test layout, helpers in `tests/include`, mock classes, templated headers, how to build/run/add tests |

```mermaid
flowchart LR
  H["include/mppi (header-only library)"] --> LIB["mppi_header_only_lib = MPPI::MPPI"]
  LIB --> INST["src/controllers/* -> libcartpole_mppi.so etc."]
  LIB --> EX["examples/*.cu"]
  LIB --> TST["tests/**"]
  INST --> TST
  RES["resources/*.npz"] --> TST
  SCR["scripts/autorally/test/*.py"] -->|"configure time"| TST
  EX -->|".npy files"| PLOT["scripts/double_integrator/*.py"]
```

Parent docs: [architecture](../architecture.md), [getting started](../getting-started.md).
