# Scripts

Python and shell helpers in `scripts/`. None are required to build the C++ library, except `scripts/autorally/test/*.py`, which CMake runs at configure time when `MPPI_BUILD_TESTS=ON`. Python dependencies used (not pinned anywhere in the repo): `numpy`, `matplotlib` (+ `ffmpeg` for videos, LaTeX for `plot_stuff.py`), `Pillow` (imported by test generators), `torch` (only `lstm_converter.py`).

**Source:** `scripts/colored_noise.py`, `scripts/run_autoformatter.sh`, `scripts/autorally/lstm_converter.py`, `scripts/autorally/test/generateTestMaps.py`, `scripts/autorally/test/generateTestNetwork.py`, `scripts/double_integrator/generate_free_energy_video.py`, `scripts/double_integrator/generate_trajectory_video.py`, `scripts/double_integrator/plot_DI_test_trajectories.py`, `scripts/double_integrator/plot_DI_test_trajectories_tube_only.py`, `scripts/double_integrator/plot_stuff.py`

## `colored_noise.py`

Reference implementation of power-law ($1/f^\beta$) Gaussian noise, copied from `felixpatzelt/colorednoise`. Function `powerlaw_psd_gaussian(exponent, size, fmin=0)` (Timmer & König 1995):

$$S(f) \propto f^{-\beta},\qquad \beta=\text{exponent}$$

> **In words:** the noise power at frequency $f$ falls as $f^{-\beta}$. $\beta=0$ is white noise (independent per step), $\beta=1$ is pink and $\beta=2$ is brown noise, which are progressively smoother, more slowly varying signals.

Algorithm: scale factors $s(f)=f^{-\beta/2}$ with low-frequency cutoff `fmin` (at least $1/N$), draw independent Gaussian real/imaginary parts with std $s(f)$ (imag. of DC and, for even $N$, Nyquist set to 0), inverse real FFT (`irfft`), divide by the theoretical $\sigma = 2\sqrt{\sum w^2}/N$ for unit variance. `size` is an int or tuple; the last axis is time. Running the file prints 20 samples with $\beta=1$, `fmin=0.07`. This is the mathematical model for the library's C++ `ColoredNoiseDistribution` ([sampling distributions](../sampling_distributions/README.md)); it is not called by the build or tests.

## `run_autoformatter.sh`

`scripts/run_autoformatter.sh [dir]` (default `./`): runs `clang-format --style=file -i` (using the root `.clang-format`, see [build_system.md](build_system.md)) on all `*.cuh` (with `--assume-filename=cu`), `*.cu`, `*.cpp`, `*.h`, `*.hpp` found under `dir`, excluding paths containing `build` or `submodules`. Edits files in place.

## `autorally/lstm_converter.py`

Converts a pickled-dict LSTM `.npz` produced by an external training repo into the four flat `.npz` files that `cnpy` can read in C++. Hard-coded absolute input path (a user's home directory) – edit `filename` before use. It loads `network["hidden_init"]`, `["cell_init"]`, `["output"]`, `["lstm"]` (`allow_pickle=True`, each a pickled dict via `.item()`), and writes, in the current directory, `PF_200_hidden_init.npz`, `PF_200_cell_init.npz`, `PF_200_output.npz`, `PF_200_lstm.npz` (each saved with `np.savez(**dict)` so the dict keys become array names, e.g. `dynamics_W1`). The remaining code prints keys of two reference files (an absolute path in another workspace and `PF_1000_hidden_init.npz`) as a sanity check and will fail if they are missing.

## `autorally/test/generateTestNetwork.py`

`python3 generateTestNetwork.py -o <dir>` (default `../../../resource/autorally/test/`, a path that does not exist in this repo, so always pass `-o`). Invoked by `tests/CMakeLists.txt` with `-o ${PROJECT_BINARY_DIR}`.

Outputs (in `<dir>/`):

- `neuralNetLoadTest.npz`: for net structure $[6,32,32,4]$, arrays `dynamics_W{i}` and `dynamics_b{i}` ($i=1..3$) holding consecutive integers (`np.arange`, float64) so that tests can verify parameter ordering/loading: weights $W_i$ have $n_{i-1} n_i$ entries, biases $n_i$.
- `neuralNetComputeTest.npz`: structure $[4,3,4]$, `dynamics_W1,b1,W2,b2` all the scalar `1` (used for a hand-computable forward pass).

Referenced from C++ through `test_load_nn_file` / `test_compute_nn_file` in the generated header `autorally_test_network.h`.

## `autorally/test/generateTestMaps.py`

`python3 generateTestMaps.py -o <dir>/` (the code concatenates `args.output + "track_map.npz"`, so the argument must end in `/`; `tests/CMakeLists.txt` passes `${TEST_MAP_FOLDER}/`). Writes three synthetic cost-map files, each with keys `xBounds`, `yBounds` (float32 pairs, metres), `pixelsPerMeter`, and four flattened row-major float32 channels `channel0..3`:

| File | Size (m) / ppm | Content |
|---|---|---|
| `track_map.npz` | $10\times20$ at 2 | channels are a counter $c$, $10c$, $100c$, $1000c$ – checks load order/indexing; bounds $x\in[-5,5]$, $y\in[-10,10]$ |
| `track_map_standard.npz` | $30\times30$ at 20 | `channel0` $=\lvert H/2-y\rvert + x/W$; bounds $x\in[-13,17]$, $y\in[-10,20]$; other channels 0 |
| `track_map_robust.npz` | $70\times55$ at 20 | `channel0` = 1.0 where $x>50$ or $x<15$, 0.6 where $x>40$ or $x<25$; `channel1` $=\lvert H/2-y\rvert + x/W$; `channel2` $=x$; `channel3` $=\operatorname{atan2}(y,x)$; bounds $x\in[-25,45]$, $y\in[-50,5]$ |

Consumed via `test_map_file`, `standard_test_map_file`, `robust_test_map_file` in `autorally_test_map.h` by the AutoRally cost tests.

## `double_integrator/` (plotting the CORL 2020 results)

All take `--build_dir <path ending in />` (string concatenated directly, so include trailing slash). Data come from `examples/double_integrator_CORL2020` (files in `<build>/examples/`; run the example from that directory) unless noted. Track: annulus of centre radius 2, half-width 0.125 (`track_radius_inner/outer = 2 ∓ 0.125`).

| Script | Inputs | Output |
|---|---|---|
| `plot_stuff.py` | `--build_dir`, `--show_fig`, `--save_fig`; loads `vanilla_*`, `vanilla_large_*`, `tube_*`, `tube_robust_*`, `robust_sc_*`, `robust_rc_*` `.npy` from `<build>/examples/` **and** `robust_large_*_CCM_t_2999.npy` (CCM runs, not produced by this repo's example) | matplotlib figures; helper functions `plot_fe_vs_time` (free energy / crash cost vs time, $dt=0.02$), `plot_fe_bounded`, `plot_trajectory`, `plot_nominal_trajectory`, `plot_nominal_state_used_vs_time`; with `--save_fig` saves PDFs named by title. As committed, only the robust-cost and CCM free-energy-growth-vs-bound plots are active; other calls are commented out. Requires usetex (Computer Modern). Will fail unless the CCM files exist. |
| `generate_trajectory_video.py` | `--build_dir`, `--controller` key (`v`,`vr`,`t`,`tr`,`rs`,`rr`,`cc`), `--fps` (50), `--save_mp4` | `FuncAnimation` of the actual state (blue), nominal state (red) and nominal horizon (green) on the track; saves `<title>_trajectory.mp4` via ffmpeg when `--save_mp4` is given. Reads `<prefix>state_trajectory.npy`, `<prefix>nominal_trajectory.npy`. |
| `generate_free_energy_video.py` | `--build_dir`, `--controller` key (`v`,`t`,`rs`,`rr`,`vr`,`tr`,`cc`, plus AutoRally keys `rhv`,`rht`,`rhr` that read `.npz` files with time in `arr_0`), `--time_window` (5 s), `--fps`, `--save_mp4` | Rolling log-scale plot of real (blue) vs nominal (red) free energy, normalised by a per-controller constant (e.g. 1000 for standard cost, 100 for robust cost) against the crash level 1; saves `<title>_free_energy.mp4`. |
| `plot_DI_test_trajectories.py` | `--build_dir`, `--CCM` | Reads `<build>/tests/controllers/` `.npy` files written by the controller tests (`robust_large_actual*.npy`, `robust_large_nominal*.npy`, plus CCM files for `--CCM`), plots nominal horizons and the actual path over the track, prints mean speed. Names must match what `tests/controllers/rmppi_test.cu` writes; verify before use. |
| `plot_DI_test_trajectories_tube_only.py` | `--build_dir`, `--controller` (`0` tube, `1` robust) | Interactive viewer (GTK3 matplotlib backend imports): left/right arrow keys step through time showing actual, nominal and feedback-propagated horizons, from `tube_large_{actual,nominal,feedback}.npy` / `robust_large_*` and `*_ancillary.npy` in `<build>/tests/controllers/`. |

Note: key mismatches exist between scripts and the C++ output (e.g. the C++ example writes `robust_sc_*`/`robust_rc_*` while the tests write `robust_sc_large_actual.npy`, `tube_large_actual.npy`).

## Data-flow

```mermaid
flowchart LR
  EX["double_integrator_CORL2020"] -->|".npy"| PS["plot_stuff.py"]
  EX -->|".npy"| TV["generate_trajectory_video.py"]
  EX -->|".npy"| FV["generate_free_energy_video.py"]
  CT["tests/controllers (tube / rmppi tests)"] -->|".npy"| PT["plot_DI_test_trajectories*.py"]
  GN["generateTestNetwork.py / generateTestMaps.py"] -->|".npz at configure"| T["tests"]
  TR["external LSTM training repo"] -->|"pickled npz"| LC["lstm_converter.py"] -->|"flat npz"| RES["resources/"]
```
