# Tutorial: Debugging and Visualising Sampled Trajectories

When MPPI misbehaves the cause is usually one of: a wrong cost, a wrong model, noise that is too small or too large, or
a temperature that does not match the cost scale. Numbers alone rarely tell you which. This tutorial shows how to look
*inside* the optimiser: the scalar diagnostics, a replay of the nominal plan on the CPU, and a plot of the sampled
rollouts.

**Source:** `include/mppi/controllers/controller.cuh` and `controller.cu` (sampled-trajectory buffers),
`include/mppi/controllers/MPPI/mppi_controller.cu` (`calculateSampledStateTrajectories`),
`include/mppi/core/mppi_common.cu` (visualisation kernels), `tests/controllers/vanilla_mppi_test.cu`. The snippets reuse
the point-mass objects from the [custom system tutorial](tutorial_custom_system.md) and have not been compiled; the
plotting script was run on synthetic data. Statements about library behaviour come from reading the source, not from
running it.

## 1. Four places to look

| Layer | Question it answers | Cost |
|---|---|---|
| **Scalars and logs** | is the optimiser healthy at all? (baseline, effective sample size, NaNs, kernel choice) | free |
| **CPU replay of the nominal plan** | is the cost or the model computing what I think? (per-term cost along the plan) | cheap, host only |
| **Sampled trajectories** | where do the samples go, which ones win, do they hit things? | extra GPU memory, one more kernel and copies per solve |
| **Raw noise** | what perturbations were actually drawn? | downloads $K\cdot T\cdot m$ floats; debugging only |

Start at the top; most problems are visible without ever drawing a picture.

## 2. Scalars and logging

```cpp
controller.setLogLevel(mppi::util::LOG_LEVEL::DEBUG);   // also available on a BasePlant
...
controller.computeControl(x, 1);
auto fe = controller.getFreeEnergyStatistics().real_sys;
std::cout << "baseline=" << controller.getBaselineCost() << "  increase=" << fe.increase
          << "  mean_weight=" << fe.normalizerPercent
          << "  finite=" << controller.getControlSeq().allFinite() << std::endl;
```

| Reading | Meaning |
|---|---|
| `getBaselineCost()` | cost of the best sample (horizon-averaged). Should trend down as the task is solved; large jumps up mean the plan became worse (disturbance, bad model, cost discontinuity). Vanilla logs a debug message when it rises by more than 1 between passes |
| `increase` | this baseline minus the previous one |
| `normalizerPercent` $=\eta/K$ | mean sample weight; $\approx1/K$ means one sample dominates, $\approx1$ means all samples are equal |
| effective sample size | derived from the two statistics above; see the [tuning tutorial](tutorial_tuning.md#2-what-to-measure) |
| `getControlSeq().allFinite()` | NaN/Inf in the plan almost always means a model or cost produced NaN (division by zero, `sqrt` of a negative, an unbounded state) |

At `INFO` level or lower the controller also logs, at construction, which rollout kernel it chose (fused or split) with
the measured times. `controller.setDebug(true)` forces the `DEBUG` level (it takes no other value).

## 3. Replay the nominal plan on the CPU

The nominal plan's predicted output trajectory is computed on the **host** with your CPU `step` function, and the CPU cost
overloads can be evaluated term by term. This exposes wrong cost terms, a model that drifts, or a plan that the model
says is already lost.

```cpp
// After controller.computeControl(x, 1):
auto Y = controller.getTargetOutputSeq();     // OUTPUT_DIM x MAX_TIMESTEPS; column 0 is the initial output
const int T = controller.getNumTimesteps();

// The rollouts charge the outputs after steps 1..T, the host plan stores x_0..x_{T-1}: compare on columns 1..T-1.
float total = 0.0f;
for (int t = 1; t < T; ++t)
{
  float q = cost.computeStateCost(Y.col(t), t);           // host overload of your cost
  total += q;
  std::printf("t=%2d  y=(%.2f, %.2f)  state cost=%8.3f\n", t, Y(0, t), Y(1, t), q);
}
const float terminal = cost.terminalCost(Y.col(T - 1));
std::printf("sum=%.3f  terminal=%.3f  average per step=%.3f  baseline=%.3f\n", total, terminal,
            (total + terminal) / (T - 1), controller.getBaselineCost());
```

What to look for:

- Costs that are huge at a few steps (an obstacle or constraint term) or constant everywhere (a term that never
  changes, usually a unit mistake).
- The average per step is on the scale of `getBaselineCost()`: the stored cost is the horizon-averaged sample cost, so
  a factor-$T$ discrepancy means you compared a sum with an average
  ([theory.md](theory.md#3-what-one-rollout-computes)). Exact equality is not expected, because the baseline also
  contains the sampler's control-noise term and belongs to the best *sample*.
- If the CPU replay looks sensible but the GPU behaves differently, the host and `__device__` versions of your model or
  cost differ. Compare them in a kernel test (see [project/testing.md](project/testing.md)).

## 4. Sampled trajectories

### 4.1 Turn them on and read them

Copying samples back is **off by default**. Enable it before the loop and call `calculateSampledStateTrajectories()`
*after* each `computeControl()`:

```cpp
controller.setPercentageSampledControlTrajectories(0.02f);   // keep 2 % of the K rollouts, chosen at random
controller.setTopNSampledControlTrajectoriesHelper(10);      // plus the 10 lowest-cost rollouts

for (...)
{
  controller.computeControl(x, 1);
  controller.calculateSampledStateTrajectories();            // evaluates the stored samples on the GPU

  auto outputs = controller.getSampledOutputTrajectories();  // std::vector<output_trajectory>
  auto crashes = controller.getSampledCrashStatusTrajectories();
  auto weights = controller.getTopTransformedCosts();        // weight of each top-N sample, see below
  ...
}
```

The buffers are (re)allocated by the two setters, so call them once, not every iteration.

| Item | Layout |
|---|---|
| number of entries | `getTotalSampledTrajectories()` $=\lfloor\text{perc}\cdot K\rfloor+\text{topN}$; Tube and RMPPI allocate twice as many (one set per system), check the ordering for your controller |
| order | first the randomly sampled rollouts (index 0 is reserved for the nominal plan, see the caveats), then the top-N, from `getNumberSampledTrajectories()` on |
| each output trajectory | `output_trajectory` $=$ `OUTPUT_DIM` $\times$ `MAX_TIMESTEPS`; in Vanilla and Colored only the first $T-1$ columns are filled, and column $j$ is the output **after step $j+1$** (the initial state is not stored, so prepend `x` yourself) |
| crash status | `crash_status_trajectory` per sample: one `int` per step (the flag your cost writes to `*crash_status`) |
| `top_n_costs_` | $w_k/\eta$ of each top-N sample |

$$
\texttt{top\_n\_costs}[i]=\frac{w_{k_i}}{\eta},\qquad w_k=e^{-(S_k-\rho)/\lambda},\quad \eta=\sum_k w_k
$$

> **In words:** the entry for the $i$-th best rollout $k_i$ is its share of the total weight, a number between 0 and 1.
> If the best rollout's share is close to 1, the new plan is basically that single rollout.

### 4.2 Write them to a file

Writing a CSV decouples your robot or simulation from plotting. This function writes the $(p_x,p_y)$ of every stored
trajectory (adapt the output indices to your system):

```cpp
#include <fstream>

template <class CONTROLLER, class DYN>
void dumpSamples(CONTROLLER& controller, const std::string& path, float x0, float y0)
{
  const auto outputs = controller.getSampledOutputTrajectories();
  const auto crashes = controller.getSampledCrashStatusTrajectories();
  const int n_random = controller.getNumberSampledTrajectories();
  const int steps = controller.getNumTimesteps() - 1;          // columns that are filled
  const int px = static_cast<int>(DYN::DYN_PARAMS_T::OutputIndex::POS_X);
  const int py = static_cast<int>(DYN::DYN_PARAMS_T::OutputIndex::POS_Y);

  std::ofstream file(path);
  file << "sample,kind,step,x,y,crash\n";                     // kind: 1 = random sample, 2 = top-N
  for (size_t i = 1; i < outputs.size(); ++i)                  // index 0: see the caveats
  {
    const int kind = static_cast<int>(i) < n_random ? 1 : 2;
    file << i << "," << kind << ",0," << x0 << "," << y0 << ",0\n";
    for (int j = 0; j < steps; ++j)
    {
      file << i << "," << kind << "," << j + 1 << "," << outputs[i](px, j) << "," << outputs[i](py, j) << ","
           << crashes[i](j) << "\n";                           // crash flag of the step that produced column j
    }
  }
}

// plus the nominal plan, computed on the host (always trustworthy):
//   auto Y = controller.getTargetOutputSeq();  write columns 0..T-1 as kind 0
```

(`crashes[i](0)` is never written by the visualisation kernel, so the flag of the first column is not meaningful; the
CSV simply reports it.) To write the nominal plan, add rows with `kind = 0` from `getTargetOutputSeq()` (column 0 is
the initial output).

### 4.3 Plot them

Save as `plot_samples.py` (needs `numpy` and `matplotlib`):

```python
#!/usr/bin/env python3
"""Plot MPPI samples written by dumpSamples(). Usage:
   plot_samples.py samples.csv out.png [--goal GX GY] [--circle CX CY R]"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("out")
ap.add_argument("--goal", nargs=2, type=float)
ap.add_argument("--circle", nargs=3, type=float, help="obstacle: cx cy radius")
args = ap.parse_args()

data = np.genfromtxt(args.csv, delimiter=",", names=True)
fig, ax = plt.subplots(figsize=(7, 5))
style = {0: ("nominal", "k", 2.5, 1.0), 1: ("random samples", "tab:blue", 0.8, 0.35), 2: ("top-N (lowest cost)", "tab:orange", 1.6, 0.9)}
labelled = set()
for sample in np.unique(data["sample"]):
    rows = data[data["sample"] == sample]
    rows = rows[np.argsort(rows["step"])]
    label, color, width, alpha = style[int(rows["kind"][0])]
    ax.plot(rows["x"], rows["y"], color=color, lw=width, alpha=alpha, label=None if label in labelled else label)
    labelled.add(label)
    crashed = rows[rows["crash"] > 0]
    if len(crashed):
        ax.scatter(crashed["x"], crashed["y"], c="red", s=12, zorder=5, label=None if "crash" in labelled else "crash flag")
        labelled.add("crash")
if args.goal:
    ax.plot(*args.goal, "g*", ms=14, label="goal")
if args.circle:
    ax.add_patch(plt.Circle(args.circle[:2], args.circle[2], color="tab:red", alpha=0.25, label="obstacle"))
ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(loc="best")
fig.savefig(args.out, dpi=120, bbox_inches="tight")
```

```bash
./point_mass_example                       # your program writes samples.csv at a few moments in the run
python3 plot_samples.py samples.csv samples.png --goal 5 0 --circle 2.5 0.3 1.0
```

To see how the picture evolves, dump `samples_000.csv`, `samples_010.csv`, ... every few control steps and make one image
per file (an animation is then one `ffmpeg` call).

### 4.4 How to read the picture

| You see | Likely cause | Try |
|---|---|---|
| samples are a thin bundle around the nominal | noise std-dev too small: the optimiser cannot find anything different | raise `std_dev` ([tuning](tutorial_tuning.md)) |
| samples fan out wildly or pile up at control limits | noise std-dev too large for the control range | lower `std_dev`; use colored/smooth noise |
| top-N (orange) are far from the nominal | the plan is lagging behind better options: too small $\lambda$ or too few iterations, or the cost changed abruptly | check the ESS, raise `max_iter` |
| top-N all hug the nominal, one dominates | weights collapsed (very small $\lambda$) | raise $\lambda$ |
| almost all samples go through an obstacle | the penalty is too weak relative to the goal term, or the horizon is too short to see it | raise the penalty or the horizon |
| red crash flags on the *nominal* | the plan is infeasible; the cost cannot find a way out | add exploration (noise, more rollouts) |
| samples never reach the goal region | horizon too short, control range too small, or $\lambda$ too large | check the CPU replay in Section 3 |
| nothing looks wrong but the real robot disagrees | model mismatch (not an MPPI problem) | compare the predicted output with the measured state; consider Tube-MPPI/RMPPI |

## 5. Caveats and limits (read before trusting a plot)

These come from reading the source and are collected in [known_issues.md](known_issues.md):

- **Index 0 is documented as the optimised plan, but do not rely on it.** `copySampledControlFromDevice` copies the
  nominal control from `control_d_` into slot 0, and in the current source nothing writes `control_d_` (only an
  allocation and that read were found), so slot 0 may hold uninitialised data. Draw the nominal from
  `getTargetOutputSeq()` (host-computed) instead, and start your loop at index 1 as above.
- **Per-step costs of sampled rollouts** (`getSampledCostTrajectories()`) are written with different strides for running and
  terminal costs in the visualisation kernels, and the first step's cost is skipped, so they are unreliable for samples
  after the first. Recompute per-term costs yourself from the output trajectories with your CPU cost (as in Section 3).
- **The visualisation path is the least exercised code.** The only test (`getSampledStateTrajectoriesTest`) checks the
  vector length. In Tube-MPPI and RMPPI the path looks stale (`known_issues.md`); verify it on a known case before using
  it there.
- **Cost.** Enabling samples allocates `OUTPUT_DIM·MAX_TIMESTEPS` floats per stored trajectory, launches a visualisation
  kernel and copies results to the host on a second stream. Keep the percentage small (a few percent) and switch it off
  for production runs.
- **Outputs, not states.** The trajectories are what your dynamics' `stateToOutput` produces; add the quantities you want
  to plot to `OutputIndex`.
- **Random choice.** The random subset is drawn without replacement from the first 98 % of rollouts (above 98 % all
  rollouts are taken in order), so the last ~2 % of rollouts, including the Gaussian sampler's 1 % zero-mean "pure noise"
  rollouts, are never shown.
- **`getSampledNoise()`** returns all $K\cdot T\cdot m$ controls the sampler wrote (after actuator clamping, layout
  `[rollout][time][control]`) and synchronises the stream: use it in offline debugging, never in a control loop.

## 6. Using it with a real-time plant

`BasePlant` never calls `calculateSampledStateTrajectories()` itself. Call it from the control thread, for example in
your plant's `pubFreeEnergyStatistics` override (it runs right after each optimisation), and only every few iterations
so it does not add to the loop time:

```cpp
void pubFreeEnergyStatistics(MPPIFreeEnergyStatistics& fe) override
{
  if (++counter_ % 10 == 0)                 // ~2 Hz at 20 Hz optimisation
  {
    controller_->calculateSampledStateTrajectories();
    latest_samples_ = controller_->getSampledOutputTrajectories();   // hand over to your visualiser thread
  }
}
```

Never call it from another thread while the loop runs (it shares the controller's buffers). See the
[real-time tutorial](tutorial_real_time_plant.md).

See also: [controllers/controller.md](controllers/controller.md#sampled-trajectory-visualisation) (API reference),
[tutorial_tuning.md](tutorial_tuning.md), [known_issues.md](known_issues.md).
