# BasePlant: real-time control loop around a controller

`BasePlant<CONTROLLER_T>` is the abstract adapter between a robot/simulator and an MPPI controller. The user derives from it, implements the publishing/time/status virtuals, feeds in state estimates with `updateState`, and runs `runControlLoop` (usually on its own thread). The plant slides the previous solution, calls `controller_->computeControl`, stores the solution, and (on each new state) publishes a feedback-corrected control interpolated from the latest solution. It is a global-namespace class (not in `mppi::`).

**Source:** `include/mppi/core/base_plant.hpp`

## Template requirements

`CONTROLLER_T` must be a controller (see [`../controllers/README.md`](../controllers/README.md)) exposing these typedefs/members, which `BasePlant` re-exports:

| Alias in `BasePlant` | From `CONTROLLER_T` |
|----------------------|---------------------|
| `c_array`, `c_traj` | `control_array`, `control_trajectory` |
| `s_array`, `s_traj` | `state_array`, `state_trajectory` |
| `o_array`, `o_traj` | `output_array`, `output_trajectory` |
| `DYN_T`, `DYN_PARAMS_T` | `TEMPLATED_DYNAMICS`, `DYN_T::DYN_PARAMS_T` |
| `COST_T`, `COST_PARAMS_T` | `TEMPLATED_COSTS`, `COST_T::COST_PARAMS_T` |
| `CONTROLLER_PARAMS_T` | `TEMPLATED_PARAMS` |
| `SAMPLER_T`, `SAMPLER_PARAMS_T` | `TEMPLATED_SAMPLING`, `TEMPLATED_SAMPLING_PARAMS` |
| `FB_STATE_T` | `TEMPLATED_FEEDBACK::TEMPLATED_FEEDBACK_STATE` |
| `TEMPLATED_CONTROLLER` | `CONTROLLER_T` |
| `buffer_trajectory` | `std::map<std::string, Eigen::VectorXf>` |

Controller members used: `model_` (`getParams`, `setParams`, `getZeroState`, `checkRequiresBuffer`, `updateFromBuffer`, `stream_`, `stateFromMap` in the buffered plant), `cost_` (`getParams`, `setParams`), `setParams`, `setSamplingParams`, `setLogger`, `setLogLevel`, `getDt`, `getNumTimesteps`, `interpolateState`, `getCurrentControl`, `updateImportanceSamplingControl`, `slideControlSequence`, `computeControl`, `getFreeEnergyStatistics`, `getControlSeq`, `getTargetStateSeq`, `getTargetOutputSeq`, `getFeedbackEnabled`, `computeFeedback`, `getFeedbackState`, `computeFeedbackPropagatedStateSeq`, `resetControls`.

## Construction

```cpp
BasePlant(std::shared_ptr<CONTROLLER_T> controller, int hz, int optimization_stride);
virtual ~BasePlant() = default;
```

* `hz`: nominal control rate (Hz) – the loop waits for `optimization_stride/hz` seconds of *robot time* per iteration.
* `optimization_stride`: minimum number of control timesteps to slide the plan per iteration (default member 1).
* Initialises `control_traj_`, `state_traj_` to zero, copies the model and cost params into `dynamics_params_` / `cost_params_`, sets `init_state_`/`state_` to `model_->getZeroState()`, and creates an `mppi::util::MPPILogger`, forwarded to the controller (`setLogger`).

The `controller_` member (`std::shared_ptr<CONTROLLER_T>`) is public.

## Pure virtuals the user must implement

| Method | Purpose |
|--------|---------|
| `void pubControl(const c_array& u)` | Apply the control to the platform. Called from `updateState` on every new state inside the current plan. |
| `void pubNominalState(const s_array& s)` | Publish the nominal target state (only when `debug_mode_`). |
| `void pubFreeEnergyStatistics(MPPIFreeEnergyStatistics& fe_stats)` | Called after every optimisation with the controller's free-energy stats. |
| `int checkStatus()` | `0` normal, `1` something wrong, `2` stop immediately (stored in `status_` after each optimisation; not otherwise acted on by the base class). |
| `double getCurrentTime()` | Current time (robot/simulation time, not necessarily wall time). |
| `double getPoseTime()` | Timestamp of most recent pose. |

`virtual double getStateTime()` returns `state_time_` and may be overridden.

## Timing model

Two clocks are distinguished:

* **Robot time**: timestamps from the state estimator (`state_time_`, `last_used_state_update_time_`; atomics). Used to decide *how far to slide* the plan and when to publish.
* **Wall clock**: `std::chrono::steady_clock` for profiling (`optimization_duration_`, `feedback_duration_`, `optimize_loop_duration_`, `sleep_duration_` in ms and running averages `avg_*_time_ms_`).

Running average update, with $n$ = `num_iter_`: $\bar a_n=\frac{n-1}{n}\bar a_{n-1}+\frac1n a_n$ (`prev_iter_percent = (num_iter_-1.0)/num_iter_`).

Stride of the sliding plan after a new state at time $t_s$ and last used state time $t_u$ (`dt = temp_last_state_time - temp_last_used_state_update_time`):

$$
s_{\text{last}}=\max\!\Big(\operatorname{round}\!\big(\tfrac{t_s-t_u}{\Delta t}\big),\;s_{\text{target}}\Big),
$$

> **In words:** the plan is shifted by the number of control steps that elapsed between state updates, but by at least the configured target stride.

with $\Delta t$ = `controller_->getDt()` and $s_{\text{target}}$ = `optimization_stride_`; on the first iteration `dt=0`, `last_optimization_stride_=0`.

## Control iteration

```mermaid
flowchart TD
    A["runControlIteration(is_alive)"] --> B{"is_alive?"}
    B -- no --> Z["return"]
    B -- yes --> C["wait (usleep 50us) until state time != last used state time<br/>(skip on first iteration if a state was received)"]
    C --> D["updateParameters()"]
    D --> E["lock access_guard_: copy state_, state_time_"]
    E --> F{"state finite?"}
    F -- no --> Z
    F -- yes --> G{"model->checkRequiresBuffer()"}
    G -- yes --> H["model->updateFromBuffer(getSmoothedBuffer(state_time)) ; cudaStreamSynchronize(model stream)"]
    G -- no --> I["status = checkStatus()"]
    H --> I
    I --> J["compute last_optimization_stride_"]
    J --> K{"0 < stride < num_timesteps"}
    K -- yes --> L["controller.updateImportanceSamplingControl(state, stride)<br/>controller.slideControlSequence(stride)"]
    K -- no --> M
    L --> M["controller.computeControl(state, stride)"]
    M --> N["fetch control / state / output trajectories (throw std::runtime_error if NaN/Inf)"]
    N --> O["if feedback enabled: computeFeedback(state), feedback_state"]
    O --> P["setSolution(...) ; status_ ; pubFreeEnergyStatistics"]
    P --> Q["controller.computeFeedbackPropagatedStateSeq(); update timing averages"]
```

`runControlLoop(std::atomic<bool>* is_alive)`:

1. `state_ = init_state_; u_ = init_u_; controller_->resetControls();`
2. While alive: compute `wait_until_real_time` (unused), call `runControlIteration`, then busy-wait with `usleep(50)` (calling `updateParameters()` each poll) until `getStateTime() >= last_used_state_update_time_ + optimization_stride_/hz_`, and update `sleep_duration_` / `avg_sleep_time_ms_`.

So the loop is paced by the *state stream*, not by a wall-clock timer: a new optimisation starts once a state at least `stride/hz` seconds newer than the previous one arrives.

## `updateState(Eigen::Ref<s_array> state, double time)`

Called by the state-estimator thread (may be overridden; `BufferedPlant::updateOdometry` calls it):

1. Stores `state_ = state`, `state_time_ = time`, `has_received_state_ = true` (**not** guarded by `access_guard_`).
2. If no optimisation has run (`num_iter_ == 0`) return.
3. $t_{\text{since}}=$ `time - last_used_state_update_time_`. If $t_{\text{since}}>0$ and `time` is within `[t_u, t_u + dt*num_timesteps)` the plan is valid at this time: the nominal target state is `controller_->interpolateState(state_traj_, t_since)` and `pubControl(controller_->getCurrentControl(state, t_since, target_nominal_state, control_traj_, feedback_state_))` is invoked (open-loop plan + feedback gains). If `debug_mode_`, `pubNominalState(target)` too.

Control is therefore published at the state-estimator rate, not the optimisation rate.

## Solution hand-off

`virtual void setSolution(state_seq, control_seq, output_seq, fb_state, double timestamp)`: sets `last_used_state_update_time_ = timestamp`, then under `access_guard_` stores `state_traj_`, `output_traj_`, `control_traj_`, `feedback_state_` and increments `num_iter_`. Getters: `getStateTraj()`, `getControlTraj()`, `getFeedbackState()` (not locked), `getState()` (locked copy of `state_`).

## Parameter hand-off (thread-safe updates)

Each of dynamics, cost, controller and sampler params has a mutex-guarded stored copy and an atomic "new" flag.

| Setter (any thread) | Getter used by the loop | Flag query |
|---------------------|-------------------------|------------|
| `setDynamicsParams(const DYN_PARAMS_T&)` | `getNewDynamicsParams(bool set_flag=false)` | `hasNewDynamicsParams()` |
| `setCostParams(const COST_PARAMS_T&)` | `getNewCostParams(bool set_flag=false)` | `hasNewCostParams()` |
| `setControllerParams(const CONTROLLER_PARAMS_T&)` | `getNewControllerParams(bool)` | `hasNewControllerParams()` |
| `setSamplerParams(const SAMPLER_PARAMS_T&)` | `getNewSamplerParams(bool)` | `hasNewSamplerParams()` |

The `getNew*Params(set_flag)` functions set the flag to `set_flag` (default clear) and return the stored params. `virtual bool updateParameters()` (called at the start of each iteration and while waiting) applies pending params: `cost_->setParams`, `model_->setParams`, `controller_->setParams`, `controller_->setSamplingParams`; returns whether any changed. Because it is called only from the control thread between optimisations, parameter changes never race with a running kernel. (Controller-parameter changes made by `controller_->setParams` run in the control thread.)

## Other API

| Member | Description |
|--------|-------------|
| `setState`, `setControl`, `setDebugMode(bool)` | Direct setters (`setState`/`setControl` are unguarded). |
| `resetStateTime()` | Sets `last_used_state_update_time_ = -1` so the next state is treated as new. |
| `getAvgOptimizationTime()` | `avg_optimize_time_ms_` (ms). |
| `getTargetOptimizationStride()`, `setTargetOptimizationStride(int)`, `getLastOptimizationStride()` | Stride accessors. |
| `getHz()/setHz(int)`, `getVisualizationHz()/setVisualizationHz(int)` | Loop rate (visualisation rate default 5, informational). |
| `virtual buffer_trajectory getSmoothedBuffer(double)` | Default throws `std::logic_error("Invalid dynamics with current plant, it requires the buffered plant")`; overridden by [`BufferedPlant`](buffered_plant.md). |
| `setLogger`, `setLogLevel`, `getLogger` | Forward to the controller too. |

## Minimal subclass

For a step-by-step walkthrough with a simulated robot, see [../tutorial_real_time_plant.md](../tutorial_real_time_plant.md).

```cpp
class MyPlant : public BasePlant<MyController>
{
public:
  using BasePlant<MyController>::BasePlant;
  void pubControl(const c_array& u) override { robot.apply(u); }
  void pubNominalState(const s_array& s) override {}
  void pubFreeEnergyStatistics(MPPIFreeEnergyStatistics& fe) override {}
  int checkStatus() override { return 0; }
  double getCurrentTime() override { return clock.now(); }
  double getPoseTime() override { return pose_time; }
};

auto plant = std::make_shared<MyPlant>(controller, /*hz=*/50, /*stride=*/1);
std::atomic<bool> alive{true};
std::thread t([&] { plant->runControlLoop(&alive); });
// estimator thread: plant->updateState(x, stamp);
```

(Tests in `tests/` use the same pattern with a mock plant.)

## Gotchas

* `updateState` writes `state_`/`state_time_` without taking `access_guard_`, while `runControlIteration` reads them under it (the time is atomic; the state array is not).
* `runControlIteration` throws `std::runtime_error` if the controller returns non-finite control/state/output sequences, but silently returns (no solution update) if the *input* state is non-finite.
* `checkStatus()` values are recorded in `status_` but the base class never stops the controller on status `2`.
* The waiting loops poll with `usleep(50)` and have no timeout; stop them by setting `*is_alive=false`.
