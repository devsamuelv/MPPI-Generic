# Tutorial: Running MPPI in Real Time with a `BasePlant`

Calling `computeControl()` in a simple loop (as in [getting-started.md](getting-started.md)) is fine in simulation. On a
robot the optimisation takes real time, state estimates arrive asynchronously, and the actuators need a command at
every estimate, not only when an optimisation finishes. `BasePlant` handles this for you. This tutorial wires the
[point-mass controller](tutorial_custom_system.md) into a plant, runs it against a simulated "robot", and then shows
what to replace with real hardware.

**Source:** `include/mppi/core/base_plant.hpp`, `tests/mppi_core/base_plant_tester.cu`. The reference description is in
[core/base_plant.md](core/base_plant.md); this page is the how-to. The code below follows the pattern of the repository's
`TestPlant` but **has not been compiled** (no CUDA toolchain was available when it was written).

## 1. What the plant does for you

| Problem on a real robot | What `BasePlant` does |
|---|---|
| Optimisation takes tens of ms, but the robot needs commands at the state-estimator rate | two threads: one optimises continuously, the other (your estimator callback) calls `updateState` and gets a fresh command each time |
| The plan was computed for a state that is already old when it is finished | the plan is time-stamped with the state it started from; commands are interpolated at the *current* time |
| Control is only an open-loop plan | the DDP feedback correction (if enabled) is added at publish time |
| Compute time varies | the amount the plan is shifted each iteration is derived from the state timestamps, not from a fixed assumption |
| Costs, noise or model parameters change on-line | thread-safe setters; changes are applied between optimisations |
| You need timing numbers | running averages of optimisation, feedback and loop time |

```mermaid
sequenceDiagram
    participant E as Estimator thread (your code)
    participant P as Plant
    participant C as Control thread (runControlLoop)
    participant G as MPPI controller + GPU
    E->>P: updateState(x, t1)
    P-->>C: new state is available
    C->>G: computeControl(x, stride)
    Note over E,C: optimising (takes tens of ms)
    E->>P: updateState(x, t2)
    P->>E: pubControl(u from previous plan at t2) 
    G-->>C: control / state trajectories
    C->>P: setSolution(plan, timestamp = t1)
    E->>P: updateState(x, t3)
    P->>E: pubControl(u from new plan at t3 - t1 + feedback)
```

## 2. How it decides things

**Stride.** When the loop starts an optimisation from a state with timestamp $t_s$, and the previous optimisation used a
state stamped $t_u$, the plan is first shifted by

$$
s=\max\!\Big(\operatorname{round}\!\big(\tfrac{t_s-t_u}{\Delta t}\big),\; s_{\text{target}}\Big)
$$

> **In words:** shift the plan by the number of controller steps ($\Delta t$ = the controller's time step) that really
> elapsed since the last optimisation, but by at least the configured stride $s_{\text{target}}$. If the optimiser falls
> behind, the plan is advanced further so that it still starts at the right moment.

**Publishing.** On every `updateState(x, t)`, if a solution exists and $t$ lies inside it, the plant computes
$r=t-t_u$ (time since the solution's start state), interpolates the planned control between its two neighbouring
steps, adds feedback, clamps to the actuator limits, and calls your `pubControl`:

$$
u(t)=(1-a)\,\bar u_{i}+a\,\bar u_{i+1}+u_{\text{fb}},\qquad i=\lfloor r/\Delta t\rfloor,\quad a=\tfrac{r}{\Delta t}-i
$$

> **In words:** the plan is a list of controls every $\Delta t$ seconds; for a time in between, blend the two nearest
> ones linearly. $u_{\text{fb}}$ is the feedback correction (zero unless feedback is enabled).

Two consequences:

- **The horizon must be longer than your latency.** The plan only covers $r<\Delta t\,T$ seconds, and the interpolation
  reads step $i+1$. Choose $\Delta t\cdot T$ well above the optimisation time plus the state age, and in particular keep
  $r<\Delta t\,(T-1)$ (see [known_issues.md](known_issues.md)). Outside the window, nothing is published.
- **Commands go out at the *estimator* rate**, not the optimisation rate.

## 3. Step 1: derive a plant

Six functions are pure virtual. Everything else is inherited.

| Function | What to do on a robot |
|---|---|
| `pubControl(const c_array& u)` | send `u` to the actuators. Called from inside `updateState`, i.e. on *your estimator thread* |
| `pubNominalState(const s_array& s)` | optional debugging output (only called after `setDebugMode(true)`) |
| `pubFreeEnergyStatistics(MPPIFreeEnergyStatistics& fe)` | optional diagnostics, called after every optimisation (control thread) |
| `checkStatus()` | return `0` normal, `1` no data / wrong, `2` stop. Stored in `status_`; the base class does **not** act on `2`, you must |
| `getCurrentTime()` | current time in your clock |
| `getPoseTime()` | timestamp of the latest pose |

Times are **robot time** (the timestamps of your state estimates), so a simulator can run faster or slower than wall
clock; only differences between timestamps matter.

```cpp
#include <mppi/core/base_plant.hpp>

// CONTROLLER is the VanillaMPPIController type from the point-mass tutorial.
class PointMassPlant : public BasePlant<CONTROLLER>
{
public:
  PointMassPlant(std::shared_ptr<CONTROLLER> controller, int hz, int optimization_stride)
    : BasePlant<CONTROLLER>(controller, hz, optimization_stride)
  {
  }

  // Called by updateState(); on a robot this sends the command to the motors.
  void pubControl(const c_array& u) override
  {
    latest_u_ = u;
  }
  void pubNominalState(const s_array& s) override
  {
  }
  void pubFreeEnergyStatistics(MPPIFreeEnergyStatistics& fe) override
  {
  }
  int checkStatus() override
  {
    return 0;
  }
  double getCurrentTime() override
  {
    return robot_time_;
  }
  double getPoseTime() override
  {
    return robot_time_;
  }

  c_array latest_u_ = c_array::Zero();
  double robot_time_ = 0.0;
};
```

(`c_array` and `s_array` are the control and state vector types re-exported by `BasePlant`.)

## 4. Step 2: build the controller and the plant

The plant takes a `std::shared_ptr` to the controller and uses `controller_->model_` and `controller_->cost_`. Create
the components first, then the controller, then the plant, so that they are destroyed in the opposite order. Enable the
feedback controller if you want the plant to add it.

```cpp
const float dt = 0.05f;
DYN model(/*drag=*/0.1f);
for (int i = 0; i < DYN::CONTROL_DIM; i++) { model.control_rngs_[i].x = -3.0f; model.control_rngs_[i].y = 3.0f; }
COST cost;
SAMPLER::SAMPLING_PARAMS_T sampler_params;
for (int i = 0; i < DYN::CONTROL_DIM; i++) { sampler_params.std_dev[i] = 1.0f; }
SAMPLER sampler(sampler_params);

FB fb(&model, dt);
auto fb_params = fb.getParams();                 // tracking weights for the DDP feedback law
fb_params.Q.diagonal() << 50, 50, 10, 10;
fb_params.Q_f = DYN::dfdx::Identity();
fb_params.R = FB::square_control_matrix::Identity();
fb.setParams(fb_params);

auto controller = std::make_shared<CONTROLLER>(&model, &cost, &fb, &sampler, dt, /*max_iter=*/1, /*lambda=*/1.0f,
                                               /*alpha=*/0.0f);
auto params = controller->getParams();
params.dynamics_rollout_dim_ = dim3(64, 1, 1);
params.cost_rollout_dim_ = dim3(64, 1, 1);
controller->setParams(params);
controller->initFeedback();                      // after fb.setParams: DDP is set up from the current weights

const int hz = 20;                               // optimisation rate = 1 / dt for a stride of one step
PointMassPlant plant(controller, hz, /*optimization_stride=*/1);
plant.setLogLevel(mppi::util::LOG_LEVEL::WARNING);
```

`hz` and `optimization_stride`: after each optimisation the loop waits until a state stamped at least
`optimization_stride / hz` seconds later has arrived. With $\Delta t=0.05$ s, `hz = 20` and stride 1 means "re-plan every
controller step". A smaller `hz` re-plans less often (cheaper), a larger stride shifts the plan by more steps each time.

## 5. Step 3: run the loop

`runControlLoop(&alive)` blocks until `alive` becomes false, so run it on its own thread. Your estimator (or here, the
simulator) calls `updateState(state, time)` whenever a new estimate is available.

```cpp
std::atomic<bool> alive(true);
std::thread control_thread([&]() {
  try
  {
    plant.runControlLoop(&alive);
  }
  catch (const std::exception& e)            // the plant throws if the controller returns NaNs
  {
    std::cerr << "control loop stopped: " << e.what() << std::endl;
  }
});

// ---- simulated robot, 100 Hz, deliberately with MORE drag than the controller's model ----
DYN sim(/*drag=*/0.3f);
DYN::state_array x = sim.getZeroState(), x_next, xdot;
DYN::output_array y;
const double sim_dt = 0.01;
double t = 0.0;

plant.robot_time_ = t;
plant.updateState(x, t);                      // the loop starts once the first state has arrived
for (int k = 0; k < 500; ++k)
{
  std::this_thread::sleep_for(std::chrono::milliseconds(10));  // run the simulation in real time
  DYN::control_array u = plant.latest_u_;                      // last command published by the plant
  sim.enforceConstraints(x, u);
  sim.step(x, x_next, xdot, u, y, t, sim_dt);
  x = x_next;
  t += sim_dt;

  plant.robot_time_ = t;
  plant.updateState(x, t);                    // publishes a new command via pubControl
}

alive.store(false);                           // always stop the loop before destroying anything
control_thread.join();
std::cout << "final state " << x.transpose() << ", mean optimisation time " << plant.getAvgOptimizationTime()
          << " ms" << std::endl;
```

The simulated system differs from the controller's model (drag $0.3$ versus $0.1$). That is the situation feedback is
for: the plan assumes a slightly different system, and the feedback term corrects the discrepancy at the estimator rate.
Compare runs with `controller->initFeedback()` removed to see the difference.

## 6. Moving to a real robot

| Replace | With |
|---|---|
| the simulator loop | your state-estimator callback calling `plant.updateState(x, stamp)` with a monotonically increasing `stamp` |
| `latest_u_ = u` in `pubControl` | the call that sends `u` to the actuators (keep it short: it runs on the estimator thread) |
| `robot_time_` | the clock of your stamps (`getCurrentTime`) and the latest pose stamp (`getPoseTime`) |
| `checkStatus()` | real health checks; on `2` stop the robot yourself |

If the dynamics model needs a history of measurements (`checkRequiresBuffer()`), use `BufferedPlant`
([core/buffered_plant.md](core/buffered_plant.md)), which also builds the state for you from asynchronous odometry,
control and extra-value streams.

**Changing parameters on-line** is thread safe: call `plant.setCostParams(p)`, `setDynamicsParams`,
`setControllerParams` or `setSamplerParams` from any thread; the control thread applies them between optimisations, so a
parameter change never races with a running kernel.

## 7. Sizing and monitoring

Choose the numbers in this order:

1. **Optimisation time $\tau$** — `plant.getAvgOptimizationTime()` (ms, running average; the feedback solve is timed
   separately). Tune $K$ and block sizes for speed first ([tuning tutorial](tutorial_tuning.md)).
2. **Horizon** — make $\Delta t\cdot T$ comfortably larger than $\tau$ plus the age of the state estimates (rule of
   thumb: at least a few times that), and keep $\Delta t$ small enough that the model is accurate over one step.
3. **`hz` and stride** — if $\tau$ is longer than `stride / hz`, the loop simply runs back-to-back and the stride grows
   automatically; if you want a *fixed* re-plan rate choose `hz` so that `stride / hz` $>\tau$.

Check at run time that commands keep flowing: if `pubControl` stops being called, the plan has expired (latency greater
than the horizon) or no new timestamps are arriving.

## 8. Pitfalls

- **Timestamps must increase.** A control is published only when `time` is newer than the state used for the last
  solution; a repeated timestamp publishes nothing and does not start a new optimisation.
- **Non-finite states are ignored silently**, but non-finite *controller output* makes the control thread throw. An
  uncaught exception on a `std::thread` terminates the process, hence the `try/catch` above.
- **`checkStatus() == 2` does not stop anything** by itself.
- **`updateState` runs on your thread and calls `pubControl`:** do not block in it, and note that it writes the state
  without taking the plant's lock (see [core/base_plant.md](core/base_plant.md#gotchas)).
- **Use a separate model object for a simulator** (as above); the controller's `model_` is used by the control thread.
- **Always set `alive` to false and join** before destroying the plant, controller or components; the waiting loops have
  no timeout.
- **Tube-MPPI and RMPPI:** `BasePlant` already calls `updateImportanceSamplingControl` and `slideControlSequence` before
  each `computeControl` (and `computeFeedback` when feedback is enabled), so you do not call them yourself
  ([choosing a controller](tutorial_choosing_controller.md)). Both controllers enable feedback in their constructors and
  call `initTrackingController()` there, so set the DDP weights (`fb.setParams`) **before** constructing them; no
  `initFeedback()` call is needed.
- **Startup:** `runControlLoop` resets the plant's state to its initial (zero) state when it starts. If you send a first
  estimate before the thread has started it may be overwritten; keep streaming estimates (the next one replaces it) or
  start the loop first.

See also: [core/base_plant.md](core/base_plant.md) (every member), [core/buffered_plant.md](core/buffered_plant.md),
[tutorial_choosing_controller.md](tutorial_choosing_controller.md).
