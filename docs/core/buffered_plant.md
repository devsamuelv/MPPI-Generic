# BufferedPlant: plant with sensor buffering

`BufferedPlant<CONTROLLER_T>` extends [`BasePlant`](base_plant.md) with a [`Buffer`](buffer.md) of asynchronously arriving odometry, control, and "extra" scalar measurements. It is for dynamics that need a *history* of past measurements (e.g. models with delayed or learned components whose `checkRequiresBuffer()` returns true): each odometry update interpolates every buffered signal to the odometry timestamp to build the state, and `getSmoothedBuffer` provides a uniformly resampled history window for `model_->updateFromBuffer(...)` before each optimisation.

**Source:** `include/mppi/core/buffered_plant.hpp`

## Class

```cpp
template <class CONTROLLER_T>
class BufferedPlant : public BasePlant<CONTROLLER_T>
{
  BufferedPlant(std::shared_ptr<CONTROLLER_T> controller, int hz, int opt_stide);
  ...
protected:
  Buffer<typename CONTROLLER_T::TEMPLATED_DYNAMICS> buffer_;
  double buffer_time_horizon_ = 2.0;  // how long to store values in the buffer [s]
  double buffer_tau_ = 1.0;           // length of history window for the smoothed buffer [s]
  double buffer_dt_ = 0.02;           // spacing of resampled history points [s]
};
```

The dynamics class must define `buffer_trajectory`, `control_array`, `stateFromMap(std::map<std::string,float>)`, and (for the loop) `checkRequiresBuffer()` / `updateFromBuffer(buffer_trajectory)` – see [`../dynamics/README.md`](../dynamics/README.md).

Constructor forwards `(controller, hz, opt_stide)` (parameter name is misspelt in source) to `BasePlant`.

## Methods

| Method | Behaviour |
|--------|-----------|
| `updateExtraValue(const std::string& name, float value, double time)` | Insert an additional named scalar measurement (e.g. `"STEERING_ANGLE"`) into the buffer. |
| `updateControls(c_array& control, double time)` | Insert the applied control at `time` (exposed to the state map as `CONTROL_i`). |
| `updateOdometry(Eigen::Vector3f& pos, Eigen::Quaternionf& quat, Eigen::Vector3f& vel, Eigen::Vector3f& omega, double time)` | Insert odometry, then `smoothed = buffer_.getInterpState(time)`, `state = controller_->model_->stateFromMap(smoothed)`, and call `BasePlant::updateState(state, time)` – i.e. the state time is the **odometry time**; any other source that is older is held at its latest value, any newer is interpolated back to `time`. Triggers control publication via `updateState`. |
| `getInterpState(double time)` | `buffer_.getInterpState(time)` (map of named floats). |
| `updateParameters()` (override) | `buffer_.cleanBuffers(getStateTime(), buffer_time_horizon_)` then `BasePlant::updateParameters()`. Called each loop iteration, so old data is purged automatically. |
| `getSmoothedBuffer(double latest_time)` (override) | `buffer_.getSmoothedBuffer(latest_time, buffer_tau_, buffer_dt_)`; used by `runControlIteration` when the model requires a buffer. |
| `cleanBuffers(double time)`, `clearBuffers()` | Manual purge/clear. |
| `getBufferDt()`, `setBufferDt(double)` | Access `buffer_dt_`. (`buffer_tau_` and `buffer_time_horizon_` have no setters; change them in a subclass.) |

## Data flow

```mermaid
sequenceDiagram
    participant S as Sensor threads
    participant BP as BufferedPlant
    participant B as Buffer
    participant L as Control loop thread
    S->>BP: updateControls / updateExtraValue
    BP->>B: time-sorted insert
    S->>BP: updateOdometry(pos, quat, vel, omega, t)
    BP->>B: insert
    BP->>B: getInterpState(t)
    B-->>BP: std::map name -> float
    BP->>BP: state = model.stateFromMap(map), then BasePlant.updateState(state, t)
    L->>BP: updateParameters()
    BP->>B: cleanBuffers(state_time, horizon)
    L->>BP: getSmoothedBuffer(t_state)
    BP->>B: getSmoothedBuffer(t, tau, dt)
    B-->>L: buffer_trajectory (steps = tau/dt + 1)
    L->>L: model.updateFromBuffer(buffer_trajectory)
```

## Gotchas

* `updateOdometry` and `updateControls` take **non-const lvalue references**; pass named variables.
* `cleanBuffers` is called from `updateParameters()` in the control thread while sensor threads insert; `Buffer` guards both with its mutex.
* If fewer than `buffer_tau_` seconds of odometry have been received, `Buffer::getSmoothedBuffer` returns an empty map (and prints a message), so the model's `updateFromBuffer` receives empty data until enough history exists.
