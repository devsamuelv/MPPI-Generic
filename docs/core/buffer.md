# Buffer: time-sorted measurement buffers with interpolation

`Buffer<DYN_T>` stores time-stamped odometry (position, orientation quaternion, linear velocity, angular velocity), applied controls, and arbitrary named scalar signals. Messages may arrive out of order; they are kept sorted by time. Any signal can be queried at an arbitrary time with linear interpolation (spherical for the quaternion), and a uniformly sampled history window can be extracted for dynamics that need delayed measurements. Used by [`BufferedPlant`](buffered_plant.md). Global namespace, header only.

**Source:** `include/mppi/core/buffer.hpp`

## `BufferMessage<T>`

```cpp
template <class T> struct BufferMessage {
  double time = -1;
  T data;
  bool required = true;   // never read by Buffer
  BufferMessage(double time, T data);
};
```

## `Buffer<DYN_T>`

`DYN_T` supplies `buffer_trajectory` (the result type of `getSmoothedBuffer`, a `std::map<std::string, Eigen::VectorXf>`) and `control_array`.

Internal storage (private, all guarded by `buffer_guard_`, a `std::mutex`):

| Member | Type |
|--------|------|
| `prev_position_` | `std::list<BufferMessage<Eigen::Vector3f>>` |
| `prev_quaternion_` | `std::list<BufferMessage<Eigen::Quaternionf>>` |
| `prev_velocity_`, `prev_omega_` | `std::list<BufferMessage<Eigen::Vector3f>>` |
| `prev_controls_` | `std::list<BufferMessage<c_array>>` |
| `prev_extra_` | `std::map<std::string, std::list<BufferMessage<float>>>` |

Each list is ascending in time (front = oldest).

### Insertion

* `updateExtraValue(name, value, time)`, `updateControls(control, time)`, `updateOdometry(pos, quat, vel, omega, time)`: lock, then `insertionSort` into the relevant list(s). (`updateOdometry` inserts the same timestamp into the four odometry lists, which stay aligned.)
* `static insertionSort<T>(list, time, val)`: scans from the newest element backwards and inserts after the first element with `it->time < time`; if none is older it pushes to the front. Elements with an equal timestamp are inserted *before* the existing one (strict `<`). Typically O(1) because messages arrive nearly in order.

### Interpolation

`static interp(list, time)` (generic `T`, plus an `Eigen::Quaternionf` overload):

* Empty list → `T()` (Identity for the quaternion).
* Walk from the newest element backwards to the first element $a$ with `a.time <= time`; let $b$ be the next newer element.
* If `time` is newer than the newest sample (no later sample) → return the newest value (**hold**).
* If `time` is older than the oldest sample → return the oldest value.
* Otherwise, with $\alpha=\operatorname{clamp}\!\big(\frac{t-t_a}{t_b-t_a},0,1\big)$:

$$
v(t)=(1-\alpha)\,v_a+\alpha\,v_b\quad(\text{vectors/floats/controls}),\qquad
q(t)=\operatorname{slerp}(q_a,q_b;\alpha)\quad(\text{quaternion}).
$$

> **In words:** between two stored samples, $\alpha$ says how far along ($0$ = first sample $a$, $1$ = second sample $b$). Vectors are blended linearly; rotations use slerp, which blends along the shortest rotation.

### `getInterpState(double time) -> std::map<std::string,float>`

Locks, returns an empty map if no positions are stored, otherwise interpolates every signal to `time` and flattens it into named floats:

| Keys | Source |
|------|--------|
| `POS_X`, `POS_Y`, `POS_Z` | position |
| `Q_W`, `Q_X`, `Q_Y`, `Q_Z` | slerped quaternion |
| `ROLL`, `PITCH`, `YAW` | `mppi::math::Quat2EulerNWU` of the interpolated quaternion |
| `VEL_X`, `VEL_Y`, `VEL_Z` | linear velocity |
| `OMEGA_X`, `OMEGA_Y`, `OMEGA_Z` | angular velocity |
| `CONTROL_0 … CONTROL_{n-1}` | interpolated applied control (zeros if no controls were stored: `c_array()` is uninitialised for Eigen fixed vectors – populate controls before use) |
| any name given to `updateExtraValue` | interpolated extra scalar |

The dynamics' `stateFromMap` consumes this map to build the state vector.

### `getSmoothedBuffer(latest_time, buffer_tau, buffer_dt) -> buffer_trajectory`

Builds a uniformly sampled window of all the keys above ending at `latest_time`:

1. `start_vals = getInterpState(latest_time)` defines the key set.
2. If the odometry history span `newest - oldest < buffer_tau`, prints "not enough time for buffer, returning early …" and returns an **empty** map.
3. `steps = int(buffer_tau / buffer_dt + 1)`; each key gets an `Eigen::VectorXf(steps)`; sample $i=0..steps-1$ is the interpolated value at

$$
t_i = t_{\text{latest}}-(\text{steps}-1)\,\Delta t_{buf}+i\,\Delta t_{buf},
$$

> **In words:** sample times are evenly spaced by $\Delta t_{buf}$ and end exactly at the latest time.

so the last element equals the value at `latest_time` (oldest first).

With the plant defaults ($\tau=1.0$ s, $\Delta t_{buf}=0.02$ s) this is 51 samples per key.

### Maintenance and accessors

| Method | Description |
|--------|-------------|
| `cleanBuffers(time, horizon)` | Under lock, for every list erase the leading elements with `msg.time < time - horizon` (`cleanList`). |
| `clearBuffers()` | Clear all lists and extra map. |
| `getPrevPositionList()`, `getPrevQuaternionList()`, `getPrevVelocityList()`, `getPrevOmegaList()`, `getPrevControlList()`, `getPrevExtraList()` | Return **copies** of the lists (not locked). |
| `getLatestOdomTime()`, `getOldestOdomTime()` | Time of newest / oldest stored position (0 if empty; not locked). |

```mermaid
flowchart LR
    IN["updateOdometry / updateControls / updateExtraValue"] --> SORT["insertionSort (time-ordered list)"]
    SORT --> L["lists: position, quaternion, velocity, omega, controls, extra[name]"]
    L --> INTERP["interp(list, t): linear / slerp, hold at ends"]
    INTERP --> MAP["getInterpState -> map name -> float"]
    MAP --> SB["getSmoothedBuffer: steps = tau/dt + 1 samples"]
    MAP --> ST["model.stateFromMap -> state"]
    L --> CLEAN["cleanBuffers(time, horizon)"]
```

## Gotchas

* `getSmoothedBuffer` dereferences `prev_position_.rbegin()` without checking emptiness; call it only after odometry has been received (the `BufferedPlant` loop does so only once a state exists).
* `getPrev*List` and `getLatestOdomTime`/`getOldestOdomTime` do not lock the mutex.
* Interpolation holds the **newest** value when queried beyond the newest sample, the oldest when before the oldest; sources with different latencies are therefore held (not extrapolated).
* `updateControls` takes a non-const reference.
