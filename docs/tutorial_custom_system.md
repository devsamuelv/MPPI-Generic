# Tutorial: Your Own Dynamics and Cost Function

This tutorial builds a complete MPPI controller for a new system in three small files:

| File | Contents |
|---|---|
| `point_mass_dynamics.cuh` | the dynamics model (`PointMassDynamics`) |
| `point_mass_cost.cuh` | the cost function (`PointMassCost`) |
| `point_mass_example.cu` | assembles the controller and runs a closed loop |

**What we control:** a 2-D point mass pushed by an acceleration command, with linear air drag. The task is to reach a
goal point while staying out of a circular obstacle.

**Background.** [getting-started.md](getting-started.md) shows a ready-made example, [theory.md](theory.md) explains
what the controller does with your model and cost, and the full reference for the two base classes is in
[dynamics_base.md](dynamics/dynamics_base.md) and [cost_base.md](cost_functions/cost_base.md). The code below follows
the repository's own `DoubleIntegratorDynamics`/`CartpoleQuadraticCost` pattern, but the files are new and **have not
been compiled by the doc authors** (no CUDA toolchain was available); if the compiler disagrees with this page, trust
the compiler and the bundled models in `include/mppi/dynamics/` and `include/mppi/cost_functions/`.

```mermaid
flowchart LR
    U["controls u (2 accelerations)"] --> D["PointMassDynamics<br/>x_dot = f(x, u)"]
    D --> X["state x: px, py, vx, vy"]
    X --> Y["output y (here a copy of x)"]
    Y --> C["PointMassCost<br/>q(y), terminal(y)"]
    C --> S["trajectory cost S_k"]
```

Each of the thousands of simulated trajectories calls your dynamics once per step (on the GPU) and then your cost once
per step; the controller does the rest.

## 1. The model

State $x=(p_x,p_y,v_x,v_y)$ and control $u=(a_x,a_y)$ (accelerations). With drag coefficient $c$:

$$
\dot p = v,\qquad \dot v = u - c\,v
$$

> **In words:** position changes at the current velocity; velocity changes by the commanded acceleration minus a drag
> force that slows the mass in proportion to its speed.

The library integrates this with explicit Euler, $x_{t+1}=x_t+\dot x\,\Delta t$, which is the default
`Dynamics::updateState` (nothing to write). The state and control layout is declared with three enums; the cost will
read the **output** $y$, which by default is a copy of the first `OUTPUT_DIM` state entries.

### `point_mass_dynamics.cuh`

```cpp
#pragma once
#include <mppi/dynamics/dynamics.cuh>

struct PointMassParams : public DynamicsParams
{
  // The three enums define STATE_DIM, CONTROL_DIM and OUTPUT_DIM. Each must end with NUM_*.
  enum class StateIndex : int   { POS_X = 0, POS_Y, VEL_X, VEL_Y, NUM_STATES };
  enum class ControlIndex : int { ACCEL_X = 0, ACCEL_Y, NUM_CONTROLS };
  enum class OutputIndex : int  { POS_X = 0, POS_Y, VEL_X, VEL_Y, NUM_OUTPUTS };

  float drag = 0.1f;  // model parameter: plain data only, it is memcpy'd to the GPU

  PointMassParams() = default;
  explicit PointMassParams(float drag) : drag(drag) {}
};

using namespace MPPI_internal;

class PointMassDynamics : public Dynamics<PointMassDynamics, PointMassParams>
{
public:
  using PARENT_CLASS = Dynamics<PointMassDynamics, PointMassParams>;  // needed by S_INDEX / C_INDEX

  PointMassDynamics(float drag = 0.1f, cudaStream_t stream = 0) : PARENT_CLASS(stream)
  {
    this->params_ = PointMassParams(drag);
  }

  std::string getDynamicsModelName() const override
  {
    return "2D Point Mass with Drag";
  }

  // ---- CPU version (Eigen): used for the "real" system, tests, nominal trajectories ----
  void computeDynamics(const Eigen::Ref<const state_array>& x, const Eigen::Ref<const control_array>& u,
                       Eigen::Ref<state_array> xdot)
  {
    xdot[S_INDEX(POS_X)] = x[S_INDEX(VEL_X)];
    xdot[S_INDEX(POS_Y)] = x[S_INDEX(VEL_Y)];
    xdot[S_INDEX(VEL_X)] = u[C_INDEX(ACCEL_X)] - params_.drag * x[S_INDEX(VEL_X)];
    xdot[S_INDEX(VEL_Y)] = u[C_INDEX(ACCEL_Y)] - params_.drag * x[S_INDEX(VEL_Y)];
  }

  // ---- GPU version (raw float*): used inside the rollout kernel. Same math as above. ----
  __device__ void computeDynamics(float* x, float* u, float* xdot, float* theta_s = nullptr)
  {
    xdot[S_INDEX(POS_X)] = x[S_INDEX(VEL_X)];
    xdot[S_INDEX(POS_Y)] = x[S_INDEX(VEL_Y)];
    xdot[S_INDEX(VEL_X)] = u[C_INDEX(ACCEL_X)] - params_.drag * x[S_INDEX(VEL_X)];
    xdot[S_INDEX(VEL_Y)] = u[C_INDEX(ACCEL_Y)] - params_.drag * x[S_INDEX(VEL_Y)];
  }

  // Optional analytic Jacobians A = d(xdot)/dx and B = d(xdot)/du, used by the DDP feedback controller. If you omit
  // computeGrad (or return false) DDP falls back to central finite differences. Write only the non-zero entries
  // (the caller passes zero-initialised matrices).
  bool computeGrad(const Eigen::Ref<const state_array>& x, const Eigen::Ref<const control_array>& u,
                   Eigen::Ref<dfdx> A, Eigen::Ref<dfdu> B)
  {
    A(S_INDEX(POS_X), S_INDEX(VEL_X)) = 1.0f;
    A(S_INDEX(POS_Y), S_INDEX(VEL_Y)) = 1.0f;
    A(S_INDEX(VEL_X), S_INDEX(VEL_X)) = -params_.drag;
    A(S_INDEX(VEL_Y), S_INDEX(VEL_Y)) = -params_.drag;
    B(S_INDEX(VEL_X), C_INDEX(ACCEL_X)) = 1.0f;
    B(S_INDEX(VEL_Y), C_INDEX(ACCEL_Y)) = 1.0f;
    return true;
  }

  // Required (pure virtual): build a state from named values, e.g. from a robot's sensor messages.
  state_array stateFromMap(const std::map<std::string, float>& map) override
  {
    state_array s;
    s[S_INDEX(POS_X)] = map.at("POS_X");
    s[S_INDEX(POS_Y)] = map.at("POS_Y");
    s[S_INDEX(VEL_X)] = map.at("VEL_X");
    s[S_INDEX(VEL_Y)] = map.at("VEL_Y");
    return s;
  }
};
```

Points to understand:

- **Two copies of the math.** The GPU cannot use Eigen, so every model has a `float*` `__device__` version for the
  rollouts and an Eigen version for the CPU. Keep them identical; the library's own tests compare them.
- **Index enums, not magic numbers.** `S_INDEX(VEL_X)`, `C_INDEX(ACCEL_X)` and `O_INDEX(...)` expand to the enum
  value; they need the `PARENT_CLASS` alias. Costs and samplers reuse the same enums.
- **Everything else is inherited:** Euler integration, copying the object to the GPU (`GPUSetup`, `paramsToDevice`),
  control clamping (`enforceConstraints`), and `stateToOutput`.
- **Optional hooks** you can add later: `computeKinematics` (the part of $\dot x$ that does not depend on $u$),
  `updateState` (e.g. angle wrapping), `stateToOutput` (if the cost needs derived quantities), shared-memory requests
  for per-block data. See [dynamics_base.md](dynamics/dynamics_base.md#how-to-write-a-new-dynamics-class).

## 2. The cost function

With goal $g$, obstacle centre $o$ and radius $r$, the cost on the output $y=(p,v)$ at each step is

$$
q(y)= w_g\,\lVert p-g\rVert^2 \;+\; w_v\,\lVert v\rVert^2 \;+\; w_o\,\max\!\big(0,\; r-\lVert p-o\rVert\big)^2,
\qquad
\phi(y_T)= w_T\,\lVert p-g\rVert^2
$$

> **In words:** pay for being far from the goal, pay a little for moving fast (so the mass settles instead of
> overshooting), and pay a quadratic penalty that grows with how deep the mass is inside the obstacle (zero outside
> it). The terminal cost $\phi$ adds an extra penalty for ending the plan far from the goal.

Remember that the controller divides the summed step costs **and** the terminal cost by the horizon length $T$ (see
[theory.md](theory.md#3-what-one-rollout-computes)), so the temperature $\lambda$ you choose later is compared against
an *average* per-step cost.

A `Cost` needs a params struct and four functions: `computeStateCost` and `terminalCost`, each in a CPU and a GPU
version. To avoid writing the formula four times, the code below puts it once in a `__host__ __device__` helper that
works on plain floats, and the four overloads just unpack their arrays.

### `point_mass_cost.cuh`

```cpp
#pragma once
#include <mppi/cost_functions/cost.cuh>
#include <mppi/utils/math_utils.h>  // SQ(x) = x * x
#include "point_mass_dynamics.cuh"

struct PointMassCostParams : public CostParams<2>  // 2 = number of controls
{
  float goal[2] = { 5.0f, 0.0f };
  float goal_coeff = 5.0f;           // w_g
  float vel_coeff = 0.5f;            // w_v
  float obstacle_center[2] = { 2.5f, 0.3f };
  float obstacle_radius = 1.0f;      // r
  float obstacle_coeff = 100.0f;     // w_o
  float terminal_coeff = 20.0f;      // w_T
};

// Template args: derived class, its params, and the *dynamics* params (gives OUTPUT_DIM / CONTROL_DIM).
class PointMassCost : public Cost<PointMassCost, PointMassCostParams, PointMassParams>
{
public:
  // Positions of the entries inside the output array y.
  enum : int
  {
    PX = O_IND_CLASS(PointMassParams, POS_X),
    PY = O_IND_CLASS(PointMassParams, POS_Y),
    VX = O_IND_CLASS(PointMassParams, VEL_X),
    VY = O_IND_CLASS(PointMassParams, VEL_Y)
  };

  PointMassCost(cudaStream_t stream = nullptr)
  {
    bindToStream(stream);
  }

  std::string getCostFunctionName() const override
  {
    return "Point mass: goal + obstacle";
  }

  // The formula, written once for both CPU and GPU.
  __host__ __device__ float stepCost(float px, float py, float vx, float vy) const
  {
    float cost = params_.goal_coeff * (SQ(px - params_.goal[0]) + SQ(py - params_.goal[1]));
    cost += params_.vel_coeff * (SQ(vx) + SQ(vy));
    float dist = sqrtf(SQ(px - params_.obstacle_center[0]) + SQ(py - params_.obstacle_center[1]));
    float penetration = fmaxf(0.0f, params_.obstacle_radius - dist);
    return cost + params_.obstacle_coeff * SQ(penetration);
  }

  __host__ __device__ float goalCost(float px, float py) const
  {
    return params_.terminal_coeff * (SQ(px - params_.goal[0]) + SQ(py - params_.goal[1]));
  }

  // ---- CPU ----
  float computeStateCost(const Eigen::Ref<const output_array> y, int timestep = 0, int* crash_status = nullptr)
  {
    return stepCost(y[PX], y[PY], y[VX], y[VY]);
  }
  float terminalCost(const Eigen::Ref<const output_array> y)
  {
    return goalCost(y[PX], y[PY]);
  }

  // ---- GPU (y points into shared memory) ----
  __device__ float computeStateCost(float* y, int timestep = 0, float* theta_c = nullptr, int* crash_status = nullptr)
  {
    return stepCost(y[PX], y[PY], y[VX], y[VY]);
  }
  __device__ float terminalCost(float* y, float* theta_c)
  {
    return goalCost(y[PX], y[PY]);
  }
};
```

Points to understand:

- **`y` is the dynamics' output, not the state.** Here they coincide; if your cost needs something derived (a
  distance to a wall, a tyre slip angle), compute it in the dynamics' `stateToOutput` and add it to `OutputIndex`.
- **You do not write the control-noise term.** The base `Cost` adds nothing for the control effort; the sampling
  distribution contributes the importance-sampling term (`computeLikelihoodRatioCost`). `computeStateCost` only sees
  the output $y$, not the control. To penalise control effort explicitly, shadow `computeRunningCost(y, u, t, ...)` in
  your class (see [cost_base.md](cost_functions/cost_base.md)).
- **Forgetting the CPU overloads** leaves the base versions that throw `std::logic_error` the first time CPU code
  evaluates the cost.
- **Hard constraints** (e.g. a crash) can set `*crash_status = 1`; it stays set for the rest of that rollout. A smooth
  penalty like the one above is usually easier for MPPI to optimise around.

## 3. Assemble and run

The controller needs four components: dynamics, cost, a **sampling distribution** (here Gaussian noise) and a
**feedback controller** (DDP; vanilla MPPI never calls it, but the template requires one). Then it is the usual
receding-horizon loop.

### `point_mass_example.cu`

```cpp
#include <mppi/controllers/MPPI/mppi_controller.cuh>
#include <mppi/feedback_controllers/DDP/ddp.cuh>
#include "point_mass_dynamics.cuh"
#include "point_mass_cost.cuh"

#include <iostream>

const int TIMESTEPS = 60;       // planning horizon: 60 * dt = 3 s
const int NUM_ROLLOUTS = 1024;  // random trajectories per update

using DYN = PointMassDynamics;
using COST = PointMassCost;
using FB = DDPFeedback<DYN, TIMESTEPS>;
using SAMPLER = mppi::sampling_distributions::GaussianDistribution<DYN::DYN_PARAMS_T>;
using CONTROLLER = VanillaMPPIController<DYN, COST, FB, TIMESTEPS, NUM_ROLLOUTS, SAMPLER>;

int main()
{
  const float dt = 0.05f;

  // 1. Model and actuator limits (set before the controller is built; it copies the model to the GPU).
  DYN model(/*drag=*/0.1f);
  for (int i = 0; i < DYN::CONTROL_DIM; i++)
  {
    model.control_rngs_[i].x = -3.0f;  // min acceleration
    model.control_rngs_[i].y = 3.0f;   // max acceleration
  }

  // 2. Cost (defaults from PointMassCostParams; change with cost.setParams(...))
  COST cost;

  // 3. Exploration noise: standard deviation of the random perturbation of each control
  SAMPLER::SAMPLING_PARAMS_T sampler_params;
  for (int i = 0; i < DYN::CONTROL_DIM; i++)
  {
    sampler_params.std_dev[i] = 1.0f;
  }
  SAMPLER sampler(sampler_params);

  // 4. Feedback controller (unused by vanilla MPPI, required by the template)
  FB fb_controller(&model, dt);

  // 5. Controller: max_iter optimisation passes per call, temperature lambda, control-cost mixing alpha
  const int max_iter = 1;
  const float lambda = 1.0f;
  const float alpha = 0.0f;
  CONTROLLER controller(&model, &cost, &fb_controller, &sampler, dt, max_iter, lambda, alpha);

  // CUDA thread-block shapes: (samples per block, threads per sample, 1)
  auto params = controller.getParams();
  params.dynamics_rollout_dim_ = dim3(64, 1, 1);
  params.cost_rollout_dim_ = dim3(64, 1, 1);
  controller.setParams(params);

  // 6. Closed loop. Here the "real" system is the same model; on a robot you would measure x instead.
  DYN::state_array x = model.getZeroState();  // start at the origin, at rest
  DYN::state_array x_next, xdot;
  DYN::output_array y;
  for (int t = 0; t < 200; ++t)
  {
    controller.computeControl(x, 1);  // plan from the current state

    DYN::control_array u = controller.getControlSeq().col(0);  // first control of the plan
    model.enforceConstraints(x, u);                             // apply actuator limits
    model.step(x, x_next, xdot, u, y, t, dt);                   // advance the real system one step
    x = x_next;

    controller.slideControlSequence(1);  // shift the plan so the next solve starts from a good guess

    if (t % 10 == 0)
    {
      std::cout << "t=" << t * dt << "  x=" << x.transpose() << "  baseline cost=" << controller.getBaselineCost()
                << std::endl;
    }
  }
  return 0;
}
```

### Build

The repository's `examples/CMakeLists.txt` builds every `examples/*.cu` as its own executable, so the quickest route is
to copy the three files into `examples/` and rebuild:

```bash
cp point_mass_dynamics.cuh point_mass_cost.cuh point_mass_example.cu /path/to/MPPI-Generic/examples/
cd /path/to/MPPI-Generic/build
cmake -DMPPI_BUILD_EXAMPLES=ON ..
make point_mass_example && ./examples/point_mass_example
```

To build outside the repo, use `find_package(MPPI-Generic REQUIRED)` and link `MPPI::MPPI` as shown in
[getting-started.md](getting-started.md#3-use-it-from-another-cmake-project). The headers define their functions inside
the class bodies, so every file that includes them must be compiled by `nvcc` (a `.cu` file). The bundled models split
the implementation into a `.cu` that the `.cuh` includes under `#if __CUDACC__`, which additionally lets plain C++ files
include the header; you can adopt that layout later.

## 4. Check it before trusting it

Before building the controller, test your two classes on the CPU. These checks use only the host overloads:

```cpp
DYN model(0.1f);
DYN::state_array x = model.getZeroState(), x_next, xdot;
DYN::control_array u;  u << 1.0f, 0.0f;
DYN::output_array y;
model.step(x, x_next, xdot, u, y, 0, 0.05f);
std::cout << x_next.transpose() << std::endl;            // expect 0 0 0.05 0  (vx = 1 * 0.05)

COST cost;
DYN::output_array y0 = DYN::output_array::Zero();        // output at the origin
std::cout << cost.computeStateCost(y0) << std::endl;     // expect 125 = 5 * 5^2 (obstacle is 2.5 m away)
```

If the closed loop misbehaves, the usual suspects are:

| Symptom | Likely cause |
|---|---|
| Controls are jittery | noise `std_dev` too large for the control range, or $\lambda$ too small; try a smoother sampler (colored noise, [sampling_distributions](sampling_distributions/README.md)) |
| Barely moves / ignores the goal | $\lambda$ too large relative to the average cost (weights become uniform), or too few rollouts; lower $\lambda$ |
| Hits the obstacle | penalty too weak or horizon too short to see it; raise `obstacle_coeff` or `TIMESTEPS` |
| Runtime `std::logic_error` | a CPU cost overload (`computeStateCost`/`terminalCost`) is missing |
| Compiler error about `PARENT_CLASS` or `S_INDEX` | the `using PARENT_CLASS = Dynamics<...>;` alias is missing in the dynamics class |
| CPU and GPU behave differently | the host and `__device__` versions of `computeDynamics` differ |

`controller.getFreeEnergyStatistics()` (`normalizerPercent` near 0 means very few samples matter) is the main health
indicator; see [theory.md](theory.md#5-diagnostics-free-energy-estimate).

## 5. Where to go next

- **Tuning:** pick $\lambda$, the noise std-dev and the rollout count with the [tuning tutorial](tutorial_tuning.md).
- **Different noise:** swap `SAMPLER` for the colored-noise or smooth sampler ([sampling_distributions](sampling_distributions/README.md)).
- **Disturbances / tracking error:** use `TubeMPPIController` or `RobustMPPIController` with a real DDP feedback
  controller ([controllers](controllers/README.md), [feedback_controllers](feedback_controllers/README.md)); both
  compute their feedback gains from your model (analytic `computeGrad` as written above, else finite differences).
- **Maps and learned models:** cost functions that read a map use texture helpers, and learned dynamics use the network
  helpers ([nn_and_textures](nn_and_textures/README.md)).
- **Real-time use with a robot:** wrap the controller in a plant ([real-time tutorial](tutorial_real_time_plant.md), [core/base_plant.md](core/base_plant.md)).
- **Reference for every hook:** [dynamics_base.md](dynamics/dynamics_base.md), [cost_base.md](cost_functions/cost_base.md).
