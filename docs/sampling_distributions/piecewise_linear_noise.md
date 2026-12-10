# Piecewise-linear noise

Header-only helper that builds control trajectories from randomly placed linear segments plus Gaussian perturbations of the nominal. It is **not** a `SamplingDistribution` subclass; it is called by the Primitives controller (`include/mppi/controllers/Primitives/primitives_controller.cu`) to fill its noise buffer.

**Source:** `include/mppi/sampling_distributions/piecewise_linear/piecewise_linear_noise.cuh`

## API

```cpp
__global__ void createPiecewiseLinearNoise(
    int num_timesteps, int num_trajectories, int control_dim, int num_piecewise_segments,
    int optimization_stride, const float* scale_piecewise_noise, const float* frac_add_nominal_traj,
    const float* scale_add_nominal_noise, const unsigned int* switch_num, const float* switch_times,
    const float* switch_values, float* nominal_control, const float* control_std_dev, float* output);

void piecewise_linear_noise(int num_timesteps, int num_trajectories, int control_dim,
    int num_piecewise_segments, int optimization_stride,
    std::vector<float>& scale_piecewise_noise, std::vector<float>& frac_add_nominal_traj,
    std::vector<float>& scale_add_nominal_noise, float* control_d, float* control_noise_d,
    const float* control_std_dev_d, curandGenerator_t& gen, cudaStream_t stream = 0);
```

Arguments of `piecewise_linear_noise`: `control_d` = device nominal control $[T\times m]$; `control_noise_d` = device in/out buffer $[K\times T\times m]$ pre-filled with $\mathcal N(0,1)$ noise (used for the "nominal + noise" trajectories) and overwritten with the result; `control_std_dev_d` = device $\sigma_i$; `scale_piecewise_noise` size $m$ (amplitude $a_i$); `frac_add_nominal_traj` – only elements `[0]` and `[1]` are used (fractions $\phi_0,\phi_1$); `scale_add_nominal_noise` – elements `[0]`,`[1]` used ($\gamma_0,\gamma_1$). The call synchronises `stream`.

## Process

```mermaid
flowchart TD
    A["curandGeneratePoisson: number of switch points n_ki per (traj, control)"] --> D
    B["curandGenerateUniform: switch_times in 0..1"] --> D
    C["curandGenerateUniform: switch_values in 0..1"] --> D
    D["createPiecewiseLinearNoise kernel"] --> E["output = u / sigma - nominal"]
```

Random draws (`S = num_piecewise_segments`): $n_{k,i}\sim\text{Poisson}(S/2)$ (clamped to $S$), switch times $\tau_{k,i,j}\sim U(0,1)$, values $v_{k,i,j}\sim U(0,1)$ for $j=0..S$.

Kernel (thread per `(k, t, i)`), with $\theta=t/T$, nominal $\bar u_{t,i}$, stride $s$:

* $k=1$ or $t<s$: $u=\bar u_{t,i}$ (sample 0 is later replaced by zero controls by the sampling kernel, per the code comment).
* $k<\phi_0K$: $u=\bar u_{t,i}+\gamma_0\,\varepsilon_{k,t,i}$.
* otherwise: find the segment containing $\theta$ from the first $n_{k,i}$ switch times (segment index = number of switch times $<\theta$; `start_time` = latest switch before $\theta$, `end_time` = earliest after, defaulting to $0$ / $1$). If `start_time` $<s/T$ the left value is $\bar u_{s,i}$ and `start_time` becomes $s/T$; else it is $v_{\text{seg}}$. The right value is $v_{\text{seg}+1}$, and
$$
r=\frac{\theta-t_{\text{start}}}{t_{\text{end}}-t_{\text{start}}},\quad
u=a_i\Big(2\big[(1-r)v_{\text{left}}+r\,v_{\text{right}}\big]-1\Big).
$$

> **In words:** $r\in[0,1]$ is how far $\theta$ lies between the segment's start and end times. The control blends the left and right random values $v\in[0,1]$ linearly, then rescales from $[0,1]$ to $[-a_i,a_i]$.

  If additionally $k<(\phi_0+\phi_1)K$: $u\leftarrow\gamma_1 u+\bar u_{t,i}$.

The kernel then stores the *noise* the downstream Gaussian-style kernel expects: $\text{output}=u/\sigma_i-\bar u_{t,i}$, because the consumer adds the nominal and scales by $\sigma$ (in-code comment: "control noise output gets scaled by the kernel, and added to nominal control, so we need to undo these operations").

Block size is fixed at $32\times32\times1$.

## Source oddities

* `frac_add_nominal_traj_d`, `scale_add_nominal_noise_d` are allocated with `control_dim` floats but only 2 values are read, so `control_dim < 2` would read out of bounds; the host vectors must have at least `control_dim` elements for the `memcpy`.
* `switch_num_d`, `frac_add_nominal_traj_d`, `scale_add_nominal_noise_d` are never freed (leak per call).
* The function is defined non-`inline` in a header and uses blocking `cudaMalloc`; include from one translation unit.
