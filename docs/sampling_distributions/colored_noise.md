# ColoredNoiseDistribution

`ColoredNoiseDistributionImpl` replaces white Gaussian exploration noise by temporally correlated noise whose power spectral density follows a power law, $S(f)\propto f^{-\beta}$ (pink $\beta=1$, red/Brownian $\beta=2$), using the algorithm of Timmer & König (1995) as implemented in the `colorednoise` Python package. It reuses everything from [`GaussianDistributionImpl`](gaussian.md) (mean update, std-dev, likelihood cost) and only changes `generateSamples`.

**Source:** `include/mppi/sampling_distributions/colored_noise/colored_noise.cuh`, `include/mppi/sampling_distributions/colored_noise/colored_noise.cu` (reference implementation: `scripts/colored_noise.py`, a copy of `colorednoise.powerlaw_psd_gaussian`)

## Params

`ColoredNoiseParamsImpl<C_DIM, MAX_DISTRIBUTIONS = 2>` extends `GaussianParamsImpl` (alias `ColoredNoiseParams<C_DIM>`):

| Field | Type | Default | Meaning |
|---|---|---|---|
| `exponents[C_DIM*MAX_DISTRIBUTIONS]` | `float[]` | `0` | $\beta_i$ per control dimension. `0` = white noise, `1` = pink, `2` = red. *Only `exponents[0..C_DIM-1]` are read by `generateSamples`* (the same exponent is used for every distribution). |
| `offset_decay_rate` | `float` | `0.97` | $\rho$: rate at which the time-offset subtraction decays (see below). `0` disables the offset correction. |
| `fmin` | `float` | `0.0` | low-frequency cut-off (cycles/sample); effective cutoff is $\max(f_{\min},1/(2T))$ |

`copyExponentToDistribution` has the same pointer-vs-value typo as `copyStdDevToDistribution` (see [gaussian.md](gaussian.md)).

Class: `ColoredNoiseDistribution<DYN_PARAMS_T>` (name `"Colored Noise"`), accessors `getOffsetDecayRate()` (`__host__ __device__`) and `setOffsetDecayRate(float)` (host param only; call `paramsToDevice` if the GPU copy matters).

## Algorithm (Timmer–König)

Let $N=2T$ (`sample_num_timesteps`: noise is generated for **twice** the horizon and the first $T$ samples are kept), $F=N/2+1$ (`freq_size`), $f_j=j/N$, $j=0..F-1$ (`fftfreq`). For each control dimension $i$ with exponent $\beta_i$:

1. Amplitude scale per frequency, with low-frequency clamp $f_j\leftarrow\max(f_j,f_c)$ for $f_c=\max(f_{\min},1/N)$:
$$
s_{j,i}=f_j^{-\beta_i/2}\quad\Rightarrow\quad S(f)=s^2\propto f^{-\beta_i}.
$$

> **In words:** each frequency gets amplitude $f^{-\beta/2}$, so its power falls as $f^{-\beta}$. $\beta=0$ is white noise (all frequencies equal), $\beta=1$ pink (slow wiggles stronger), $\beta=2$ brown/red (mostly slow, random-walk-like drift).

2. Expected standard deviation of the resulting time series (so output has unit variance):
$$
\sigma_i=\frac{2}{N}\sqrt{\sum_{j=1}^{F-2}s_{j,i}^2+\Big(s_{F-1,i}\,\tfrac{1+(N\bmod 2)}{2}\Big)^2}\ .
$$

> **In words:** $\sigma_i$ is the natural standard deviation of the generated noise, found by summing the power over all frequencies. It is later divided out so the noise has unit variance. The last term is the Nyquist bin, counted at half weight when $N$ is even.

3. Draw $a_{k,i,j},b_{k,i,j}\sim\mathcal N(0,1)$ (one cuRAND call for all $2\,B F$ numbers, $B=D\,K\,m$) and form $Z_{k,i,j}=s_{j,i}(a+\mathrm{i}b)$. The imaginary part is forced to $0$ for the DC bin ($j=0$) and, when $N$ is even (`num_freq % 2 == 1`), the Nyquist bin (`configureFrequencyNoise`).
4. Inverse real FFT (`cufftExecC2R`, plan `plan_ = cufftPlan1d(N, CUFFT_C2R, D*K*m)`, bound to `stream_`): $y_{k,i}[t]=\sum_j Z_{k,i,j}e^{2\pi\mathrm{i}jt/N}$ (unnormalised).
5. `rearrangeNoise` normalises, subtracts a decaying offset, and transposes `[traj][control][time]` $\to$ `[traj][time][control]`:
$$
\varepsilon_{k,t,i}=\frac{y_{k,i}[t]-y_{k,i}[t_0]\,\rho^{\,t}}{2T\,\sigma_i}\ ,\quad t_0=\text{optimization\_stride}.
$$

> **In words:** the final noise at step $t$ is the raw inverse-FFT value, minus a correction that makes it zero at the first non-executed step $t_0$ and fades as $\rho^t$ (with $\rho=0.97$, about 40% left after 30 steps), divided by $2T\sigma_i$ for unit variance.

   The subtraction makes the noise vanish at the first non-executed step (continuity with the already executed control) and fades out at rate $\rho$. (`variance[control_index] * 2 * num_timesteps` in the code equals $\sigma_i N$; the `2/N` factor in $\sigma_i$ and the unnormalised cuFFT together give unit-variance noise.)
6. The unit-variance coloured noise is written into `control_samples_d_` and then turned into controls by the shared `setGaussianControls` kernel ($u=\mu+\bar\sigma\varepsilon$, with sample 0 / early steps / pure-noise rules, see [gaussian.md](gaussian.md)).

```mermaid
flowchart TD
    A["generateSamples"] --> B["host: fftfreq, clamp at fmin, s = f^(-beta/2), sigma per control dim"]
    B --> C["curandGenerateNormal into samples_in_freq_complex_d_"]
    C --> D["upload freq_coeffs_d_ and frequency_sigma_d_"]
    D --> E["configureFrequencyNoise: scale by s, zero imag of DC/Nyquist"]
    E --> F["cufftExecC2R with plan_"]
    F --> G["rearrangeNoise: normalise, offset decay, transpose"]
    G --> H["setGaussianControls: mean + std_dev * noise"]
```

## Memory / resources

`allocateCUDAMemoryHelper()` (after the parent's) allocates `freq_coeffs_d_` ($F\cdot m$), `frequency_sigma_d_` ($m$), `samples_in_freq_complex_d_` (`cufftComplex`, $K\,m\,F\,D$) and `noise_in_time_d_` ($K\,m\,N\,D$) and recreates the cuFFT plan; `freeCudaMem()` frees them and calls `cufftDestroy(plan_)`. Note: the frequency tables are recomputed on the host and re-uploaded on **every** `generateSamples`. Link requirement: `cufft` (and `curand`).

## Free function `powerlaw_psd_gaussian`

```cpp
void powerlaw_psd_gaussian(std::vector<float>& exponents, int num_timesteps, int num_trajectories,
                           float* control_noise_d, int offset_t, curandGenerator_t& gen,
                           float offset_decay_rate, cudaStream_t stream = 0, float fmin = 0.0);
```

Stand-alone version of the same pipeline (allocates temporaries and a cuFFT plan per call, synchronises `stream`), writing normalised noise `[traj][time][control]` (`control_dim = exponents.size()`) into `control_noise_d`. Together with the kernels `configureFrequencyNoise(noise, variance, num_samples, control_dim, num_freq)` and `rearrangeNoise(input, output, variance, num_trajectories, num_timesteps, control_dim, offset_t, decay_rate)` and `fftfreq(n, result, spacing=1)` these are declared at global scope (not in a namespace).

## Relation to `scripts/colored_noise.py`

`scripts/colored_noise.py::powerlaw_psd_gaussian(exponent, size, fmin)` is the numpy reference: `rfftfreq`, `s_scale = f**(-exponent/2)`, same `fmin` clamp, same $\sigma$, `irfft(...)/sigma`. Differences in C++: noise is generated for $2T$ steps, truncated to $T$, and the decaying offset ($\rho^t$ term) is added.

## Usage

```cpp
mppi::sampling_distributions::ColoredNoiseDistribution<DYN::DYN_PARAMS_T>::SAMPLING_PARAMS_T sp;
sp.num_rollouts = 1024; sp.num_timesteps = 64;
for (int i = 0; i < DYN::CONTROL_DIM; i++) { sp.std_dev[i] = 1.0f; sp.exponents[i] = 1.0f; } // pink
sp.offset_decay_rate = 0.97f;
```

Tests: `tests/sampling_distributions/colored_noise_tests.cu`.

## Gotchas

* `exponents` are applied per control dimension, not per distribution.
* `fftfreq` and `powerlaw_psd_gaussian` are non-`inline` definitions in a header; include `colored_noise.cuh` from a single translation unit (or beware ODR/duplicate symbols).
* Larger $\beta$ gives smoother, lower-frequency samples; $\beta=0$ gives white noise up to the offset correction.
