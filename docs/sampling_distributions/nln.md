# NLNDistribution (normal-log-normal)

`NLNDistributionImpl` implements the Normal-Log-Normal noise of log-MPPI (Mohamed et al., https://github.com/IhabMohamed/log-MPPI_ros): each noise element is the product of a Gaussian and a log-normal variable, which gives heavier tails and a non-negative random scaling of the exploration magnitude. Mean update and likelihood cost are inherited from [`GaussianDistributionImpl`](gaussian.md).

**Source:** `include/mppi/sampling_distributions/nln/nln.cuh`, `include/mppi/sampling_distributions/nln/nln.cu`

## Params / class

Uses plain `GaussianParams` (no extra fields): `NLNDistribution<DYN_PARAMS_T>` derives `NLNDistributionImpl<NLNDistribution, GaussianParams, DYN_PARAMS_T>`; name `"NLN"`.

* `std_dev[i]` serves two roles: it is the standard deviation $s_i$ of the underlying normal of the log-normal factor *and* the final Gaussian scale in `setGaussianControls`.
* `setParams(params, sync)` overrides the base: if any `std_dev` entry for the current distribution count changed, `calculateLogMeanAndVariance()` is re-run.
* `calculateLogMeanAndVariance()` fills host vectors `log_noise_mean_`, `log_noise_std_dev_` ($C\cdot D$ entries) with
$$
\mathbb E[L]=e^{s^2/2},\qquad \sqrt{\operatorname{Var}}=\sqrt{e^{s^2}\,(e^{s^2}-1)}
$$

> **In words:** mean and spread of a log-normal factor $L$ (always positive; its logarithm is normal with std $s$). The mean is slightly above 1 (about 1.13 for $s=0.5$) and the right tail gets heavier as $s$ grows.

(the log-normal mean and std for $\ln L\sim\mathcal N(0,s^2)$). *These vectors are computed (also in the constructors) but not used by `generateSamples`.*

## Sampling

For each control dim $i$ (only distribution 0 is drawn; the rest are copied):

$$
\varepsilon^{N}_{k,t,i}\sim\mathcal N(0,1),\qquad
\ell_{k,t,i}\sim\text{LogNormal}(0,\,s_i^2)\ \ (\ln\ell\sim\mathcal N(0,s_i^2),\ s_i=\texttt{std\_dev}[i]),
$$

> **In words:** two independent draws per element: a standard normal $\varepsilon^N$ (symmetric, mean 0) and a positive random multiplier $\ell$ whose logarithm is normal with std $s_i$.

$$
\tilde\varepsilon_{k,t,i}=\varepsilon^{N}_{k,t,i}\;\ell_{k,t,i},
\qquad
u_{k,t}=\mu_t+\bar\sigma\odot\tilde\varepsilon_{k,t}\ \text{(Gaussian kernel rules)} .
$$

> **In words:** the NLN noise is normal times log-normal: usually a normal-sized kick, occasionally scaled up a lot (heavy tails), giving rarer large exploration. The control is then the mean plus scaled noise, as in the Gaussian sampler.

Steps in `generateSamples`: (1) for each control dim, `curandGenerateLogNormal(gen, log_normal_noise_d_ + i*K*T, K*T, 0, std_dev[i])` (layout `[control][sample][time]`); (2) `curandGenerateNormal` into `control_samples_d_` (layout `[sample][time][control]`); (3) `createNLNNoise` multiplies elementwise; (4) copy to distributions $1..D-1$; (5) `setGaussianControls` adds $\mu$ and applies $\bar\sigma$ (note $\sigma$ therefore appears twice in the effective scale: $\sigma_i\,\ell\,\varepsilon$ with $\ell$'s spread controlled by $\sigma_i$).

```mermaid
flowchart TD
    A["generateSamples"] --> B["curandGenerateLogNormal per control dim -> log_normal_noise_d_"]
    A --> C["curandGenerateNormal -> control_samples_d_"]
    B --> D["createNLNNoise: normal * log-normal"]
    C --> D
    D --> E["copy to distributions 1..D-1"]
    E --> F["setGaussianControls: mu + std_dev * noise"]
```

`use_same_noise_for_all_distributions` is effectively always true here (the flag is not consulted). `allocateCUDAMemoryHelper` adds `log_normal_noise_d_` ($m\,K\,T\,D$ floats); `freeCudaMem` frees it.

## Gotchas

* The log-normal draw uses `params_.std_dev[i]` of distribution 0 for every distribution.
* `std_dev_decay` only scales the Gaussian factor.
* Uses `cudaMallocAsync`/`cudaFreeAsync` unconditionally (CUDA $\ge$ 11.2).
