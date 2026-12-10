# Risk utilities (`risk_utils.cuh/.cu`)

`mppi::RiskMeasure` provides host/device reductions of a small set of sampled costs into one scalar: mean, min, max, median, Value-at-Risk (VaR) and Conditional-VaR (CVaR). It is a stand-alone helper: `math_utils.h` includes it (so it is available wherever the math helpers are), but no controller, kernel, test or example in the repo currently calls it. It is intended for risk-aware cost aggregation over several stochastic cost samples.

**Source:** `include/mppi/utils/risk_utils.cuh`, `include/mppi/utils/risk_utils.cu`

## API (`namespace mppi`, `class RiskMeasure`)

`enum FUNC_TYPE : int { MAX = 0, MIN, VAR, CVAR, MEAN, MEDIAN, NUM_FUNCS }`.

Members: `FUNC_TYPE func_ = CVAR`, `float alpha_ = 0.8`.

| Function | Notes |
|---|---|
| `__host__ __device__ float shaping_func(float* costs, int num_costs)` | instance form, uses `func_`, `alpha_` |
| `static ... float shaping_func(float* costs, int num_costs, FUNC_TYPE type = MEAN, float risk_tolerance = 0.5f)` | `num_costs == 1` returns `costs[0]`; otherwise dispatches (`MEDIAN` = `var(.., 0.5)`; unknown type falls to `MEAN`) |
| `max_measure`, `min_measure`, `mean_measure(const float*, int)` | plain reductions |
| `h_index(int num_costs, float alpha)` | $h=\alpha\,(N-1)$ |
| `var(float* costs, int N, float alpha)` | sorts **in place**, then linear-interpolated quantile |
| `cvar(float* costs, int N, float alpha)` | calls `var` (sorts in place) then averages the upper tail |

All are `__host__ __device__`. `var` and `cvar` **mutate (sort) the input array**; pass a scratch copy if the order matters. Host uses `std::sort`; device uses an in-register `insertionSort` (O(N²), intended for small N); no shared memory.

## Maths

Sorted costs $c_{(0)}\le\dots\le c_{(N-1)}$, $h=\alpha(N-1)$, $i_0=\lfloor h\rfloor$, $i_1=\min(\lceil h\rceil, N-1)$:

$$
\mathrm{VaR}_\alpha = c_{(i_0)} + (h-i_0)\big(c_{(i_1)}-c_{(i_0)}\big)
$$

> **In words:** sort the sampled costs from best to worst and read off the value at fraction $\alpha$ of the way along (interpolating between neighbours). VaR at 0.8 is a cost that 80 % of samples stay below.


$$
\mathrm{CVaR}_\alpha = \frac{\mathrm{VaR}_\alpha + \sum_{i=\lceil h\rceil}^{N-1} c_{(i)}}{1 + (N-\lceil h\rceil)}
$$

> **In words:** CVaR averages the worst tail: it takes the VaR value and all sorted costs from the $\lceil h\rceil$-th upward and averages them. It answers "how bad is it in the worst cases?", so a high $\alpha$ makes the controller cautious about rare bad outcomes.


so $\alpha$ (`risk_tolerance`) is the quantile level: $\alpha=0.5$ gives the median, $\alpha\to1$ the worst case. `MAX`, `MIN`, `MEAN` are $\max_i c_i$, $\min_i c_i$, $\frac1N\sum_i c_i$. Note when $h$ is an integer, $c_{(h)}$ is counted twice in CVaR (once as VaR, once in the loop) — a source quirk.

## Usage

```cpp
float samples[8] = { ... };                       // per-sample costs for one rollout
float risk = mppi::RiskMeasure::shaping_func(samples, 8, mppi::RiskMeasure::CVAR, 0.8f);

mppi::RiskMeasure rm;  rm.func_ = mppi::RiskMeasure::VAR;  rm.alpha_ = 0.9f;
float v = rm.shaping_func(samples, 8);
```
