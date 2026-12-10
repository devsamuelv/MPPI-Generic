# meta_math.h

Variadic `constexpr` helpers that compute network sizes from a pack of layer widths at compile time. `FNNHelper` computes the same quantities at runtime in `setupMemory`.

**Source:** `include/mppi/utils/nn_helpers/meta_math.h`

All functions are global (no namespace) `template <typename... Args> constexpr int f(int, Args...)` and take layer widths $n_0, n_1, \dots, n_{L-1}$ (input first).

| Function | Result | Formula |
|---|---|---|
| `input_dim(first, args...)` | width of first layer | $n_0$ |
| `output_dim(first, args...)` | width of last layer (recursive) | $n_{L-1}$ |
| `param_counter(n0, n1, ...)` | total weights + biases | $\sum_{l=1}^{L-1}(n_{l-1}+1)\,n_l$ |
| `layer_counter(n0, ...)` | number of layers incl. input/output | $L$ |
| `neuron_counter(n0, ...)` | width of the largest layer | $\max_l n_l$ |

Each weight matrix of layer $l$ has $n_{l-1}n_l$ entries plus $n_l$ biases, hence the $(n_{l-1}+1)n_l$ term. Single-argument `param_counter(first)` returns `first` (base case; not meaningful alone). Example: `param_counter(5, 10, 3) == 6*10 + 11*3 == 93`, matching `FNNHelper::getNumParams()` for `{5,10,3}` (see `tests/nn_helpers/fnn_helper_test.cu`, `ParamsConstructor1`).

`FNNHelper` does not call these functions (its layer sizes are a runtime `std::vector<int>`); the header is only included by `fnn_helper.cuh`, so the helpers are available to any code including it, e.g. `constexpr int LAYERS = layer_counter(5, 10, 3);`.
