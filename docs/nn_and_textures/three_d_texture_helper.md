# ThreeDTextureHelper

`ThreeDTextureHelper<DATA_T>` stores each map as a 3D `cudaArray` (`cudaMalloc3DArray`), sampled with `tex3D` (trilinear) on the device and a software trilinear mimic on the host. Data is uploaded one 2D layer at a time (`z_index`) and only the changed layers are copied to the GPU. Typical use: stacked layers of a map, e.g. cost over heading.

**Source:** `include/mppi/utils/texture_helpers/three_d_texture_helper.cuh`, `include/mppi/utils/texture_helpers/three_d_texture_helper.cu`

`class ThreeDTextureHelper : public TextureHelper<ThreeDTextureHelper<DATA_T>, DATA_T>`. Constructor: `ThreeDTextureHelper(int number, bool synced = false, cudaStream_t stream = 0)`. A source TODO notes there is no 3D angle wrap-around handling on the GPU.

## Data layout
`cpu_values_[i]` holds `w*h*d` elements; texel $(x,y,z)$ at `(z*h + y)*w + x` (row-major slices stacked along $z$). `updateTexture(index, z_index, data, column_major)` writes slice `z_index`; column-major input is transposed per slice like in 2D.

## API

| Method | Semantics |
|---|---|
| `allocateCudaTexture(i)` override | base cleanup, `cudaMalloc3DArray(&array_d, &channelDesc, extent)` |
| `setExtent(i, extent)` override | throws `std::runtime_error` if `depth == 0`; returns false if unchanged; otherwise (base sets `update_mem`) resizes `cpu_buffer_values_[i]`, `cpu_values_[i]` to `w*h*d`, resizes every `layer_copy_` row to `d` and marks all layers dirty |
| `updateTexture(i, z, std::vector<DATA_T>& data, column_major=false)` | `data.size()` must be `w*h` (`std::runtime_error` otherwise). Copies into the buffer slice (copy, not move); if the buffer was moved out by `copyToDevice` it is first refilled from `cpu_values_`. Marks `layer_copy_[i][z]`; sets `update_data` unless `synched_` |
| `updateTexture(i, z, Eigen::Ref<...> values, column_major=true)` | same for Eigen input |
| `copyDataToGPU(i, sync=false)` | groups consecutive dirty layers and issues `cudaMemcpy3DAsync` per contiguous run (pitched source `w*sizeof(DATA_T)`), then clears **all** `layer_copy_` flags and `update_data` |
| `getLayerCopy()` | the dirty-layer matrix `layer_copy_[texture][z]` |
| `queryTexture(i, point)` `__host__ __device__` | device: `tex3D<DATA_T>(tex_d, x, y, z)`; host: software trilinear |

`synched_` (constructor arg `synced`): when true, `updateTexture` does not set `update_data`, so data is only uploaded when something else marks it (e.g. `updateDataAtIndex(i)`) — used to require all layers be written before a single upload.

## Trilinear interpolation

CPU mimic: $q=(uw-\tfrac12,\ vh-\tfrac12,\ sd-\tfrac12)$, address modes per axis (`Clamp`, `Border`; axis $z$ additionally supports `Wrap`: while $q_z>d-1$ subtract $d-1$, while $q_z<0$ add $d-1$; other modes throw). Let $x_0=\min(\lfloor q_x\rfloor,w-2)$, $x_1=x_0+1$ (same for $y,z$) and fractional parts $x_d=q_x-x_0$, $y_d=q_y-y_0$, $z_d=q_z-z_0$. With corners $c_{abc}$ (`c_000..c_111`, index order $x,y,z$):

$$
\begin{aligned}
c_{00}&=c_{000}(1-x_d)+c_{100}x_d, & c_{01}&=c_{001}(1-x_d)+c_{101}x_d,\\
c_{10}&=c_{010}(1-x_d)+c_{110}x_d, & c_{11}&=c_{011}(1-x_d)+c_{111}x_d,\\
c_0&=c_{00}(1-y_d)+c_{10}y_d, & c_1&=c_{01}(1-y_d)+c_{11}y_d,\\
f&=c_0(1-z_d)+c_1 z_d.
\end{aligned}
$$

> **In words:** Trilinear interpolation: blend the eight surrounding texels $c_{abc}$. First interpolate along $x$ (four results), then along $y$ (two), then along $z$ (final $f$); each fraction $x_d,y_d,z_d\in[0,1]$ says how far past the lower corner the point is.

`cudaFilterModePoint` returns the texel at `round(q)`. Address mode / filter mode on the GPU is whatever `texDesc` specifies (`updateAddressMode(i, dim, mode)`; `updateBorder`).

## Example (from tests)

```cpp
ThreeDTextureHelper<float4> helper(1);
cudaExtent extent = make_cudaExtent(10, 20, 3);
helper.setExtent(0, extent);
helper.GPUSetup();
for (int depth = 0; depth < 3; depth++)
  helper.updateTexture(0, depth, data_vec);        // data_vec.size() == 10*20
helper.copyToDevice(true);
float4 v = helper.queryTextureAtMapPose(0, make_float3(0.5f, 0.5f, 0.5f)); // CPU path
// device: helper.ptr_d_->queryTexture(0, make_float3(u, v, s));
```
