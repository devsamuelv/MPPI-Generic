# TwoDTextureHelper

`TwoDTextureHelper<DATA_T>` stores each map as a 2D `cudaArray` (`cudaMallocArray`), samples it with hardware `tex2D` on the device (bilinear when `cudaFilterModeLinear`) and with a software bilinear mimic on the host. Typical use: costmaps, elevation maps.

**Source:** `include/mppi/utils/texture_helpers/two_d_texture_helper.cuh`, `include/mppi/utils/texture_helpers/two_d_texture_helper.cu`

`class TwoDTextureHelper : public TextureHelper<TwoDTextureHelper<DATA_T>, DATA_T>`. Constructor: `TwoDTextureHelper(int number, cudaStream_t stream = 0)` creates `number` default textures (extent 1x1x1).

## Data layout
`cpu_values_[i]` is **row-major**: texel $(x,y)$ at `y*w + x`, $w$=`extent.width`, $h$=`extent.height`. `updateTexture` can take column-major input and transposes into row-major:

$$\text{row}[i\,w+j]=\text{col}[j\,h+i]\quad(i<h,\ j<w).$$

> **In words:** Converts a column-by-column array to row-by-row order: the texel in row $i$, column $j$ is read from $j\cdot h+i$ and stored at $i\cdot w+j$.

The extent must have `depth == 0` (`setExtent` throws `std::runtime_error` otherwise); the extent given to the underlying texture `cudaExtent` thus is (w,h,0).

## API

| Method | Semantics |
|---|---|
| `allocateCudaTexture(i)` override | base cleanup then `cudaMallocArray(&array_d, &channelDesc, w, h)` |
| `setExtent(i, extent)` override | depth check, then base (sets `update_mem` if changed) |
| `updateTexture(i, std::vector<DATA_T>& data, bool column_major=false)` | size must equal `w*h` else `std::runtime_error`. Row-major input is **moved** from the caller's vector (`std::move`), leaving it empty. Flags `update_data` |
| `updateTexture(i, data, cudaExtent& extent, column_major=false)` | `setExtent` then above |
| `updateTexture(i, Eigen::Ref<const MatrixX<DATA_T>, 0, Stride<Dynamic,Dynamic>> values, bool column_major=true)` | Eigen input (default Eigen layout is column-major, hence default `true`); `memcpy` when `false`. No size check |
| `updateTexture(i, eigen, extent, column_major=true)` | with extent change |
| `copyDataToGPU(i, sync=false)` | `cudaMemcpy2DToArrayAsync` of `cpu_values_[i]` (pitch `w*sizeof(DATA_T)`); clears `update_data` |
| `queryTexture(i, point)` `__host__ __device__` | device: `tex2D<DATA_T>(tex_d, point.x, point.y)`; host: `queryTextureCPU`. `point` is normalized $(u,v)$ ($z$ ignored) |
| `queryTextureCPU(i, point)` | software version |

Inherited conveniences (`queryTextureAtWorldPose` etc.) are in [texture_helper.md](texture_helper.md).

## Interpolation

With hardware linear filtering and normalized coords the sample at $(u,v)$ uses texel centers at half-integers. The CPU mimic converts $q_x=uw-\tfrac12$, $q_y=vh-\tfrac12$, applies the address mode, then interpolates the four neighbours ($x_0=\min(\lfloor q_x\rfloor,w-2)$, $x_1=x_0+1$, likewise $y$):

$$
f(q)=\Bigl[(x_1-q_x)\,Q_{00}+(q_x-x_0)\,Q_{10}\Bigr]\frac{y_1-q_y}{y_1-y_0}+\Bigl[(x_1-q_x)\,Q_{01}+(q_x-x_0)\,Q_{11}\Bigr]\frac{q_y-y_0}{y_1-y_0}
$$

> **In words:** Bilinear interpolation: the value at $q$ is a weighted blend of the four surrounding texels $Q_{ab}$, with weights proportional to proximity (first along $x$, then along $y$). At a texel centre you get that texel exactly; halfway between four you get their average.

where $Q_{ab}$ is the texel at $(x_a, y_b)$ (`Q_11..Q_22` in code). `cudaFilterModePoint` returns the texel at `round(q)`. Address modes supported on the CPU: `Clamp` (clamps $q$ to $[0,w-1]$) and `Border` (returns `createPartialCudaTuple<DATA_T>(borderColor[0..3])` if $q\le0$ or $q>w-1$ — slightly stricter than hardware, which only returns border beyond the half-texel); other modes (`Wrap`, `Mirror`) throw `std::runtime_error`. Filter modes other than linear/point throw.

## Example (from tests)

```cpp
TwoDTextureHelper<float4> helper(1);
helper.GPUSetup();
helper.setExtent(0, extent);                  // extent = make_cudaExtent(10, 20, 0)
helper.updateTexture(0, data_vec);            // row-major vector of float4
helper.updateOrigin(0, make_float3(0,0,0));
helper.updateResolution(0, 0.1f);
helper.enableTexture(0);
helper.copyToDevice(true);
// device: helper.ptr_d_->queryTextureAtWorldPose(0, make_float3(x, y, 0));
// host:   helper.queryTextureAtWorldPose(0, make_float3(x, y, 0));
```
