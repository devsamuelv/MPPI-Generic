# math_utils.h

Host/device math helpers: macros, integer utilities, quaternion / DCM / Euler conversions in the NWU frame, interpolation, and the host-only inverse error function / normal CDF used by samplers and risk code. All functions are in `mppi::math` unless stated.

**Source:** `include/mppi/utils/math_utils.h`

Includes `angle_utils.cuh`, `matrix_mult_utils.cuh`, `risk_utils.cuh`. Alias `namespace matrix = ::mppi::matrix_multiplication;` inside `mppi::math`. Constant `const float GRAVITY = 9.81f;`.

## Macros

| Macro | Meaning |
|---|---|
| `SQ(a)` | `((a) * (a))`; argument is evaluated twice. Defined only if not already defined. |
| `MPPI_ALIGN(n)` | Alignment attribute: `__align__(n)` (nvcc), `__attribute__((aligned(n)))` (GCC), `__declspec(align(n))` (MSVC); `#error` otherwise. Use as `float name[size] MPPI_ALIGN(16) = {0.0f};` so arrays in params structs can be loaded with 128-bit vector loads. |

## General helpers

| Function | Description |
|---|---|
| `std::vector<int> sample_without_replacement(int k, int N, std::default_random_engine g = {})` | Host. Floyd's algorithm: returns $k$ distinct indices in $[0,N)$ in random order. Throws `std::logic_error` if `k > N`. The engine is taken **by value**, so the default argument always yields the same default-seeded sequence and the caller's engine is not advanced. |
| `float expr(float r, float x)` | $\left[1+(r-1)x\right]_+^{1/(r-1)}$ — Tsallis q-exponential (`r` is $q$); returns 0 when the base is $\le 0$. `r == 1` gives a division by zero (not handled; callers use the plain exponential then). |
| `float linInterp(x, x_min, x_max, y_min, y_max)` | $y = \frac{x-x_{\min}}{x_{\max}-x_{\min}}(y_{\max}-y_{\min}) + y_{\min}$. Extrapolates outside the range; no guard for $x_{\max}=x_{\min}$. |
| `template<class T=float> int sign(const T& a)` | $(a>0)-(a<0)$, i.e. $\{-1,0,1\}$. |
| `float sign(float)` | non-template overload at end of file: returns $+1$ for `value >= 0` (so `sign(0)=+1`) else $-1$. A call `sign(1.0f)` selects this non-template overload, **not** the template — they differ at 0. |
| `float clamp(float value, float min, float max)` | `fminf(fmaxf(value,min),max)`. |
| `int int_ceil(a, b)` / `constexpr int_ceil_const(a, b)` | $\lceil a/b\rceil$ for $a\ge0,b>0$ via $(a-1)/b+1$, with $0\mapsto0$. |
| `constexpr int int_multiple_const(a, b)` | smallest multiple of $b$ that is $\ge a$: $b\lceil a/b\rceil$. |
| `int nearest_quotient_4(a)` | $\lceil a/4\rceil$. |
| `int nearest_multiple_4(a)` | $4\lceil a/4\rceil$; used for aligned shared-memory sizes. |
| `float normDistFromCenter(r, r_in, r_out)` | $\dfrac{\lvert r-\tfrac12(r_{in}+r_{out})\rvert}{\tfrac12(r_{out}-r_{in})}$; 0 on the track centre line, 1 on either boundary. |
| `double timeDiffms(end, start)` | Host. `(end-start).count()/1e6` for `steady_clock::time_point` (assumes ns ticks) → milliseconds. |
| `Eigen::Matrix3f skewSymmetricMatrix(Eigen::Vector3f& v)` | $[v]_\times=\begin{bmatrix}0&-v_z&v_y\\v_z&0&-v_x\\-v_y&v_x&0\end{bmatrix}$. Takes a non-const reference. |

## Quaternions

Convention: arrays `float q[4]` are $(w,x,y,z)$ (scalar first), matching `Eigen::Quaternionf(w,x,y,z)`; frame is NWU, Euler sequence 3-2-1 (roll $\phi$, pitch $\theta$, yaw $\psi$), body→world.

Product $q_3=q_1\otimes q_2$:

$$
\begin{aligned}
w_3&=w_1w_2-x_1x_2-y_1y_2-z_1z_2\\
x_3&=x_1w_2+w_1x_2-z_1y_2+y_1z_2\\
y_3&=y_1w_2+z_1x_2+w_1y_2-x_1z_2\\
z_3&=z_1w_2-y_1x_2+x_1y_2+w_1z_2
\end{aligned}
$$

| Function | Host/Device | Semantics |
|---|---|---|
| `QuatMultiply(const float q_1[4], const float q_2[4], float q_3[4], bool normalize=true)` | both | product above; if `normalize`, divides by $\lVert q_3\rVert$ (`rsqrtf` on device, `1/sqrtf` on host). `q_3` must not alias inputs. |
| `QuatMultiply(Eigen::Quaternionf ×3, bool normalize=true)` | both (host in practice) | `q_3 = q_1*q_2`, optionally `normalize()`. |
| `QuatInv(const float q[4], float q_inv[4])` | both | $q^{-1}=q^*/\lVert q\rVert$ — conjugate scaled by inverse **norm** (not squared norm), so the result is only the true inverse for unit $q$. |
| `QuatInv(Eigen::Quaternionf, Eigen::Quaternionf&)` | both | `q.inverse()`. |
| `QuatSubtract(float q_1[4], float q_2[4], float q_3[4])` | **device only** | $q_3=q_2\otimes q_1^{-1}$ (rotation taking $q_1$ to $q_2$), normalised. Non-const params. |
| `QuatSubtract(Eigen::Quaternionf q_1, q_2, q_3&)` | both | `q_3 = q_2 * q_1.inverse()`. |
| `Euler2QuatNWU(r,p,y, q)` | `float`+`float[4]` and `float`+`Eigen::Quaternionf&`: both; `double`+`double[4]`: **device only** | With half angles $c_\phi=\cos\frac\phi2$ etc.: $w=c_\phi c_\theta c_\psi+s_\phi s_\theta s_\psi$, $x=s_\phi c_\theta c_\psi-c_\phi s_\theta s_\psi$, $y=c_\phi s_\theta c_\psi+s_\phi c_\theta s_\psi$, $z=c_\phi c_\theta s_\psi-s_\phi s_\theta c_\psi$. On device the half angles are wrapped with `angle_utils::normalizeAngle` and evaluated with fast `__sincosf`; on host `sincosf` is used. |
| `Quat2EulerNWU(q, r, p, y)` (`float[4]` or `Eigen::Quaternionf`) | both | $\phi=\operatorname{atan2}(2(zy+wx),\,w^2+z^2-y^2-x^2)$, $\theta=-\arcsin\!\big(\operatorname{clamp}(2(xz-wy),-1,1)\big)$, $\psi=\operatorname{atan2}(2(yx+zw),\,w^2+x^2-y^2-z^2)$. The clamp prevents NaNs from round-off. |
| `Quat2DCM(const float q[4], float M[3][3])` | both | Standard rotation matrix $M_{00}=w^2+x^2-y^2-z^2$, $M_{01}=2(xy-wz)$, $M_{02}=2(xz+wy)$, … assuming unit $q$. |
| `Quat2DCM(const Eigen::Quaternionf&, Eigen::Ref<Eigen::Matrix3f>)` | host (not `__device__`) | `q.toRotationMatrix()`. |
| `omega2edot(p,q,r, e[4], ed[4])` | device only (float array) / host (Eigen) | Quaternion kinematics $\dot e=\tfrac12\,e\otimes(0,p,q,r)$ for body rates $\omega=(p,q,r)$; each component is e.g. $\dot e_0=\tfrac12(-pe_1-qe_2-re_3)$. |

## Rotating points

$$p' = q\otimes(0,p)\otimes q^{-1}$$

- `RotatePointByQuat(const float q[4], const float3& point, float3& output)` – via two non-normalising `QuatMultiply` calls.
- `RotatePointByQuat(const Eigen::Quaternionf&, const float3&, float3&)`, `RotatePointByQuat(q, Eigen::Ref<Vector3f> point, Eigen::Ref<Vector3f> output)` (`q*point`).
- In-place overloads: `(const float q[4], float3& point)`, `(Quaternionf, float3&)`, `(Quaternionf, Eigen::Ref<Vector3f>)`.
- `RotatePointByDCM(M, point, output, matrix::MAT_OP operation = NONE)` with `M` as `const float[3][3]`, or `Eigen::Ref<Matrix3f>` (with `float3` or `Vector3f` points). `NONE` computes $Mp$; `TRANSPOSE` computes $M^\top p$. The `float[3][3]` version calls `matrix::gemm1` with the opposite `MAT_OP` because the C array is row-major while `gemm1` is column-major.

## Euler → DCM

`Euler2DCM_NWU(r, p, y, float M[3][3])` / `(…, Eigen::Ref<Matrix3f>)` (both host+device), body→world 3-2-1:

$$
M=\begin{bmatrix}
c_\theta c_\psi & s_\phi s_\theta c_\psi-c_\phi s_\psi & c_\phi s_\theta c_\psi+s_\phi s_\psi\\
c_\theta s_\psi & s_\phi s_\theta s_\psi+c_\phi c_\psi & c_\phi s_\theta s_\psi-s_\phi c_\psi\\
-s_\theta & s_\phi c_\theta & c_\phi c_\theta
\end{bmatrix}
$$

(Device: angles wrapped to $[-\pi,\pi]$ and `__sincosf` used.)

## Body offset → world position

$$x_{world}=x_{body}+R\,o$$

`bodyOffsetToWorldPoseQuat`, `bodyOffsetToWorldPoseEuler` (`rotation` = roll,pitch,yaw as `float3` or `Eigen::Ref<Vector3f>`), `bodyOffsetToWorldPoseDCM` — each with `float3` and Eigen overloads; signature `(offset, body_pose, rotation, output)`. Useful for e.g. mapping a sensor/wheel offset into world coordinates.

## Normal CDF and inverse (host)

| Function | Formula |
|---|---|
| `double normalCDF(double x)` (host+device) | $\Phi(x)=\tfrac12\operatorname{erfc}(-x/\sqrt2)$ |
| `std::vector<double> calculateCk(size_t steps)` | Series coefficients $c_0=1$, $c_k=\sum_{m=0}^{k-1}\frac{c_mc_{k-1-m}}{(m+1)(2m+1)}$ cached in a function-local `static` vector (not thread-safe). |
| `double inverseErrorFunc(double x, int num_precision=5)` | $\operatorname{erf}^{-1}(x)=\sum_{k=0}^{n}\frac{c_k}{2k+1}\left(\tfrac{\sqrt\pi}{2}x\right)^{2k+1}$ evaluated with Horner's method. Accuracy degrades as $\lvert x\rvert\to1$. |
| `inverseErrorFuncSlow` | same series with explicit `pow` (reference implementation). |
| `inverseNormalCDF(x, num_precision=10)` | $\Phi^{-1}(x)=\sqrt2\,\operatorname{erf}^{-1}(2x-1)$ |
| `inverseNormalCDFSlow` | same using the slow erf⁻¹. |

Note: `calculateCk` resizes the cache to `steps` elements but then writes `c_vec[steps]` (loop `k <= steps`), which is one past the end — callers should be aware (potential out-of-bounds; source oddity).

Inverse-CDF values are used by risk-averse costs/sampling (see [`../cost_functions/README.md`](../cost_functions/README.md)).
