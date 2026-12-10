# angle_utils.cuh

Angle wrapping and interpolation, `__host__ __device__ static inline`, with `double` and `float` overloads. Namespace `angle_utils`.

**Source:** `include/mppi/utils/angle_utils.cuh`

| Function | Formula |
|---|---|
| `normalizeAngle(angle)` | Wraps to $(-\pi,\pi]$ (approximately; see below). With $r=\operatorname{fmod}(\theta+\pi,\,2\pi)$: result $=r+\pi$ if $r\le0$, else $r-\pi$. |
| `shortestAngularDistance(from, to)` | $\operatorname{normalize}(\text{to}-\text{from})$ — signed shortest rotation from `from` to `to`. Meaning: the turn needed to get from one heading to another without going the long way round (e.g. $350^\circ\to10^\circ$ is $+20^\circ$). |
| `interpolateEulerAngleLinear(a1, a2, alpha)` | $\operatorname{normalize}\big(a_1+\alpha\,\operatorname{shortest}(a_1,a_2)\big)$ (Kuffner 2004, algorithm 6). $\alpha=0\to a_1$, $\alpha=1\to a_2$ wrapped. Meaning: blends two angles by moving a fraction $\alpha$ of the shortest way from $a_1$ to $a_2$. |

Details:
- `fmod` keeps the sign of the dividend: for $\theta+\pi<0$, $r\in(-2\pi,0]$, and $r+\pi$ lands in $(-\pi,\pi]$. For $r>0$, $r-\pi\in(-\pi,\pi)$. Input exactly at $\pm\pi$ maps to $+\pi$ or $-\pi$ depending on rounding; the float version "might not be exact" and differs slightly between systems (source comment).
- Constants used: `M_PI` (cast to `float` in the float version). Large magnitudes lose precision in `float` due to the `fmodf` of a large number.
- Mixed `float`/`double` arguments are ambiguous for overload resolution; cast explicitly.

```cpp
float err = angle_utils::shortestAngularDistance(yaw, yaw_ref);  // in (-pi, pi]
```
Used in dynamics (yaw states), costs (heading error), and the Euler routines in [math_utils.md](math_utils.md).
