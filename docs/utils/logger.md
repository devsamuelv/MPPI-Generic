# logger.hpp

A tiny printf-style, colourised, levelled logger used by `Managed` and everything deriving from it. Namespace `mppi::util`.

**Source:** `include/mppi/utils/logger.hpp`

## Levels
`enum class LOG_LEVEL : int { DEBUG = 0, INFO, WARNING, ERROR, NONE }`. A message of level $\ell$ is printed iff `log_level_ <= ℓ`, so `NONE` silences everything and `DEBUG` prints everything. `static LOG_LEVEL GLOBAL_LOG_LEVEL = LOG_LEVEL::WARNING;` is the initial default of each logger (note `static` in a header ⇒ one copy per translation unit; it is read when a logger is constructed).

Colour escape constants (`const char[]`): `BLACK, RED, GREEN, YELLOW, BLUE, MAGENTA, CYAN, WHITE, RESET`. Colours used: DEBUG green, INFO cyan, WARNING yellow, ERROR red.

## `MPPILogger`
| Member | Semantics |
|---|---|
| `MPPILogger()`, `explicit MPPILogger(LOG_LEVEL)` | defaults: level `GLOBAL_LOG_LEVEL`, output `stdout`. Copyable/movable; virtual destructor. |
| `setLogLevel(level)` / `getLogLevel()` | |
| `setOutputStream(std::FILE*)` / `getOutputStream()` | any `FILE*` (`stderr`, file). The logger does not own or close it. |
| `template <class... Args> void debug/info/warning/error(const char* fmt, Args const&... args)` | format with `snprintf` (printf specifiers; args must be printf-compatible, i.e. not `std::string`), then call the virtual `*_impl(const std::string&)`. Formatting happens even if the message is filtered out. **No newline is appended** — include `\n` in `fmt`. |
| protected virtual `debug_impl/info_impl/warning_impl/error_impl` | level check + `surround_fprintf`. |
| protected virtual `surround_fprintf(FILE*, prefix, suffix, message)` | `fprintf("%s%s%s", prefix, message, suffix)`. |
| protected `format_string(fmt, args...)` | two-pass `snprintf` into a `std::vector<char>`. |

`using MPPILoggerPtr = std::shared_ptr<MPPILogger>;`

Customising: subclass and override `*_impl`/`surround_fprintf` (e.g. route to ROS logging), then pass to `obj->setLogger(std::make_shared<MyLogger>())`.

```cpp
auto logger = std::make_shared<mppi::util::MPPILogger>(mppi::util::LOG_LEVEL::INFO);
dynamics.setLogger(logger);        // Managed API
logger->info("rollouts: %d, dt: %f\n", num_rollouts, dt);
logger->setOutputStream(stderr);
```
Host only; do not call from device code.
