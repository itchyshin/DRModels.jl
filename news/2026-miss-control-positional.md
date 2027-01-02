- **`miss_control` accepts drmTMB's positional calls and `nothing` (refs #2026).**
  `miss_control("drop")`, `miss_control("include", "model")` and
  `miss_control(response = nothing)` were errors. The Julia default (`"fail"`, `"fail"`)
  is unchanged. Which arguments were supplied is not recorded, and drmTMB's `engine`
  argument is not available.
