# 2026-12-30: hurdle Poisson restored as `TruncatedPoisson()` + `hu` (refs drmTMB#1267)

- Julia 1.10.12, Linux. 25 targeted test files, one process at a time. `test_hurdle_poisson_1267.jl`: 35/35 on the branch; it errors and fails on `main`.
- drmTMB 0.9.0 reference on the #1267 data: log-likelihood -180.727425089.
- Not run: the full test suite, Julia 1.13, macOS, Windows, the docs build.
