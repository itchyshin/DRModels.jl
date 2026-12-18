# 2026-12-13 — Tweedie series cache (#1544)

Shannon coordinating. Noether on the series, Karpinski on the allocation path.
No subagents.

## What was slow

A `Tweedie()` fit with `mu ~ (1 | g)` evaluates the Dunn–Smyth series at every
Gauss–Hermite node and at the two nested η derivatives inside it. Near the
upper power clamp the window is about 7,000 terms. Two things dominated:

- Extending that window toward smaller indices threw away the coefficients
  already stored and recomputed `polygamma` for the whole range.
- The same `(power, linear predictor)` was walked again for the density, its
  first derivative, and its second derivative.

Dual `loggamma` is not used. The dual value is the degree-3 Taylor of the
cached log-sum-exp while the gradient is running, and degree 4 only for the
final Hessian. Order above 4 still sums `loggamma` directly.

## Measured, one thread, Julia 1.11.7

`nu ~ 1`, n = 25, seed 1, warm second fit. Before, on `main`
(`7efdff56e7d1c2b1209c4fc2d715e74b45f77f94`): 82.858 s, 9.543e6 bytes,
loglik −23.19665797878853. After: 4.658 s, 1.220e7 bytes, loglik
−23.196657978030, identified coefficients within 1e-10. The power coefficient
sits past the upper clamp in both fits.

`sigma ~ x`, `nu ~ x`, n = 240, seed 77. The issue's run did not finish
inside 60 s. Warm after this change: 24.405 s, 2.051e8 bytes, loglik
−25.420354464788, 52 iterations, converged. The first call in a fresh process,
including compile, was 59.379 s and 5.560e9 bytes.

## Tests

Fourteen Tweedie files, 327 passed, 0 failed. The new file is
`test/test_tweedie_series_perf.jl` (19 of those).

## Rose

The speed and allocation figures above are from this session, not extrapolated.
No public function, export, default, tolerance, or convergence rule changed.
No drmTMB source was added. The sparse q4 engine was not edited.
