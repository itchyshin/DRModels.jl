# Gaussian `(1 | p | g)` in mu and sigma, ML, correlation near 1 (#1366)

## What changed

The ML route for a Gaussian fit with `(1 | p | g)` in both the mean and the sigma formula now
evaluates the group effects in whitened coordinates `za, zb` with `va = za` and
`vb = tanh(eta) za + sech(eta) zb`, where `rho = tanh(eta)`. The prior on `(za, zb)` is the identity.
The change is the single commit of PR #1674, cherry-picked so its authorship is kept. It applied to current
`main` without a conflict. It removes `_gsl_at_gradient_floor` and the `prior_prec` argument of
`_gsl_mode`, which the earlier #1366 attempt had added.

Why it fails on `main`: the correlated prior `(va^2 - 2 rho va vb + vb^2) / (1 - rho^2)` subtracts nearly
equal numbers and multiplies their rounding error by `1 / (1 - rho^2)` (about `2e6` at `atanh(rho)` 8 and `1.6e7` at 9).
The inner Newton solve then cannot see the objective decrease it is looking for, stalls just above its
gradient gate, and the fit returns `-1e18` with `converged = false`. Which side of the gate a run lands on
depends on last-bit differences between processor kernels, so it fails on some machines only.

## Algebra check (read by hand, then tested)

- Prior and Jacobian: `(va, vb) = J z` with `J = [1 0; tanh sech]`, `det J = sech(eta) = sqrt(1 - rho^2)` per
  group. The old code added `+0.5 log(1 - rho^2)` per group to the objective and used the Hessian in `(va, vb)`.
  In `z`, `logdet H_z = logdet H_v + 2 Ga log sech(eta)`, so `0.5 logdet H_z` supplies exactly the old term and the
  caller adds nothing. The identity prior has no normalising term to add.
- Gradient and Hessian: with `da = d tanh`, `db = d sech`, `g[k] = c fa + da fe + za`, `g[Ga+k] = db fe + zb`,
  `H_aa = c^2 faa + 2 c da fae + da^2 fee + 1`, `H_ab = c db fae + da db fee`, `H_bb = db^2 fee + 1`. These match
  the chain rule through `eta = eta0 + d (tanh za + sech zb)`. The `+1` on the diagonal is the identity prior; it replaces a prior block of size
  `1 / (1 - rho^2)`, so the Hessian no longer carries a `1e7`-sized term that cancels.
- Derivative through ForwardDiff including `eta`: the Laplace value takes one Newton step in `z` for a Dual `theta`
  (unchanged mechanism), and `tanh`, `sech` carry the `eta` partials. `_gsl_sech` uses `exp(-|x|)`; its
  derivative at `x = 0` is 0, which is the true derivative.
- Map back: `vb = tanh(eta) za + sech(eta) zb` is applied to the conditional modes before the reported random
  effects (`c * va`, `d * vb`) are formed.
- Independent check: `test_gaussian_musigma_corr_laplace_bigfloat.jl` (kept) compares the Laplace value, its outer
  gradient including the `eta` component, and the reported modes with a 256-bit reference that works in the
  original coordinates, at `eta = 1, +-8, +-atanh(prevfloat(1.0))`. It fails on `main` (0/20 settings) and passes with the change (20/20).
- Other users of the removed names: `_gsl_at_gradient_floor` and the `prior_prec` keyword of `_gsl_mode` had no
  caller outside `_fit_gaussian_sigma_sd_laplace`; no test, doc or other source file mentions them. Other
  callers of `_gsl_mode` (`sigma_ranef_blocks_laplace.jl`, `sigma_structured_laplace.jl`, the REML routes) never
  passed `prior_prec` and are unchanged. The REML correlated route still uses the old `rho =` path of `_gsl_joint`.

## Four variants compared

Same data and settings: the issue fixture plus 42 simulated data sets (correlation in
`{-0.999, -0.8, 0, 0.5, 0.8, 0.95, 0.999}`, six sizes from 20 groups of 3 rows to 80 groups of 3 rows, fixed seeds),
5 processor settings (`OPENBLAS_CORETYPE` unset, Haswell, Zen, SkylakeX, Sandybridge), Julia 1.13.5 and 1.10.14.
A fit fails if it returns the `-1e18` sentinel or `converged = false`.

| Variant | Failures, Julia 1.13.5 (of 215) | Failures, Julia 1.10.14 (of 215) | Converged flag differs between processors |
|---|---:|---:|---:|
| base (`main`) | 81 (31 sentinel) | 93 (27 sentinel) | 18 and 18 of 43 data sets |
| whitened (this change) | 0 | 0 | 0 and 0 |
| #1827 (damping seed and cap) | 85 (5 sentinel) | 81 (2 sentinel) | 21 and 20 |
| roundoff-tolerant line search | 63 (0 sentinel) | 81 (0 sentinel) | 17 and 24 |

Where base converges and the true correlation is not near 1 (|rho| <= 0.8), whitened differs from base by at most
`3.9e-7` in log-likelihood and `2.9e-5` in the seven non-correlation parameters. The correlation parameter itself
is not comparable there: the likelihood is flat towards the edge, whitened runs on to `atanh(rho)` of 14 to 18
where base stops near 9, at the same log-likelihood. Whitened results are the same across processors to `1e-6` in the
seven non-correlation parameters. Whitened is the best of the four; no other variant was implemented.

## Tests

- `test_gaussian_musigma_corr_ml_near1.jl`: added `@test fit.converged`; header comment corrected. No value or tolerance changed.
- New `test_gaussian_musigma_corr_ml_negedge.jl`: simulated data, 40 groups of 5 rows, true `rho = -0.999`.
- Each of the three files, 2 Julia versions x 5 processor settings x `--check-bounds` yes and auto (20 settings):
  | File | `main` | this change |
  |---|---:|---:|
  | near1 (with the new assertion) | 5 of 20 pass | 20 of 20 |
  | negative edge | 0 of 20 | 20 of 20 |
  | 256-bit reference | 0 of 20 | 20 of 20 |
  The new `fit.converged` assertion is the only one that catches `main` in 4 of the 15 failing near1 settings (finite
  log-likelihood but `converged = false`).

## Wider checks

- 16 related Gaussian location-scale files (the 12 named in the diagnosis plus the files that mention `_gsl_` or
  `musigma_corr`), default setting, both Julia versions: 32 of 32 file runs pass.
- Full suite, `--check-bounds=yes`, `DRM_TEST_SHARD` k/4 as in CI, on the committed source (the only later edit is the
  header comment of `test_gaussian_musigma_corr_ml_near1.jl`):
  Julia 1.13.5, all four shards exit 0. Julia 1.10.14, shards 3 and 4 exit 0. Shards 1 and 2 stop early on two
  old problems that are on `main` too (checked on a pristine copy of `main`): `test_coverage_chibar_lrt_q2.jl`
  fails on 1.10.14 (`t.pvalue <= naive1`, 0.1337 against 0.1190; passes on 1.13.5), and `test_cholesky_guards.jl`
  and `test_cox_reid_characterization.jl` hit `invalid redefinition of constant Main.D` because an earlier file in the
  same shard runs `import Distributions as D` (1.10.14 only; both pass alone on both versions). Re-running those two shards
  with a keep-going copy of `runtests.jl` (not committed) shows no other failing file.

## Not covered

- `method = :REML` for the same model still returns `-1e18` and `converged = false` on the issue data, on
  every processor setting tried (5 of 5, base and this change, Julia 1.13.5). Its route calls the same inner solver
  without the correlated-pair information. It needs its own change and test. Not touched here.
- Edge fits: at `atanh(rho)` of 14 to 18 the reported standard error of the correlation parameter is meaningless
  (1e-15 or `Inf`, from the pseudo-inverse printed with the singular-Hessian warning); the code was not changed to report
  `NaN` there. Reported random effects at the edge were wrong on `main` (largest error 1.66 against a 256-bit mode,
  `2e-16` now). Fits that converged on `main` with the correlation not at the edge change by at most `7e-8` in the
  parameters and `2e-9` in the log-likelihood; routes without the correlated pair are bit-identical.
- Inner mode with several solutions: at strongly negative `eta` the Laplace objective can have two modes per group, and
  the value of `fit.nll(theta)` then depends on the warm start (on one simulated case 187.760 from a warm start against
  184.838 from a cold start at `eta = -12`; the algebra is right, the warm start picks the other mode). The 256-bit
  reference test uses the fitted object's warm state, so it passes only when that state lands in the lowest mode. The test
  was not changed. The existing mode-uniqueness check at the estimate still compares against a zero start.
- Outer optimiser, unchanged and not fixed here (so processor dependence is reduced about 3 to 5 times, not removed):
  on a 300-data-set adversarial campaign the change still stops with `converged = false` where `main` converged on a
  few data sets (for example `y` scaled by 0.01 with `rho = -0.999`, 3 of 5 processors), stops at a lower
  log-likelihood than `main` on 26 of 300 (all `converged = false`), and reports `converged = true` at a point
  worse than one it can itself evaluate on 4 of 300 (R066, R288, R063, R044; gaps 0.02 to 1.1). `main` has the same
  problem on 14 of 18 such data sets.
- `-1e18` still returned on some data: 34 of 1500 fits against 250 on `main` (Julia 1.13.5). R264 (`rho = -1`, 40 groups,
  `y * 100 + 1000`, unbalanced) gives the sentinel 10 of 10 runs where `main` returned `-1521` with
  `converged = false`. Traced on Totoro: the inner solve at the failing theta stops with a Hessian that is not positive
  definite although the gradient is about `1e-6` (a slow drift along a direction of negative curvature, minimum diagonal
  1.01), so a relative gradient gate would not help; the outer optimiser then ends on that point. It is not a scale
  problem of the gradient gate. All-singleton groups with `rho = 0.99` are not identified and give the sentinel on 2 of 10
  runs. Not fixed here; no test added because it would fail.
- The near1 fixture test depends on the processor on `main` (it passed there in 1 to 4 of 10 settings, depending on the bounds-checking mode); the negative-edge and
  256-bit tests are the reliable detectors (each fails on `main` 10 of 10).
- Cherry-picked commit `d94766841` keeps the original trailer (`Claude Opus 5.5`); the follow-up commits use `Claude Code`.
- Pre-existing, separate: `F_both_tiny_rho0` (both SDs about `e^-7`) converges to -222.310 while drmTMB reaches -222.132; same on `main`.
- Julia versions other than 1.10.14 and 1.13.5; Windows and macOS runners; processors beyond the five kernel settings.
