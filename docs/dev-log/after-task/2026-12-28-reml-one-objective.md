# One objective for every exact Gaussian REML fit

## 1. Goal
Make `loglik`, `gradient`, `hessian`, `convergence_status`, `objective_at` and profile intervals of a REML
fit use the likelihood that was maximised. Extends brain decision D-342, option A, from two responses with a
structured effect to the other exact Gaussian REML models. Refs #2025, #2065.

## 2. Implemented
- `fit.nll` is the restricted objective on 14 routes that returned the ML one.
- `gradient(fit)` reads the REML score on every REML fit, q = 4 and phylogenetic `sigma` included.
- `objective_at` moves the means to their GLS values, and works on fits it used to refuse.
- Profiles are available for two-response `(1 | p | g)` REML fits. Profiles of the Laplace REML fits now warn
  that they are ML profiles.
- `objective_at` refuses `sigma` labels on phylogenetic-`sigma` REML fits. It returned the fitted value.

## 3a. Decisions and Rejected Alternatives
- Shinichi asked to "finish the implementation" on 28 December 2026. It was read as option three of the list
  before it: correct the other REML models, and merge nothing.
- q = 4 and phylogenetic `sigma` keep the ML objective behind `fit.nll`. Their REML criterion integrates the
  coefficients out by a Laplace approximation and is not a function of them.
- Those profiles warn and are not refused, because existing code uses them.
- `objective_at` uses central differences, exact on a quadratic, since some objectives take no dual numbers.

## 4. Files Touched
Seventeen files in `src/` and `docs/`, `news/2025-reml-one-objective.md`, new `test/test_reml_objective_all.jl`
and `test/fixtures/reml_profile/`, and ten existing test files that pinned the ML objective.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-28-reml-one-objective.md`.

## 6. Tests of the Tests
The new tests failed on the old code on every route, and the tests for the review findings failed before the
fixes. A logging pass over 208 test files recorded 319 REML fits from 25 places in the code: only q = 4 and
phylogenetic `sigma` still differ from `-loglik`, as intended.

## 7a. Issue Ledger
- #2025: the status of crossed and `sd()` REML fits no longer reads the ML score. Left open for its owner.
- Draft PR #1999 also moves the means in `objective_at`. The two changes overlap and need one of them dropped.
- Draft PRs #2027, #1948 and #1899 touch neighbouring REML code.

## 8. Consistency Audit
Consumers of `fit.nll` were read one by one: status, curvature check, profiles, profile curves, ratio
profiles, response rescaling, the lognormal wrappers. ML and MAP branches are not touched.

## 9. What Did Not Go Smoothly
- The first version shared one variable between threaded calls, and `objective_at` stopped with an error far
  from the fit. An independent reviewer found both. All 14 routes are now tested for each.
- A comparison run in R used about 250 cores on the shared server for five minutes, because its OpenMP
  threads were not capped. It was stopped and rerun on one core.

## 10. Known Residuals
- A profile end can stop slightly early when a group variance is close to zero (`rho12`: deviance drop 3.821
  where 3.841 is wanted). Seen under ML too, so older than this change.
- Profiles of a mean coefficient use the restricted objective at that coefficient. Their coverage was not studied.
- `parameter_surface` and `profile_curve` of the Laplace REML fits show the ML likelihood, with a warning.

## 11. Team Learning
Cap `OMP_NUM_THREADS` as well as the BLAS threads for any R process that loads TMB. Run each new test file with
shifted seeds before trusting it.

## 12. Cross-Product Coverage
Covers: Gaussian, `method = :REML`; fixed effects, `(1 | g)`, crossed, `relmat`, `meta_V` alone and with
`(1 | g)`, `sd()` formulas (ordinary and phylogenetic), `phylo(1 + x | g)`, two responses with fixed effects or
`(1 | p | g)`.
It does NOT cover: q = 4; phylogenetic effects on `sigma`; non-Gaussian REML; interval coverage in simulation;
a drmTMB comparison of mean, `rho12` or group-correlation profiles.

Memory receipt: D-342 set the choice of objective. Golden Set: not run.
