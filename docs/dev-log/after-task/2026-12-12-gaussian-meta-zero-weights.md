# Skip zero-weight rows in the Gaussian meta-analysis likelihood (CCE-24)

## 1. Goal

Match the native drmTMB likelihood for a fixed-effect Gaussian model with known per-row sampling variances and a zero prior weight.

## 2. Implemented

The `meta_V(v)` row loop checks the prior weight before evaluating the variance and residual. This keeps the likelihood finite when a row that contributes zero would otherwise produce an infinite variance.

## 3a. Decisions and Rejected Alternatives

The regression uses a fixed coefficient vector to isolate the defect from optimization. An excluded row has an extreme but finite scale predictor. The reference drops only that row and evaluates the same coefficients. The retained-row count remains nine in the weighted fit.

## 4. Files Touched

- `src/gaussian_meta.jl`
- `test/test_gaussian_meta_zero_weights.jl`
- `test/fixtures/gaussian_meta_zero_weights/{data.csv,expected.meta.toml,make_r.R,r_reference.tsv}`
- `news/gaussian-meta-zero-weights.md`
- `docs/dev-log/check-log.d/2026-12-12-gaussian-meta-zero-weights.md`
- `docs/dev-log/after-task/2026-12-12-gaussian-meta-zero-weights.md`

## 5. Checks Run

- `Rscript --vanilla test/fixtures/gaussian_meta_zero_weights/make_r.R` generated the same negative log-likelihood for the weighted and dropped-row fits. The R comparator was drmTMB 0.9.0 at `8d950ba76517d6edf189fdf96404626fcf546e21`, installed in the private library under R 4.6.0.
- `julia +1.12 --startup-file=no --color=no --project=. --check-bounds=yes test/test_gaussian_meta_zero_weights.jl` passed 6/6 after the fix.
- Six full affected test files passed 488/488 under the same Julia flags.
  - `test/test_meta.jl` passed 3/3.
  - `test/test_meta_v_fixed_route.jl` passed 23/23.
  - `test/test_meta_v_reml.jl` passed 68/68.
  - `test/test_meta_random_effect.jl` passed 101/101.
  - `test/test_weights_re_parity.jl` passed 208/208.
  - `test/test_fitted_modes_sigma_weights.jl` passed 85/85.
- `julia +1.12 --startup-file=no --color=no --project=. --check-bounds=yes bench/run_sparse_tmb_nd.jl` converged at log likelihood −256.5084.

The tests ran from `ffe6b6f33` plus this patch. By closeout, `origin/main` had advanced to `db7eff6033`. The `gaussian_meta.jl` blob, control path, and all six affected test files matched the tested base.

## 6. Tests of the Tests

Julia 1.12.6 with bounds checks on `ffe6b6f33d7076e07797a1c5d5d850d9572fd11d` gave three passes and three failures. The retained-row fit returned `NaN` at the probe. Removing the row gave 18.341220651313037 in Julia. Native drmTMB gave 18.341220651313041 both ways.

## 7a. Issue Ledger

CCE-24 item 3 tracks this defect. Open PR #1707 changes the stored REML objective after fitting. The older stacked #1321 patch adds prior weights and a weighted REML restriction to its older base. Its row loop still evaluates the density before multiplying by the weight.

## 8. Consistency Audit

The row sum supplies both optimization and the Hessian. Positive weights enter the same expression as before. Native drmTMB checks the prior weight before evaluating the Gaussian density. The fixture generator calls the public R package and stores generated numbers. The independent review checked the likelihood, curvature, red regression, and scope. [Pinned R kernel](https://github.com/itchyshin/drmTMB/blob/8d950ba76517d6edf189fdf96404626fcf546e21/src/drmTMB.cpp#L2977-L2984)

## 9. What Did Not Go Smoothly

A fit can reach a finite optimum while the objective still returns `NaN` at a finite trial point. The regression probes the objective directly so an apparently good fit cannot hide the failure. The general preflight lease listing stalled. The target ref diffs, CCE lane ledger and current GitHub PR files provided the ownership check. The closeout wrapper reported an R validator failure from the brain root. The report structure and placeholder checks passed when run directly in this worktree.

## 10. Known Residuals

The case uses one zero-weight row with known per-row sampling variance and a fixed-effect scale formula. Other Gaussian likelihoods have their own row loops.

## 11. Team Learning

Memory receipt: The lane ownership checks and the project rule about exact R provenance guided the work. The R generation script records a fitted-objective value at the same coefficients used by Julia.

Golden Set: Outside the scope of this repair.

## 12. Cross-Product Coverage

Covers: The fixed-effect Gaussian `meta_V` ML row likelihood, with a direct R comparison and a dropped-row comparison.

Does NOT cover: Weighted REML, meta-analytic random effects, or other Gaussian likelihoods.
