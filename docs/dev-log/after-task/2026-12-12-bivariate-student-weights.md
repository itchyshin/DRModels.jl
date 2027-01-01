# Prior weights for bivariate Student fits (D11-F3)

## 1. Goal

Apply row prior weights to fixed-effect bivariate Student fits and check complete-pair results against the compiled drmTMB likelihood.

## 2. Implemented

The Student entry point uses the fixed-effect bivariate weight check. After the existing predictor and response filters run, the residual fitter reads the aligned weights. It excludes zero-weight rows from the likelihood and initial-value regressions. The same objective supplies the optimizer, the Hessian and the reported likelihood.

## 3a. Decisions and Rejected Alternatives

The fit retains the row count and fitted values for zero-weight observations. The existing complete-pair identification check also requires a positive-weight pair when weights are supplied. Estimates for partly observed rows continue to use the Student marginal density for the observed response.

## 4. Files Touched

- `src/bivariate_student.jl`
- `test/test_bivariate_student_weights.jl`
- `test/fixtures/bivariate_student_weights/{data.csv,expected.meta.toml,make_r.R,r_reference.tsv}`
- `news/bivariate-student-weights.md`
- `docs/dev-log/check-log.d/2026-12-12-bivariate-student-weights.md`
- `docs/dev-log/after-task/2026-12-12-bivariate-student-weights.md`

## 5. Checks Run

- `Rscript --vanilla test/fixtures/bivariate_student_weights/make_r.R` produced the weighted reference. R 4.6.0 loaded private drmTMB 0.9.0 built from `8d950ba76517d6edf189fdf96404626fcf546e21`. At unit weights the rebuilt TMB objective matched the public R fit within 1e-10. The weighted optimum had a maximum absolute score of 3.61e-6.
- `julia +1.12 --startup-file=no --color=no --check-bounds=yes --project=. test/test_bivariate_student_weights.jl` passed 20 assertions.
- Seven complete Julia test files ran with the same flags. Student passed 17, Student large-nu passed 152, bivariate missing defaults passed 97, bivariate schema caching passed 13, Student inference passed 15, bridge passed 150, and prior weights passed 208. All 652 assertions passed.
- `julia +1.12 --startup-file=no --color=no --check-bounds=yes --project=. bench/run_sparse_tmb_nd.jl` converged at log likelihood −256.5084.

## 6. Tests of the Tests

On Julia 1.12.6 with bounds checks, the four weighted cases all errored on the original source. The first failure in each case was the control check rejecting prior weights.

## 7a. Issue Ledger

CCE-24 D11-F3 tracks this change. Open PR #1555 changes Student convergence and covariance handling after optimization. This patch edits the objective and leaves that post-fit code intact.

## 8. Consistency Audit

The weight vector is subset by the same two row filters as the response and design data. The Gaussian source was read for its weight pattern. The reference generator uses the public unweighted fit to supply inputs to the compiled R objective. It commits generated data and numerical summaries. An independent source review checked the objective, Hessian, retained row count, and existing PR overlap.

## 9. What Did Not Go Smoothly

The pinned R wrapper refuses explicit weights before it reaches TMB. The generator checks the rebuilt unit-weight objective against the public R result, then replaces the row-weight vector to produce the weighted reference. The first native optimizer tried, nlminb, stopped with a larger gradient. The fixture uses BFGS and checks the final gradient and Hessian.

## 10. Known Residuals

The R wrapper requires complete response pairs and refuses explicit weights. The native comparison uses the compiled likelihood for complete pairs. The Julia partial-response test uses integer row replication as its reference.

## 11. Team Learning

Memory receipt: The operating contract and lane checks guided source pinning, ownership, and the red-first tests.

Golden Set: Outside the scope of this bug repair.

## 12. Cross-Product Coverage

Covers: Native Julia fixed-effect Student log likelihood, covariance, and row alignment. The compiled R comparison covers fixed-effect fits with complete pairs and fractional or zero prior weights.

Does NOT cover: random and structured effects, weighted REML, or R partial-response fits.
