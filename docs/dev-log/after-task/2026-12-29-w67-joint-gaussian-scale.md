## 1. Goal

Find out whether the residual scale accounts for the likelihood gap in the
constant Gaussian joint fit. [DRModels.jl #2094](https://github.com/itchyshin/DRModels.jl/issues/2094)

## 2. Implemented

The pinned R oracle exports the negative log likelihood, effective log SD
and scale derivative at 13 shared coefficients for each of two models.
One has a constant outcome and zero predictor slope. The other has a nonzero
predictor slope and small nonzero residuals. Both include all four combinations
of observed and missing outcomes and predictors. Julia evaluates its prepared
objective at the effective log SD from R.

The largest objective difference was `1.23e-10`. The largest difference
between the R scale score and the Julia score adjusted by the measured
clamp derivative was `6.97e-9`.

## 3a. Decisions and Rejected Alternatives

Use the scale reported by the running R model and measure its derivative by
central differences. This keeps the comparison independent of any Julia
implementation of the clamp. The results support an explicit compatibility
option that scores the R scale. The two runtime files needed for the option
are on the forbidden list and appear in open PRs.

## 4. Files Touched

- `test/fixtures/joint_missing_predictor/w67_scale_oracle.R`
- `test/fixtures/joint_missing_predictor/w67_scale_oracle.tsv`
- `test/test_w67_joint_gaussian_scale.jl`
- `docs/dev-log/check-log.d/2026-12-29-w67-joint-gaussian-scale.md`
- `docs/dev-log/after-task/2026-12-29-w67-joint-gaussian-scale.md`
- `/tmp/codex-w67/logs/prbody-DRModels.jl.md`

## 5. Checks Run

- Built drmTMB from a clean archive of `99bb72f653ab9517475752b94b8da2b4022c4bb3` using R 4.6.2. The oracle checks the installed namespace fingerprint before fitting. Two runs produced byte-identical tables.
- Julia 1.13.5 passed 463 assertions across seven files with bounds checking, including 133 new assertions. The suite discovery check found the Wave 67 file.
- On the original constant-response reproduction, fitted log likelihoods were 447.2921 in pinned R and 582.8616 in Julia. Both withheld convergence.

## 6. Tests of the Tests

Substituting the raw log SD for the effective log SD in the Julia objective
comparison failed all 18 comparisons outside the clamp band. All 115 other
assertions passed in the same mutation run.

## 7a. Issue Ledger

#2094 remains open. The commit supplies the shared-coordinate evidence.
Changing the Julia fit depends on a free lane for
`src/joint_missing_predictor.jl` and `src/joint_missing_frontend.jl`.

## 8. Consistency Audit

The test checks both ends of the scale band and includes its endpoints.
It checks that the residual scale affects the observed outcome with a missing
predictor, while rows with missing outcomes contribute only predictor
information or zero. The commit contains only new tests, generated R values
and reports. The staged paths have zero overlap with the forbidden list.

## 9. What Did Not Go Smoothly

Homebrew R could not load the TMB binary in the shared R library. The local
framework R wrapper loaded it and built the clean pinned package.

## 10. Known Residuals

The explicit fitting option and its convergence verdict are pending.
Verification targets the joint missing-predictor tests and oracle replay.

## 11. Team Learning

Memory receipt: The former DRM.jl routing name resolved the missing manifest.
The project note calls for aligning likelihoods before changing a scale.
The prior-work sweep found previous local time-zone and residual-row fixes.
Golden Set: outside the scope of this numerical fixture.

## 12. Cross-Product Coverage

The evidence covers the single Gaussian predictor route with an intercept-only
outcome scale and all four row masks. It does NOT cover predictor-dependent
scales, Bernoulli or multiple imputation predictors, optimizer parity,
covariance estimates or post-fit reporting under a new scale rule.
