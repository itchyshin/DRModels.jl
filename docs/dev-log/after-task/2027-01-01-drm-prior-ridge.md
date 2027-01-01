## 1. Goal

Compare `drm_prior_ridge` on DRModels.jl d924c6710 with drmTMB 58d51ecda.

## 2. Implemented

Julia accepts `dpar, coef, lambda, intercept` in R order. Callers can name
trailing arguments. All forms check the target and precision before fitting.

## 3a. Decisions and Rejected Alternatives

Keep the existing keyword form, symbol selectors and optional intercept.
Reject Boolean precision even though Julia treats a Boolean as an integer.
The shared penalty calculation already gives zero for `lambda=0`.

## 4. Files Touched

- `src/fixed_priors.jl`
- `test/test_drm_prior_ridge_parity.jl`
- `news/2138-drm-prior-ridge.md`
- `docs/dev-log/check-log.d/2027-01-01-drm-prior-ridge.md`
- `docs/dev-log/after-task/2027-01-01-drm-prior-ridge.md`
- `PRBODY.md` (local only)

## 5. Checks Run

On one Totoro core, `pkgload::load_all()` loaded a fresh drmTMB main clone.
All three Gaussian fits converged. The temporary clone was removed.

| Penalized coefficients | Data log likelihood | Penalty | Objective |
| --- | ---: | ---: | ---: |
| Mean slope and log sigma intercept | -16.46704409 | 0.24012502 | 16.70716911 |
| Mean intercept and slope | -17.27828243 | 3.65606417 | 20.93434660 |
| None (zero precision) | -16.39810781 | 0 | 16.39810781 |

Julia 1.13.5 ran with `JULIA_NUM_THREADS=1` and `--project=. -O1`.
All 154 checks passed across four test files.

- `test_drm_prior_ridge_parity.jl` (47)
- `test_cov_1125n5_link_fixed_prior.jl` (21)
- `test_w14_zero_ridge_prior_value.jl` (4)
- `test_fixed_priors.jl` (82)

## 6. Tests of the Tests

Before the change, 5 constructor checks passed, 15 failed and 8 errored.
Julia accepted unsupported targets and Boolean precision. Positional calls
raised method errors.

## 7a. Issue Ledger

Refs #2138. This change covers only `drm_prior_ridge`.

## 8. Consistency Audit

The prior table and bridge call the keyword constructor. The formula in
`docs/src/priors.md` still applies. The test checks each fitted coefficient
on its link scale and separates the data likelihood from the ridge penalty.

## 9. What Did Not Go Smoothly

The December ledger described checks on a different revision. Julia main
had only a keyword constructor and deferred target checks until resolution.

## 10. Known Residuals

Open PR #1933 also adds positional ridge methods. Reconcile those methods
before integrating both changes.

## 11. Team Learning

Memory receipt: The December 27 prior constructor note identified zero
precision and Boolean input as separate cases. The fresh R run confirmed both.

Golden Set: No hub regression in scope.

## 12. Cross-Product Coverage

Covers: The four parameter selectors at construction and three ordinary
Gaussian fits with positive or zero precision.

Does NOT cover: Numerical fits for other families, other prior constructors
or the full package suite.
