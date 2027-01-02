# A correlated Binomial SD fit must not stop at a false perfect correlation

## 1. Goal
Make the fit in `test_binomial_sd_bootstrap_corr_refit_1334.jl` reach its log-likelihood floor of -129.25 (#2137).

## 2. Implemented
When a two-coefficient correlated Binomial fit with an `sd()` formula ends with a raw correlation parameter of 12 or more
in size, it restarts from zero correlation with BFGS. The restart is kept if it is a converged optimum and gains more than
1e-5 in log-likelihood. Otherwise the existing retry at 8.3 runs as before.

## 3a. Decisions and Rejected Alternatives
- The cause: the gradient vanishes in the tail (correlation near 1 or -1), so the first optimiser reports convergence there
  at -129.33370. The same likelihood reaches -129.24286 at a correlation parameter of 1.26. The floor in the test is right.
- The old retry sometimes found the better optimum and rejected it, because it accepts only an equal objective.
- Accepting any better result from the retry at 8.3 was not enough: that restart can stall in the tail.
- Always starting from several points was rejected: fits that end away from the tail are left exactly as they were.

## 4. Files Touched
`src/binomial_sd_regression.jl`, new `test/test_2137_binomial_sd_corr_boundary_restart.jl`,
`news/2137-binomial-sd-corr-boundary-restart.md`, the check-log entry and this report.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-30-binomial-sd-corr-boundary.md`.

## 6. Tests of the Tests
On the base the new test fails for seeds 4 and 6 (4 failures of 11). Seed 2 checks that a true boundary optimum stays there.

## 7a. Issue Ledger
Refs #2137. The retry and warm start of #1334 are unchanged.

## 8. Consistency Audit
The retry at 8.3 exists only in this function. In 120 new data sets, 5 fits gained and none lost log-likelihood.

## 9. What Did Not Go Smoothly
The unchanged test passes on Kohaku with Julia 1.13.5 and 1.10.12. The reported value appears there once the starting
intercept is moved by a few 1e-12: 6 of 12 such starts ended at -129.3337016624. Those six, rerun through the whole
fitter, give that value before the change and -129.2428550831 after it.

## 10. Known Residuals
The machine of the report was not used for a rerun. A fit that ends in the tail takes one more optimisation.

## 11. Team Learning
A zero gradient in a flat tail is not evidence of a maximum. Compare the likelihood at an interior restart.

## 12. Cross-Product Coverage
Covers: `(1 + x | g)` with an `sd()` formula, logit link tested.
It does NOT cover: correlated blocks of three or more coefficients, or the same check in other families.
