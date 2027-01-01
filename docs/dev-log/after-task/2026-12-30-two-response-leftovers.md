# Leftovers of the REML work: bootstrap, status label, profile searches, coverage

## 1. Goal
Clear the residuals listed at the end of the #2065 work: the bootstrap crash for two-response fits, a
status label that depended on units, a `rho12` interval that stopped early, a timing test that failed on busy
machines, and the missing coverage study. Refs #2065.

## 2. Implemented
- `bootstrap_result` for a bivariate Gaussian fit with one `phylo`, `relmat`, `animal` or `spatial` intercept on
  `mu1` and `mu2` (`_bootstrap_sigma_a_q2`). It draws new random effects from the fitted 2 by 2 covariance and
  refits with the same estimator.
- `convergence_status` tests every bivariate covariance after rescaling to common units.
- The profile search restarts from a non-zero SD for the group covariance of bivariate fits, as it already did
  for univariate ones.
- Profile searches finish when a random-effect SD is near zero. Found by the coverage study, not on the list.
- The Tweedie timing test takes the first of up to three tries under 40 s.
- `bench/reml_profile_coverage.jl` and developer note section 12: coverage of the profile intervals.

## 3a. Decisions and Rejected Alternatives
- Shinichi asked for this on 30 December 2026 ("Fix them all if possible. So number 2 and get them fixed.").
- The bootstrap reads the tree or matrix from the fit, so the caller does not supply it twice.
- When every solve in a search stops short, the arm still fails. A retry is accepted only when no other solve,
  accepted or not, reached a lower objective.
- A first version recorded a new reason, `:evaluation_limit`, for a search stopped by a rejected point. An
  existing test expects the reason of the rejection itself, which says more. That is what is kept.

## 4. Files Touched
`src/bootstrap_q4_phylo.jl`, `src/convergence_status.jl`, `src/inference.jl`,
`test/test_biv_bootstrap_label_profile.jl` (new), `test/test_tweedie_series_perf.jl`,
`bench/reml_profile_coverage.jl` (new), `bench/out/aireml/profile_coverage.csv` (new), developer note section 12,
`docs/src/tutorials/bivariate-coscale.md`, `news/2065-two-response-leftovers.md`.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-30-two-response-leftovers.md`.

## 6. Tests of the Tests
The phylo profile tests were run on the commit before that fix: 27 of their 54 checks failed. The `rho12` seeds
were chosen from 120 fits because their ends moved when the fix was switched off. The unit test uses the
cases that read `:degenerate` before.

## 7a. Issue Ledger
- #2065: this closes its listed residuals except those in section 10.
- Draft PR #1999 (#1976): its own 20 tests pass on `main`, which now fixes the same fault another way
  (`95f4baa67`, `d42acd1a1`). It conflicts with `main`. Not changed here.
- Draft PR #1899 (#946, #1430): still needed. Of its 76 tests, 21 do not pass on `main`: some check new
  internal functions, others that a fit stopped by a loose tolerance is not called converged. It conflicts with
  `main` in `src/reml_q2.jl` and `src/coevolution_q.jl`. Not changed here.

## 8. Consistency Audit
The profile fix is in the shared search, so it reaches every model that uses it. The full suite is the check on
the others. Draft PRs #2114 and #2115 also edit `src/inference.jl`.

## 9. What Did Not Go Smoothly
- The first coverage score counted failed searches (written as infinite) as covering the truth. Failures are now
  written as missing, and count against coverage.
- The coverage run of the two-response `relmat` design took longer than estimated and was split further.

## 10. Known Residuals
- Four-axis (q = 4) fits with `relmat`, `animal` or `spatial` still cannot be bootstrapped.
- ML searches for two responses in very different units (a ratio of 1e9) often end `:not_converged`. The label is
  honest; the search itself is not improved here.
- From R, drmTMB refuses profile and bootstrap intervals for these fits on its own side, so R users do not get
  them yet.
- A fit whose likelihood rises again towards a zero SD still reports a failed lower search. That is intended.

## 11. Team Learning
Score a failed interval as a failure, never as an infinite interval: the second reading hides the fault.

## 12. Cross-Product Coverage
Covers: Gaussian, ML and REML; one response with `(1 | g)`, `relmat`, `phylo`; two responses with `(1 | p | g)` and
one structured intercept. The coverage study does NOT cover: `animal` and `spatial` as separate designs, q = 4,
random slopes, predictors of sigma, the group SDs and correlation of two-response fits, bootstrap intervals, or
other families.

Memory receipt: D-414 records the REML objective used here. Golden Set: not run.
