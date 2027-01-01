# Beta random slopes with a tightly clustered sigma level

## 1. Goal
Stop `Beta()` fits with `(0 + x | g)` or `(1 | g) + (0 + x | g)` from returning `-1e18`, or ending far below the
fixed-effect model, when one `sigma` level has tightly clustered responses (#2154).

## 2. Implemented
- Beta terms for shapes above 1e6 use a form in which the large log-gamma parts cancel exactly.
- A Beta fit that ends below the fixed-effect model it contains is refitted from that model.
- Log sigma has the soft limit of the fixed-effect fit; a fit that ends at it warns; the reported sigma is the scored one.
- `converged` for these Beta fits needs a stationary point.
- An absent SD is released after the refit from the fixed-effect model, or with a tight sigma level.
- Where a search reaches a sigma at which the new density or limit differs from the old, the old search is repeated
  and its end point kept if it scores higher under the new ones.

## 3a. Decisions and Rejected Alternatives
A looser inner tolerance was rejected: the value itself was wrong by up to 0.08 per observation at log sigma -15, so the
outer gradient would have stayed wrong. `_fit_beta` was left alone; it still uses the old density.

## 4. Files Touched
`src/indep_slopes_laplace.jl`, `test/test_2154_beta_slope_tight_sigma.jl`, `news/2154-beta-slope-tight-sigma.md`, and the
two dev-log files.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-30-2154-beta-slope-tight-sigma.md`.

## 6. Tests of the Tests
The new file failed on the old code (41 failures) and passes now. The density is checked against 256-bit arithmetic.

## 7a. Issue Ledger
Refs #2154. Related: #1225, whose clamp warning is unchanged.

## 8. Consistency Audit
The other Beta routes (crossed, structured, quadrature, fixed effects) keep the old density and were not checked at tiny
sigma. The other families in this file keep their own terms and `converged` rule.

## 9. What Did Not Go Smoothly
52 of 96 ordinary fits differ from main in the last digits. Instrumenting main showed that exactly those fits try an extreme
log sigma during the search. A first version of the test asserted `converged` where rounding decides it.

## 10. Known Residuals
- `(1 | g) + (0 + x | g)` can still stop at a local optimum below `(0 + x | g)`: 0.56 lower for seed 1, noise 1e-6.
- Fits can stay a few hundredths below main where log sigma runs far down (largest seen 0.02).
- The repeated search roughly doubles the time of many slope fits.
- With exact ties the likelihood has no maximum; the fit warns and reports `converged = false`.
- The fixed-effect fits of this design still report `converged = false`.

## 11. Team Learning
When a line search fails at an extreme scale, measure the rounding error of the objective before changing tolerances.

## 12. Cross-Product Coverage
Covers: Beta, independent intercept and slope terms on the mean, ML, fixed effects in `sigma`.
It does NOT cover: `sd()` formulas at tiny sigma, other families, or other Beta routes.
