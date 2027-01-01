## 1. Goal

Compare `drm_phylo_penalty_sweep` on DRModels.jl main d924c6710 with drmTMB main 58d51ecda.

## 2. Implemented

Gaussian is the default. Callers can pass data, family, scales and control in R order. With `compat = :drmtmb`, the sweep uses a unit-height tree and returns fits and names in input order, including repeats.

## 3a. Decisions and Rejected Alternatives

The native dictionary keeps its numbered keys. Separate vectors let the R report repeat a name without losing a fit. The coupled solver retains only a Boolean, so the numeric code is missing.

## 4. Files Touched

- `src/phylo_penalty.jl`
- `test/test_2138_phylo_penalty_sweep.jl`
- `news/2138-phylo-penalty-sweep.md`
- `docs/dev-log/check-log.d/2027-01-01-2138-phylo-penalty-sweep.md`
- `docs/dev-log/after-task/2027-01-01-phylo-penalty-sweep.md`
- `PRBODY.md` (local summary only)

## 5. Checks Run

On Totoro, one core built drmTMB with `pkgload::load_all()` in 37 seconds. Three R checks took about 19 seconds in total. I removed the temporary clone.

Local Julia 1.13.5 with `JULIA_NUM_THREADS=1 julia --project=. -O0` passed all 291 checks in 67.7 seconds of test time. The new comparison passed 63, the existing penalty tests 73, prior conventions 21, tiny scales 21 and docstring examples 113. A separate dispatch check found no ambiguity among the seven methods.

## 6. Tests of the Tests

Before the change, the first positional data call raised `UndefKeywordError`. The test checks the fit at each position, including both 0.5 entries. Doubling all branch lengths tests the scale conversion.

## 7a. Issue Ledger

Refs #2138. The default and keyword family forms overlap #1935. This change leaves the separate penalty constructor alone.

## 8. Consistency Audit

R returned code zero on every fit. The test checks the Julia convergence flag separately from the absent integer code. R returned `pdHess = true` with standard errors enabled and `false` when disabled.

## 9. What Did Not Go Smoothly

R multiplies the transformed correlation by 0.999999. Julia applies the Fisher transform to the correlation directly. The largest observed absolute gaps were 0.0000123 in log likelihood and 0.00000131 in correlation.

## 10. Known Residuals

The tests allow absolute differences of 0.00002 and 0.000002 respectively. They leave the two engines' correlation parameterizations intact.

## 11. Team Learning

Memory receipt: The repository's parity scorecard flagged the tree-scale difference. Repeating the R sweep at twice the height checked that the reference values still applied.

Golden Set: No release fixtures changed.

## 12. Cross-Product Coverage

This comparison covers a coupled Gaussian mean and log scale, repeated scales, custom penalty settings and disabled standard errors. It does NOT cover bivariate fits, other families or the full package suite.
