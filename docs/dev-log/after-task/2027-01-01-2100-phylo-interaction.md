# Why ci-ok failed on PR #2100

## 1. Goal

Trace the failed check and verify the Gaussian fit when one pair drops out.

## 2. Implemented

Two assertions compare the log likelihood and pair-effect standard deviation with drmTMB.

## 3a. Decisions and Rejected Alternatives

The [ci-ok log](https://github.com/itchyshin/DRModels.jl/actions/runs/52780072372/job/163600914746) records a cancelled test matrix. Shard 2 passed. GitHub recorded a user cancellation on shards 1, 3 and 4. There was no evidence for changing the solver.

## 4. Files Touched

The change adds three lines to `test/test_w64_phylo_interaction.jl`, a news fragment and the two dated verification notes.

## 5. Checks Run

All 182 original checks in the file passed locally. On Totoro, one core ran drmTMB 0.9.0 (`58d51ecda`) via `pkgload::load_all`. The check log records the final Julia run.

## 6. Tests of the Tests

The original covariance check uses Julia's own fitted standard deviation. The new check compares it directly with R at an absolute tolerance of 1e-6.

## 7a. Issue Ledger

Refs #2080. PR #2100 needs a complete CI run.

## 8. Consistency Audit

For the R fit, take the full grid in `data.tsv` and omit rows 1–3, 11, 13 and 24. Fit the Gaussian pair intercept to `varying` with predictor `x` and constant residual scale. The 42 rows represent 15 pairs.

## 9. What Did Not Go Smoothly

The supplied log was empty. The GitHub job annotations identified the cancellation.

## 10. Known Residuals

The cancelled shards left part of the suite untested.

## 11. Team Learning

Check the individual job annotations before treating a failed aggregate check as a numerical error.

## 12. Cross-Product Coverage

This extra comparison covers Gaussian maximum likelihood. It does NOT cover count models or restricted maximum likelihood.
