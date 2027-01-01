## 1. Goal

Compare `coevolution_vc` with drmTMB for the four axes of a bivariate Gaussian fit. Refs #2138.

## 2. Implemented

`coevolution_vc(fit; rule = :drmtmb)` reports the variance and SD of each axis in covariance order. For trees, it multiplies the covariance by the maximum tip depth after checking that all tips have the same depth within R's relative tolerance.

## 3a. Decisions and Rejected Alternatives

Issue #2039 calls for an explicit rule. Existing callers still receive dictionaries and the raw fitted covariance. I used named tuples for R's ordered, named values. The `axes` field gives the row and column order of the Julia matrix.

Julia's unlabelled shared block represents one full block. R requires explicit labels in its formula. Julia can also fit a separate block per trait, which R refuses. The new reporting rule rejects this layout without changing the fitting grammar.

## 4. Files Touched

- `src/coevo_accessors.jl`
- `test/test_coevolution_vc_drmtmb.jl`
- `news/2138-coevolution-vc.md`
- `docs/dev-log/check-log.d/2026-12-31-coevolution-vc.md`
- `docs/dev-log/after-task/2026-12-31-coevolution-vc.md`
- `PRBODY.md` stays outside the commit.

## 5. Checks Run

On Totoro, R 4.6.1 loaded drmTMB main `fe68249fe` with `pkgload::load_all()` on one core. The build took 39 seconds and the nine reference fits took 12.5 seconds. The R optimizer returned code 0 for all nine. Repeating both tree fits at height 4 gave the same printed values as height 2. I removed the temporary clone.

Local Julia 1.13.5 used `JULIA_NUM_THREADS=1 julia --startup-file=no --project=. -O1` to include the new test, `test/test_coevo_accessors.jl` and `test/test_associate_corpairs_coevolution_parity.jl` in one process. On DRModels.jl base `2aaf21fe4`, the three files passed 293, 51 and 222 checks in 137 seconds overall.

On 1 January 2027, PR #2203 merged main `d924c6710` without conflicts. All 566 checks passed on one Julia thread. On one Totoro core, all 11 fits with drmTMB `58d51ecda` returned optimizer code 0. At 12 decimal places, the full model's covariance between mu2 and sigma1 rounded to −0.118910660904. Both symmetric entries now use that value. The tolerances are unchanged.

## 6. Tests of the Tests

The first comparison failed on the unsupported keyword. The negative controls check a split by trait, a relative tip depth spread of 1e-7, a lognormal fit and an unknown rule. R also rejected the split by trait for every provider and the uneven tree.

## 7a. Issue Ledger

Refs #2138. This addresses the variance report in #2039. The summary accessor remains separate.

## 8. Consistency Audit

On the height-2 tree, R gave a variance of 1.649652190170 for the first mean. The same covariance on the raw scale gives half that variance. Tests check the stored matrix after reporting, unchanged correlations and exact zeros between separate blocks.

## 9. What Did Not Go Smoothly

The initial 1e-6 limit on covariance differences between independent fits failed. Tightening the Julia optimizer tolerances left the largest difference at 4.98e-5. The test checks independent fits within 1e-4 per component and 1e-6 in log likelihood. At the same fitted covariance, reconstructed from R's Cholesky factor, it checks the report within 1e-12.

The shared closeout wrapper ran its ledger check in the hub and flagged unrelated projects. The report validator passed from this checkout and the evidence check passed separately.

Julia found the news fragment once and parsed it as one bullet. The release script on main expects a `## Development` heading, but `NEWS.md` uses `## Unreleased`. Its dry run stopped before assembling any fragments.

## 10. Known Residuals

These are point estimates. With `q4_vcov = false` the Julia fits skip the Hessian. During the comparison run, six fits had status `degenerate` and five had status `not_converged`. The stored log likelihood checks the objective value only. These fits cannot support model selection.

## 11. Team Learning

**Memory receipt:** The project router had no DRModels.jl manifest. The shared note on drmTMB and DRModels.jl numerics identified the scale difference. I checked both main branches and compared the providers on a common correlation matrix.

**Golden Set:** The relevant regression here is the scale check from #2039. Changing every branch length by the same factor should leave the unit-height report unchanged.

## 12. Cross-Product Coverage

The comparison covers full and separate mean and scale blocks for phylo, relmat, animal and spatial, plus identity K. It does NOT cover uncertainty, REML, other accessors, the R bridge or the full package test suite.
