# Four-axis correlations in Julia and R

## 1. Goal

Compare `coevolution_cor` on DRModels.jl `b0c2672a1` with native drmTMB `fe68249fe`.

## 2. Implemented

The new test fits the same 384 paired observations in Julia that supplied the R references. It checks the field order, axis labels, symmetry, unit diagonal and every correlation.

## 3a. Decisions and Rejected Alternatives

I treated the R row and column names as the order given by Julia's `axes` field. The existing tests require a plain Julia matrix. I kept the tree at height four because the common scale factor cancels in a correlation.

## 4. Files Touched

- `test/test_coevolution_cor_drmtmb.jl`
- `news/2138-coevolution-cor.md`
- `docs/dev-log/check-log.d/2026-12-31-coevolution-cor.md`
- This report and the uncommitted `PRBODY.md`

## 5. Checks Run

On Totoro, one core, `pkgload::load_all()` took 36 seconds to build drmTMB. The two reference runs took 12 and 7 seconds. A 7-second repeat supplied the tree covariance. All ten final R fits converged. Both dimension names matched the axes in each R result.

Locally, `JULIA_NUM_THREADS=1 julia --project=. test/test_coevolution_cor_drmtmb.jl` passed 67 checks in 79 seconds on Julia 1.13.5.

On 1 January 2027, merge `ce5f078da` brought in DRModels.jl main `d924c6710` without conflicts. The same one-thread Julia test passed all 67 checks in 83.4 seconds. On one Totoro core, all ten fits converged with drmTMB `58d51ecda9ef5fab266a06c7428e5373f7ddaa1b`. The 40 correlations matched to 12 decimal places and the 16 tree covariance entries matched to 16 decimal places. The test values and tolerances stayed unchanged.

## 6. Tests of the Tests

The first run caught a difference of 0.000169 for the full correlated relatedness matrix. Tightening Julia's stopping rules reduced the difference. The largest difference after tightening was 0.000017 on the full tree. I used 0.00005 for independent fits and 1e-12 when both accessors read the same R covariance. The split tests require exactly zero in every cross-block position.

## 7a. Issue Ledger

Refs #2138. Covariance scaling remains with #2039 and validation of malformed fits with #1909.

## 8. Consistency Audit

The DRM.jl project notes directed the comparison to current main. Both implementations standardise the stored covariance. The existing Julia accessor tests check that calculation internally. These tests compare it with fitted R results.

## 9. What Did Not Go Smoothly

R flagged singular convergence on the first spatial examples. I discarded them and used 24 observations per group on a permuted four-by-four grid.

On 1 January, the news preview stopped because main uses `## Unreleased` and the assembler expects `## Development`. With that heading in a temporary copy, the unchanged assembler included this fragment once.

## 10. Known Residuals

The public Julia convergence check scores four fixed Cholesky terms in split models. The test uses the package's constrained diagnostic for these models. It checks the gradient and curvature on the free parameters. The public diagnostic remains unchanged.

## 11. Team Learning

The same data distinguish the two providers that use a supplied matrix. For the full model the means correlate at 0.23928 with the animal relationship matrix and 0.18875 with the correlated relatedness matrix.

## 12. Cross-Product Coverage

The comparison covers full and separate mean and scale blocks for animal, spatial, phylogenetic and relatedness models, including identity and correlated relatedness matrices. It does NOT cover uncertainty, REML or the other coevolution accessors. R rejects trait-wise blocks before fitting. Julia supports them under #309, so there is no matching R result for that layout.
