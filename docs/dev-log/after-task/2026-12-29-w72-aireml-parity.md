# Which Gaussian REML solver ran?

## 1. Goal

For [#2065](https://github.com/itchyshin/DRModels.jl/issues/2065), compare the two restricted maximum likelihood (REML) solvers on the same data. Time maximum likelihood (ML) separately and check each criterion against drmTMB.

## 2. Implemented

The baseline used to label the default fit L-BFGS. The default had changed for relatedness models and for two responses. The benchmark now requests L-BFGS on these routes and records which engine finished. It also runs automatic selection for two responses. Each time stays with the fit that produced it.

R matches Julia estimates by method and parameter name. For the second group effect, let `b = L21` and `c = L22` in the Cholesky factor of the group covariance. The SD is `hypot(b, c)` and the group correlation is `b / hypot(b, c)`. The delta method uses the covariance between `b` and `log(c)`. Residual correlation has its own row. Both R correlation links use the measured limit 0.999999.

## 3a. Decisions and Rejected Alternatives

I chose to withhold timing ratios if any REML repeat fails, falls back or disagrees with the reference fit. The absolute tolerances are 1e-6 for log likelihood and native coefficients. The relative tolerance for standard errors is 1e-5. This choice affects benchmark summaries only. The files retain the measurements. Subtracting an independently timed standard error calculation cannot measure the automatic solver's search time, so that field is recorded as `NA`.

## 4. Files Touched

- `bench/aireml_baseline.jl`, `bench/aireml_parity.jl` and `bench/aireml_drmtmb_speed.R`
- `bench/aireml_q2_speed.jl`, `bench/aireml_q2_exact_lbfgs.jl` and `bench/aireml_relmat_speed.jl`
- `test/test_w72_aireml_parity.jl` and `test/fixtures/w72_aireml_parity.csv`
- `news/w72-aireml-parity.md`, `docs/dev-log/check-log.d/2026-12-29-w72-aireml-parity.md` and this report

## 5. Checks Run

Julia 1.13.5, one BLAS thread, R 4.6.2, TMB 1.9.27 and drmTMB 0.9.0. The fixture test records the build fingerprint from `tools/drmtmb_provenance.R`. Set `DRM_AIREML_R_LIB` to the library containing drmTMB for live R checks. The default test uses the stored results.

```sh
julia --project=. --check-bounds=yes test/test_w72_aireml_parity.jl
out=$(mktemp -d)
export AIREML_DATA="$out"
julia --project=. bench/aireml_baseline.jl --smoke --out="$out"
julia --project=. bench/aireml_q2_speed.jl "$out/two.csv" phylo 32 4 --smoke
Rscript bench/aireml_drmtmb_speed.R "$out/r.csv" "$out" "$DRM_AIREML_R_LIB" two_phylo_32 2 both
```

All 104 checks passed with the live R comparison enabled. The L-BFGS baseline reproduced the fitted coefficients and covariance matrices within tolerance for all 36 repeats across 12 fits. At 32 tips, the three two-response searches took 204, 120 and 60 value-only calls and 203, 120 and 60 gradient calls, respectively. Counts exclude standard error calculations.

Four data sets gave eight comparisons with R across ML and REML. The largest absolute gaps were 9.21e-12 for log likelihood, 3.79e-7 for estimates and 2.35e-7 for standard errors. Three additional 32-tip REML comparisons gave a maximum log likelihood gap below 2e-11 between Julia solvers. The exact-score benchmark ran on three 20-group examples.

## 6. Tests of the Tests

Before the fix, the automatic two-response command skipped its requested fit and wrote no result. An empty R input directory also returned success. The R script now rejects missing data, a gap in numbering, partial Julia output, competing tree and matrix files, unknown groups, duplicate terms and missing terms. Synthetic repeats test that a fast but invalid result cannot earn a speed ratio.

## 7a. Issue Ledger

Refs #2065. The existing estimation code was unchanged. This work covers the benchmark and numerical comparison. The question of whether ML or REML should be the default remains open.

## 8. Consistency Audit

The exact-score script now imports the two-response functions directly. It previously cut the source at a particular line of text. A second calculation differentiated the covariance transformation with ForwardDiff, including a negative group correlation and a positive residual correlation.

## 9. What Did Not Go Smoothly

The sparse one-response phylogenetic route rejected an explicit L-BFGS keyword. It uses the default call. Optim also warned about a nonfinite gradient during a two-response search. The retained fit converged. The R comparisons use the retained fits.

## 10. Known Residuals

The small examples establish numerical agreement for those inputs. They cannot establish a speed advantage or interval coverage. Automatic Julia fits report whole-fit time. The L-BFGS evaluation counts come from a checked replica.

## 11. Team Learning

Check which engine finished before reading a benchmark label. Two solvers reaching the same likelihood can conceal a dispatch mistake.

Memory receipt: the DRM.jl routing note and the Wave 71 audit guided the check for earlier work. The coordination board and file exclusions kept this change in the benchmark scripts.

Golden Set: no memory retrieval behaviour changed. The numerical tests above exercise solver selection.

## 12. Cross-Product Coverage

The paired runs cover one-response relatedness fits with two and ten mean coefficients, and two-response relatedness and phylogenetic fits with constant residual scales.

Does NOT cover: full package tests, coverage simulations, new estimators, random log scales or a change to the public fitting API.
