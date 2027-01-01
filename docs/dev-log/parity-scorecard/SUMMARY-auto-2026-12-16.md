# drmTMB (R) vs DRModels.jl (Julia) parity scorecard, 2026-12-16

Rows: 472.  PASS: 416 (88.1%).  PASS share among rows where both sides ran a comparison (PASS+FAIL): 97.7%.  EXISTS_ONLY rows (10) compare no values and are not counted as PASS.  KNOWN_GAP rows (5) are FAIL (or accepted MISSING_IN_JULIA) rows with a documented cause (see below); they are reported separately and are in neither the PASS nor the FAIL count above.

## Status counts

| status | rows |
|---|---|
| PASS | 416 |
| MISSING_IN_R | 18 |
| FAIL | 10 |
| EXISTS_ONLY | 10 |
| MISSING_IN_JULIA | 9 |
| KNOWN_GAP | 5 |
| REFUSED_BOTH | 4 |

Split by row kind: feature/EXISTS_ONLY=9; feature/FAIL=3; feature/KNOWN_GAP=2; feature/MISSING_IN_JULIA=8; feature/MISSING_IN_R=12; feature/PASS=167; fit/EXISTS_ONLY=1; fit/FAIL=7; fit/KNOWN_GAP=3; fit/MISSING_IN_JULIA=1; fit/MISSING_IN_R=6; fit/PASS=249; fit/REFUSED_BOTH=4

## Top 10 red rows by user impact
(ranked by family/feature commonality x status severity; red = FAIL, ERROR_*, HARNESS_ERROR, TIMEOUT, MISSING_IN_JULIA)

| # | row_id | status | quantity | max_rel_diff | linked | note |
|---|---|---|---|---|---|---|
| 1 | ft_confint_bootstrap | FAIL | val:lo[3] | 0.609 | drmTMB#1970;drmTMB#1805;drmTMB#1458;drmTMB#1315 | approx comparison tol=approx:0.5 ; percentile convention (codex 3 Dec, verdict c): drmTMB interpolates Hyndman-Fan type 8, DRModels.jl Statistics.quantile type  |
| 2 | re_gaussian_mu_sigma_re | FAIL | se:sd:sigma:h | 1 | DRModels.jl#1685 | logLik not compared: R=Laplace vs Julia marginal=LA ; julia marginal=LA ; converged R=FALSE Julia=false ; 1 of 12 quantities beyond tol |
| 3 | sp_poisson_s2 | FAIL | coef:mu:(Intercept) | 0.000254 |  | julia marginal=LA (docs: this route is Laplace despite the LA tag) ; second dataset spatial_c2 (seed 20261209): its own 50 sites on a 20 x 15 square (spatial_c2 |
| 4 | sp_nbinom2 | FAIL | coef:sd:site | 0.935 | DRModels.jl#1685;DRModels.jl#1511 | julia marginal=LA (docs: this route is Laplace despite the LA tag) ; converged R=FALSE Julia=false ; zero-SD boundary fixture (codex 3 Dec, verdict b): the fitt |
| 5 | ft_icc | FAIL | val:lower | 0.118 |  | return shape may differ ; 2 of 4 quantities beyond tol; also val:upper |
| 6 | ft_repeatability | FAIL | val:lower | 0.118 |  | return shape may differ ; 2 of 4 quantities beyond tol; also val:upper |
| 7 | ft_fitted_distribution | MISSING_IN_JULIA |  |  | drmTMB#1938;drmTMB#1784;DRModels.jl#1409;DRModels.jl#1381 | no Julia equivalent. no Julia counterpart exported (R adequacy/distribution outputs) |
| 8 | bx_biv_phylo_q2_s2 | FAIL | se:mu1:(Intercept) | 0.000143 |  | julia marginal=LA ; converged R=TRUE Julia=false ; SE not compared for 3 param(s) (NaN on one side): sd:mu1,sd:mu2,cor:mu1-mu2 ; second dataset phylo_t2b (phylo |
| 9 | re_student_crossed | FAIL | loglik | 0.6 | DRModels.jl#1685;DRModels.jl#1073 | julia marginal=LA (docs: this route is Laplace despite the LA tag) ; converged R=TRUE Julia=false ; 8 of 15 quantities beyond tol; also coef:sigma:(Intercept),c |
| 10 | biv_student | FAIL | converged |  |  | documented skip (4 Dec 7:38 PM decision): nu:(Intercept) (df) above 1e3 not compared (flat likelihood at the Gaussian limit; scorecard skip, not a package skip) |

## KNOWN_GAP rows

Known, accepted gaps (Shinichi, 3 Dec 4:58 PM): not chased further, not red, not counted as FAIL. The row, its worst quantity and its numbers stay in the CSV. If a listed row stops failing it reverts to its own status.

| row_id | quantity | max_rel_diff | reason |
|---|---|---|---|
| ph_gaussian_reml | se:mu:x | 0.00392 | REML SE convention: Julia keeps the plug-in (X'V^-1 X)^-1 SEs by design (this file's D1, 3 Dec); drmTMB adds the J Sth J' term. Coefficients and REML logLik agree to 1e-9; worst se:mu:x 0.00392 (Brian on recommendation 15 Dec, card D13) |
| ft_make_mesh |  |  | no Julia counterpart to drmTMB make_mesh (INLA-style SPDE mesh helper); accepted gap, not chased (Shinichi 17 Dec 2026 6:49 AM MT) |
| ft_coevolution | val:c24 | 0.0948 | flat q4 ridge, same cause as bx_coevolution_cor (D12): both fits stop non-converged on the small q4 set, so val:c24 differs by 0.0948 on main dab56d10; a duplicate of the bx_coevolution_* rows (Shinichi 17 Dec 2026 6:49 AM MT) |
| bx_biv_phylo_q4 | coef:cor:mu2-sigma2 | 0.0948 | flat-ridge residual: Shinichi 4 Dec: flat-ridge residual 4.87e-4, accepted (that figure is with #1709's q4 warm restart, which is not in this branch; this re-score on the #1689 tree without #1709 shows max_rel_diff 0.0948 on cor:mu2-sigma2); tol 1e-4 kept; Julia logLik >= R per earlier lane note |
| bx_coevolution_cor | val:c24 | 0.0948 | flat q4 ridge: both fits stop non-converged on the small q4 set (logLik within 1.2e-3, Julia >= R), so val:c24 differs by 0.09 (0.0948 on dab56d10); #1709's q4 warm restart does not close it (0.0806 on its head 1b37417f7). Optimiser path, no package change (Brian on recommendation 15 Dec, card D12, under this file's D5) |

## Method

- One dataset per data family is simulated in R with fixed seed (`gen_data.R`, `set.seed(20261203)`), written to CSV; both languages read the same CSV.
- Each row = one R process (`run_row.R`) and one Julia process (`run_row.jl`), table-driven from `rows.tsv` (generated by `make_rows.py` / `rows_def.py` / `rows_feat.py`); 10-minute cap each (TIMEOUT).
- Coefficients and SEs are compared at |a-b| <= 1e-6 + 1e-4*max(|a|,|b|). Random-effect SDs are compared on the SD scale (Julia log-SD transformed, SE by delta method). Correlated-slope blocks: R sd/cor vs Julia Cholesky/atanh parameters converted.
- logLik is compared only under the same integration rule: Laplace rows use `marginal = :Laplace` in DRModels.jl where accepted. Crossed/structured non-Gaussian routes carry the tag `:LA` but are documented as Laplace; they are compared and flagged in notes (see DRModels.jl#1677 for the `:LA` naming issue).
- Feature rows (predict, simulate, confint, bootstrap, residuals, plots, ...) compare numeric outputs when comparable; simulation and bootstrap rows use loose tolerances (different RNGs); plot/summary/print rows are existence/behaviour only.
- Status is MISSING_IN_JULIA / MISSING_IN_R when one side refuses by name (error message matches a refusal pattern) or has no counterpart; ERROR_* for other crashes; REFUSED_BOTH when both error. A Julia MethodError/UndefVarError is HARNESS_ERROR (call-shape or harness defect to triage), never MISSING_IN_JULIA. EXISTS_ONLY = the row only checks that the feature runs/exists; no value is compared, so it is not a PASS. KNOWN_GAP = a FAIL or MISSING_IN_JULIA row listed with a one-line reason in `known_gaps.tsv` (see README.md); `compare.py` relabels it, nothing else changes.
- Parameter names are paired exactly or through the explicit per-row `NAME_MAP` in `compare.py`; unmatched names are a `coefset` FAIL, never paired by position. Quantities the drivers cannot extract (logLik, SE, converged, ...) are recorded as `SWALLOWED` warnings: a note, or FAIL when the other language produced the quantity. A converged/non-converged disagreement between R and Julia is a FAIL on `converged` even when the numbers agree.
- `linked` = keyword-matched candidate OPEN issues/PRs in itchyshin/DRModels.jl and itchyshin/drmTMB (`link.py`); these are candidates, not verified matches. Nothing was filed or commented.

## Re-run

```
bash run_scorecard.sh            # all rows; env: DRM_JL_REPO, RLIB, DEPOT, JOBS (<=60), STAMP
bash run_scorecard.sh '^fe_'  # subset by row_id regex
```
Requires R with drmTMB installed (RLIB), Julia with the DRModels.jl project instantiated, python3. Output: `scorecard-<STAMP>.csv`.
