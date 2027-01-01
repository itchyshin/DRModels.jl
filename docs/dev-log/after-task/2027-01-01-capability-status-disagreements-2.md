# After-Task Report: Capability-Status Disagreement Audit Round 2, ZeroOneBeta Phylo SE Fix, and Citation Guard (2027-01-01)

## 1. Goal

Audit the Julia side of the 10 remaining `capability-status-join.md` status-word disagreements left after the initial 13-to-10 pass, verify live two-engine evidence on Totoro for all 4 non-`DECISION` rows, fix any small under-40-line code or harness defect with test-driven development, repair stale line citations and family/route descriptions in `docs/design/capability-status.md`, refresh `docs/dev-log/evidence/parity-phylo-nongaussian.tsv` with current `#473` build provenance, and document precise `REAL-GAP` notes without touching Shinichi-owned decisions or permanent fences.

## 2. Implemented

- Fixed a default `se = true` crash on `ZeroOneBeta()` `phylo(1 | species)` and `relmat(1 | species)` fits (`Refs #739`):
  - Added `_dispersion_clamp(::Val{:zeroonebeta_fixed}) = 4.0` in `src/sparse_laplace_glmm.jl:261`, matching `aux_from` (`clamp(-2 * logsigma, -8.0, 8.0)`) in `src/zeroonebeta.jl:484` and the existing `_kind_sigma_clamp(::Val{:zeroonebeta_fixed}) = (-4.0, 4.0)` entry. Prior tests in `test/test_twin_gap_739.jl` passed `se = false`, leaving the default `se = true` Hessian selection path (`_se_hessian_path` at `src/sparse_laplace_glmm.jl:1349`) untested.
  - Added `test/test_zeroonebeta_phylo_se.jl` exercising default `se = true` on both `phylo(1 | species)` and `relmat(1 | species)` (verified RED before the 1-line fix, GREEN after).
- Repaired three R-to-Julia parity harness scripts in `tools/` (`Refs #473`):
  - Updated `tools/parity_phylo_nongaussian.R` to load `using DRModels` after `drmTMB:::drm_julia_setup()` (required since `drmTMB:::drm_julia_load_module()` switched from `using DRModels` to `Base.require(id)`) and replaced the unexported `drmTMB::beta()` call with `drmTMB::beta_family()`.
  - Applied the same 1-line `JuliaCall::julia_command("using DRModels")` repair to `tools/parity_phylo_penalty.R` and `tools/parity_associate.R`, which carried the identical `UndefVarError: DRModels not defined` regression.
  - Re-ran `tools/parity_phylo_nongaussian.R` on Totoro against `drmTMB 0.9.0` (`drmtmb_code_hash` `2415fac2e0c32cd5c76e424f3e010673f8ae6689d9d416ab244cc47584762dda`) and updated `docs/dev-log/evidence/parity-phylo-nongaussian.tsv`: all 3 cells (`phylo_gamma`, `phylo_binomial`, `phylo_beta`) pass `PARITY_PASS` (`phylo_beta` `max_abs_coef_diff = 1.556e-10`, `loglik_diff = 3.064e-11`, `max_rel_se_diff = 1.618e-07`).
- Tightened `tools/check_capability_citations.py` and repaired stale citations and prose in `docs/design/capability-status.md` (`Refs #339`):
  - Extended `tools/check_capability_citations.py` (+26 lines) to resolve clause-local single-line `include(...)` / `wired via` citations when a long paragraph names several `.jl` files within `+/- 400` characters, backed by `test/test_check_capability_citations.jl` (verified RED on synthetic and live stale citations, then GREEN `9/9`).
  - Re-pointed `src/DRModels.jl:161` to `src/DRModels.jl:178` (`chibar.jl`), `src/DRModels.jl:131` to `src/DRModels.jl:181` (`missing_data.jl`), and `src/DRModels.jl:40` to `src/DRModels.jl:38` (`fit_q4_sparse_tmb.jl`), and removed stale non-include line pointers (`src/DRModels.jl:160` and `src/gaussian_core.jl:740`).
  - Corrected the 4 non-`DECISION` rows in `docs/design/capability-status.md`:
    1. `Non-Gaussian phylogenetic random intercept (mean)`: updated from an outdated 8-of-16 split to the verified 10-of-16 family set shared by both engines (`Poisson`, `NegBinomial2`, `Gamma`, `Binomial`, `Beta`, `CumulativeLogit`, `BetaBinomial`, `ZeroOneBeta`, `LogNormal`, and `Tweedie`), with the same 6 shared non-Gaussian families refused on both sides (`Student` on `mu` `phylo`, `SkewNormal`, `TruncatedNegBinomial2`, `HurdleNegBinomial2`, `ZI-Poisson`, `ZI-NegBinomial2`).
    2. `Non-Gaussian phylogenetic location-scale (mu + log sigma)`: named the 2 supported coupled families (`NegBinomial2` and `Gamma`, plus standalone structured `sigma` in `src/sigma_structured_laplace.jl`) out of 16 non-Gaussian families.
    3. `Bivariate structured random effect on all four axes (q4 PLSM)`: noted bivariate `LogNormal()` `q=4` delegation (`src/bivariate_lognormal.jl`, `#471`) and native `drmTMB`'s ML `phylo`/`spatial` `diagnostic_only` boundary.
    4. `Missing-response handling (native, per fitted route)`: recorded landed `miss_control(response = "include")` masked/partial-pair likelihoods on bivariate `Gaussian`/`LogNormal`/`Student` (`#1409`) and univariate `Gaussian` (`#517`, `#559`), while preserving the `missing` chip under `#49` for the 13 univariate non-Gaussian routes that still use auto-triggered listwise deletion.

## 3a. Decisions and Rejected Alternatives

- Kept all 5-word capability status chips unchanged in `docs/design/capability-status.md`:
  - `Missing-response handling (native, per fitted route)` stays `missing` because 13 of 14 univariate family routes still auto-drop unobserved response rows (`_fit_observed_response_rows`) rather than evaluating a masked likelihood, and issue `#49` plus the 2026-08-24 chip-flip gate remain parked (~180 to 260 lines across 13 `@drm_entry` family front ends, `src/missing_data.jl`, and `src/bridge.jl`, well above the 40-line threshold).
  - `Non-Gaussian phylogenetic random intercept (mean)` stays `implemented` because `DRModels.jl`'s 5-word ladder has no `scope-limited` word; adding a sixth ladder word would require a maintainer taxonomy decision.
- Left all 6 `DECISION` / skip rows untouched (`REML (Gaussian fixed-effect location-scale)`, `AGHQ adaptive-quadrature marginal estimator`, `Model comparison suite`, `Heritability/repeatability/ICC accessors`, `Cross-family bivariate`, and `Missing-predictor imputation (mi())`).

## 4. Files Touched

- `src/sparse_laplace_glmm.jl`
- `test/test_zeroonebeta_phylo_se.jl`
- `test/test_check_capability_citations.jl`
- `tools/check_capability_citations.py`
- `tools/parity_phylo_nongaussian.R`
- `tools/parity_phylo_penalty.R`
- `tools/parity_associate.R`
- `docs/dev-log/evidence/parity-phylo-nongaussian.tsv`
- `docs/design/capability-status.md`
- `docs/dev-log/check-log.d/2027-01-01-capability-status-disagreements-2.md`
- `docs/dev-log/after-task/2027-01-01-capability-status-disagreements-2.md`

## 5. Checks Run

- `julia --startup-file=no test/test_check_capability_citations.jl` (Mac Studio): RED before `tools/check_capability_citations.py` (`4/9`) and RED on repo citations before `docs/design/capability-status.md` (`8/9`), then GREEN (`9/9` pass).
- `python3 tools/check_capability_citations.py --verbose` (Mac Studio): `OK -- 5 citation(s) verified against the source, 13 skipped as not precisely resolvable` (`0` failures).
- `python3 tools/parity_crosscheck.py` (Mac Studio): `CROSSCHECK: PASS`.
- `julia --startup-file=no --project=. test/test_zeroonebeta_phylo_se.jl` (Totoro, Julia 1.10.12, `OPENBLAS_NUM_THREADS=1`): verified RED (`ArgumentError: _dispersion_clamp: no log-dispersion bound registered for family kind zeroonebeta_fixed`) before `src/sparse_laplace_glmm.jl:261`, then GREEN (`6/6` pass) alongside `test/test_twin_gap_739.jl` and `tools/build_check_log.jl --check` on Totoro.
- `Rscript --no-init-file tools/parity_phylo_nongaussian.R` (Totoro, R 4.6.1 + Julia 1.10.12): verified RED on unmodified script (`UndefVarError: DRModels not defined` and unexported `drmTMB::beta()`), then GREEN (`3 of 3` `PARITY_PASS`, stamped `2415fac2e0c32cd5c76e424f3e010673f8ae6689d9d416ab244cc47584762dda`).

## 6. Tests of the Tests

- `test/test_check_capability_citations.jl` embeds a synthetic multi-file paragraph where `chibar.jl`, `missing_data.jl`, and `fit_q4_sparse_tmb.jl` sit within 250 characters of `mixed_family.jl`, `sparse_aug_plsm.jl`, and an `exports` citation; it proves the checker fails on each drifted include line while leaving the `exports` citation untouched.
- `test/test_zeroonebeta_phylo_se.jl` omits `se = false` on both `phylo(1 | species)` and `relmat(1 | species)`, reproducing the exact production crash caught by the Totoro live sweep.

## 7a. Issue Ledger

- Local-only freeze active (Shinichi, 2027-01-01): no GitHub pushes, issue comments, or PR writes were performed. Commit messages cite `Refs #339`, `Refs #473`, and `Refs #739`.

## 8. Consistency Audit

- Verified that `test/test_check_capability_citations.jl` and `test/test_zeroonebeta_phylo_se.jl` declare only `Test`, `DRModels`, `Random`, and `LinearAlgebra` (all present in `test/Project.toml`), adding zero undeclared test imports to `tools/check_test_deps.py`.
- Verified all `jsl(...)` anchors consumed by `drmTMB/tools/write-parity-matrix.R` (`exports chibar_pvalue/lrt_boundary`, `the same underlying operation as drm_listwise`, `Poisson (1 | g) only`, `The recorded A11 decision explicitly`, `D-181 (2026-08-28, reaffirmed by`) remain intact in `docs/design/capability-status.md`.

## 9. What Did Not Go Smoothly

- Running `tools/parity_phylo_nongaussian.R` on Totoro uncovered two layered harness regressions: first `drmTMB:::drm_julia_load_module()` now loads `DRModels` via `Base.require(id)` into `Main.drmTMB_backend` without binding `Main.DRModels` or exporting `@formula` markers (`phylo`, `cbind`) into `Main`, and second `drmTMB::beta()` was unexported in `drmTMB 0.7.1` in favour of `drmTMB::beta_family()`. Adding `JuliaCall::julia_command("using DRModels")` and `drmTMB::beta_family()` resolved both and surfaced two sister scripts (`parity_phylo_penalty.R`, `parity_associate.R`) with the same missing `using DRModels` line.

## 10. Known Residuals

- `Missing-response handling (native, per fitted route)` remains a >40-line `REAL-GAP` on the Julia side (~180 to 260 lines): wiring `missing = miss_control(response = "include")` across the 13 univariate non-Gaussian `@drm_entry` family front ends (`beta.jl`, `betabinomial.jl`, `binomial.jl`, `cumulative.jl`, `gamma.jl`, `lognormal.jl`, `negbinomial.jl`, `poisson.jl`, `skewnormal.jl`, `student.jl`, `truncated_poisson.jl`, `tweedie.jl`, `zeroonebeta.jl`) plus `src/missing_data.jl` and `src/bridge.jl` remains tracked under `#49`.
- `Non-Gaussian phylogenetic random intercept (mean)` still lacks 6 shared non-Gaussian families (`Student` on `mu`, `SkewNormal`, `TruncatedNegBinomial2`, `HurdleNegBinomial2`, `ZI-Poisson`, `ZI-NegBinomial2`) on both engines, and `Non-Gaussian phylogenetic location-scale` lacks 14 of 16 non-Gaussian families in `DRModels.jl`.

## 11. Team Learning

- Never pass `se = false` as the sole integration test of a new sparse-Laplace family kind: `_se_hessian_path` calls `_dispersion_clamp(kind)` only when `se = true`, so a missing `_dispersion_clamp` method passes every `se = false` recovery test while crashing every default user call.

## 12. Cross-Product Coverage

- Covered: default `se = true` fits for `ZeroOneBeta()` `phylo(1 | species)` and `relmat(1 | species)`, live `Gamma`/`Binomial`/`Beta` `phylo(1 | species)` parity receipts (`parity-phylo-nongaussian.tsv`), clause-local `include(...)` line checking in `tools/check_capability_citations.py`, and accurate family/route documentation for the 4 non-`DECISION` disagreement rows in `docs/design/capability-status.md`.
- This slice does NOT cover univariate non-Gaussian `miss_control(response = "include")` (`#49`), new non-Gaussian phylogenetic Laplace families (`Student`, `SkewNormal`, `TruncatedNegBinomial2`, `ZI`/`Hurdle`), coupled `locscale_phylo` for families beyond `NegBinomial2`/`Gamma`, or the 6 Shinichi-owned `DECISION` / permanently fenced rows.
