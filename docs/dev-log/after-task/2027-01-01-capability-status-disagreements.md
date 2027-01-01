# After-Task Report: Capability-Status Disagreement Receipts and Citation Repair (2027-01-01)

## 1. Goal

Audit the Julia side of the 13 `capability-status-join.md` status disagreements between `drmTMB` and `DRModels.jl`, stamp `drmtmb_code_hash` provenance on `tools/parity_fixture.R` (`gaussian_response_mask`), refresh the live `gaussian_phylo_mu_ml` SE receipt on Totoro, and repair stale `src/DRModels.jl` include line citations and the incomplete non-Gaussian phylogenetic family list in `docs/design/capability-status.md`.

## 2. Implemented

- Updated `tools/parity_fixture.R` to source `tools/drmtmb_provenance_lib.R` and stamp `tab$drmtmb_code_hash <- drmtmb_code_hash()` before writing `docs/dev-log/evidence/parity-fixtures.tsv` (`Refs #473`).
- Re-ran the `gaussian_response_mask` (`tools/parity_fixture.R`) and `gaussian_phylo_mu_ml` (`tools/parity_ranef.R`, 64 tips by 3 observations, seed 404) harness cells on Totoro under Julia 1.10.12 (`OPENBLAS_NUM_THREADS=1`) against `drmTMB` `0.9.0` (`f2fc24f2f`, `drmtmb_code_hash` `2415fac2e0c32cd5c76e424f3e010673f8ae6689d9d416ab244cc47584762dda`) and `DRModels.jl` `b88da56bd`:
  - `docs/dev-log/evidence/parity-fixtures.tsv:35` (`gaussian_response_mask`): `PARITY_PASS`, `max_abs_coef_diff = 7.410e-12`, `loglik_diff = 8.527e-14`, `nobs = 54/54`, replacing `unknown (pre-#473)` with `2415fac2...`.
  - `docs/dev-log/evidence/parity-classc.tsv:16` (`gaussian_phylo_mu_ml`): `PARITY_PASS` and `SE_PASS` (`max_abs_coef_diff = 2.695e-09`, `loglik_diff = 1.506e-12`, `max_rel_se_diff = 2.595e-07` vs the September 2026 `SE_FAIL` `3.491e-03`).
- Updated `docs/design/capability-status.md` (`Refs #339`):
  - Re-pointed `src/DRModels.jl:65` to `src/DRModels.jl:61` (`include("reml_q4.jl")`) and `src/DRModels.jl:91` to `src/DRModels.jl:94` (`include("aghq_1d.jl")`).
  - Expanded the `Non-Gaussian phylogenetic random intercept (mean)` prose family list to include `CumulativeLogit`, `BetaBinomial`, and `ZeroOneBeta` (`src/zeroonebeta.jl`), documenting the 8-of-16 family split (`LogNormal` R-only, `BetaBinomial` Julia-only).

## 3a. Decisions and Rejected Alternatives

- Kept `DRModels.jl`'s 5-word capability status words (`implemented`, `experimental`, `planned`, `missing`, `rejected`) unchanged across all 13 join rows: on the three stale-ledger rows (`Gaussian phylogenetic random intercept (mean)`, `REML with ordinary random effects (Gaussian mean)`, and `REML bivariate phylogenetic location-scale (q4, all axes)`), the stale status word lived in `drmTMB/docs/design/capability-status.md` rather than in `DRModels.jl`.
- Refreshed only the two targeted receipt rows (`gaussian_response_mask` and `gaussian_phylo_mu_ml`) rather than rewriting unrelated historical rows in `parity-fixtures.tsv` and `parity-classc.tsv`, preserving audit provenance on untouched cells.

## 4. Files Touched

- `tools/parity_fixture.R`
- `docs/dev-log/evidence/parity-fixtures.tsv`
- `docs/dev-log/evidence/parity-classc.tsv`
- `docs/design/capability-status.md`
- `docs/dev-log/check-log.d/2027-01-01-capability-status-disagreements.md`
- `docs/dev-log/after-task/2027-01-01-capability-status-disagreements.md`

## 5. Checks Run

- `python3 tools/check_capability_citations.py` (Mac Studio): failed before the edit (`rc = 1`, 2 stale include citations at `docs/design/capability-status.md:234` and `:273`), passed after the edit (`rc = 0`, 0 failures).
- `python3 tools/parity_crosscheck.py` (Mac Studio): `CROSSCHECK: PASS` (0 status contradictions).
- `Rscript --no-init-file -e 'parse(file = "tools/parity_fixture.R")'` (Mac Studio): `PARSE_OK`.
- Totoro harness receipt probe (Julia 1.10.12, R 4.6.1, 1 core, `OPENBLAS_NUM_THREADS=1`): `gaussian_response_mask` `PARITY_PASS` (`67.56 s` cold start) and `gaussian_phylo_mu_ml` `PARITY_PASS` / `SE_PASS` (`15.39 s`).
- `julia --startup-file=no tools/build_check_log.jl --check` and `test/test_build_check_log.jl` verified on Totoro during the combined preview check.

## 6. Tests of the Tests

- Verified the red control on `tools/check_capability_citations.py`: before editing `docs/design/capability-status.md`, the checker exited `1` naming both `src/DRModels.jl:65` (actual `:61`) and `src/DRModels.jl:91` (actual `:94`), then exited `0` once re-pointed.
- Verified `diff -u` on `parity-fixtures.tsv` and `parity-classc.tsv` touches solely line 35 and line 16 respectively, with column counts preserved (`10` and `15`).

## 7a. Issue Ledger

- Local-only freeze active (Shinichi, 2027-01-01): no GitHub issue comments, labels, or PR writes were performed. Commit messages cite `Refs #339` and `Refs #473`.

## 8. Consistency Audit

- Scanned `docs/`, `test/`, `tools/`, and `src/` with `rg -n "src/DRModels\.jl:65|src/DRModels\.jl:91|Non-Gaussian phylogenetic random intercept \(mean\)"`: zero stale line citations remain.
- Verified all `jsl(...)` substring anchors used by `drmTMB/tools/write-parity-matrix.R` remain verbatim in `docs/design/capability-status.md`.

## 9. What Did Not Go Smoothly

- Initial `git clone` of `drmjl.bundle` on Totoro lacked a default `HEAD` ref because the bundle packaged `origin/main` plus a scratch rehearsal branch; fetching `refs/*:refs/bundle/*` and checking out `b88da56bd387b1a30f7513a13a60873a74f9de47` explicitly resolved the checkout without re-uploading the bundle.

## 10. Known Residuals

- Non-Gaussian FIML missing-response handling outside `q4` PLSM and Gaussian phylo-mean remains listwise observed-rows deletion (`missing` in `docs/design/capability-status.md`, tracked under `#49`).
- On `gaussian_phylo_mu_ml`, fixed-effect coefficients, logLik, and Wald SEs agree (`SE_PASS`), while `fit$sdpars$mu` reports raw-branch-length SD (`0.466172`) versus `drmTMB`'s correlation-normalised SD (`0.40507`).

## 11. Team Learning

- Run `python3 tools/check_capability_citations.py` whenever `src/DRModels.jl` `include(...)` lines shift; two drifted line pointers (`:65` and `:91`) were sitting on `origin/main` undetected.

## 12. Cross-Product Coverage

- Covered: `gaussian_response_mask` (`miss_control(response = "include")` on Gaussian location-scale fixed effects) and `gaussian_phylo_mu_ml` (`phylo(1 | species)` Gaussian mean intercept under ML), plus `docs/design/capability-status.md` citation integrity.
- This slice does NOT cover non-Gaussian missing-response FIML routes (`#49`), non-Gaussian `LogNormal` phylogenetic Laplace in Julia, `REML` ordinary random-slope bridge passthrough, or Shinichi-owned fence and API decisions (AGHQ exposure, model-comparison suite, variance-ratio bridge wiring, cross-family bivariate simulation promotion, and `mi()` twin scope).
