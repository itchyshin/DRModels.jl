# After-Task Report: Phylo and Structured R-Bridge Interval Parity Cells

## Task goal

Add live R-bridge (`engine = "tmb"` versus `engine = "julia"`) interval parity cells (`wald`, `profile`, and `bootstrap` via `confint()`) to `docs/dev-log/evidence/parity-intervals.tsv` for the four phylogenetic and general-covariance random-intercept scorecard rows (`gaussian_phylo_mean`, `phylo_count_large_p`, `phylo_gamma_beta_binomial`, and `general_covariance_structured`; `Refs #563`, `Refs itchyshin/drmTMB#544`).

## Files created or changed

- `tools/parity_phylo_structured_intervals.R`: measures `wald`, `profile`, and `bootstrap` interval parity across four converged cells (`phylo_gauss_mean`, `phylo_poisson_mean`, `phylo_gamma_mean`, and `relmat_gauss_mean`), stamps `#473` `drmtmb_code_hash()`, and merges by `(cell_id, method)` while preserving existing fixed-effect rows byte-for-byte.
- `docs/dev-log/evidence/parity-intervals.tsv`: appended 12 measured rows (4 cells times 3 interval methods).
- `test/test_parity_phylo_structured_intervals.jl`: offline Julia regression test verifying the 17-column TSV schema, key uniqueness, `#473` build hash format, `INTERVAL_PASS` on all 4 profile rows, `max_rel_diff <= 1e-4` on shared Wald parameters (`only_tmb == 1`), and finite overlapping bootstrap intervals.
- `news/phylo-structured-interval-cells-0102.md` and `docs/dev-log/check-log.d/2027-01-02-phylo-structured-interval-cells.md`: added news fragment and 5-column check-log shard.

## Checks run and exact outcomes

- TDD RED phase on Totoro (Julia `1.10.12` against unmodified `parity-intervals.tsv` at `1ca61cb6a`): `test_parity_phylo_structured_intervals.jl` failed on missing phylo/structured `(cell_id, method)` keys as expected.
- Live R-bridge measurement on Totoro (`R 4.6.1`, `drmTMB 0.9.0` at `eaf5c5f59`, `#473` code hash `cab77b48a154a1c83427f4e81b8296566134154b97c9f524b34cf30e5f5b809c`, Julia `1.10.12`, `OPENBLAS_NUM_THREADS=1`, 1 core, `199s`): `Rscript tools/parity_phylo_structured_intervals.R` converged on both engines for all 4 cells (`R_boot = 99`, `seed = 20260824`), producing `INTERVAL_PASS` on all 4 `profile` rows (`max_rel_diff` `6.05e-10` to `2.73e-08`), `PARAM_COVERAGE_DIFF` with `max_rel_diff` `3.27e-08` to `6.13e-08` (`only_tmb = 1`, `only_julia = 0`) on all 4 `wald` rows, and `bootstrap_overlap=TRUE` on all 4 `bootstrap` rows.
- TDD GREEN phase and repo gates: `test_parity_phylo_structured_intervals.jl` (`207/207` passed in `0.4s` on Totoro under Julia `1.10.12`), `tools/build_check_log.jl --check` (`0` errors on `2027-01-02-phylo-structured-interval-cells.md`), `python3 tools/parity_ledger.py` (`CLOSURE: PASS`), and `python3 tools/parity_crosscheck.py` (`CROSSCHECK: PASS`) all passed.

## Consistency audit

Verified that all 42 pre-existing fixed-effect rows in `docs/dev-log/evidence/parity-intervals.tsv` remained byte-identical, no GPL `drmTMB` source code was copied into `DRModels.jl` (generated numeric outputs only), and `tools/parity_intervals.R` was left untouched so this branch merges cleanly with open PR `#2209`.

## Tests of the tests

Verified `test_parity_phylo_structured_intervals.jl` fails before running `tools/parity_phylo_structured_intervals.R`, and verified `stopifnot(isTRUE(is_converged(ft)), isTRUE(is_converged(fj)))` plus `sd > 0.05` guards reject boundary-clamped coalescent draws.

## What did not go smoothly

Raw coalescent branch lengths (`ape::rcoal`) with small tip counts bunch terminal branches near zero and can collapse non-Gaussian phylogenetic SDs toward the `-8.0` log-SD clamp; using Grafen unit-height trees (`power = 0.7`, `24` tips times `4` replicates, `sd >= 0.75`) keeps both engines interior and cleanly converged.

## Team learning and process improvements

When extending shared evidence tables (`parity-intervals.tsv` or `parity-classc.tsv`) across parallel lanes, put new cells in a dedicated `tools/parity_*.R` script that merges by primary key with `colClasses = "character"` rather than rewriting pre-existing rows.

## Design-doc updates

None required; this slice adds measurement scripts, evidence rows, and tests without changing formula grammar or engine likelihoods.

## pkgdown/documentation updates

No Documenter pages or public docstrings changed; added fragment `news/phylo-structured-interval-cells-0102.md`.

## GitHub issue maintenance

Local-only hold in effect (`Refs #563`, `Refs itchyshin/drmTMB#544`); zero GitHub writes performed.

## Known limitations and next actions

`wald` rows on random-effect cells currently report `PARAM_COVERAGE_DIFF` (`only_tmb = 1`) on `main` because `drmTMB` native Wald intervals include the random-effect SD parameter `sd:mu:*` whereas the `main` Julia bridge omits it until the Wave 2/3 Wald RE SD PRs land and re-measure. Single-seed interval parity is not a nominal coverage claim.
