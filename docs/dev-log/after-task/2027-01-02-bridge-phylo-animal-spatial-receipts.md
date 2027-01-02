# After-Task Report: R-Bridge Phylo Gamma/Binomial/Beta and Animal/Spatial Receipts

## Task goal

Bank end-to-end R-bridge (`drmTMB(..., engine = "tmb")` versus `drmTMB(..., engine = "julia")`) same-target parity receipts in `docs/dev-log/evidence/parity-classc.tsv` for `phylo_gamma_beta_binomial` (`phylo_gamma_bridge`, `phylo_binomial_bridge`, `phylo_beta_bridge`) and `general_covariance_structured` (`gaussian_animal_bridge`, `gaussian_spatial_bridge`; `Refs #563`, `Refs itchyshin/drmTMB#544`).

## Files created or changed

- `tools/parity_bridge_phylo_structured.R`: runs all five cells through `drmTMB(..., engine = "tmb")` and `drmTMB(..., engine = "julia")`, asserts convergence and interior random-effect SDs on both engines, stamps `#473` `drmtmb_code_hash()`, and merges into `parity-classc.tsv` by `cell_id` while preserving pre-existing rows byte-for-byte.
- `docs/dev-log/evidence/parity-classc.tsv`: appended 5 `PARITY_PASS` and `SE_PASS` bridge receipt rows.
- `test/test_parity_bridge_phylo_structured.jl`: offline Julia regression test locking the 15-column TSV schema, unique `cell_id` keys, `#473` build hash format, `PARITY_PASS`, `SE_PASS`, and `converged=TRUE/TRUE` on all 5 new cells.
- `news/bridge-phylo-animal-spatial-receipts-0102.md` and `docs/dev-log/check-log.d/2027-01-02-bridge-phylo-animal-spatial-receipts.md`: added news fragment and 5-column check-log shard.

## Checks run and exact outcomes

- TDD RED phase on Totoro (Julia `1.10.12` against unmodified `parity-classc.tsv` at `1ca61cb6a`): `test_parity_bridge_phylo_structured.jl` failed on missing `cell_id` rows as expected.
- Live R-bridge measurement on Totoro (`R 4.6.1`, `drmTMB 0.9.0` at `eaf5c5f59`, `#473` code hash `cab77b48a154a1c83427f4e81b8296566134154b97c9f524b34cf30e5f5b809c`, Julia `1.10.12`, `OPENBLAS_NUM_THREADS=1`, 1 core, `105s`): `Rscript tools/parity_bridge_phylo_structured.R` achieved `PARITY_PASS` (`max_abs_coef_diff` `1.47e-13` to `7.76e-10`, `loglik_diff` `1.42e-14` to `5.70e-11`) and `SE_PASS` (`max_rel_se_diff` `2.02e-08` to `3.33e-07`) with `converged=TRUE/TRUE` across all 5 cells.
- TDD GREEN phase and repo gates: `test_parity_bridge_phylo_structured.jl` (`92/92` passed in `0.2s` on Totoro under Julia `1.10.12`), `tools/build_check_log.jl --check` (`0` errors on `2027-01-02-bridge-phylo-animal-spatial-receipts.md`), `python3 tools/parity_ledger.py` (`CLOSURE: PASS`), and `python3 tools/parity_crosscheck.py` (`CROSSCHECK: PASS`) all passed.

## Consistency audit

Verified that all 17 pre-existing rows in `docs/dev-log/evidence/parity-classc.tsv` remained byte-identical, no GPL `drmTMB` source code was copied into `DRModels.jl`, and `spatial(1 | id, coords = coords)` plus `animal(1 | id, A = A)` directly address the two missing marker receipts noted in `drmTMB/tools/write-parity-matrix.R` lines 773 and 779.

## Tests of the tests

Verified `test_parity_bridge_phylo_structured.jl` fails before `tools/parity_bridge_phylo_structured.R` populates `parity-classc.tsv`, and verified `stopifnot(conv_t, conv_j)` rejects unconverged fits.

## What did not go smoothly

`parity_phylo_nongaussian.R` previously called `DRModels.drm()` directly through `JuliaCall` and predated native `binomial() + phylo()` support in `drmTMB`; routing through `drmTMB(..., engine = "julia")` with a 32-tip times 10 Bernoulli Grafen-tree fixture (`n = 320`) gives interior phylogenetic SDs and converged `SE_PASS` agreement on both engines.

## Team learning and process improvements

Keep R-bridge structured receipts in `parity-classc.tsv` (one of the four tables joined by `drmTMB/tools/write-parity-scoreboard.R`) rather than opening a fifth TSV that downstream generators do not read.

## Design-doc updates

None required; evidence-only receipt slice.

## pkgdown/documentation updates

No Documenter pages or public docstrings changed; added fragment `news/bridge-phylo-animal-spatial-receipts-0102.md`.

## GitHub issue maintenance

Local-only hold in effect (`Refs #563`, `Refs itchyshin/drmTMB#544`); zero GitHub writes performed.

## Known limitations and next actions

Once this commit lands on `DRModels.jl` `main` and `drmTMB` repins `source-pins.json`, `drmTMB/tools/write-parity-matrix.R` can cite `gaussian_animal_bridge` and `gaussian_spatial_bridge` directly via `rec("classc", "cell_id", ...)` and clear the two relmat-only `green_override` notes.
