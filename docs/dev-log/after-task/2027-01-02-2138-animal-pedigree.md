# animal pedigree drmTMB parity

## 1. Goal

Add `pedigree = ...` support for univariate `Gaussian` `animal(...)` models matching `drmTMB::animal(..., pedigree = pedigree)`, addressing the `animal` partial row (line 3) of the R-to-Julia API map (`drm-function-map.tsv`, PR #2219). Refs #2138.

## 2. Implemented

- Implemented `_pedigree_to_relatedness(pedigree)` and `_pedigree_as_labelled_A(f, pedigree, A, Ainv, ids)` in `src/input_validation.jl`:
  - Validates `Tables.jl` table with equal-length non-empty `id`, `dam`, and `sire` columns.
  - Treats `missing`, `nothing`, `NaN`, `""`, and `"0"` as unknown founder parents.
  - Refuses duplicate or empty `id` values, parent labels absent from `id`, and self-parent or multi-node cycles via Kahn topological sorting.
  - Computes the exact dense additive genetic relationship matrix `A` (including `1 + 0.5 * A[dam, sire]` inbreeding) in topological order, supporting arbitrary input row ordering and unmeasured ancestors.
  - Refuses `pedigree` combined with `A`, `Ainv`, or `ids`, or on formulas without an `animal(...)` term.
- Wired `pedigree` translation into `drm(f::DrmFormula, fam::Gaussian; kwargs...)` in `src/gaussian_core.jl` (converting `pedigree` to labelled `(A, ids)` before `_gaussian_offset_shift`, leaving `_drm_gaussian_fit` untouched to avoid conflicts with open PR #2217).
- Updated `animal(1 | id)` docstring in `src/gaussian_structured.jl` and the `Animal model` row in `docs/src/rosetta.md`.

## 3. Decisions and Rejected Alternatives

- Translated `pedigree` into `(A, ids)` inside `drm(f::DrmFormula, fam::Gaussian; ...)` rather than adding a new parameter to `_drm_gaussian_fit`, keeping the diff minimal and conflict-free with open PR #2217 (`relmat`).
- Kept `Ainv` + `ids` refusal unchanged rather than altering existing `Ainv` validation rules without owner approval.
- Did not copy `docs/src/assets/drm-function-map.tsv` from open PR #2219 onto this branch.

## 4. Files Touched

- `src/input_validation.jl`
- `src/gaussian_core.jl`
- `src/gaussian_structured.jl`
- `docs/src/rosetta.md`
- `test/test_animal_pedigree_drmtmb.jl`
- `news/2138-animal-pedigree.md`
- `docs/dev-log/check-log.d/2027-01-02-2138-animal-pedigree.md`
- `docs/dev-log/after-task/2027-01-02-2138-animal-pedigree.md`

## 5. Checks Run

- R reference fits on Totoro (`drmTMB 0.9.0`, R 4.6.1, `OPENBLAS_NUM_THREADS=1`): 12-individual pedigree (inbreeding, unsorted offspring-before-parent rows, unmeasured founder `a1`) on Gaussian ML (`sigma ~ x`, `ll = -49.837762977722`), REML (`ll = -51.115760455868`), slope `animal(1 + x | id)` (`ll = -50.965343447954`), plus malformed-pedigree refusals.
- TDD RED on Totoro Julia 1.10.12 (`OPENBLAS_NUM_THREADS=1`, `JULIA_NUM_THREADS=1`): `test/test_animal_pedigree_drmtmb.jl` failed with 10 pass / 0 fail / 4 error (unknown `pedigree` keyword and missing `_pedigree_to_relatedness`).
- TDD GREEN on Totoro Julia 1.10.12: `test/test_animal_pedigree_drmtmb.jl` (37/0/0, 56.91s), `test/test_animal_slope_routes.jl` (65/0/0, 50.60s), `test/test_animal_labels_marginal_guard.jl` (9/0/0, 55.61s); total 111/0/0 in 163.21s.

## 6. Tests of the Tests

Verified TDD RED before editing `src/`, exact agreement with `drmTMB 0.9.0` on ML/REML/slope fits, exact row-order invariance, exact inbreeding entry `A[a7, a7] = 1.25`, equivalence to passing precomputed labelled `(A, ids)`, and explicit error-message checks for cycles, duplicates, missing parents, missing columns, and argument conflicts.

## 7. Issue Ledger

Refs #2138. API map row: `drm-function-map.tsv` line 3 (`animal`, `partial`); updated `docs/src/rosetta.md` line 97.

## 8. Consistency Audit

Verified existing `test_animal_slope_routes.jl` (65/65) and `test_animal_labels_marginal_guard.jl` (9/9) pass unchanged. Checked `git merge-tree` cleanliness against PR #2217 (`relmat`) and sibling `antigravity/corpairs-0102`.

## 9. What Did Not Go Smoothly

Initial test draft omitted `using LinearAlgebra` for `I`; fixed before GREEN run.

## 10. Known Residuals

- Bivariate Gaussian and non-Gaussian `animal(..., pedigree = ...)` routes and univariate dense `V` with `animal(...)` remain separate follow-ups (dense univariate `V` depends on PR #2217's `relmat` path).
- API map file `docs/src/assets/drm-function-map.tsv` is still in open PR #2219.

## 11. Scope Boundary

Covers `pedigree = ...` additive relationship construction and univariate `Gaussian` `animal(...)` fits (ML, REML, varying `sigma`, independent slope). Does not modify `A`, `Ainv`, or `relmat` behaviour.
