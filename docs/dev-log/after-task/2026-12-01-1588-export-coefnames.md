# 2026-12-01 — Export, document, and test `coefnames(fit)` (refs #1588)

Perspectives: **Shannon** (slice), **Emmy** (public surface), **Pat** (docs), **Rose** (claim vs evidence). No subagents.

## What changed

Shinichi approved (1 Dec 2026): export `coefnames(fit)`. The method, export, and `API_STABLE` row were already on this PR. This commit:

- Adds `coefnames` to the model-fitting `@docs` block next to `coef`.
- Documents it in getting-started (`coefnames(fit)` labels the concatenated `coef(fit)` vector) and the rosetta (`lapply(coef(fit), names)` ↔ `coefnames(fit)`; drmTMB's `coef(fit)` is a list by dpar, and the Julia names repeat across blocks).
- Strengthens `test/test_cursor_1127fx_1580.jl`: export + `hasmethod`, pinned names for a fixed-effect loc-scale fit and a `(1 | g)` fit, `StatsAPI.coefnames(fit)` identity.

## Evidence

Julia 1.13.4, `JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `--project=.`:

- `test_cursor_1127fx_1580.jl`: 9/9
- `test_api_stability.jl`: 206/206

215/215, 44s wall. Recorded on the PR as `LOCAL-CI`.

## Rose

**Claim:** `coefnames` is a public StatsAPI accessor, documented, and tested against formula-implied names. **Evidence:** `names(DRModels)`, the `@docs` entry, and the pinned-name tests. **Scope honesty:** no change to `coef`, block order, or name spelling; `fit.coefnames` (the per-block field) is unchanged.
