# 2026-12-01 — Hurdle NB2 `fitted()` includes RE modes, with a drmTMB reference (refs #1606)

Perspectives: **Shannon** (slice), **Noether** (Laplace modes), **Hopper** (drmTMB 0.8.1 fitted()), **Rose** (claim vs evidence). No subagents.

## What changed

Shinichi approved (1 Dec 2026): hurdle NB2 `fitted()` includes random-effect modes, **only after** a drmTMB `fitted()` reference exists so the parity check actually runs.

- Generated `test/fixtures/zi_re_parity/hnb_g/fitted_r.csv` and `hnb_sx_hx/fitted_r.csv` from drmTMB **0.8.1** at commit `6fc0910ede9dff8312bd1bd0cd9ea5dd71d23c94` (tag `v0.8.1`; R 4.3.3). R `logLik` matched the existing 0.8.1 / R 4.6.1 `ref.toml` values (`hnb_g` −515.1294433366, `hnb_sx_hx` −497.6699799830).
- `test/parity/gen_zi_re_fitted.R` now writes those routes and a `fitted_r.provenance.toml` naming the drmTMB commit.
- The `#1598` testset no longer skips when `fitted_r.csv` is missing: it requires the file, the provenance commit, and `|Julia − R| ≤ 1e-6` on `fitted()`.

Engine change (`:hnb` in `_indep_records_modes`) was already on this PR.

## Evidence

Julia 1.13.4, `JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `--project=test`:

- `test_zi_re_laplace_parity.jl`: 391/391 (hurdle fitted() testset 18/18; the drmTMB `fitted()` comparison ran)

176s wall. Recorded on the PR as `LOCAL-CI`.

## Rose

**Claim:** hurdle NB2 `fitted()` matches drmTMB 0.8.1 `fitted()` (RE modes included), and that comparison runs. **Evidence:** generated R outputs (not GPL source) plus the required-file parity assertions. **License:** no drmTMB source vendored. **Scope honesty:** no tolerance change (`_ZR_FITTED_TOL` stays 1e-6); ZIP `fitted_r.csv` not regenerated.
