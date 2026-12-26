# 2026-12-01 — Predict-missing refusal: drmTMB wording minus emmeans; drop duplicate gna (refs #1528)

Perspectives: **Shannon** (slice), **Hopper** (drmTMB 0.8.1 wording), **Pat** (reader-facing error), **Rose** (claim vs evidence). No subagents.

## What changed

Shinichi approved (1 Dec 2026): keep drmTMB's missing-predictor refusal, drop the R-only emmeans hint, drop the duplicate gap-map `gna` test.

- Shared helper `_predict_missing_required_predictor_msg` (`src/finite_inputs.jl`) now ends at ``before calling `predict()`.`` Gaussian's schema check (`src/gaussian_core.jl`) uses the same helper.
- `test/fixtures/predict_miss/refusals.csv` stays the drmTMB 0.8.1 source of truth (still includes ` or emmeans`). Julia equality checks strip that substring.
- The gap-map `gna` testset added on this PR in `test/test_1112_missing_group_label.jl` is removed. Gaussian `(1 | gna)` remains in `test/test_gap_v2_crashes.jl`; Poisson missing grouping labels remain in the original #1112 choke-point tests.

## Evidence

Julia 1.13.4, `JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `--project=.`:

- `test_1112_missing_group_label.jl`: 9/9
- `test_predict_missing_predictor.jl`: 56 + 18 = 74/74
- `test_lane_j4_predict_numerics.jl`: 125/125
- `test_gap_v2_crashes.jl`: 45/45

253/253, 298s wall. Recorded on the PR as `LOCAL-CI`.

## Rose

**Claim:** Julia's predict-missing message matches drmTMB 0.8.1 except for the R-only emmeans hint; the duplicate `gna` testset is gone. **Evidence:** equality against `_pm_julia_refusal` plus `!occursin("emmeans", …)`; refusals.csv still contains ` or emmeans`. **Scope honesty:** no tolerance, ledger, or estimand change; grouping still refuses rather than auto-drops.
