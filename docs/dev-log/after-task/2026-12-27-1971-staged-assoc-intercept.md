# After-task — staged association intercept refusal (refs #1971)

## What changed

`_assoc_intercept_only` accepted any `ConstantTerm` as the intercept-only
association design. `@formula(alpha ~ 0)` is a `ConstantTerm`, so the validator
let it through and the scalar staged fit still estimated an intercept. The
validator now refuses a formula that drops the intercept (`~ 0`, `~ 0.0`,
`~ 0 + x`) with `association must include an intercept`, matching the drmTMB
refusal named in the issue. Intercept-only `~ 1` and the default `nothing`
path are unchanged. Predictor formulas that omit the intercept were already
refused as non-intercept-only; they now take the intercept-specific message.

This PR leaves #1971 open.

## Verification

Targeted tests only (`OPENBLAS_NUM_THREADS=1`):

- `julia --project=. test/test_assoc_intercept_1971.jl` — 14 pass, 0 fail
- `julia --project=. test/test_associate_pairs.jl` — 53 pass, 0 fail
- `julia --project=. test/test_cov_1124d_associate_margin.jl` — 10 pass, 0 fail

`tools/wrong_close_guard.py` is not present in this checkout.

## Rose audit

Claim: staged association no longer accepts a formula that removes its
intercept. Evidence: the new regression file failed on `origin/main` for
constant-zero formulas (`~ 0` returned a fit) and is the gate for this slice.
Scope is the staged-association validator only; bivariate residual `rho12`
formulas are a different route and were not changed. No drmTMB GPL source was
copied.
