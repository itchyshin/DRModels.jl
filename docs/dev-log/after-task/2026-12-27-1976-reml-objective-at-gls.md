# Gaussian REML `objective_at` recomputes the GLS mean (refs #1976)

## Goal

When `objective_at` changes a variance parameter on a Gaussian REML fit, score
the restricted likelihood at the GLS mean of the queried covariance. Leave
#1976 open.

## What changed

`src/objective_at.jl`: on a Gaussian `method = :REML` fit, omitted mean
coefficients are replaced by the GLS estimate at the queried variance
parameters before the stored objective is evaluated. The GLS solve is one
Newton step on the quadratic mean block of that objective (a second step only
mops up rounding). Routes whose stored REML objective already profiles the
mean out have a zero mean Hessian and are left unchanged. ML fits still use
the supplied mean coefficients.

Noether / Fisher lane: restricted-likelihood evaluation, not a change to the
fitted engine.

## Reproduction on `origin/main`

The issue MRE as written (`drm(f; data=..., REML=true)`) is not a current
`drm` method. The equivalent call
`drm(f, Gaussian(); data=(; y, x, g), method=:REML)` reproduced the bug:

- fitted group SD ≈ 0.45905363
- `objective_at(... log(0.66))` returned 142.3865164310
- direct restricted likelihood with recomputed GLS mean: 142.3864050573

After the change the same query returns 142.3864050572.

## Tests

```
OPENBLAS_NUM_THREADS=1 julia --project=. -e 'using DRModels, Test; include("test/test_1976_reml_objective_at_gls.jl")'
# 20 pass

OPENBLAS_NUM_THREADS=1 julia --project=test -e 'using DRModels, Test; include("test/test_objective_at.jl")'
# 19 pass + 26 pass
```

`tools/wrong_close_guard.py` is not in this checkout.

## Scope

Did not change the optimiser objective, ML evaluation, or the REML refusal of
mean labels. Full `Pkg.test()` was not run.
