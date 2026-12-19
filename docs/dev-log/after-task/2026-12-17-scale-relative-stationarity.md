# Scale-relative stationarity (D4)

## What changed

`convergence_status` already compared
`maximum(|g| .* max(1, |θ|)) / max(1, |objective|)` with `1e-4`. That expression
now lives in `_scale_relative_gradient`, and both the free and projected
gradients call it.

The remaining hardcoded absolute stationarity predicate was the Gamma SD-prior
MAP gate, `max |score| <= 1e-6`, in `_sd_prior_stationary`. It now uses the
same rule. The log-SD interior clamp (`abs(η) < 30`) is unchanged.

REML and bivariate Student-t fits already reach this rule through
`convergence_status` (`_relative_objective_gradient` / the REML
`_FitObjectiveGradient` callback). Inner Newton stops, Optim `g_tol`, and the
separate Newton-step-in-SE test (`_unitfree_converged`) were left as solver
certificates.

## Checks

Julia 1.11.7, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `JULIA_NUM_THREADS=1`,
`julia --project=test`.

| File | Pass | Total |
|---|---:|---:|
| `test/test_scale_relative_stationarity.jl` | 34 | 34 |
| `test/test_convergence_status.jl` | 90 | 90 |
| `test/test_prior_fit_convergence.jl` | 93 | 93 |
| `test/test_ranef_sd_gamma_priors.jl` | 207 | 207 |
| `test/test_two_ri_sd_priors.jl` | 762 | 762 |

1186 passed, 0 failed. Not a full `Pkg.test()`.

## Rose

The new test pins the disagreement the decision names: `max |g| = 1e-5`,
`|θ_i| <= 1`, `|NLL| = 100` has relative gradient `1e-7` and is stationary;
relative gradient `2e-4` is `:not_converged`. A six-row SD-prior MAP fit, and
the same fit with the response scaled by 2.5 and the prior rate divided by
2.5, are both `:converged` under that rule. No drmTMB source is vendored.
