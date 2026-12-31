# Singular-Hessian warning context (refs #2157)

- **Scope.** `_reconcile_guard_flags` (`src/vcov_guard.jl`): when a guard record has an empty
  context and the fit is a `DrmFit`, the warning says `"<Family> fit"`. Covers the matched record
  and the deferred ones.
- **Outcome.** The boundary Binomial `(1 | g)` fit warns with `context = "Binomial fit"`.
  Coefficients, log-likelihood and vcov are unchanged.
- **Checks.** New test fails before the fix and passes after. Nearby vcov and Binomial test files
  run one by one; full suite not run.
- **Claim check.** The label names the family only, not the model structure. The warnings for a
  non-positive-definite or non-finite Hessian do not pass through this function and are unchanged.
- **Follow-up.** A route-specific context in `src/binomial.jl` could replace the generic label.
