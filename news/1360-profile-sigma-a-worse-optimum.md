- **`profile_sigma_a` no longer returns limits for a fit that is not at the best optimum (refs #1360).**
  It re-optimises from a few other starts for the `Σ_a` block. If one of them, or
  the profile floor, is better by more than 0.05 in deviance, every `lower` and
  `upper` is `NaN` with `bounded = false`, and it warns. Before, the limits were
  read against the worse optimum and looked normal. It now also warns when
  `convergence_status` is `:not_converged`.
