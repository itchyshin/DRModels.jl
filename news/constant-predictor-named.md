- **A predictor that never varies is now named.** In an `sd()` formula, including a
  phylogenetic one, `drm` stops with an error that names the predictor. Before, some
  routes returned meaningless coefficients (one Gaussian phylogenetic fit even reported
  convergence), and others refused without naming it. For `mu`, `sigma` and the other
  parameters the `fixed_effect_rank_deficiency` warning now says that the predictor never
  varies. Two-response fits, and Gaussian fits where the predictor varies only on rows with
  a missing response, gave no such warning and could report convergence; they are now
  flagged. Intercept-only formulas are unchanged.
