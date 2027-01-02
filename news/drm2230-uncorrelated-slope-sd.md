- **`LogNormal()` and `TruncatedNegBinomial2()` accept `sd()` formulas for an independent
  intercept and slope on one group**, as in
  `y ~ x + (1 | id) + (0 + x | id)` with `sd(id, coef(x)) ~ w` (drmTMB #2230). Either
  coefficient or both may carry a formula. LogNormal is exact; zero-truncated NB2 uses
  drmTMB's Laplace approximation. A bare `sd(id)` is ambiguous here and is refused.
  `sigma ~ 1` and observed responses are required. These are point fits: interval coverage
  has not been studied.
