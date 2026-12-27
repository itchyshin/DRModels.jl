- **The one-line display of a fit follows `is_converged(fit)` (refs #1594).**
  `show(fit)` printed the raw optimiser flag, so a binomial fit with complete
  separation read "converged" there and "NOT converged" in the full display.
  Both now agree. The fit and `fit.converged` are unchanged.
