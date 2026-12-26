- **One-line display of degenerate fits says "NOT converged" (refs #1602).**
  As for #1594: a `ZeroOneBeta` fit to an all-zero response or a `Tweedie` fit
  to a mostly-zero one no longer reads "converged" in `show(fit)` when
  `is_converged(fit)` is false.
