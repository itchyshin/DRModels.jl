- **Help for `predict(...; type = :mean)` covers `CumulativeLogit` (refs #1601).**
  The help text said the type was not defined for that family. It returns the
  expected category score, the same quantity as `fitted(fit)` in-sample.
