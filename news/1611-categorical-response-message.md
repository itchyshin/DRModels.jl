- **A categorical response column gets a clear error (refs #1611).**
  A `CategoricalArray` response on a numeric family such as `Poisson()` stopped
  with a `MethodError`. It now throws an `ArgumentError` that suggests
  `unwrap.(y)`, `levelcode.(y)` or `CumulativeLogit()`.
