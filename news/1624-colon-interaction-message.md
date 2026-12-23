- **An R-style `x:g` interaction gets a clear error (refs #1624).**
  In a Julia formula `:` is a range, so `y ~ x + x:g` stopped with a
  `MethodError`. It now throws an `ArgumentError` that names the term and
  points to `x & g` and `x * g`, wherever the term stands in the formula.
