- **A text response column gets a clear error (refs #1610).**
  A response of strings such as `["0", "1", "2"]` stopped with a `MethodError`
  from `Float64`. It now throws an `ArgumentError` that names the column and
  the row and says to convert it to `Int` or `Float64`.
  A `Char` column, which was read as character codes (`'1'` became 49), is
  refused in the same way.
