- **`chibar_pvalue` now accepts several statistics at once (#2138).**
  It returns a vector in column order and preserves `missing` and `NaN`.
  You can pass `q` by position or by name, as in `chibar_pvalue([0, 3.2]; q = 2)`.
