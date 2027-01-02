- **`biv_associate()` adds positional `data` parity, univariate-formula checks, and a complete-row guard (#2138).**
  `biv_associate(formula_1, formula_2, family, data; ...)` now matches `drmTMB`'s
  positional argument order alongside keyword `data =`, refuses `BivariateDrmFormula`,
  invalid `family` entries, and non-`DRMControl` controls up front, and rejects
  incomplete tables when either margin drops rows rather than silently pairing
  misaligned observations.
