- **`miss_control(response = "include")` now treats a `NaN` predictor as missing.** A row with `NaN`
  in both the response and a predictor could pass the completeness check. It now raises the same
  `ArgumentError` as a `missing` predictor, following R `complete.cases`.
