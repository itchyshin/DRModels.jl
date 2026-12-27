- **Predict-missing refusal drops the R-only emmeans hint (refs #1498, #1528).**
  `predict(fit, newdata)` still uses drmTMB 0.8.1's wording when a required
  predictor is missing (`New prediction data contains missing value for required
  predictor \`x\`. ℹ Supply complete prediction rows before calling \`predict()\`.`),
  but omits `or emmeans`. Gap-map `gna` coverage stays in
  `test/test_gap_v2_crashes.jl` only.
