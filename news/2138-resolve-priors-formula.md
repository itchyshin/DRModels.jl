- **`DRModels.@formula` rejects identical random terms.**
  Writing `(1 | site) + (1 | site)` now raises an error before a prior preview
  or fit. Repeated fixed predictors such as `x + x` still work. If you load
  both DRModels and StatsModels, use `DRModels.@formula` for this check.
