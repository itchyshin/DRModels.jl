- **`exceedance(...; rule=:drmtmb)` now refuses a `Bool` threshold (refs #2018).**
  `true` was read as 1.0. drmTMB refuses it. Numeric thresholds and the native rule
  are unchanged.
