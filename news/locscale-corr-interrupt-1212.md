- **InterruptException in the structured-slope parser**: the formula-term
  scan in `src/locscale_corr.jl` now rethrows `InterruptException` instead of
  treating Ctrl-C as "not a structured slope" and continuing.
