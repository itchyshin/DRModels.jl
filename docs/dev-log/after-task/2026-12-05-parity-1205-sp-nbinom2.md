# 2026-12-05 — parity sp_nbinom2 interior fixture

Refs #1689. Personas: Shannon (coordination), Hopper (R pin), Noether (engine untouched), Rose (licence and claim check). No subagents.

## What

Codex verdict (b) on scorecard row `sp_nbinom2`: the shared `spatial.csv` puts the fitted spatial SD on the zero boundary (this machine: R `1.11e-5`, Julia `2.35e-4`), both non-converged, `coef:sd:site` relative difference 0.953. The row stays FAIL. Clamp and convergence reporting stay with #959.

This slice adds a separate fixture (24 sites × 12 rows, true SD 1.15, NB size 5, seed `20261205`) and pins drmTMB against `NegBinomial2` `spatial(1 | site)` under the scorecard rule `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. Nine quantities, worst relative difference `5.05e-7` on `coef:sd:site`. Both `is_converged` true. Fitted SD 0.925.

## Rose

Generated data and a numeric reference only. The R script calls installed drmTMB; no GPL source is in the tree. No tolerance, default, or `src/` edit.
