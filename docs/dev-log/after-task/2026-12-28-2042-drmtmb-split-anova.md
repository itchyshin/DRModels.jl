# refs #2042: drmTMB-rule split ANOVA uses free q=4 counts

## What changed

`anova(fit_a, fit_b; rule=:drmtmb)` orders the two fits by the free parameter count and uses that count for the likelihood-ratio degrees of freedom. A split four-axis Gaussian fit stores 17 working coordinates and pins four cross-block log-Cholesky entries, so the nested pair is 13 vs 17 rather than 17 vs 17.

Native `anova` / `lrtest` still compare storage-width `dof` and still refuse the equal-width pair. Public `dof`, AIC, BIC, and `lrtest(...; mixture = true)` are unchanged. Issue #2041's likelihood-metadata counts are out of scope.

## Evidence

Reproduction fixture: `test/parity/q4-reml/biv-q4-phylo-reml`. Full formula uses one block label on all four axes; split uses location vs scale labels. Pinned drmTMB reports LRT 4.31821 and df = 4.

Targeted run with `OPENBLAS_NUM_THREADS=1`:

- `test/test_issue_2042_drmtmb_split_anova.jl`: 48/48. The drmTMB-rule comparison reports df = 4 and LRT matching 4.31821 within 5e-4, in either argument order. Native ANOVA still refuses the equal-storage pair.
- Neighboring anova/lrtest files: 239/239, including `test/test_comparison.jl` (12/12), `test/test_lrtest_mixture.jl` (88/88 across its testsets), and the boundary-warning, mixture, and native comparison guards.

Full `Pkg.test()` was not run.

Active perspectives: Fisher (ANOVA / LRT), Hopper (drmTMB rule), Noether (q=4 pins). No spawned subagents.

## Rose audit

Claim: `rule=:drmtmb` ANOVA uses free counts. Native comparison unchanged. AIC/BIC/`dof` unchanged. Scope stays on #2042; leaves #2042 open. The 48/48 and 239/239 counts are from the targeted runs above.
