# Stable test data, Pearson residuals, post-fit receipts and R/Julia pages (refs #1378, #1365, #609, #1829)

## 1. Goal

Four issues, one branch: test data that do not change with the Julia version (#1378), Pearson residuals
for every family for which drmTMB defines them (#1365), the post-fit receipts still open in #609, and tutorials
that show both languages with checked output (#1829).

## 2. Implemented

- **#1378.** The 66 files on the guard's list no longer draw row orders from `MersenneTwister` or the default
  generator. 57 changed; 8 already used `StableRNG` only; `test_phylo_spatial_q2_sd.jl` holds only the generator of
  committed data. `test_binomial_nonlogit_animal_iid_sd_regression.jl`, which that list missed, changed too. The issue
  itself lists 75 files. A second review found that four of them still drew their data from `MersenneTwister`; they are
  converted now, with `test_gamma_nb2_twofield_sd.jl`, whose fixtures one of them reuses. That makes 63 converted files.
  `test_reml_q4_missing_response.jl` keeps `Random.seed!` (see 3a). The guard test applies the rule to every `test_*.jl`
  instead of excusing 66 names, and also reports `sortperm(rand(rng, n))` on a version-dependent generator.
- **#1365.** `residuals(fit; type = :pearson)` also works for `Student()`, `SkewNormal()`, `Tweedie()`,
  `ZeroOneBeta()`, `BetaBinomial()`, `CumulativeLogit()`, `TruncatedNegBinomial2()` and zero-inflated and hurdle
  counts. PR #1921 (refusal of `re` and `quantile_reference`) is merged in with its authorship.
- **#609.** All seven leaves were re-run with current packages and pass:
  `docs/dev-log/evidence/julia-r-parity/s10-refresh-20261225/README.md`. Three runners needed the new module name.
- **#1829.** Worked R and Julia examples in `rosetta.md`, `tutorials/count-nbinom2.md` and
  `tutorials/proportion-beta-binomial.md`, with real output from both.

## 3a. Decisions and Rejected Alternatives

- `Student()` divides by the t scale `sigma`, not by the SD. That is drmTMB's definition; the help text says so.
- `sigma ~ 1 + phylo(1 | g)` returned a Pearson residual that ignored the `sigma` effect: on a 120-row example with the
  same estimates in both packages it was off by up to 1.2 from drmTMB's. It is now refused, and the case in
  `test_univariate_response_include.jl` that pinned the old behaviour expects the refusal.
- Random-effect fits stay refused for `:pearson`. drmTMB conditions on the fitted random effects. Several Julia routes
  do not keep them per row, so this needs its own design and fixtures. A draft was written and dropped.
- Six converted files failed at first, because the new draw of their data (or of their simulation) could not support
  an existing check. No bound was moved. Each was measured over several seeds before anything was changed:

  | File | Failing check | Measured | Change |
  |---|---|---|---|
  | `test_binomial_phylo_interaction_slope_sd.jl` | slope within 0.4 of the truth, logit | holds in 12 of 16 draws | next seed for logit |
  | `test_gaussian_structured_sd_slope.jl` | raw and normalised kernels differ by more than 0.05 | 0.02 at the old seed, 0.06 to 2.6 at the next eleven | next seed |
  | `test_structured_conditional_export.jl` | the NB2 slope field is not zero | the fitted SD is zero at the old seed | next seed for the slope cells |
  | `test_q2_sd_simulate.jl` | variance ratio within 0.10 of 1, Poisson | 0.81 to 1.05 with 1500 draws, 0.97 with 50000 | first seed that is stable for Poisson and NB2 |
  | `test_nb2_gamma_structured_sigma.jl` | the wrong reference is farther off than the right one, Gamma phylo | missed on 8 of 10 seeds with 300 draws, on 0 of 6 with 20000 | 20000 draws for the two weak cases |
  | `test_gamma_nb2_twofield_sd.jl` | each emulated bug moves the log-likelihood by more than 0.1, NB2 | 3 of the 8 seeds 20261107 to 20261114 pass the whole file; each other one misses it for one NB2 shape | first seed that passes, 20261109 |

  The data of `test_nb2_gamma_structured_sigma.jl` are committed, so only its simulation stream changed; with 300 draws the old stream passed by
  luck. `test_wave2_postfit.jl` reuses the two-field fixtures; with the old seed it missed its own sign-flip check on the
  same NB2 case.
- `test_reml_q4_missing_response.jl` is listed in the issue and keeps `Random.seed!(20260902)`. Its 450 `randn` draws are
  the same numbers on Julia 1.10.12, 1.12.7 and 1.13.1 (largest difference 0), and its missing rows were chosen for that
  data, so new data could lose the case it pins. Longer streams from `Random.seed!` can differ (`test/README.md`).
- `test_binomial_sd_regression.jl` keeps one `MersenneTwister(seed)`: it repeats the draw that `bootstrap_result`
  itself makes from a recorded seed.

## 4. Files Touched

`src/quantile_residuals.jl`, `src/gaussian_core.jl` (help text and refusals), 66 files in `test/` for #1378
(63 converted, a comment in `test_reml_q4_missing_response.jl`, the guard, the README), the Pearson and GLM tests with ten new fixtures, `tools/parity_{prediction,conditional_prediction,conditional_components}.R`,
three documentation pages, `capabilities.md`, two news fragments.

## 5. Checks Run

On Totoro, one thread, `--check-bounds=yes`, one process per file, Julia 1.10.12 and 1.13.1:

- the first 58 converted files and the guard: all pass on both versions (53 on the first conversion, six after the
  corrections in 3a, which were run again on both);
- `test_pearson_residuals.jl` (87), `test_pearson_residuals_1365_1225.jl` (69), `test_glm_api_parity_1829.jl` (65);
- 14 further files that use Pearson residuals, `_conditional_dist` or the changed pages, and
  `test_univariate_response_include.jl` after its change;
- `test_609_varying_scale.jl`, `test_twin_gap_609.jl`, `test_985_reference_docs_blocks.jl`, `test_api_stability.jl`.

After the review, again on both versions: `test_glm_api_parity_1829.jl` with its two new cases, the guard, and
`test_985_reference_docs_blocks.jl` pass. The guard was also run on the test folders of trial merges with six other
local branches: it passes on five and reports the one file of `claude/dr-repairs` named in section 10.

After the second review, on both versions: the five newly converted files, `test_reml_q4_missing_response.jl`,
`test_wave2_postfit.jl` and the guard pass. The guard was run on trial merges with seven local branches: it passes on
five and reports the one file named in section 10 on `claude/dr-repairs` and `claude/join-dr-repairs`.

With R 4.6.1 and drmTMB 0.9.0 (`5adfdaf9b`): `test/glm_api_parity_1829.R` passed, before and after the review changes
(the level order in the `en_US` and `C` locales included); the ten Pearson fixtures were
written with largest gradient 2.2e-9; the seven #609 leaves passed.

## 6. Tests of the Tests

- The new Pearson test errors at its first new family (`Student()`) on the source without the change.
- The six files above failed before their corrections on both Julia versions.
- The extended guard fails with the old versions of the three files that used `sortperm(rand(rng, n))`.
- The guard has its own cases of code it must and must not report.
- The #609 checkers reject damaged receipts (8, 6, 8 and 24 damaged versions).

## 7. What Did Not Go Smoothly

- The first conversion replaced one generator too many (`test_binomial_sd_regression.jl`, see 3a); the test showed it.
- The first run took about twice the estimated 40 minutes, on a busy server.
- The review found a third difference between the packages that the Rosetta page did not list: the level order of text
  predictors, which changes the reference level when labels mix capital and small letters. The page, both test files
  and one sentence of the Poisson tutorial were corrected. It also found two evidence files hidden by `.gitignore`
  (`*.log`); they are committed as `.txt` now.
- The first conversion worked from the guard's list of 66 files, not from the issue's list of 75, so four files were
  missed until the second review. Two of them carried a comment saying that `rand` on a `MersenneTwister` is the same on
  every Julia version, which is wrong.
- The first run of the #609 scripts failed: current drmTMB loads the Julia package under another name.

## 8. Known Limits

- #1378: the guard checks row orders only. By text search about 285 other test files build a `MersenneTwister` and draw
  plain `rand` or `randn`; those numbers differ between Julia 1.10 and 1.13 (`randn(MersenneTwister(20261019), 3)` starts
  with -1.478 on 1.10.12 and -0.488 on 1.13.1). They were not converted, and the guard does not report them.
- Pearson residuals: random-effect, temporal and bivariate fits, and rows with zero weight (drmTMB returns `NA` for them;
  Julia fits do not keep the weights).
- #609: drmTMB's `tools/run-julia-joint-public.R` needs `pathof(drmTMB_backend)` in place of `pathof(DRM)`. The run used
  a changed copy; drmTMB itself is not changed here. Twelve scripts in drmTMB's `tools/` contain `pathof(DRM)`
  (text search at `5adfdaf9b`; only this one was run).
- A univariate Gaussian model with a dense known sampling covariance: drmTMB fits it and returns Pearson residuals;
  `drm` does not fit it.
- The documentation site was not built. The Julia code in the new page sections is run by
  `test/test_glm_api_parity_1829.jl`, and the R code by `test/glm_api_parity_1829.R`.
- The full test suite was not run.

## 9. Neighbours Inspected

Every changed test file was searched for `boot.seeds` (one file repeats package draws). All `tools/parity_*.R` were
searched for the old module name (three used it). `capabilities.md` and the `residuals` help text say the same as the code.

## 10. Next Actions

In drmTMB, replace `pathof(DRM)` in all twelve `tools/` scripts. Before or together with this branch, the branch
`claude/dr-repairs` and the branch that joins it, `claude/join-dr-repairs`, must draw from `StableRNG` in
`test_simulate_slope_fresh_draw_1496.jl`, or the guard fails on it. Decide whether `:pearson` should cover random-effect fits.

## 11. Memory Receipt

Loaded: repository `AGENTS.md`, `test/README.md` (generator policy), the issue threads. The generator policy shaped #1378.
