# `predict(fit, newdata)` stops on a group that was not fitted (refs #1564)

## 1. Goal

Follow the approved answer to #1564 (reviewed answers of 23 December 2026): stop on unseen or missing
group levels in `predict`, by drmTMB's rule, with each of its conditions.

## 2. Implemented

`src/newdata_groups.jl` records the levels of each grouping column at the `drm` entry, and checks
`newdata` in the public `predict`, `predict_parameters` and `rho12`.

| Condition of the answer | Where |
|---|---|
| Only the grouping terms of the predicted parameter | `_predicted_dpars`: `mu` (or `mu1`, `mu2`) for `predict`; what `E[Y]` is built from for `type = :mean`; every parameter for `predict_parameters`, with the group of an `sd(g) ~ z` formula |
| Population value when the column is left out | unchanged for `mu`, `sigma` and the rest; an `sd(g) ~ z` prediction used to be an error without the column, and now takes each row as its own group, as drmTMB does |
| A column that is also a predictor is exempt | `_newdata_column_is_predictor`: any use by the same parameter, or complete numbers when another parameter reads the column as a number |
| Only levels actually fitted | `_used_row_masks`: rows with an observed response and no missing predictor (the rows `lrtest` already compares) |
| Existing tests may change | eight files, listed in section 5 |
| Land with or after the drmTMB refusal | drmTMB #1965 is merged (23 December) |
| The same check for `engine = "julia"` fits in R | not here: it belongs to the drmTMB repository |

## 3a. Decisions and Rejected Alternatives

- The package's own predictions on the rows of the fit (marginal simulators, bootstrap, the full-row means
  of a fit with missing responses) call `_predict_zero_re` and `_predict_parameters_zero_re`, which do
  not check. Those rows may hold a group whose responses are all missing.
- Labels are compared by their text, with one spelling for a whole number, as drmTMB's `drm_id_labels` does:
  `"3"`, `:s1` and a categorical label match the integer `3` and the text `"s1"`.
- `simulate(fit; newdata)`, `repeatability(fit, newdata)`, `icc(fit, newdata)` and `heritability(fit, newdata)`
  are unchanged and do not check. The answer covers `predict`, and drmTMB has no `newdata` simulation to
  follow. The docstrings and the parity page say so.
- The group check still comes before the checks of `type` and of the predictor columns. With two mistakes in one
  call the group is reported first; no value is wrong.
- An `animal()` or `relmat()` level that is in the matrix but has no data is refused. drmTMB accepts it,
  because its fit keeps every row of the matrix; DRModels.jl drops those rows, so the level is not in the fit. The
  parity page lists this difference.
- `temporal(1 | id, time, ar1)`: `id` is checked, `time` is not. drmTMB refuses any `newdata` there.

## 4. Files Touched

`src/newdata_groups.jl` (new), `src/gaussian_core.jl`, `src/missing_data.jl`, `src/tweedie.jl`,
`src/binomial_sd_regression.jl`, `src/heritability.jl` (docstring), `src/inference.jl`, `src/summary.jl`, `src/adequacy_plots.jl`,
`src/DRModels.jl`; the tests of section 5; the prediction page, the `sd()` tutorial and the parity page;
`news/1564-predict-unfitted-groups.md`.

The long docstring of `predict(fit, newdata)` was attached to an internal helper, because a comment and
that helper stood between it and the method. It is now on the method.

## 5. Checks Run

All on Totoro, one thread per process; nothing was run on the Mac. The whole suite was not run.

- The new test against `origin/main` (Julia 1.10): fails on the refusals, as it should.
- The new test: 121 of 121 pass on Julia 1.10 and on 1.13.
- The 219 test files that name a changed function, on Julia 1.10 and 1.13: 217 pass and 2 fail, the same two on both. Both
  expected success at an unseen group. After they were changed, both pass on both versions, with the same `src/`.
- The examples of the prediction page run on Julia 1.13. The site was not built.
- A Poisson bootstrap with missing responses gives the same draws as `origin/main`.

Existing tests that expected success at an unseen group, now a refusal plus the value without the column:
`test_predict_random_effects.jl`, `test_nb2_relmat_intercept_slope_sd.jl`, `test_nb2_animal_intercept_slope_sd.jl`,
`test_poisson_relmat_intercept_slope_sd.jl`, `test_poisson_animal_intercept_slope_sd.jl`,
`test_gaussian_structured_q2_sd.jl`, `test_1121_cumulative_predict.jl`, `test_cumlogit_ordinary_laplace_parity.jl`.

Second round, after an independent review found two gaps (labels of another type were refused; the group of an
`sd()` formula that no random term names was not checked):

- The new test, now 161 assertions: 161 of 161 pass on Julia 1.10 and on 1.13.
- The 229 other test files that name a changed function, on Julia 1.10 and 1.13: all 458 runs pass.
- The examples of the prediction page were not run again; this round changed only its prose.

## 6. Tests of the Tests

`test/test_predict_unseen_groups_1564.jl` was run against the source of `origin/main` (ba1fceb85) first:
the refusals fail there, because `predict` returns a value.

The tests of the second round were run against the source of the first round (a4d8479a9, Julia 1.13): 145 pass,
3 fail and 13 error. The failures and errors are all in the two new testsets, on the labels of another type and on
the group of the `sd()` formula.

## 7a. Issue Ledger

- #1564: the DRModels.jl part. The R part (`predict()` on an `engine = "julia"` fit) is a separate change in drmTMB,
  so the issue stays open until both are on main.
- Found, not changed: `bootstrap_result` on a Gaussian `(1 | g)` fit with missing responses fails
  ("bootstrap draw has length 96, expected 98"). `origin/main` gives the same message.

## 8. Consistency Audit

All calls to `predict(fit, data...)` and `predict_parameters(fit, data...)` inside `src/` were read. Those on
the rows of the fit now use the internal functions. The family methods (Binomial, Tweedie) are split the
same way, so no family method skips the check. `rho12(fit, newdata)` checks the `rho12` terms only.
`drm_bridge(...; newdata)` goes through the public functions and follows the rule.

## 9. What Did Not Go Smoothly

Two of the eight existing tests were found only by the wide run. The first version of the new test had five mistakes of its own (keywords some families do not take, a random
intercept in a family without one, and the bootstrap limitation above). None was in the source.

## 10. Known Residuals

- `simulate`, `repeatability`, `icc` and `heritability` with `newdata` do not check grouping columns; whether they
  should is a question for the maintainer.
- A fit saved by an older version and loaded again holds no record of its levels, so nothing is checked.

## 11. Team Learning

A docstring binds to the next expression. A helper placed between a docstring and its method takes the
docstring, and the documentation build does not complain.

## 12. Cross-Product Coverage

Covers: `predict` (`:response`, `:link`, `:mean`, `:median`), `predict_parameters`, `rho12` with `newdata`; ordinary,
`phylo`, `relmat`, `animal`, `spatial` and `temporal` terms; univariate and bivariate fits. A Binomial
`phylo_interaction` fit with `sd(pair, phylogenetic_interaction) ~ z` is tested too.

This does NOT cover: `simulate`, `repeatability`, `icc` and `heritability` with `newdata`; `centile_data`, whose grid the package builds itself; predictions
made in R from an `engine = "julia"` fit.
