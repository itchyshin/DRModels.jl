# Two-tree effects on the mean, issue #2080

## 1. Goal

Fit interactions between two phylogenies with the ordinary Julia formula and compare the results with drmTMB.

## 2. Implemented

Gaussian models can use a predictor for residual SD or a numeric loading on the pair effect. Poisson and negative binomial (NB2) models can use a pair intercept. The two trees enter in formula order. For example, with the columns in the fixture and the two Newick strings in the test, fit the first model as follows.

```julia
form = bf(@formula(varying ~ x + phylo_interaction(1 | host:partner)), @formula(sigma ~ z))
fit = drm(form, Gaussian(); data, tree1, tree2)
re_sd(fit)[Symbol("host:partner")]
```

## 3a. Decisions and Rejected Alternatives

I indexed pairs after dropping rows with missing predictors or responses. Each pair contributes one row to the correlation matrix, even when several measurements share that pair. Each entry multiplies the two tip correlations. Using raw tree covariances would change the meaning of the reported SD when branch units change.

I kept the existing Binomial grammar and used the existing Gaussian and count solvers. The count fits use the Laplace approximation. I recovered pair modes at the fitted parameters so that `ranef(fit)` and `fitted(fit)` use the same estimates, including when `se=false`.

## 4. Files Touched

- `src/phylo_interaction.jl`
- `test/test_w64_phylo_interaction.jl`
- `test/fixtures/w64_phylo_interaction/` with `generate.R`, `data.tsv`, `expected.tsv`, `fitted.tsv` and `fresh.tsv`
- `news/w64-phylo-interaction.md`
- `docs/dev-log/check-log.d/2026-12-29-w64-phylo-interaction.md`
- `docs/dev-log/after-task/2026-12-29-w64-phylo-interaction.md`

## 5. Checks Run

I reran the fixture generator with drmTMB 0.9.0. Its four tables reproduced byte for byte. All four full-grid estimates matched the earlier results for revision `99bb72f65` exactly. The installed package reports no Git revision. Its source archive date and documentation match that revision.

Julia 1.13.5 passed 182 new checks and 134 neighbouring checks. The eight fits supplied 324 conditional means and 32 population predictions. The tests independently reconstructed the Gaussian likelihood and the two count models' mode equations and Laplace likelihoods.

I repeated all 182 new checks with Julia's default optimisation settings. The largest absolute differences from R were 2.91e-10 for log likelihood, 2.28e-10 for the interaction SD, 7.51e-9 for conditional means and 3.09e-9 for fresh predictions. Julia found no method ambiguities involving the new code.

## 6. Tests of the Tests

All eight comparisons failed on the original checkout. Each family rejected the two tree arguments. The first implementation passed the count likelihood checks but failed the conditional count predictions. A later run exposed six failures in fresh Gaussian slope predictions.

## 7a. Issue Ledger

Closes #2080. This branch is local.

## 8. Consistency Audit

I ran the new file and seven existing test files with `julia --project=. --startup-file=no -O0`. They check formula construction and reuse, Binomial kernels, the two-partner requirement, Gaussian convergence and Binomial interaction slopes. The Binomial tests include the logit, probit and complementary log-log links.

## 9. What Did Not Go Smoothly

The existing relatedness-matrix parser rejected a slope at prediction time. The fit now keeps the slope and its fixed predictors together so predictions on fresh rows use only the fixed part.

## 10. Known Residuals

Pair correlations require a dense matrix. The checks cover modest numbers of observed pairs. They do not establish performance on large trees. The full package suite was not run.

## 11. Team Learning

Memory receipt: the repository route returned no manifest. The local fit-health note identified the earlier Gaussian comparison on a separate branch. The observed-group lesson in WHAT-WORKS informed the precision calculation. The code forms the covariance of observed pairs before inversion.

Golden Set: no memory retrieval benchmark changed.

## 12. Cross-Product Coverage

The two tree heights were 2 and 0.7. Each of the four formulas ran on the full grid and a shuffled subset that omitted one tip. A separate check removed an entire pair. This work does NOT cover count slopes, offsets, weights, prediction for unknown groups, simulation or bootstrap refits. Gaussian REML remains unavailable for this marker.
