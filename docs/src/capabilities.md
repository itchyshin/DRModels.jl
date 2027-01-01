# Detailed capabilities and limits

Use this page **after** choosing a scientific route, not as a first tutorial.
For a first distributional model, start with [Getting started](getting-started.md).
For a tree, start with [Phylogenetic structured effects](tutorials/phylogenetic-models.md).
For Gaussian meta-analysis with supplied sampling variances, start with
[Mean effects and residual heterogeneity](tutorials/meta-analysis.md).

This is the detailed map of what `DRModels.jl` can fit today. It is deliberately
conservative: “tested” means the route has numerical checks for the listed
use. It does not imply a complete worked analysis for every route or calibrated
interval coverage; the rows identify those limits. “Implemented, untested”
means it is not yet a recommended analysis route; “not available” means the
request cannot currently be fit with DRModels.jl.

Status legend:

- **Tested**: numerical checks exist for the listed use; read the row's
  worked-analysis and inference limits before reporting results.
- **Impl, untested** — not yet a recommended analysis route.
- **Not available** — this request cannot currently be fit with DRModels.jl.

Use [What can I fit today?](model-guides/model-map.md) for a model-building
route, and [Getting started](getting-started.md) for runnable syntax.

## Response families

Each family below can be fitted with fixed effects. The family-level tests use
simulated data with known parameters; comparisons with the optional R bridge are
run separately.

| Family | Mean-axis random effects | Status and boundary |
|---|---|---|
| Gaussian | intercepts, slopes, correlated, crossed, and structured effects | **Tested**; crossed fits are fast at moderate sizes but still slower than drmTMB at tens of thousands of rows (see [Working with large data](model-guides/large-data.md)) |
| Student-t | intercepts and slopes | **Tested**; independent `(1 \| g) + (0 + x \| g)` terms are checked against drmTMB 0.8.1 without `sd()` formulas; with `sd()` formulas they fit but drmTMB 0.8.1 errors on that shape, so there is no reference. A coordinate `spatial(1 \| g, coords = …)` or `spatial(1 + x \| g, coords = …)` term (no `sd()` formula, `sigma ~ 1`, `nu ~ 1`) uses drmTMB's fixed-range kernel and the TMB-convention Laplace; the `+ x` form is the independent intercept and slope. Checked against drmTMB 0.8.1 on the gap-map data (`test/test_student_spatial_coords.jl`). Other spatial shapes (`sd()` formulas, labelled correlated blocks, `sigma` or `nu` covariates) are still refused |
| SkewNormal | one ordinary random intercept `(1 \| g)` on the mean | **Tested** fixed effects; `(1 \| g)` on `mu` fits by the Laplace approximation (`marginal = :Laplace`; `sigma` and `nu` may carry fixed-effect formulas) and agrees with drmTMB 0.8.1 on the committed data sets; slopes, several random terms, a random effect on `sigma` or `nu`, structured markers, REML and `offset(...)` are refused by name. Where drmTMB is itself stuck at `alpha = 0`, DRModels.jl can reach a higher log-likelihood |
| Poisson | intercepts, slopes, crossed, and phylogenetic effects | **Tested**; independent `(1 | g) + (0 + x | g)` terms (Laplace only; checked against drmTMB 0.8.1 on the committed gap-map data, `test/test_nongauss_indep_routes.jl`), with or without an `sd(g, coef(·)) ~ …` formula per term (the single-slope `sd()` cells still run the older quadrature routes and differ from drmTMB's Laplace logLik by up to 0.99); a correlated `(1 + x \| g)` block takes an `sd(g, coef(·))` formula on one or both coefficients (the other keeps a constant SD; logLik agrees with drmTMB 0.8.1 to 1e-9, `test/test_nongauss_corr_blocks.jl`) |
| NegBinomial2 | intercepts, slopes, crossed, and phylogenetic effects | **Tested**; independent `(1 | g) + (0 + x | g)` terms (Laplace only; checked against drmTMB 0.8.1 on the committed gap-map data, `test/test_nongauss_indep_routes.jl`), with or without an `sd(g, coef(·)) ~ …` formula per term (the single-slope `sd()` cells still run the older quadrature routes and differ from drmTMB's Laplace logLik by up to 0.99); dispersion cap on crossed and structured routes (see the note below the table); an unlabelled correlated `(1 + x \| g)` block takes an SD formula on one coefficient as well as on both (logLik agrees with drmTMB 0.8.1 to 1e-9) |
| TruncatedNegBinomial2 | one ordinary random intercept `(1 \| g)` on the mean, with or without `hu` | **Tested** fixed effects; `(1 \| g)` on `mu` fits by the Laplace approximation (`marginal = :Laplace`) and agrees with drmTMB 0.8.1 on the committed data sets, including the hurdle form `hu ~ …`. Slopes, several random terms, a random effect on `sigma` or `hu`, structured markers, REML and `offset(...)` are refused by name |
| TruncatedPoisson | — | **Tested** fixed effects |
| Beta | intercepts, slopes, crossed, and phylogenetic effects | **Tested**; crossed random effects have numerical tests but no complete worked analysis; independent `(1 | g) + (0 + x | g)` terms (no `sd()` formula; drmTMB 0.8.1 errors with one); `sd(g, level) ~ z` is available on `phylo`, `relmat`, `animal` and `spatial` intercepts (`sigma ~ 1`) and on independent `(1 + x \| g)` blocks with one `sd(g, level, coef(·))` formula per coefficient (seven datasets checked against committed drmTMB 0.8.1 reference values in `test/fixtures/beta_structured_sd/r_reference.csv`; the phylo q1 dataset has the intercept SD at its lower bound, so its SD estimates are not compared); precision cap on crossed and structured routes (see the note below the table) |
| BetaBinomial | intercepts, slopes, crossed, and phylogenetic effects | **Tested**; constant `sigma` only; precision cap on crossed and structured routes (see the note below the table) |
| Binomial | intercepts, slopes, correlated slopes, crossed (two, or three or more), and phylogenetic effects | **Tested**; three or more crossed intercepts `(1 \| g) + (1 \| h) + (1 \| k)` fit by the dense Laplace route and agree with drmTMB 0.8.1 (`marginal = :AGHQ` is refused there); correlated `(1 + x \| g)` is admitted; independent `(1 | g) + (0 + x | g)` terms (Laplace only; checked against drmTMB 0.8.1 on the committed gap-map data, `test/test_nongauss_indep_routes.jl`); an `sd()` formula on only some terms uses the same route (known bad cells: Binomial `sd-first` q = 2 and q = 4 stop 0.44 and 0.45 logLik below drmTMB with `converged = false`, and an `sd()` formula on every term, q = 2 to 4, differs from drmTMB by 0.03 to 0.99 logLik). A slope SD that goes to zero (the q = 4 cell) is a boundary, its SD criterion is waived, and drmTMB flags that cell itself; a bare q = 3 or 4 block `(1 + x + z [+ w] \| g)` is also admitted (logit; adaptive Gauss-Hermite, so its logLik is above drmTMB's Laplace value: q = 3 is 0.57 above, and a one-off `nq = 1` run gave a value equal to it to 1e-5, with `converged = false` and no test; the test pins Julia's own values; drmTMB's q = 4 fit is not converged) |
| Gamma | intercepts, slopes, crossed, and phylogenetic effects | **Tested**; independent intercept and slope terms with an `sd()` formula per term (checked against drmTMB 0.8.1 for two terms; drmTMB errors on three or four, so those fits have no reference); crossed random effects have numerical tests but no complete worked analysis; shape cap on crossed and structured routes (see the note below the table) |
| LogNormal | intercepts, slopes, phylogenetic, and known-matrix effects | **Tested**; independent `(1 \| g) + (0 + x \| g)` terms (exact Gaussian marginal of `log(y)`, agrees with drmTMB 0.8.1; the test asserts logLik within 1e-4, and the tighter gaps quoted in the design note come from `tools/nongauss_indep_compare.jl` output that is not committed); `animal` and coordinate-spatial effects are refused; a correlated `(1 + x \| g)` block takes SD formulas on one or both coefficients, q = 2 only (logLik agrees with drmTMB 0.8.1 to 1e-9) |
| ZeroOneBeta | mean (`mu`) random intercepts, `(1 \| g)` | **Tested**; `sigma`, `zoi` and `coi` stay fixed-effects-only; `coi` is not identified unless the data have both exact 0s and exact 1s |
| Tweedie | intercepts, independent slopes, and a single `phylo(1 \| g)` or `relmat(1 \| g)` mean intercept (optionally with `sd(g, level) ~ z`) | Checked against drmTMB 0.8.1 on 10 pre-registered fits (5 simulated datasets, `sd(g, level) ~ 1` and `~ z`): 9 of 10 agree (largest coefficient difference 5.6e-7), and the tenth (phylo, `sd ~ z`) is R's worse optimum, 2.7 log-likelihood units below Julia's; R's standard error for the bare-`sd` intercept came back non-finite in the comparison, so the standard-error check is incomplete. Structured slopes and structured `q >= 2` blocks are refused, as in drmTMB 0.8.1 |
| CumulativeLogit (ordinal) | intercepts, independent slopes, independent `(1 \| g) + (0 + x \| g)` terms, and phylogenetic effects | **Tested**; the independent pair `(1 \| g) + (0 + x \| g)` fits by the Laplace approximation with the cutpoints as ordinary parameters (so their standard errors are reported) and agrees with drmTMB 0.8.1; `sd(...)` formulas on it are refused by name |
| Underdispersed counts (variance below the mean) | — | **Not available**: no Conway–Maxwell–Poisson or generalised Poisson family. Use glmmTMB's `compois()` or `genpois()` families |
| Censored responses (left-, right- or interval-censored values) | — | **Not available** in any family (including `Gaussian()`, `LogNormal()`, and `Gamma()`). Dropping censored rows or treating censored times as exact events biases location and scale estimates; use a censored-likelihood package such as R `survival::survreg` or `brms` (`y \| cens(censored) ~ ...`). See [Response families](families.md) and [DRModels.jl#955](https://github.com/itchyshin/DRModels.jl/issues/955) |

!!! warning "Dispersion cap on crossed and structured routes"
    With crossed random effects or a structured effect (`phylo`, `relmat`) on
    the mean, NegBinomial2, Gamma, Beta and BetaBinomial fits cap the
    precision-type parameter (NB2 size, Gamma shape, Beta precision) at
    `exp(8)` ≈ 2981. On the `sigma` scale this is a floor of `exp(-4)` ≈ 0.018.
    Data that need a smaller `sigma` can stop at the cap: Gamma data with a
    coefficient of variation below about 1.8%, very tightly concentrated
    proportions, or nearly Poisson counts with large means. The raw optimiser
    flag can still be true at the cap; this is not evidence that the optimum
    lies inside the permitted range. The fit warns when it ends at a
    likelihood clamp. If you see that warning, or your
    fitted `sigma` is at 0.018, treat the dispersion estimate as a bound, not
    an estimate, and compare with the same model without the random effect or
    with drmTMB, which uses a wider cap. The cap itself is unchanged; see
    [DRModels.jl#959](https://github.com/itchyshin/DRModels.jl/issues/959).
    Ordinary `(1 | g)` random intercepts and fixed-effect fits do not use this
    cap.

**Count modifiers** `zi` (zero-inflation) and `hu` (hurdle): implemented in the
Poisson/NB2 paths; **Tested**. One ordinary random intercept `(1 | g)` on `mu` is
accepted with `zi` on `Poisson()`, with `zi` or `hu` on `NegBinomial2()`, and with
or without `hu` on `TruncatedNegBinomial2()`; these fit by the Laplace approximation
(tagged `marginal = :Laplace`) and agree with drmTMB 0.8.1 on the committed data
sets. A random effect on `zi` or `hu` itself, random slopes, several random terms,
structured markers, REML and `hu` on `Poisson()`
(#726) are refused by name. `offset(...)` in the mean is accepted together with `zi`
and `(1 | g)` on `Poisson()` and `NegBinomial2()` (one simulated data set each against
drmTMB 0.8.1: log-likelihood, coefficients, standard errors, `fitted()` and
population predictions; `test/test_zi_re_laplace_parity.jl`). With `hu`, truncated
NB2 or `SkewNormal()` it is refused on this route; drmTMB itself refuses `offset()`
for `truncated_nbinom2()`. On a few data sets with a boundary zero-inflation or
dispersion estimate the fit reports `converged = false`; it then stands below or
beside drmTMB's value and should not be read as a match. The reverse also happens:
`converged = true` is not a guarantee that the fit sits at the best mode on
zero-heavy or separated data. In a check of 120 simulated data sets, a few fits
still ended below drmTMB's log-likelihood (they report `converged = false`), and two more
stop at a lower local mode and still report `converged = true`: a zero-inflated
NB2 set whose drmTMB fit is separated (zero-inflation coefficients beyond 10 in size)
and a zero-inflated Poisson set. On the Poisson set the default fit ends at a
log-likelihood of -90.4, while fits started near drmTMB's estimate reach values
between -84 and -74. drmTMB's first fit on that set reaches about -81 (-80.8 in a
rerun, flagged not converged), or -77.7 with `multi_start = 10`. On such data, compare
the fit with drmTMB before you trust it. The Poisson set is in
[#1371](https://github.com/itchyshin/DRModels.jl/issues/1371), which tracks the cause.

**Beta boundary modifiers** `zoi` / `coi` (zero-/one-inflation): the
`ZeroOneBeta()` family handles the boundary mass; **Tested** when the data
contain both exact zeros and exact ones. With only one kind, `coi` sits at its
boundary while the fit still reports convergence; an ordered-beta family is not
available ([DRModels.jl#975](https://github.com/itchyshin/DRModels.jl/issues/975)).

## Distributional (location–scale) sub-models

A formula per distributional parameter is the core grammar: `bf(...)` gives
the mean, scale, and any additional parameter supported by the chosen family
their own formulas.

| Capability | Status and boundary |
|---|---|
| Gaussian mean μ and scale σ formulas | **Tested**; both intercepts and slopes are recovered. |
| Non-Gaussian `sigma` or dispersion formula | **Tested** for families with a dispersion model. |
| Student-t `nu` (degrees of freedom) formula | **Tested**. |
| Random effect on the Gaussian scale axis, `sigma ~ (1\|g)` | **Tested**. By default each group's effect is integrated by 32-node Gauss–Hermite quadrature. That is close to exact for small groups but loses accuracy as groups grow. In our checks with 150 to 400 rows per group, a default fit's log-likelihood differed from drmTMB's by up to about 4 units, sometimes above and sometimes below, and in two of those checks its random-effect SD estimate was about twice drmTMB's. Pass `marginal = :Laplace` to use the Laplace approximation that drmTMB uses; it then gives the same log-likelihood, estimates and standard errors as drmTMB, and stays within 0.01 units of the exact value at those group sizes. Use it for large groups or when you compare results with drmTMB. `:Laplace` needs a fixed-effect mean and maximum likelihood; other models refuse it. `lrtest` accepts a `:Laplace` fit against the fixed-effect model `sigma ~ 1`, but refuses to compare it with a default-integrator fit of a random-effect model. Parametric bootstrap now redraws the Gaussian scale-axis random intercept, including when a mean random effect is also present. This repairs the replicate generator; it does not establish interval coverage for the random-effect SD. Inspect refit diagnostics and keep inference claims within directly checked model cells. |
| Random effects on the scale axis beyond that single Gaussian intercept: LogNormal, Gamma, NegBinomial2 and BetaBinomial `sigma ~ x + (1\|g)`; Gaussian `sigma ~ x + (0 + x\|g)`, `(1 + x\|g)`, `(1\|g) + (1\|h)`, and a mean `(1\|g)` with `sigma ~ x + (1\|h)` on a different group | **Tested** against drmTMB 0.8.1 (eight fits on one simulated dataset: log-likelihood within 1e-4, fixed effects within 1e-3 of a standard error, log random-effect SDs within 5e-3). The Laplace approximation only, with a fixed-effect mean except for the Gaussian mean-plus-sigma pair. `fitted` and `residuals` use the population-level mean and sigma (random effects set to zero), so quantile residuals are not N(0, 1) when the scale random effects are large. Other shapes are refused by name. |
| `sigma(fit)` and `corpairs(fit)` | **Tested** post-fit accessors. |

## Location–scale–scale models (LSS, `sd()`)

A third submodel can put a linear predictor on the log standard deviation of a
random effect: `sd(group) ~ z` or `sd(species, phylogenetic) ~ z`.

| Capability | Status and boundary |
|---|---|
| Plain IID LSS `sd(group) ~ z` | **Tested** under ML and opt-in REML. |
| Phylogenetic LSS `sd(species, phylogenetic) ~ z` | **Tested** under ML and opt-in REML; large phylogenetic fits use the sparse engine. |
| Sparse phylogenetic LSS | **Tested.** Request `sparse = true` or `algorithm = :sparse_lbfgs`. |
| Multi-component LSS | **Tested** for multi-IID and IID-plus-phylogenetic structures. |
| Incomplete responses | **Tested** for `missing` or `NaN` outcomes on LSS routes. |


## Random-effect structures

### Plain (unstructured) random effects on the mean

| Structure | Status and boundary |
|---|---|
| Gaussian random intercept `(1\|g)` | **Tested** |
| Gaussian random slope `(x\|g)` | **Tested** |
| Correlated intercept and slope | **Tested** |
| Multiple, crossed, or nested grouping factors | **Tested**; Gaussian crossed factors fit in about 0.3 s at 2,000 rows and 45 s at 20,000 rows on one synthetic design, still slower than drmTMB at tens of thousands of rows (see [Working with large data](model-guides/large-data.md)) |
| Poisson crossed random effects | **Tested** with sparse Laplace integration |
| Gaussian correlated 2-coefficient blocks beside random slope terms: `(1 + x \| g) + (0 + z \| h)`, two blocks `(1 + x \| g) + (1 + z \| h)`, a block beside `(1 \| h) + (0 + z \| h)`, with optional `sd(·, coef(·)) ~ …` formulas | **Tested** by exact dense maximum likelihood (ML only; 5,000-row cap) against drmTMB 0.8.1 at the optimum on 21 fits over three datasets. Refused by name: an `sd()` formula on a grouping that carries a block and another term (drmTMB refuses it), a 3- or 4-coefficient block beside a slope term (drmTMB's own fit does not converge), two blocks when either has 3 or more coefficients (not checked), two blocks on one grouping, and a label shared by two terms (drmTMB ignores it). |
| Gaussian mean `sd(g) ~ …` with a `sigma` random intercept: independent `(1 \| g)` in `mu` and `sigma ~ 1 + (1 \| h)`, or the labelled pair `(1 \| p \| g)` in both | **Tested** by dense Laplace against drmTMB 0.8.1 (9 fits over three datasets, log-likelihood within 5e-9). ML only; `sigma` random slopes and REML are refused by name. |
| Gaussian labelled pair `(1 \| p \| g)` in both `mu` and `sigma` (fixed-effect predictors, no `sd()` formula) with `method = :REML` | **Tested** against drmTMB 0.8.1 `REML = TRUE` on three datasets (`test/test_gaussian_musigma_corr_reml.jl`): REML log-likelihood within 2e-9, coefficients within 2e-5 R standard errors, log SDs and the correlation parameter within 2e-8, standard errors within 1e-6 relative, plus an independent dense oracle. The objective is drmTMB's: one Laplace approximation over the random effects and both the `mu` and `sigma` coefficients (flat priors), so it is an approximate restricted likelihood (`estimator_exact = FALSE` in drmTMB). With `sd()` formulas or other shapes of random effect on `sigma`, REML is still refused by name. Rows with a missing response are dropped before the fit, with a warning that gives the count, as on the other random-effect routes; the fit equals the fit on the complete rows. Limit: when the correlation between the two group effects is close to 1 or -1, this route (like the ML route) can fail to converge where drmTMB converges; the result is then reported as not converged (`is_converged(fit)` is false and the standard errors in `coeftable` are `NaN`), and a failed objective shows a `NaN` log-likelihood with a warning, never the internal failure value. |

### Structured random effects with a known relatedness matrix (closed-form Gaussian)

A structured intercept `u ~ N(0, σ_s² K)` keeps the Gaussian marginal exactly
Gaussian and is fit in closed form (PGLS / matrix-determinant lemma).

| Marker | Supplies | Status |
|---|---|---|
| `relmat(1\|id)` | user matrix `K` | **Tested** |
| `animal(1\|id)` | additive-relatedness `A` | **Tested** |
| `phylo(1\|species)` on the **mean** | tree (`AugmentedPhy` or Newick) | **Tested** |
| `spatial(1\|site)` | coordinates; `K=exp(-d/ρ)+1e-6 I`, with ρ fixed at the median positive pairwise distance (not estimated), as drmTMB; the fit stores that value, the printed summary shows it and `coef(fit, :range)` returns it (it is not a parameter: not in `vcov`, `stderror`, `dof` or `aic`) | **Tested**; ML and REML pinned to drmTMB 0.8.1 (`test/test_spatial_median_range.jl`) |
| `temporal(1\|id, time, ar1)` / `temporal(1\|id, time, ou)` on the **mean** (drmTMB development version: `temporal(1 \| id, time = …, structure = "ar1"/"ou")`, not yet released) | an integer occasion (AR1) or numeric elapsed-time (OU) column | **Tested** (`test/test_temporal_ar1.jl`, `test/test_temporal_ou.jl`): dense-oracle likelihood to 1e-10, recovery, and a GLLVModels.jl logLik cross-check to 1e-13. ML, `sigma ~ 1`, optional same-id `(1\|id)` only; other families, `sigma` terms, slopes, REML and other structured terms are refused by name. `fitted`/`predict` are population-level (drmTMB's `fitted` is conditional; conditional effects are in `ranef`); `simulate`/`bootstrap_ci` draw a fresh temporal chain. Wald SEs and intervals are reported for every coordinate (drmTMB: AR1 mean coefficients only; OU Wald refused), and `bootstrap_ci` covers every coordinate (drmTMB refuses the temporal bootstrap); these are extensions with no interval calibration claimed. drmTMB parity: 8 cells (AR1 and OU, with and without `(1\|id)`, including the drmTMB article's two datasets) matched logLik to ≤ 1e-11 and every estimate to ≤ 1e-8 relative in the measured run (Julia 1.12.6, Linux, Totoro); the tests enforce 1e-8 absolute (logLik) and 1e-6 relative (`test/test_parity_temporal.jl`; worked example: [Temporal AR1, OU and Toeplitz effects](tutorials/temporal-random-effects.md)). |
| `phylo(1\|species) + temporal(1\|species, elapsed, ou)` on the **mean**, `drm(...; tree)` (drmTMB development version: `phylo(1 \| species, tree = tree) + temporal(1 \| species, time = elapsed, structure = "ou")`, not yet released) | an **ultrametric** Newick tree (or `AugmentedPhy`) whose tips are exactly the observed species; zero-length branches allowed; numeric elapsed time | **Tested** (`test/test_temporal_phylo_ou.jl`): additive phylogenetic stable intercept (tip-correlation scale, as drmTMB) + independent OU path per species + noise; dense-oracle likelihood ≤ 9.2e-13 (random θ, decay and stable-SD extremes), zero-length branches and the pruning pass on non-ultrametric trees exact to 1e-10, dense-oracle modes, recovery smoke, full-model `simulate` (Julia 1.10.12). drmTMB's rules are refused by name (OU only, same grouping, no `(1\|species)`, ≥ 3 species with ≥ 2 times, ≥ 3 lags, tips = species, ultrametric tree). drmTMB parity: 2 cells (the drmTMB commit is recorded in each cell's `expected.meta.toml`) — logLik ≤ 5.5e-12, estimates ≤ 2.1e-11 relative, conditional fitted ≤ 2.3e-12 (Julia 1.10.12). No interval claim: profile `confint` warns that the intervals are uncalibrated, as drmTMB's does. drmTMB refuses Wald and bootstrap intervals for this fit; DRModels.jl returns them as an extension, without a calibration claim, and does not warn that they are uncalibrated. Temporal boundary diagnostic in `check_drm(fit).temporal_boundary`. Worked example: [Temporal AR1, OU and Toeplitz effects](tutorials/temporal-random-effects.md). |
| `temporal(1\|id, occ, homtoep)` on the **mean** (drmTMB development version: `temporal(1 \| id, time = occ, structure = "homtoep")`, not yet released) | a complete panel: every `id` observed at the same 3–12 equally spaced integer occasions, at least as many ids as occasions (missing responses dropped first, as drmTMB) | **Tested** (`test/test_temporal_homtoep.jl`): within-series covariance σ²R, R a free positive-definite Toeplitz correlation matrix parameterised by partial autocorrelations (Durbin–Levinson); σ is the TOTAL SD and, as in drmTMB, no process SD, residual SD or `(1\|id)` (not identified). BigFloat dense-oracle likelihood ≤ 4e-15 relative (partial autocorrelations up to ±0.995) and a 2048-bit Yule–Walker reference ≤ 3e-14 at atanh PACs up to ±40, dense Schur check of the parameterisation, recovery, `simulate` lag covariances, whitened residuals (`type = :quantile`) against a dense Cholesky (Julia 1.10.12). drmTMB's panel rules refused by name. **Inference scope:** as drmTMB, mean-coefficient profile intervals; `vcov`, `stderror`, Wald `confint`, `predict(se = true)` and profiles of σ or the lag correlations are refused (`confint` and `profile_curve`, as drmTMB's `profile()`; `parameter_surface` too, which has no drmTMB counterpart); `coeftable` shows `NaN` SEs. As an extension (drmTMB refuses the temporal bootstrap), `bootstrap_ci` / `bootstrap_summary` / `bootstrap_result` give mean-coefficient percentile intervals, without a calibration claim. drmTMB parity: 3 cells (the drmTMB commit is recorded in each cell's `expected.meta.toml`) — logLik ≤ 9.6e-12, lag correlations ≤ 4.9e-10, Pearson residuals ≤ 1e-6, profile endpoints ≤ 6.6e-6 (Julia 1.10.12). No calibration claim of its own. Worked example: [Temporal AR1, OU and Toeplitz effects](tutorials/temporal-random-effects.md). |
| One `phylo`/`relmat`/`animal` marker **plus** ordinary `(1\|h)` or `(0 + x\|h)` bars on the mean | tree / `K` / `A` | **Tested**, ML only; matches drmTMB `engine = "tmb"` on nine test datasets. Independent blocks; the marker SD is on the correlation scale. (Other routes for the same `phylo` marker can report the raw branch-length scale; see the `meta_V` row below and [DRModels.jl#979](https://github.com/itchyshin/DRModels.jl/issues/979).) REML, `(1 + x\|h)`, `spatial()`, `penalty` and sparse algorithms are refused by name. With `meta_V(v)` added, the `meta_V` row below fits it (REML there covers ordinary `(1 \| g)` intercepts only). |

The Gaussian table above describes the simple intercept route. It does not rule
out the supported non-Gaussian phylogenetic mean models or the more specific
phylogenetic location--scale routes below; those routes have their own family
and inference boundaries.

A Beta `relmat()` intercept uses the supplied `K` as given, as native drmTMB
does and as Julia's closed-form Gaussian route above does: it is not rescaled to a
correlation matrix. Fitting the same data with `K` and `2K` gives identical fixed
effects and log-likelihood, and the random-effect SD shifts by `log(sqrt(2))`, as
a raw covariance scale requires.

### Coordinate-spatial `spatial(1|site)` on non-Gaussian means

Every coordinate-spatial route, the Gaussian mean route included, fixes
the kernel at drmTMB's native `exp(-d / m) + 1e-6 I`, with `m`
the median positive pairwise distance between sites, so the same data and
formula give the same covariance as native drmTMB.

| Family | Accepts | Status and boundary |
|---|---|---|
| Poisson | `coords` (native kernel, range fixed); optional `method = :REML` | **Tested**; agrees with drmTMB 0.8.1 on the wave-10 cell: log-likelihood to 2e-9, fixed effects within 1e-5 R standard errors, log SD to 2e-7 (`test/test_spatial_parity_wave10.jl`). Before wave 10 this route estimated the range, which gave a log-likelihood 1.23 higher and a sixth parameter; with `sd(site, spatial) ~ z` the SD fit also agrees with drmTMB 0.8.1 (`test/test_struct_sd_counts.jl`) |
| Gamma | `coords` (native kernel, 1-D vector allowed) or a supplied `K`, not both; with or without `sd(site, spatial) ~ z` | **Tested**; a `coords` fit equals the same fit with the native kernel passed as `K` (log-likelihoods agree to 1e-12 on one simulated dataset) |
| NegBinomial2 | a supplied `K` on `spatial(1 \| site)`; `coords` (native kernel) on `spatial(1 \| site)`, with or without `sd(site, spatial) ~ z`, or with it on a slope-only `spatial(0 + x \| site)` term | **Tested**; the intercept SD fit agrees with drmTMB 0.8.1. A bare `spatial(1 \| site)` with `coords` and no SD formula uses the same fixed-range kernel and agrees with drmTMB 0.8.1 (log-likelihood to 4e-10, fixed effects within 1e-9 R standard errors, log SD to 5e-7; `test/test_nb2_spatial_intercept_coords.jl`); a supplied `K` together with an `sd()` formula is refused, and that message calls the route a slope route even for `spatial(1 \| site)` |
| Beta | a supplied `K` on `spatial(1 \| site)` (no SD formula); `coords` (native kernel) on a bare `spatial(1 \| site)` or `spatial(1 + x \| site)` (completed with constant coefficient SDs, as drmTMB 0.8.1 fits them) or with `sd(site, spatial) ~ z` or the independent `spatial(1 + x \| site)` block with one `sd(site, spatial, coef(·))` formula per coefficient | **Tested**; `K` is refused when an SD formula is present, and `sigma ~ 1` is required |
| Binomial | `coords` with an `sd(site, spatial)` formula, or a bare `spatial(1 \| site)` (completed to `sd(site, spatial) ~ 1`, as drmTMB 0.8.1 fits it; drmTMB flags that fit as not converged on the gap-map data) | **Tested**; the kernel is drmTMB's fixed median-distance kernel (earlier versions used the mean pairwise distance); logLik, fixed effects and SD pinned to drmTMB 0.8.1 (`test/test_spatial_median_range.jl`) |
| LogNormal, Tweedie | not accepted | `spatial` is refused by name |

### Structured and positive-family SD cells added after the wave-10 gap map

Each row was compared with drmTMB 0.8.1 on the committed 400-row gap-map datasets
(`test/test_struct_sd_counts.jl`; log-likelihood to 1e-4, every coefficient to 1e-3 and 0.02 R-SE, SEs to 1%).

| Cell | Route | Status and boundary |
|---|---|---|
| NegBinomial2 `phylo(1 \| g)` with `sd(g, phylogenetic) ~ z` | tip correlation of an ultrametric `tree`, dense Laplace; `sigma ~ 1` required | **Tested** |
| Gamma `(1 \| g) + (0 + x \| g)` with one `sd(g, coef(.)) ~ z` formula | the other coefficient keeps a constant SD (the default `~ 1`); the two-field engine | **Tested** for Gamma only; Poisson and NB2 pairs are not covered here |
| LogNormal `(1 \| g) + (1 \| h)` with `sd(g)` and `sd(h)` | log y is Gaussian: the Gaussian route plus the Jacobian | **Tested**; the labelled `(1 + x \| g)` pair with two coefficient SDs is reached the same way but is not checked against drmTMB (no committed R reference cell and no test covers it) |
| Student `(1 \| g) + (1 \| h)` with `sd(g)` and `sd(h)` | crossed sparse Laplace with a log-SD regression per factor; `sigma ~ 1`, `nu ~ 1` required | **Tested** |
| Binomial `relmat(1 + x \| g)` with coefficient SDs | refused | R does not converge on these cells (`is_converged()` is FALSE, an SD at -10.7), so they stay refused |

NegBinomial2 `spatial(1 + x \| p \| site)` (the labelled, correlated intercept-and-slope block) with an `sd(site, spatial, coef(·)) ~ z` formula per coefficient has no drmTMB 0.8.1 counterpart (drmTMB refuses the labelled form). The fit starts from the default point and from four tilts of both SD blocks and keeps the best optimum, because the likelihood has a second interior mode that differs by the sign of the z coefficient of the intercept SD. The independent form `spatial(1 + x \| site)` is not restarted: it agrees with drmTMB, whose default start stops at the same value.

### Non-Gaussian phylogenetic random intercept on the mean (sparse Laplace)

A `phylo(1|species)` intercept on the mean for non-Gaussian families uses the
verified sparse augmented-state Laplace engine.

| Family | Status |
|---|---|
| Poisson | **Tested** |
| NegBinomial2 | **Tested** |
| Gamma | **Tested** |
| Binomial | **Tested** |
| Beta | **Tested**; its gradient tolerance is deliberately looser than 1e-6 |
| BetaBinomial | **Tested**; constant `sigma` only |
| CumulativeLogit (ordinal) | **Tested**; intercept-only |

## Location–scale with a phylogenetic random effect on the scale (q=2 route)

A shared random effect on **both** the mean and log-dispersion axes uses a q=2
augmented Laplace calculation with an exact derivative of its Laplace
objective. The full fit, gradient, Wald summaries, and profile-likelihood
intervals have regular package-test coverage.

| Capability | Status |
|---|---|
| Coupled mean and log-dispersion axes for NB2 and Gamma | **Tested** through the public `drm()` interface |
| Beta and Beta-binomial kernels | Not available through the public coupled location–scale interface |
| Poisson and lognormal leaves | **Implemented, untested**; do not rely on them for fitted location–scale models |

!!! note
    For **non-Gaussian** responses, coupled location–scale random effects are
    currently available only for NB2 and Gamma. Other non-Gaussian families can
    place structured or ordinary random effects on the mean axis, not the scale
    axis.

    **Gaussian has a separate, tested scale-phylogeny route.** Write
    `bf(y ~ … + phylo(1|sp), sigma ~ phylo(1|sp))` for the default separate
    mean- and scale-phylogeny effects. A scale-only phylogeny is also supported.
    `phylo_coupled = true` opts into a free mean–scale phylogenetic correlation;
    the plain two-`phylo` syntax does not do this. Retrieve the two standard
    deviations with `gaussian_locscale_phylo_sds(fit)`; a coupled fit records the
    correlation in `fit.scales[:lambda_cor]`. On the scale-only and separate
    blocks, `profile_ci = true` adds profile intervals for the standard
    deviations; the coupled block computes none.

    This Gaussian route requires a common grouping factor and one phylogenetic
    structured component; it cannot be combined with additional random effects or
    `meta_V`. `method = :REML` is available for the scale-only, separate and
    coupled blocks, and is refused for the iid `sigma ~ (1|g)` route. On these
    three blocks REML is one joint Laplace approximation over the phylogenetic
    effects and **both** the `mu` and `sigma` fixed effects, the restricted
    likelihood native drmTMB (`REML = TRUE`) maximises for this model, and the
    scale-only and coupled blocks are tested against drmTMB's REML
    log-likelihood, degrees of freedom and estimates. Under REML the reported
    `mu`/`sigma` coefficients are the joint mode at the REML variance estimates.
    As in drmTMB, the coupled block's mean–scale phylogenetic correlation is
    bounded at |cor| ≤ 0.999999. When the data put the two phylogenetic effects
    on one axis, the ML and REML estimates sit on that bound and are reported without a
    Wald covariance. Under REML, `profile_ci = true` on the scale-only and separate
    blocks profiles this restricted likelihood. Earlier versions profiled the ML
    likelihood from the REML estimate, which gave neither an ML nor a REML
    interval. A REML fit whose phylogenetic standard deviation is estimated at
    zero is reported as converged, with no Wald covariance. On the scale-only
    and separate blocks, `profile_ci = true` gives its `[0, upper]` interval.
    The coupled block computes no profile interval, under ML or REML, and
    currently ignores `profile_ci = true`. For other Gaussian formulas, passing
    `profile_ci = true` is refused unless the `sigma` formula contains
    `phylo(1 | g)`; to profile a fitted model outside these routes, use
    `confint(fit, method = :profile)` after fitting. A non-Gaussian scale-axis-only
    intercept is not part of the public formula grammar.

## Coevolution: q=4 phylogenetic bivariate location–scale model (PLSM)

The selling-point model: a shared phylogenetic random effect on all four axes
`(μ1, μ2, log σ1, log σ2)` with a 4×4 between-species covariance `Σ_a`, plus a
residual correlation ρ12. The sparse-Laplace fit, exact sparse gradient, and
public formula route are **tested**.

| Capability | Status |
|---|---|
| `bf(mu1=…, mu2=…, sigma1=…, sigma2=…, rho12=…)` with phylogeny | **Tested**; recovers fixed effects and `Σ_a` |
| `relmat`, `animal`, and fixed-range `spatial` structured providers | **Tested**; spatial range is fixed (default: median positive pairwise distance with a 1e-6 ridge, drmTMB's native kernel; `spatial_range` overrides it) |
| `vc(fit)`, `ranef(fit)`, and `coevolution_cor` summaries | **Tested**; `fit.ranef.Sigma_a` is ordered `mu1, mu2, sigma1, sigma2` |
| Fixed-effect covariance and Wald standard errors (`q4_vcov=true`) | **Tested** |
| `q4_f_reltol` (default `1e-12`) | The relative objective change at which the q=4 ML optimiser stops; the gradient tolerance is `q4_g_tol` (default `1e-5` for ML, `1e-4` for REML). Many ML fits on these defaults end within 0.001 standard errors of the optimum, which `convergence_status` needs; some stop short and read `:not_converged`, and `convergence_info` shows by how much. With few species or few rows per species the optimum often has a singular `Σ_a`, and the status says so. REML q=4 ignores it. `drm_bridge` accepts the option, but drmTMB does not send it yet, so fits from R use the default; from R, `drm_control(optimizer = list(g_tol = ))` sets `q4_g_tol`. |
| Bootstrap intervals for coevolution correlations | **Tested for tree-based phylogeny**; non-tree structured providers return point summaries only |

## Structured q=2 bivariate Gaussian (mu1/mu2 only)

This is a complete-response exact-Gaussian model with matching
structured random intercepts on `mu1` and `mu2`. ML is the default; the public
route also accepts opt-in `method = :REML`. It requires the same fixed-effect
design on both mean formulas and intercept-only `sigma1`, `sigma2`, and `rho12`
formulas. Current support covers point estimates, standard errors and exported
summaries. It does not establish calibrated intervals, non-Gaussian q2 support, or a
full R bridge workflow.

| Capability | Status |
|---|---|
| `phylo(1\|species)` on `mu1` and `mu2`, with residual `rho12` | **Tested** through `drm()` and direct export |
| `relmat(1\|id)` and `animal(1\|id)` on `mu1` and `mu2`, using known `K` / `A` | **Tested** |
| `spatial(1\|site)` on `mu1` and `mu2`, using `coords` | **Tested**; the range is fixed, never estimated: `spatial_range` if given, else drmTMB's native kernel (median positive pairwise distance, 1e-6 ridge). An explicit `spatial_range` uses a 1e-8 ridge. The range in force is `fit.ranef.spatial_range` |
| Standard errors with `method = :REML` | **Tested** against drmTMB 0.9.0 on 12 datasets (mean, `sigma` and `rho12` coefficients, relative gap under 1e-4) and against the inverse Hessian of a dense restricted likelihood (`test/test_aireml.jl`). They come from the restricted likelihood; earlier versions used the ML curvature at the REML estimates. Interval coverage has not been simulated |

## Bivariate and paired responses (residual correlation)

The Gaussian, lognormal and Student-t routes here fit two responses jointly with a
residual/scatter `rho12`; `associate_pairs` instead couples two *already-fitted*
univariate models in a second stage. Only the lognormal route reaches the
structured (`phylo`/`relmat`/`animal`/`spatial`) engines of the two sections
above, and it does so by delegation rather than by a second engine.

| Capability | Status |
|---|---|
| Bivariate Gaussian with residual `rho12` (`cbind` / `mu1`,`mu2`) | **Tested** |
| Bivariate Gaussian with `(1 \| p \| g)` on both means (ML, REML), with `weights` and `miss_control(response = "include")` | **Tested** against drmTMB 0.8.1; REML with kept missing responses, which drmTMB refuses, against `nlme::lme` and a dense calculation |
| Bivariate Gaussian with `(1 \| p \| g)` on both `sigma1` and `sigma2` | **Tested** against drmTMB 0.8.1 (Laplace, ML only). Not with a pair on the means, `weights` or kept missing responses. The best of three starts, not a global search |
| `rho12(fit)` accessor | **Tested** |
| Bivariate **lognormal** (`drm(bf(…), LogNormal())`, drmTMB's `biv_lognormal()`) | **Tested.** Both responses must be strictly positive and are modeled as bivariate normal on `log(Y)`: `mu1`/`mu2` are log-scale means and `rho12` is a log-residual correlation, not the raw-scale Pearson correlation. Structured `phylo` and `relmat` routes are tested; `animal` and `spatial` are implemented but untested on this route. `method = :REML` is refused for all bivariate LogNormal models. |
| Bivariate **Student-t** (`drm(bf(…, nu = …), Student())`, drmTMB's `biv_student()`) | **Tested.** `sigma1`/`sigma2` are scale parameters, not marginal SDs; `rho12` is a scatter correlation; and `nu = 2 + exp(η)`, so `nu > 2`. One `nu` is shared by the two responses (it may vary by row via `nu ~ x`); zero `rho12` does not imply independence at finite `nu`. This is a residual-only model: `phylo`, `relmat`, `animal`, `spatial`, and `method = :REML` are deliberately refused. |
| **Staged pair association** — `associate_pairs` / `latent_normal` / `association` / `PairAssociation` / `integration_diagnostics` (drmTMB's `associate_pairs()`) | **Tested.** This is a two-stage, frozen-margin estimator, not a joint model. It supports `gaussian_bernoulli`, `gaussian_nbinom2`, `bernoulli_bernoulli`, `bernoulli_nbinom2`, and `nbinom2_nbinom2`; integration diagnostics are available where numerical integration is used. Its uncertainty ignores margin-estimation error, and it offers no simultaneous association bands or profile intervals. The kernel must be explicit; only `association ~ 1` is supported; `marginal = :AGHQ`, non-converged margins, non-Bernoulli binomial margins, and other pair classes are refused. |
| Cross-family bivariate (different families on `y1` vs `y2`) | **Experimental.** `drm(bf(...), (Gaussian(), Poisson()); data = …)` uses a latent-scale scalar correlation in `fit.rho_latent`. It has narrow documented evidence and no interval-coverage claim. `rho12 ~ x` is refused: this route fits a scalar latent correlation, not an observation-specific residual correlation. See [Cross-family methods](model-guides/cross-family-methods.md). |

## Meta-analysis

| Capability | Status |
|---|---|
| `gaussian()` + `meta_V(v)` with **known diagonal** sampling variances; τ on the σ intercept | **Tested** |
| `meta_V(v)` plus random intercepts on the mean: `(1 \| study)`, `phylo(1 \| sp)`, `relmat(1 \| id)`, `animal(1 \| id)`, and sums of these with distinct grouping columns; `sigma ~ x` allowed | **Tested** (ML). Fits the same model as drmTMB `engine = "tmb"`: on seven comparison fits the log-likelihoods agree within 3e-10 and the estimates within 3e-9 (relative). A phylo SD is on the raw branch-length scale (× √height = drmTMB's). Which scale a phylo SD is reported on depends on the route: Gaussian `phylo` on the mean reports the correlation scale for every `sigma` formula on an ultrametric tree ([DRModels.jl#979](https://github.com/itchyshin/DRModels.jl/issues/979)), but this `meta_V` route reports the raw scale. REML: `meta_V` alone or with ordinary `(1 \| g)` intercepts and a constant `sigma` (pinned to drmTMB 0.8.1, `test/test_meta_v_reml.jl`); REML with a `sigma` predictor or a phylo/relmat/animal term is refused. Not available: random slopes, `spatial()`, a `sigma` random effect, `sd(g) ~ …`, two fields on one grouping column, missing responses; bootstrap with more than one field refuses. |
| Bivariate known sampling covariance (`meta_vcov_bivariate`) | **Tested** |
| Dense known sampling covariance `V = V` on the **univariate** Gaussian route (drmTMB's `meta_V(V = V)`) | **Not available**, by design (#974). `drm(f, Gaussian(); V = V)` throws an `ArgumentError`. Use the bivariate `meta_vcov_bivariate` route (wide `mu1`/`mu2` form), or `meta_V(vi)` for known diagonal sampling variances. |
| R’s deprecated `meta_known_V` alias | **Not available** in Julia; use `meta_V` for known diagonal sampling variances. |

## Inference

| Method | Status |
|---|---|
| Wald SEs + CIs (observed information) | **Tested** |
| Profile-likelihood CIs (`profile_result`, `confint(:profile)`) | **Tested** |
| Parametric bootstrap (`bootstrap_ci`/`_summary`/`_result`, serial + threaded) | **Tested** |
| REML for fixed-effect Gaussian location–scale and Gaussian mean `(1 \| g)`, slope-only `(0 + x \| g)`, one correlated intercept/slope `(1 + x \| g)`, several independent scalar terms (including crossed `(1 \| g) + (1 \| g2)`), `relmat(1 \| g)` / `animal(1 \| g)` and `phylo(1 + x \| g)` (constant `sigma`) | **Tested**; the new routes agree with drmTMB 0.8.1 `REML = TRUE` on three simulated datasets per route (logLik to 1e-4); the correlated-slope cell is a single restricted route |
| One objective for every exact Gaussian REML fit: `gradient`, `hessian`, `vcov`, `convergence_status`, `objective_at` and profile intervals all use the restricted likelihood | **Tested** on 14 model types against an independent dense calculation, and against drmTMB 0.9.0 profile intervals on one dataset with one and with two responses (`test/test_reml_objective_all.jl`). Earlier versions profiled the ML likelihood from the REML estimate. Not covered: q = 4 fits and phylogenetic effects on `sigma`, which use a Laplace approximation |
| Standard errors of a REML fit on the fixed-effect Gaussian location–scale route | **Tested** against drmTMB 0.8.1 (relative gap under 1e-4 on four datasets). The location block is the GLS covariance plus a term for the uncertainty in the `sigma` coefficients, as drmTMB reports it, and `vcov` has the matching location–`sigma` cross block. With `sigma ~ 1` the extra term is zero. Earlier versions reported the GLS covariance alone, 0.5 to 0.8 percent too small when `sigma` had a regression. |
| Standard errors of a REML fit of a Gaussian mean with `phylo(1 \| species)` and `sigma ~ 1` | **Tested** against drmTMB 0.9.0 on five datasets and against the inverse Hessian of the full restricted objective (`test/test_1091_reml_joint_mean_se.jl`). The mean block is the GLS covariance plus a term for the uncertainty in the two variance parameters, as drmTMB reports it, and `vcov` has the matching cross block. Mean-coefficient standard errors agree with drmTMB within 2e-6 relative on four simulated datasets and within 2e-5 on `ape::carnivora`. Earlier versions reported the GLS covariance alone, which is too small. Among these five test data sets the largest difference from drmTMB was 11 percent (`ape::carnivora` slope); it can be larger on other data, for example when the phylogenetic SD is poorly identified. |
| REML for a Gaussian correlated block of 2 to 4 coefficients `(1 + x1 + x2 [+ x3] \| g)` (labelled or not) alone or beside crossed intercepts `+ (1 \| g2)`, and for `relmat` / `animal` / `spatial(1 \| g)` with `sd(g, <level>) ~ 1` or `~ z`, and the bare unlabelled `relmat` / `animal` / `spatial(1 + x \| g)` (constant `sigma`, no `sd()` formula on the blocks) | **Tested** for the ordinary, crossed and `sd(g, <level>)` shapes: agrees with drmTMB 0.8.1 `REML = TRUE` on three simulated datasets per shape (logLik to 1e-4), except ordinary q = 4 seed 22, where neither R nor Julia converges and the cell rests on two datasets. The labelled forms have an R comparison on one shape only (ordinary q = 3). The bare structured q = 2 cells have no R reference: they are completed to the explicit `sd() ~ 1` form and tested only for equality with it |
| `reml_loglik` / `ml_loglik` / `estimation_method` accessors | **Tested** |
| Epsilon-method bias correction (`bias_correct`) | **Tested** |
| **χ̄² (chi-bar-square) boundary inference** (Self–Liang / Stram–Lee mixture) | **Tested** |
| REML on q=4 Laplace and Location–Scale–Scale models | **Tested** |

!!! warning "Percentile bootstrap intervals for `sigma` terms in mixed models"
    `bootstrap_ci` returns plain percentile intervals, and for a `sigma` coefficient in a mixed model (a model with random effects) they are too narrow. In a simulated Gaussian location-scale model with a mean random intercept (95% intervals, `B = 199`, four cells of groups and random-intercept SD), the percentile interval for the `sigma` intercept covered 83 to 90% of the time, one-sidedly, while profile intervals for the same target covered 92 to 94% (#1119). The intervals are kept as they are and `bootstrap_ci` now warns when it returns them. For `sigma` terms in a mixed model, prefer `confint(fit, method = :profile)`.

!!! warning "REML scope"
    `method=:REML` is opt-in. **ML is the default** (REML likelihoods are not
    comparable across fixed-effect structures). Supported models are: the fixed-effect
    Gaussian location–scale model; a single Gaussian mean intercept `(1 | g)`; one
    correlated Gaussian mean intercept/slope `(1 + x | g)` with no `sigma` random
    effect, structured term, `meta_V()`, crossed term, or additional random-effect
    term; and, with a constant `sigma` and no `sigma` random effect or `meta_V()`:
    slope-only `(0 + x | g)`, several independent scalar terms
    (`(1 | g) + (0 + x | g)`, crossed `(1 | g) + (1 | g2)`; at most 200 random-effect
    columns in total), one `relmat(1 | g)` or `animal(1 | g)`, and `phylo(1 + x | g)`
    with two SDs (exact restricted likelihood; agrees with drmTMB 0.8.1 `REML = TRUE`
    to 1e-4 on three simulated datasets per route); Location–Scale–Scale models (`sd(g) ~ z`, `sd(species, phylogenetic) ~ z`,
    and multi-component LSS); the bivariate q=4 location–scale engine; and the
    Gaussian `phylo(1 | g)`-on-`sigma` location–scale blocks (scale-only, separate,
    coupled), where both the `mu` and `sigma` fixed effects are integrated out with
    the phylogenetic effects. The structured intercept-and-slope SD blocks on the
    mean (`KIND(1 + x | g)` with one `sd(g, KIND, coef(·))` formula per coefficient:
    `phylo` labelled or not, unlabelled `animal` / `relmat` / `spatial` with
    `sigma ~ 1`) and the structured `sigma` intercept with an SD formula
    (`sigma ~ 1 + KIND(1 | g)`, `sd(g, KIND, sigma) ~ z`, fixed-effect mean; `beta_mu`
    and `beta_sigma` are integrated out in one joint Laplace approximation) also
    admit REML, as native drmTMB does. Also under REML (constant `sigma`, no `sd()`
    formula): one correlated block of 3 or 4 coefficients `(1 + x + z [+ w] | g)`, a
    correlated block of 2 to 4 coefficients beside random intercepts on other
    groupings `(1 + x | g) + (1 | h)` (labelled or not), a structured intercept
    `relmat` / `animal` / `spatial(1 | g)` with its own `sd(g, <level>) ~ …`, and the
    bare unlabelled `relmat` / `animal` / `spatial(1 + x | g)` (completed to
    `sd(·, coef(·)) ~ 1` for both coefficients, as under ML). Labelled `animal` / `relmat` / `spatial`
    q2 blocks and heteroscedastic `sigma` with those providers still refuse REML. Ordinary `sd()` q2/q3/q4 routes stay ML only
    (native refuses REML there too), as do the Gaussian shapes that fit by ML in
    wave 9 (an unstructured q3/q4 block with `sd()` formulas, a labelled q3/q4 block, a correlated block
    with `sd()` formulas beside random intercepts, and independent intercept and slope terms with `sd()`
    formulas) and their wave-10 extensions (a block beside slope terms, two blocks,
    a mean `sd(g)` formula with a `sigma` intercept): each refuses `method = :REML` with a
    message that says REML is not implemented. A single labelled q2 block
    `(1 + x | p | g)` is the ordinary correlated block once the label is removed, so
    it fits under REML like `(1 + x | g)`; no R comparison was run for that shape.
    Still refused under REML on the Gaussian mean routes: a correlated `(1 + x | g)` block beside a random slope term or on the same
    grouping as another term,
    ordinary σ-RE (including ordinary `sd(g, sigma)`, which native drmTMB admits
    under REML), a `sigma` predictor with a multi-term mean, `meta_V()` beside a `sigma` predictor, a random slope or a
    `phylo`/`relmat`/`animal` term (`meta_V()` alone or with ordinary `(1 | g)` intercepts and a constant `sigma` fits
    under REML), missing responses on the new routes, and other random-slope structures. Separate
    opt-in Poisson Cox–Reid routes are described under [`Poisson`](@ref); their
    recovery evidence is limited and does not establish general non-Gaussian
    REML support. This is not AI-REML. The retained
    correlated-slope comparison covers one Gaussian `sleepstudy` point fit against
    lme4 and drmTMB; it does not establish route-wide recovery or interval coverage.

    **Normalisation convention:** every REML route in DRModels.jl reports a
    **normalised** restricted log-likelihood, including the `(n_β/2)·log(2π)`
    constant, so `reml_loglik` is directly comparable to lme4's, glmmTMB's,
    TMB's and drmTMB's `logLik()`. (The bivariate q=2/q=4 Laplace routes once
    omitted that constant; this has been corrected.) Two quantities are in use.
    Most routes report the Patterson–Thompson restricted log-likelihood. The
    Gaussian `phylo(1 | g)`-on-`sigma` location–scale blocks instead report
    TMB's **joint-Laplace** restricted log-likelihood: one Laplace
    approximation over the phylogenetic effects and both sets of fixed effects,
    with flat priors on the fixed effects. That is the quantity drmTMB's
    `REML = TRUE` maximises for this model. It is not the Patterson–Thompson
    quantity, because `beta_sigma` enters the likelihood non-linearly, so the
    fixed effects cannot be integrated out exactly. On the scale-only and
    separate blocks, `profile_ci = true` profiles the same restricted
    likelihood. The other variance parameters are re-optimised, and the fixed
    effects are integrated out rather than profiled. The coupled block
    (`phylo_coupled = true`) computes no profile interval.

## Model comparison & accessors

| Capability | Status |
|---|---|
| `lrtest`, `anova`, `aicc`, `update` | **Tested** |
| `weights(fit)` and `drm(...; weights = w)` | **Tested** on the fixed-effect ML routes of the univariate families (integer weights reproduce row duplication on all 16 routes, `test/test_lane_n3_drmcontrol.jl`); `weights(fit)` is `nothing` when none were given. Also **Tested** against drmTMB 0.8.1 (`test/test_weights_re_parity.jl`): Gaussian with one `(1 | g)` (ML and REML), Poisson with one `(1 | g)` (default marginal and `marginal = :Laplace`), Poisson with `zi` and one `(1 | g)` (`test/test_2169_zip_re_weights.jl`), Gaussian `meta_V(v)` (ML, and `method = :REML` in `test/test_meta_v_reml_weights.jl`, where the weights enter the REML restriction as `w/(v + sigma^2)`), the residual bivariate Gaussian (ML), and the bivariate Gaussian with `(1 \| p \| g)` on both means (ML and REML, `test/test_biv_re_weights.jl`). `meta_V(v)` with a random effect and `weights` refuses by name. Every other random-effect, structured, `sd()`, REML or `control` shape refuses `weights =` by name (#931 tracks the rollout) |
| `drm(...; control = DRMControl(maxit, start, multi_start, se, optimizer))`, `gradient(fit)`, `hessian(fit)`, `control_info(fit)` | **Tested**: `se = false` on every route; `maxit` / `start` / `multi_start` on fixed-effect univariate ML routes; `maxit` / `start` / `multi_start` also on one mean random intercept `(1 | g)` with no other random term for Gaussian (ML, REML), Poisson (ML), NegBinomial2, Gamma, Beta, LogNormal, Student and Binomial on the default route, where the first start is the default fit; direct `optimizer = :lbfgs` / `:bfgs` on the fixed-effect routes and Gaussian ML with one mean random intercept. Other random, structured and bivariate routes refuse `maxit` / `start` / `multi_start` by name before fitting (#1219; drmTMB accepts them on mixed models); fit-based profile/bootstrap entrypoints refuse explicitly selected fits before refitting. |
| `aic` / `bic` / `dof` / `nobs` / `deviance` / `dof_residual` | **Tested** |
| `coef` / `vcov` / `confint` / `stderror` / `coeftable` | **Tested** |
| `fixef` / `re_sd` / `vc` / `ranef` / `sigma` / `corpairs` | **Tested** |
| `family` accessor | **Tested** |
| `heritability` / `repeatability` / `icc` with delta + profile CIs | **Tested** |
| Drop-in parity accessors (StatsAPI surface) | **Tested** |

## Prediction, post-fit, residuals, simulation

| Capability | Status |
|---|---|
| `fitted` / `residuals` / response-scale `predict` | **Tested** |
| `predict_parameters` / `marginal_parameters` / `prediction_grid` / delta-method prediction SEs | **Tested** |
| `simulate` / `check_drm` / Dunn–Smyth quantile residuals | **Tested** |
| `residuals(fit; type = :pearson)` | **Tested** against drmTMB (1e-6) for fixed-effect fits of every family drmTMB defines it for: Gaussian, Student, SkewNormal, LogNormal, Gamma, Tweedie, Beta, ZeroOneBeta, Binomial, BetaBinomial, CumulativeLogit, Poisson, NegBinomial2 and TruncatedNegBinomial2, with `zi` and `hu` parts. It is `(y - E[Y]) / sqrt(Var[Y])` except where drmTMB uses another scale: log scale for `LogNormal()`, proportion scale for `Binomial()` and `BetaBinomial()`, the t scale for `Student()`, the category number for `CumulativeLogit()`. A diagonal `meta_V` without a random effect is supported; one entry per kept row, as for `:response` and `:quantile` and as in drmTMB (rows dropped for a missing response are not returned). `TruncatedPoisson()`, bivariate fits, random effects and structured or temporal terms are refused by name; drmTMB does return Pearson residuals for its random-effect and bivariate Gaussian fits, and for a univariate Gaussian fit with a dense known sampling covariance, a model that `drm` does not fit (`test/test_pearson_residuals.jl`) |
| Visualization data (`profile_curve` / `parameter_surface` / `corpairs_data`) | **Tested** |
| Drawing (`drm_figure` / thin `plot_*`; Confidence Eye on `:profile`) | Optional with Makie and AlgebraOfGraphics; package checks cover the no-Makie fallback, not rendered figures |

## R → Julia bridge (engine = "julia")

The optional R bridge for `drmTMB(..., engine = "julia")` converts formulas and
data into a form that Julia can fit, then converts the result back to R.

| Capability | Status |
|---|---|
| `drm_bridge` (string/dict/named-tuple formula → fit → flattened `Dict`); univariate, bivariate, phylo-mean, and narrow q2 structured Gaussian examples | **Tested** for the listed model configurations |
| q2/q4 direct-export helpers (`q2_point_export`, `q4_point_export`) | **Tested** for point summaries only; broader bridge behaviour and interval calibration have not been established |
| `drm_bridge_inference` (profile + bootstrap) | **Tested** for the named Gaussian cases in Current evidence boundaries below; these tests do not establish general bridge interval coverage. |
| Newick tree string parsing + small LRU cache | **Tested** |
| Full R-side glue / `engine="julia"` round-trip in drmTMB | (R repo) **Not available here**: the Julia primitive is tested; the R package glue lives in the drmTMB repository |

## Marginal method selection (VA/ELBO)

| Capability | Status |
|---|---|
| `marginal=:LA`, the default integrator: per-group adaptive GHQ on an ordinary `(1\|g)` on a non-Gaussian mean other than ZeroOneBeta (5 nodes per group; 21 for Tweedie, 41 for CumulativeLogit; a single node for LogNormal, where it is exact) and on non-Gaussian `(1 + x\|g)` (5 nodes per axis, #834); a fixed 32-node grid (GHQ-32) on Gaussian `sigma ~ (1\|g)` and ZeroOneBeta `(1\|g)`; Laplace on most other random-effect structures | **Tested** |
| `marginal=:VA` Poisson `(1\|g)` public path | **Experimental**; it uses an ELBO approximation, labels the fit `:VA`, and refuses mixed LA/VA AIC or likelihood-ratio comparisons |
| `marginal=:VA` Binomial / NB2 / Gamma / Beta `(1\|g)` | **Experimental**; scale families require `sigma ~ 1` |
| `marginal=:Laplace` Poisson / Binomial / NB2 / Gamma / Beta `(1\|g)` on the mean | **Tested**; the TMB-convention Laplace approximation (the default `:LA` on this cell is per-group adaptive Gauss–Hermite quadrature, 5 nodes per group). Same log-likelihood as native drmTMB to ≤ 4e-10 on ten test datasets. Scale families take `sigma ~ 1` or fixed-effect `sigma` covariates (see below); ML only. Crossed terms, random effects on `sigma` and REML are refused here (a `zi` or `hu` part with `(1\|g)` has its own Laplace route, see the count-modifier paragraph above); the slope, `sd()` and correlated-block shapes are in the next two rows. `lrtest` against the fixed-effects model works; against a `:LA` random-effect fit it is refused. The failures at a small family `sigma` (0.003 to 0.012) that made `:Laplace` the safer choice were measured under the fixed 32-node grid used before version 0.7.2 and have not been re-run against the adaptive default; with a family `sigma` that small, compare the two fits. Otherwise `:Laplace` is for parity with drmTMB, not a better default. With covariates in `sigma` (NB2, Gamma, Beta, ZeroOneBeta), `marginal = :Laplace` now fits one `(1\|g)` on the mean with fixed-effect `sigma ~ x1` (computed as the default adaptive quadrature at one node) and matches drmTMB 0.8.1 on one simulated data set per family (`test/test_sigma_formula_laplace_parity.jl`); the default `:LA` log-likelihood there is **not comparable** with drmTMB's Laplace log-likelihood (differences of 0.04 to 1.25 units on three real data sets, [DRModels.jl#943](https://github.com/itchyshin/DRModels.jl/issues/943)), so pass `marginal = :Laplace` to compare log-likelihoods. A random effect on `sigma`, offsets with a `sigma` formula, and `sd()` formulas stay refused here |
| `marginal=:Laplace` Student `(1\|g)` on the mean | **Tested**; the TMB-convention Laplace approximation drmTMB uses (the default `:LA` on this cell is per-group adaptive Gauss–Hermite quadrature, 5 nodes per group). `sigma` and `nu` may carry fixed-effect formulas; ML only. A fixed-effects-only model, a correlated block `(1 + x\|g)` and crossed terms (already fitted by Laplace by default) are refused; a single `(0 + x\|g)` slope and independent `(1\|g) + (0 + x\|g)` terms are accepted (the second is what the default fits already) |
| `marginal=:Laplace` Binomial with `link = :probit` or `:cloglog`, one `(1\|g)` or one correlated block `(1 + x \| g)` on the mean | **Tested**; the Laplace approximation drmTMB uses, computed as the default adaptive quadrature at one node (the default `:LA` on these cells uses more nodes and sits 0.008 to 0.03 above drmTMB's log-likelihood on the test data). On one simulated data set per cell (four cells, logit excluded) the log-likelihood, fixed effects and log SDs match drmTMB 0.8.1 (`test/test_binomial_nonlogit_laplace_parity.jl`). For the probit `(1 + x \| g)` cell the correlation is on its boundary in both engines and is not compared. `fitted()` is conditional (the stored random-effect modes are included, as drmTMB's `fitted()`); `fitted(fit; re = :zero)` is the population value. A random slope alone, offsets, `sd()` formulas, `marginal = :VA` and REML are still refused. Bootstrap refits keep `:Laplace` for `(1 \| g)`; `ranef` is refused by name, and for `(1 + x \| g)` so are `bootstrap_summary` / `bootstrap_result` / `bootstrap_ci` and `simulate` (no fresh random-effect draw) |
| `marginal=:Laplace` CumulativeLogit `(1\|g)` on the mean | **Tested**; the Laplace approximation drmTMB uses (the default `:LA` on this cell is per-group adaptive Gauss–Hermite quadrature with 41 nodes, which is the more accurate integral and sits 0.01 to 0.15 above drmTMB's log-likelihood on the test data). Same log-likelihood, thresholds, fixed effect, log SD, standard errors and population-level category probabilities as native drmTMB 0.8.1 on four simulated datasets (3, 4 and 5 categories; 8 to 40 groups; log-likelihood to 2e-12). One ordinary random intercept only; ML only. A random slope, a correlated block, crossed terms, `sd()` formulas, structured terms, an offset and a fixed-effects-only model are refused, as are `marginal = :VA` and `:AGHQ`. `fitted(fit)` is conditional, the expected score with the random-effect mode included, as drmTMB's `fitted()` (pinned to drmTMB 0.8.1 in `test/test_cumlogit_ordinary_laplace_parity.jl`); `fitted(fit; re = :zero)` is the population score. `lrtest` against a `:LA` fit is refused. Bootstrap refits use `:Laplace`. |
| `marginal=:Laplace` on the routes that default to quadrature: one `(1\|g)` or `(0 + x\|g)` with or without an `sd(g, coef(·)) ~ …` formula (Poisson, NegBinomial2, Binomial logit, Beta, Gamma, Student, Tweedie), independent terms with `sd()` formulas on Binomial, and one correlated block `(1 + x\|g)` (Poisson and NegBinomial2 with two coefficients; Binomial with two to four, with or without `sd()` formulas) | **Tested** against drmTMB 0.8.1 on the committed gap-map data (`test/test_laplace_parity.jl`). The default is unchanged and stays the more accurate integral: adaptive Gauss–Hermite quadrature is closer to the exact marginal likelihood, whereas the Laplace approximation is what drmTMB reports, so the two log-likelihoods differ by 0.03 to 0.5 units on these data (Laplace is lower than exact for most families and higher for Poisson and Gamma slopes and for Tweedie). Pass `marginal = :Laplace` when you want drmTMB's number, for example to compare fits across the two packages. Do not compare a `:Laplace` and a default fit with `lrtest` or AIC. The correlated-block Binomial route is the same group integral with one adaptive node. Everything else with `sd()` (structured terms, `sigma` targets) is refused with `:Laplace`. A Binomial independent-term fit with an `sd(z)` formula can stop on a flat ridge below drmTMB's value (drmTMB flags its own fit non-converged there); Julia reports `converged = false` |
| `marginal=:Laplace` Gaussian `sigma ~ 1 + (1\|g)` (random intercept on the scale axis, fixed-effect mean) | **Tested**; the Laplace approximation native drmTMB uses (the default `:LA` is GHQ-32 on this cell). Same log-likelihood, estimates and standard errors as drmTMB on the test datasets; ML only. See the scale-axis row above for accuracy and for the remaining interval-coverage limit for the random-effect SD |
| `method=:VA` on non-Gaussian `drm()` | **Rejected** — choose `marginal=:VA`; `method` is ML/REML |

## Absent / out-of-scope (explicit)

To avoid overclaiming, note these boundaries:

- **Missing data:** listwise predictor preprocessing is not FIML. Experimental
  joint missing-predictor routes (`mi()`, `JointDrmFit`, `JointTwoDrmFit`,
  `JointFiniteDrmFit`, `imputed`, and `miss_control`) are exported for evaluation,
  but their API and numerics may change and they are not covered by R-parity
  evidence. Gaussian observed-response masking and missing-response handling for
  Location–Scale–Scale `sd()` models are available. `drm` drops rows with a
  `missing` predictor, and rows with a missing response on the Gaussian `(1|g)`
  and `meta_V` routes and with a single `relmat`, `animal` or `spatial` term (or a `phylo` term with a `sigma` formula), with a warning that gives the count (R's `na.omit`, as
  drmTMB does; #1089). A bivariate fit (Gaussian, `LogNormal`, `Student`) drops a row
  when either response is missing, with a counted warning, as drmTMB's default
  `miss_control(response = "drop")` does; `missing = miss_control(response = "include")`
  keeps partly observed rows and fits their observed-response marginal likelihood
  (drmTMB implements `"include"` for the bivariate Gaussian only). General multiple imputation outside the joint-model
  routes and an `na.action` option to choose another behaviour are absent.
  See [Handling missing data](model-guides/missing-data.md) for what to do now.
- **VA/ELBO:** experimental random-intercept VA is limited to `(1|g)` for
  Poisson, Binomial, NB2, Gamma, and Beta (`sigma ~ 1` where applicable).
  Phylogenetic, crossed, correlated-slope, and zero-inflated/hurdle variants are
  not available.
- **Experimental prototypes:** experimental optimisation and diagnostic prototypes
  are not public analysis methods. The supported REML and `algorithm = :em`
  routes are listed in the Inference table.

## Current evidence boundaries

- Retained `drm_bridge_inference` tests cover the Gaussian phylogenetic SD
  block (`param=:resd`), a fixed-effect coefficient profile/bootstrap,
  bivariate q4 phylogenetic SD intervals, and the sigma-phylogenetic SD
  (`resd_sigma`) route. These are named test cases, not a claim that every
  bridge parameter or model has qualified intervals.
- Coupled q=2 location–scale fitting is public and tested for NB2 and Gamma.
  Beta and beta-binomial cannot currently be requested through `drm()` and
  `bf()` for this model. Poisson and LogNormal versions are implemented but have
  not yet been tested as complete analyses.

## Formula shapes that differ from R

These came out of the second R-Julia gap map (2026-11-09). Each row was run against drmTMB 0.8.1.

| R spelling | Julia | Status |
| --- | --- | --- |
| `(f \| g)`, `(1 + f \| g)`, `(0 + f \| g)` with a factor `f` | Refused with an `ArgumentError` (drmTMB refuses too). Use a numeric 0/1 column for one level. | **Tested** |
| `zi ~ 1 + (1 \| g)`, `hu ~ … + (1 \| g)` | Refused with an `ArgumentError` (drmTMB refuses too). Put the random effect on `mu`. | **Tested** for `zi`; the `hu` refusal was checked by hand for NegBinomial2 and TruncatedNegBinomial2, not by a test |
| `(1 + x \|\| g)` (double bar) | `@formula` cannot parse `\|\|`. Write `(1 \| g) + (0 + x \| g)`: same log-likelihood as drmTMB on the committed fixture. | **Tested** (spelling) |
| `poly(x, 2)` | `poly(x, d)` works inside `@formula` (exported by DRModels, so `using DRModels`; after `import DRModels` write `DRModels.poly`) and builds R's orthogonal basis. Main-term coefficient names (`poly(x1, 2)1`, `poly(x1, 2)2`) and the log-likelihood match drmTMB; interaction names use `&` (`poly(x1, 2)1 & z`), where R writes `:`. Each fit computes the basis from its own rows and stores it in the fit, and `predict(newdata)` uses the basis of that fit; a `bf(...)` object can be reused for another fit on other data and gives the same result as a fresh one. Only `poly(column, d)` with a literal integer degree is accepted: `raw = true`, `degree = 2` and `coefs = ...` are stopped by `@formula` itself with its own parser error, and several variables are refused. | **Tested** against drmTMB 0.8.1 for Gaussian, Poisson, Binomial, Gamma, Beta, NegBinomial2, LogNormal and Student |
| Ordinal response as labels (`"o1"`…`"o4"`) | `CumulativeLogit()` codes string or symbol labels 1..K in sorted label order; pass integer codes for another order. drmTMB refuses a character response and an unordered factor, so this is a Julia convenience, and the R reference uses an ordered factor with the same level order. | **Tested** |
| Rows with a missing grouping label | **Intended difference:** `drm` refuses grouping variables with missing labels (`ArgumentError`, #1112); drmTMB drops those rows silently. Remove the rows first with `drm_listwise(formula, data)` to match drmTMB. | **Tested** (`test/test_1124e_grouping_missing_labels.jl`) |
| `weights` with a missing response | Weights follow their rows; one weight per row of `data`. | **Tested** |
| Cross-family pair containing `LogNormal()` | Refused with the list of supported families. drmTMB refuses every mixed-response pair, including the supported ones, so there is no R comparison for this refusal. | **Tested** |

---

*“Tested” supports the listed use, not a package-wide performance or
interval-coverage claim. Always assess your fitted model and study design.*
