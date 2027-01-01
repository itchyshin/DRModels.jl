# Capability parity with drmTMB

DRModels.jl is the Julia twin of R's `drmTMB`, a from-scratch distributional-regression
engine (mean μ, scale **σ**, residual correlation **ρ12**) built around a sparse,
exact-gradient Laplace substrate. This page says where DRModels.jl stands against
`drmTMB`, and, separately, where the R↔Julia bridge (`engine = "julia"`)
stands against DRModels.jl's own direct-Julia engine. **ML is the default** (REML likelihoods aren't comparable
across fixed-effect structures); REML is opt-in.

Naming is kept stable across both packages: `sigma`, never `tau`, for scale;
`rho12` for bivariate residual correlation. Group-level (phylo/spatial/study)
covariance summaries are named structured-effect terms, not `rho12`.

Legend: ✅ available · 🔨 in progress · ⬜ planned · ⚡ DRModels.jl advantage.

## The route axis

A capability in `drmTMB`'s R↔Julia ledger can be true in up to **four
different senses**, and conflating them is the single easiest way to
overclaim parity:

| Column | What it answers |
|:-------|:-----------------|
| **Native R** (drmTMB/TMB) | Does the R package's own C++/TMB engine fit this model? |
| **Direct Julia** (DRModels.jl) | Does DRModels.jl's own engine fit this model, called directly from Julia? |
| **R bridge** (`engine = "julia"`) | Does calling `drmTMB(..., engine = "julia")` from R reach DRModels.jl and return a result? |
| **Inference evidence** | What evidence exists that the *numbers* agree (coefficients, SEs, logLik, and separately assessed interval coverage)? |

**"Covered" in the drmTMB ledger is a capability claim, never a coverage
claim.** A row can be `claim_status = covered` (implemented, tested,
documented, with point/SE/logLik parity evidence) while its interval-coverage
fence stays separate. The R bridge has its own admission status and restrictions;
strong direct-Julia evidence does not by itself qualify an R bridge route.

## Compared routes

The twelve selected capabilities below are sourced from `drmTMB`'s
`inst/extdata/julia-capabilities.tsv`. The **claim boundary** column carries
each row's evidence; several rows have no native R comparator at
all, so their evidence route is simulation recovery or same-target
native-vs-native agreement, not R-vs-Julia parity in the ordinary sense.

| Capability | Route (plain English) | Native R | Direct Julia | R bridge | Inference evidence |
|:-----------|:-----------------------|:--------:|:-------------:|:--------:|:---------------------|
| `base_gaussian_location_scale` | Gaussian location-scale, `bf(y~x, sigma~z)` | ✅ | ✅ | ✅ supported | ✅ coef/SE/logLik parity (2026-08-24/08-15) |
| `biv_gaussian_residual` | Bivariate Gaussian, residual `rho12` | ✅ | ✅ | ✅ supported | ✅ one-draw coef/SE/logLik parity, n=400 |
| `gaussian_phylo_mean` | Gaussian phylo random intercept on the mean | ✅ | ✅ | 🔨 | ✅ phylo-SD agreement + measured mean-block coverage; sigma-axis solver defect open |
| `gaussian_response_mask` | Missing Gaussian response, `response="include"` | ✅ | ✅ | ✅ supported | ✅ include==drop equality, cross-engine `\|Δlogℓik\| = 4e-10` |
| `biv_q4_phylo_reml` | q4 bivariate phylo location-scale, REML | ✅ | ✅ | 🔨 experimental | ✅ coef parity; measured coverage argues **against** promotion (off-diagonal phylocov under/over-covers) |
| `phylo_count_large_p` | Poisson/NB2 with large-p sparse phylo RE | ✅ | ✅ | 🔨 | ✅ SE parity to p=3000 (199–295×); p=10,000 is DRModels.jl-only, no native comparator attempted |
| `phylo_gamma_beta_binomial` | Gamma/Beta/Binomial with phylo RE | ✅ | ✅ | 🔨 | ✅ native-vs-native coef/SE/logLik parity, one fixture |
| `general_covariance_structured` | `relmat()` / relatedness K, Gaussian/Poisson/NB2/Gamma | ✅ | ✅ | 🔨 | ✅ SE parity to 1e-7–1e-6, one seed/family |
| `cross_family_latent` | Shared-latent mixed-family (e.g. Gaussian × Poisson) | ⬜ **no native comparator** | ✅ | 🔨 (via drmTMB's own xfam bridge, not DRModels.jl's `bridge.jl`) | ⚡ simulation recovery only; a parity claim is structurally impossible here |
| `engine_control_surface` | `drm_control(optimizer=list(g_tol=…, algorithm=…))` | `DRMControl(optimizer=:default/:lbfgs/:bfgs)` on qualified primary ML routes | ✅ | 🔨 | 🟡 Julia route-specific selector tested; R control-surface translation, profile/bootstrap forwarding and other routes remain open. No performance/interval claim. |
| `plain_binomial_nonphylo` | Fixed-effect binomial trials, no random effects | ✅ | ✅ | ✅ supported | ✅ logLik/coef `2.48e-13`, SE `1.27e-9` abs |
| `location_scale_scale` | Location-scale-scale, `sd(group)`/`sd(group, phylogenetic)` | ✅ | ✅ | 🔨 | ✅ exact agreement across the Mizuno M2–M6q ladder (Δlogℓik = 0.000000) |

!!! note "Known twin differences with no parity row"
    One DRModels.jl route has no drmTMB counterpart today, so it is not
    covered by the table above: structured/phylogenetic effects on
    `BetaBinomial()` (drmTMB refuses structured markers on `beta_binomial`;
    #740). `hu` on `Poisson()` is refused on both sides (#726). See
    [Families](families.md). This is documentation of current behaviour only.

For these twelve selected rows, the source ledger records four R bridge routes
as `supported` and eight as `experimental`. Ten have `claim_status = covered`;
`cross_family_latent` is `partial`, and `engine_control_surface` is
`experimental`. These statuses apply to each documented route and its limits,
not every model in a family. The ledger also contains other capabilities.
The R bridge remains Experimental as an overall interface; a `supported`
route entry does not make every bridge input stable or supported.
A mixed-family pair without a native R comparator cannot establish ordinary
R-versus-Julia parity through simulation recovery alone.

## Where DRModels.jl admits a model drmTMB refuses

- **`Beta()` and `Binomial()` with `relmat` / `K =` are not on this list.**
  drmTMB 0.8.1 fits a single `relmat` intercept on `beta_family()` and on `binomial()`
  (checked on a small simulated data set for this page), so they are comparison
  cells, not models only DRModels.jl admits. The Binomial `relmat` cells with two
  coefficients are listed below. `Beta` and `Binomial` with `phylo` are
  admitted by both and are covered by the phylo row above (#741, #742).

## Comparison cells that are not parity targets

Some cells of the drmTMB comparison grid cannot be closed by more code, because
drmTMB has no valid fit to compare with, or because DRModels.jl refuses on
purpose. These are recorded as follows.

- **Binomial `(1 | g)` and `(0 + x | g)` with `method = :REML` (2 cells): fenced.**
  drmTMB fits a joint-Laplace REML that its own code labels `diagnostic_only`.
  DRModels.jl is ML-only for Binomial by design and keeps its refusal. These
  cells have no valid target.
- **Binomial `spatial` with `sd(g) ~ z` at one and two coefficients (2 cells) and
  Binomial `relmat` with two coefficients (3 cells): no valid drmTMB target on
  the gap-map comparison data.** On those data, drmTMB's own fit stopped early or
  did not converge (a log SD near -10.7 on the `relmat` cells), so these cells
  have no target there. The Binomial `spatial(1 | g)` intercept with a constant
  SD is compared with drmTMB 0.8.1 on a separate dataset; see
  [Capabilities](capabilities.md).
- **Binomial `phylo` with a labelled two-coefficient block and `sd(g) ~ z` (1
  cell): drmTMB did not converge.** The log-likelihood and the estimates agree.
  The standard errors are not comparable on this boundary fit, and DRModels.jl's
  intercept SE is inflated by its Hessian step.
- **Missing grouping labels (2 cells): DRModels.jl is stricter by design.**
  drmTMB drops the affected rows without a message. Its documentation describes
  complete-case row dropping for responses and predictors, not for grouping
  variables, so DRModels.jl keeps its refusal instead of following it.
- **Models DRModels.jl fits and drmTMB refuses (24 cells of the second grid,
  checked 12 November 2026 against drmTMB 0.8.1): Julia-only, not parity cells.**
  Examples are mixed-response bivariate pairs,
  `tweedie()` with a formula on `nu`, `truncated_poisson()`, offsets on the
  truncated and hurdle count families, and fixed-effect-only bivariate Student
  or log-normal with predictors on the scale or correlation. No drmTMB value
  exists to compare against. One of the 24 is a repeated random-effect term,
  `(1 | g) + (1 | g)`: drmTMB refuses it, and DRModels.jl fits one term because
  the formula machinery merges the repeat, so it is not a separate capability.
  The bivariate log-normal model with a `(1 | p | g)` pair is not in this
  count: both packages refuse it.

## Default marginal approximation

drmTMB's native engine integrates every random effect with TMB's Laplace
approximation. DRModels.jl's default, `marginal = :LA`, means "this route's own
integrator", which is not always the Laplace approximation. On the main routes:

- **An ordinary random intercept `(1 | g)` on a non-Gaussian mean** (Poisson,
  Binomial, NegBinomial2, Gamma, Beta, BetaBinomial, Student): per-group
  adaptive Gauss–Hermite quadrature with **5 nodes per group**, centred on each
  group's posterior mode. Tweedie uses 21 nodes and CumulativeLogit 41;
  LogNormal's single node is exact.
- **A correlated `(1 + x | g)` on a non-Gaussian mean**: the same adaptive
  quadrature, 5 nodes per axis.
- **Gaussian `sigma ~ 1 + (1 | g)` and ZeroOneBeta `(1 | g)`**: a fixed
  32-node Gauss–Hermite grid.
- **Crossed intercepts `(1 | g) + (1 | h)`, and `phylo` / `relmat` / `animal` /
  `spatial` terms, on a non-Gaussian mean**: the Laplace approximation, as in
  drmTMB (LogNormal's are exact, being Gaussian fits on log y).
- **Gaussian random or structured effects on the mean, with no random effect on
  `sigma`**: the exact marginal, which the Laplace approximation also gives
  exactly. With the same `(1 | g)` on both the mean and `sigma`, the default is
  the Laplace approximation.

On the adaptive-quadrature cells the two packages fit the same model with
different integrators, so their log-likelihoods and estimates differ by more
than rounding. On seven test datasets (Poisson, Beta, NegBinomial2, Gamma and
Student random intercepts) the default and drmTMB log-likelihoods differed by
0.01 to 0.24 units and the estimates by up to about 3%. In every case drmTMB's
value was the one further from a 61-node quadrature reference; the default
stayed within about 5e-4 of it. A later Poisson `(1 | g)` comparison
(2026-10-15, three simulated datasets) showed a smaller gap, about 0.0014.

- **To match drmTMB, pass `marginal = :Laplace`.** On ten test datasets
  (Binomial included) the refitted log-likelihoods agreed with drmTMB's to
  within 5e-11 and the estimates to within 5.4e-8 (relative); in the 2026-10-15
  Poisson comparison, the dataset checked agreed to 5.6e-9 in log-likelihood
  and 1e-11 in the estimates. `:Laplace` is accepted for one ordinary `(1 | g)`
  on the mean of Poisson, Binomial, NegBinomial2, Gamma and Beta (with
  `sigma ~ 1`), Student or CumulativeLogit (one `(1 | g)`; on four simulated
  datasets its log-likelihood matches drmTMB 0.8.1 to 2e-12, while the
  default quadrature sits 0.01 to 0.15 above it), and for a Gaussian random intercept on `sigma`
  (`sigma ~ 1 + (1 | g)`, fixed-effect `sigma` covariates allowed) with a
  fixed-effect mean, by maximum likelihood. `LogNormal()` also accepts
  `:Laplace` for one ordinary mean random intercept: it returns the same exact
  single-node mode-centred quadrature fit as its default and records the
  requested label. Other LogNormal models refuse this selector. For families
  without a documented `:Laplace` route, use their default; a `marginal`
  keyword is not accepted by every family. Crossed and structured
  non-Gaussian routes generally use Laplace by default, with exact Gaussian
  calculations for the delegated LogNormal routes.
- **Match the integration rule for the comparison.** On the named adaptive-
  quadrature test cells, the default was closer to the 61-node reference.
  Extra nodes alone do not guarantee greater accuracy. Small groups and counts
  near zero can produce non-Gaussian group posteriors, so inspect sensitivity
  to the integration rule. Gaussian `sigma ~ 1 + (1 | g)` uses a fixed grid;
  its recorded large-group comparisons favoured `:Laplace` or `:AGHQ`. See
  the scale-axis row of [What is tested](capabilities.md).
- **Compare like with like.** Use the same likelihood convention and
  approximation when comparing log-likelihoods, likelihood-ratio tests, AIC
  and BIC across these engines. For the random-effect cells discussed here,
  match the integration rule before making a cross-package comparison.
  `fit.marginal` records the option (`:LA`, `:Laplace`, `:AGHQ` or `:VA`; the
  default Gaussian fit with `(1 | g)` on both the mean and `sigma` is tagged
  `:Laplace`). `lrtest` and `anova` refuse a pair whose tags differ (a fit with
  no random effects, whose log-likelihood is exact, may be paired with any
  non-variational fit). `aic`, `bic` and `aicc` refuse a `:VA` fit but, taking
  one fit at a time, cannot check that two fits match. The tag is not the
  integrator: two default fits on different routes, such as `(1 | g)` against
  `(1 | g) + (1 | h)`, use different integrators, and no check catches that.
  `lrtest` and `anova` here also refuse two families that are not nested (for
  example `Gaussian` against `LogNormal`), where drmTMB `anova()` still returns
  a p-value.

The [Laplace vs variational marginals](model-guides/marginal-la-vs-va.md) guide
covers the approximations in more depth.

## `simulate` and random effects

On a random-effect fit, `simulate(fit; data)` draws fresh random effects for
every replicate by default (`re = :marginal`, #1092): `u* ~ N(0, sd^2 K)` at the
fitted variance components, added to the fixed-effect linear predictor before
the family draw. This matches drmTMB's default `simulate(fit)`
(`re.form = NA`, for which `~0` is a synonym). It is the simulator the
parametric bootstrap already used (#459, #462).

The packages differ in these additional ways:

- **DRModels.jl needs `data`.** A fit does not keep its grouping columns, so a
  random-effect fit takes `data =`, the table it was fitted to (plus `tree`,
  `K`, `A` or `coords` for a structured term, as in `bootstrap_ci`). Without
  it, or for a structure the marginal simulator does not cover, `simulate`
  throws an `ArgumentError`; it never falls back to `b = 0` silently.
- **`re = :zero` has no drmTMB counterpart.** It draws with every random
  effect set to zero, which was DRModels.jl's only behaviour before #1092.
  Its draws carry no between-group variation, so they do not suit a
  parametric bootstrap or a posterior-predictive check of the random effects.
- **drmTMB's `re.form = NULL` has no DRModels.jl counterpart.** It draws
  conditional on the fitted random-effect modes.

For non-temporal fits, `simulate(fit; newdata)` stays population level (random
effects at zero) in DRModels.jl, whatever `re` says, and does not check the levels of a
grouping column (`predict` does). This `newdata` simulation
route is Julia-only; drmTMB does not accept `newdata` for simulation. Temporal
fits in DRModels.jl reject `newdata`.

`predict(fit, newdata)` refuses a missing or unfitted group in both packages. One case
differs: a level that is in the matrix of an `animal()` or `relmat()` term but has no data
is refused by DRModels.jl, which fits only the levels with data, and accepted by drmTMB,
whose fit keeps every row of the matrix. Leave the grouping column out to predict for such
a level. `repeatability(fit, newdata)`, `icc(fit, newdata)` and `heritability(fit, newdata)`
do not use a grouping column and do not check its levels.

## Intraclass correlation (ICC)

For a Gaussian random-intercept fit, `icc(fit)` gives the same ratio as
`repeatability(fit)`. With two grouping factors, choose one with
`icc(fit; component = :g)`. The denominator includes the variance of
`g` and the residual variance. It leaves out the other group's variance.
In the crossed ML example in `test/test_2138_icc_drmtmb.jl`, the ICC is
0.353 for `g` and 0.154 for `h`.

The tests compare direct Julia with native drmTMB at the same likelihood.
They check the log likelihood, estimate, delta-method standard error and
both 95% Wald limits. The ML and REML examples cover one ordinary group,
two crossed groups, a single `animal`, `relmat`, `phylo` or `spatial`
effect, and an ordinary group alongside `relmat` or `phylo`.

When both the mean and log SD contain `(1 | g)`, the ML results agree.
Julia refuses the REML fit. Switching to ML changes the likelihood.
With the shared label `(1 | p | g)`, the numbers agree under both methods.
In that REML example the optimizer finishes, but Julia's
`convergence_status(fit)` reports `:not_converged`. Check the diagnostic
before interpreting the ICC.

With a random intercept on log SD, the residual term is the marginal
variance `E[σ²]`. The comparison assumes drmTMB's soft limits leave the
log SD unchanged. When a limit alters the predictor or the check is
unavailable, drmTMB refuses this ICC. Julia does not apply that check.

Both packages refuse a scalar ICC for `sigma ~ x` or a fit without a
mean random effect. With known sampling variances that varied by row
(`meta_V`), drmTMB refused the ICC while Julia used the fitted residual
variance alone for the residual term. Profile intervals and
covariate-specific ICCs are outside this comparison.

## Performance

- **Retained single-fit comparison:** on the real q4_p100 dataset, using the
  same Laplace ML objective, DRModels.jl's direct-Julia engine
  (`fit_q4_sparse_tmb.jl`) converged in 1.14 s (logLik −256.51), while drmTMB
  took 2.48 s (logLik −256.52, `converged=false` code 8). The R fit's false
  convergence limits interpretation of the timing ratio. These measurements
  describe one machine and fixture on 2026-05-30; they do not establish current
  warm-workflow performance (see `report/comparison-grid.md`).
- **O(p) sparse phylogenetic path (direct Julia only):** a biological
  per-dimension-variance model scales at k≈1.08 (near-perfect O(p)) from
  p=100 to **p=10,000** (112.9 s), using a Takahashi sparse-precision sampler
  that never forms the dense Σ_phy. A separate paired head-to-head against
  drmTMB 0.6.0 on Totoro found the ratio crosses over near p≈1000 (Julia
  faster at p=100, drmTMB comparable-or-faster from p=1000 up). An earlier
  "~12× at p=10,000" figure was an **extrapolation** and has been retired.
- **R-bridge warm-workflow performance is NOT yet measured (open gap, tracked
  informally as G5).** No number in this repo compares a *warm* R-bridge call
  against native drmTMB or against DRModels.jl's own direct-Julia path.
- A **2026-09-01 q4 bridge fixture run** exists in the repo's evidence trail
  but is **execution evidence only**; it used a mismatched control preset
  and a cold Julia start. It demonstrates the bridge round-trips a q4
  fixture and returns a result; it makes **no bridge speed claim**, and
  should not be read as one.

## Honest gaps

- **Every R-bridge route (`engine = "julia"`) is `experimental`.** All twelve
  ledger rows carry that status regardless of how mature the underlying
  direct-Julia engine is; none has been promoted to a production-ready bridge
  claim.
- **Profile-likelihood and bootstrap parity are unverified.** This page does
  not establish cross-engine agreement or interval coverage for either method.
- **q4 phylogenetic covariance correlations are derived-only.** The scale-axis
  and cross-covariance entries of the q4 PLSM `Sigma_a` block have not been
  through a calibrated coverage campaign; measured evidence on
  `biv_q4_phylo_reml` shows diagonal mean-block entries near nominal but
  off-diagonal phylocov entries systematically miscalibrated (some
  under-covering, some uninformatively wide).
- **No calibrated q4 profile/bootstrap coverage exists.** Point/SE/logLik
  parity is measured on several q4-adjacent rows; interval coverage for
  profile or bootstrap CIs on the q4 engine is not.
- **Package registration waits for v0.7.1 (D-183); CRAN is a separate,
  independently held gate.** Neither this page nor any row on it implies
  registration or CRAN release timing, which are tracked and gated
  elsewhere and are not claims this page makes.

---

Sources: `drmTMB`'s `inst/extdata/julia-capabilities.tsv` (12-row ledger,
`r_bridge_status`/`drmjl_status`/`claim_status`/`claim_boundary` columns);
this repo's `docs/design/capability-status.md` (direct-Julia
implemented/rejected/planned/missing audit); this repo's
`report/comparison-grid.md` (2026-05-30 engine × model × objective grid, the
source of the retained single-fit and scaling figures). Compiled 2026-09-01. The default marginal
approximation section was added 2026-10-16. Its seven- and ten-dataset figures
come from this repository's class-1 Laplace parity comparison (2026-09-30,
Poisson, Binomial, Beta, NegBinomial2, Gamma and Student random intercepts);
its 2026-10-15 Poisson figures from a comparison of drmTMB at commit `ca3ddef`
with DRModels.jl at commit `f71b292` (#1070).
