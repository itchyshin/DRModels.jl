# Changing residual coupling with rho12

!!! note "Status — Stable"
    Mirrors drmTMB's [Changing residual coupling with rho12](https://itchyshin.github.io/drmTMB/articles/bivariate-coscale.html).
    **In DRModels.jl today:** bivariate Gaussian location–scale with a
    predictor-dependent residual correlation `ρ12` (fixed effects, ML).

With two responses, the interesting structure is often the **residual
correlation** ρ12 — how `y1` and `y2` co-vary *after* accounting for their means.
DRModels.jl lets ρ12 depend on predictors, with its own formula, exactly as drmTMB.

## A correlation that changes with a covariate

We simulate two standard responses whose residual correlation rises with `x`,
then recover that structure. ρ12 is modelled on the `atanh` scale (so it always
stays in `(-1, 1)`):

```@example bc
using DRModels, Random
Random.seed!(11)

n = 3000
x = randn(n)
ρ = tanh.(0.2 .+ 0.6 .* x)          # true residual correlation, rising with x
z1 = randn(n); z2 = randn(n)
y1 = z1
y2 = ρ .* z1 .+ sqrt.(1 .- ρ .^ 2) .* z2
dat = (; y1, y2, x)

fit = drm(bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
             sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
             rho12 = @formula(rho12 ~ x)), Gaussian(); data = dat)

coef(fit, :rho12)        # atanh(ρ12): (Intercept), x  — ≈ [0.2, 0.6]
```

The coefficients are on the `atanh` scale. Back on the correlation scale, the
residual correlation at `x = 0` is:

```@example bc
tanh(coef(fit, :rho12)[1])     # ρ12 at x = 0  (≈ tanh(0.2) ≈ 0.197)
```

and it increases with `x` (positive `atanh` slope). The means (`mu1`, `mu2`) and
the scales (`sigma1`, `sigma2`) each have their own formula too — here the
scales were held constant (`~ 1`).

!!! note "Group-level vs residual correlation"
    `rho12` is the **residual** coupling of the two responses. Correlations that
    come from a shared phylogeny / spatial field / study are *group-level*
    covariance summaries, reported separately — not `rho12`.

## Phylogenetic location-scale coevolution

For the q=4 phylogenetic location-scale model, put the same
`phylo(1 | species)` marker on all four location/scale predictors: `mu1`,
`mu2`, `sigma1`, and `sigma2`. The residual `rho12` formula stays separate.

```julia
using DRModels, Random
Random.seed!(42)

phy = random_balanced_tree(6; branch_length = 0.2)
species = repeat(phy.leaf_names, inner = 3)
n = length(species)
x = randn(n)

# Deliberately small runnable example for learning the formula and result shape.
u = Dict(name => 0.15 .* randn(4) for name in phy.leaf_names)
y1 = [1 + 0.4*x[i] + u[species[i]][1] +
      exp(-0.4 + u[species[i]][3]) * randn() for i in 1:n]
y2 = [-0.2 + 0.3*x[i] + u[species[i]][2] +
      exp(-0.5 + u[species[i]][4]) * randn() for i in 1:n]
dat = (; y1, y2, x, species)

fit_phy = drm(
    bf(mu1 = @formula(y1 ~ x + phylo(1 | species)),
       mu2 = @formula(y2 ~ x + phylo(1 | species)),
       sigma1 = @formula(sigma1 ~ 1 + phylo(1 | species)),
       sigma2 = @formula(sigma2 ~ 1 + phylo(1 | species)),
       rho12 = @formula(rho12 ~ 1)),
    Gaussian();
    data = dat,
    tree = phy,
    q4_vcov = false,
)

fit_phy.ranef.Sigma_a      # 4x4 group-level covariance, axes below
fit_phy.ranef.axes         # (:mu1, :mu2, :sigma1, :sigma2)
```

This six-species fit demonstrates the call and the returned covariance object;
it is too small to support biological recovery or interval claims. It also sets
`q4_vcov = false`, so it does not compute the coefficient covariance matrix. For
an inferential analysis, use a design with enough species and replication, and
retain the default `q4_vcov = true` when you need Wald uncertainty.

The q=4 ML fit stops on the gradient, `q4_g_tol` (default `1e-5`), or on a
relative objective change, `q4_f_reltol` (default `1e-12`). REML q=4 uses
`q4_g_tol` with default `1e-4` and ignores `q4_f_reltol`.
[`convergence_status`](@ref) needs the fit to be within 0.001 standard errors of the
optimum. Many ML fits on the defaults reach that, not all: some stop short and read
`:not_converged`, and [`convergence_info`](@ref) shows by how much. A tighter
`q4_g_tol`, for example `1e-6`, brings some of them closer. With few species or few
rows per species the optimum itself often has a singular `Σ_a`. The status is then
`:degenerate`, `:boundary` or `:not_converged`, and some coefficients of `Σ_a` have no
standard error.

The `:phylocov` coefficient block describes group-level covariance rather than
a distributional predictor, so
[`predict_parameters`](@ref) returns `:mu1`, `:mu2`, `:sigma1`, `:sigma2`, and
`:rho12`, but not `:phylocov`. Use [`coevolution_cor`](@ref) for the among-axis
correlation matrix of `Σ_a`.

!!! warning "Wald intervals for `Σ_a` are uncalibrated"
    The Wald intervals for the `:phylocov` entries (the log-Cholesky entries of
    `Σ_a`) are **uncalibrated**: they do not have their nominal coverage, and
    `summary` labels the block accordingly. In a 1000-replicate coverage
    campaign (Gaussian REML, `q4_vcov = true`, nominal 95 %), the off-diagonal
    entries covered 0.83 to 0.89 (under-coverage, worst where both axes are
    scales), the two scale-axis diagonal entries covered 0.995 to 1.0
    (over-coverage, intervals too wide to be informative), and the two mean-axis
    diagonal entries were near nominal (0.95). Do not read these intervals as
    95 % intervals; the `Σ_a` point estimates and `coevolution_cor` are
    unchanged. See issue 495 for the measurements.

## Relmat / animal / spatial q=4 coevolution

The same q=4 model accepts level-indexed structured providers. Put
`relmat(1 | id)`, `animal(1 | id)`, or `spatial(1 | site)` on **all four** axes
and pass `K=…`, `A=…`, or `coords=…` respectively. Spatial uses a **fixed**
range, rather than estimating it jointly. Without `spatial_range` the kernel is
`exp(-d / m) + 1e-6 I`, with `m` the *median* positive pairwise site distance,
which is drmTMB's native kernel; `fit.ranef.spatial_range` records `m`. An
explicit `spatial_range = ρ` builds `exp(-d / ρ) + 1e-8 I` instead. The same
default applies to the q=2 `spatial(1 | site)` route on `mu1` and `mu2`. Before
this default, these routes used the *mean* pairwise distance. For this q=4 model `bootstrap_sigma_a` is
available only for tree-based phylogenetic fits; the other structures raise an
`ArgumentError`. With the structured term on `mu1` and `mu2` alone, all four
structures can be bootstrapped.

```julia
using DRModels, LinearAlgebra, Random
Random.seed!(189)

G = 8; nrep = 3
id = repeat([Symbol("g$k") for k in 1:G], inner = nrep)
n = length(id); x = randn(n)
R = randn(G, G); K = Matrix(Symmetric(R' * R + I))   # SPD relatedness
y1 = randn(n); y2 = randn(n)
dat = (; y1, y2, x, id)

fit_k = drm(
    bf(mu1 = @formula(y1 ~ x + relmat(1 | id)),
       mu2 = @formula(y2 ~ x + relmat(1 | id)),
       sigma1 = @formula(sigma1 ~ 1 + relmat(1 | id)),
       sigma2 = @formula(sigma2 ~ 1 + relmat(1 | id)),
       rho12 = @formula(rho12 ~ 1)),
    Gaussian(); data = dat, K = K, q4_vcov = false,
)
fit_k.ranef.Sigma_a
coevolution_cor(fit_k)
```

## See also

- [When variance carries signal](location-scale.md) — the single-response
  location–scale model.
- [Phylogenetic structured effects](phylogenetic-models.md) — tree input,
  interpretation, and limitations for phylogenetic models.
