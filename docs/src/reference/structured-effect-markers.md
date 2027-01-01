# Structured-effect markers

!!! note "Status — Reference"
    Mirrors drmTMB's [Structured-effect markers](https://itchyshin.github.io/drmTMB/reference/index.html) (6 in drmTMB). These markers wrap a random-effect term inside a [`bf`](@ref) formula to give it a known correlation structure (phylogeny, space, pedigree, an arbitrary relatedness matrix) or a known sampling-variance (meta-analysis).

## Correlation-structured random effects

```@docs
phylo
spatial
animal
relmat
phylo_interaction
```

## Correlation between two random intercepts

The experimental `corpair` option lets the correlation between two group
intercepts depend on a predictor measured once per group. The residual
correlation `rho12` still describes two observations in the same row.

```@docs
corpair
```

The example below uses the paired data in the package tests. The two
intercepts share the label `p`. Each group has five observations.

```julia
using DRModels, DelimitedFiles

file = joinpath(pkgdir(DRModels), "test", "fixtures", "corpair", "group.tsv")
m = readdlm(file, '\t', Float64; skipstart=1)
data = (id=Int.(m[:, 1]), x=m[:, 2], ecology=m[:, 3], y1=m[:, 4], y2=m[:, 5])
form = bf(mu1=@formula(y1 ~ x + (1 | p | id)),
          mu2=@formula(y2 ~ x + (1 | p | id)))
pair = corpair(@formula(id ~ ecology); block=:p)
fit = drm(form, Gaussian(); data, corpair=pair)
predict(fit; dpar=:corpair)   # one correlation per group
ranef(fit)                    # group labels and both fitted effects
fitted(fit)                   # conditional means for each observation
```

## Temporal random effects (AR1 / OU)

Wave 1 (Gaussian mean, `sigma ~ 1`, ML). The Julia spelling is positional
because `@formula` cannot carry keyword arguments: drmTMB's
`temporal(1 | id, time = occ, structure = "ar1")` is
`temporal(1 | id, occ, ar1)` here (the R bridge accepts drmTMB's spelling).

`predict` is population-level (`Xβ̂`). `fitted(fit)` is conditional, as drmTMB's
`fitted()` is: it adds the fitted temporal path and any stable `(1 | id)` mode
(`ranef(fit)[:id]`); `fitted(fit; re = :zero)` is `Xβ̂`.
`simulate` and `bootstrap_ci` draw a fresh temporal chain per series (and a
fresh `(1 | id)` intercept), as drmTMB's default `simulate()`; drmTMB refuses
the temporal bootstrap, so `bootstrap_ci` is an extension. Wald standard
errors are reported for every coordinate; drmTMB exposes only AR1
mean-coefficient Wald intervals, and no interval calibration is claimed.

```@docs
temporal
temporal_parameters
```

## Known sampling variance (meta-analysis)

```@docs
meta_V
meta_vcov_bivariate
MetaVcovBivariate
```

## Location–scale–scale submodel markers

```@docs
sd
sd_phylo
```

## Advanced tree preparation helpers

These exported helpers prepare or inspect phylogenetic covariance inputs for
advanced workflows. They do not make every tree or structured-effect
combination a supported model; use the capability page to check the combinations
available for your response family.

```@docs
augmented_phy
random_balanced_tree
random_caterpillar_tree
phylo_tree_height
augmented_tree_precision
sigma_phy_dense
phylo_correlation
```
