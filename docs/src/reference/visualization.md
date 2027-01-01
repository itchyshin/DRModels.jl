# Visualization

!!! note "Status — Reference"
    Mirrors drmTMB's [Visualization](https://itchyshin.github.io/drmTMB/reference/index.html) (3 in drmTMB). DRModels.jl keeps the base package plotting-dependency-free: these return the *data* a plot needs — a profile-deviance grid, a correlation summary, sorted quantile residuals — so any backend can render them. Drawing is optional via the **`DRModelsMakieExt`** package extension (Makie + AlgebraOfGraphics weakdeps); load a Makie backend and AlgebraOfGraphics to activate [`drm_figure`](@ref). Default CI does **not** draw figures — it only gates the method-less stub.

## Plotting data providers

```@docs
profile_curve
parameter_surface
corpairs_data
worm_data
qq_data
centile_data
```

## Drawing layer (optional Makie extension)

```@docs
drm_figure
plot_profile
plot_parameter_surface
plot_corpairs
worm_plot
qq_plot
centile_chart
```

The code below needs the `CairoMakie` and `AlgebraOfGraphics` packages. If you have not added them to your Julia environment, run `using Pkg; Pkg.add(["CairoMakie", "AlgebraOfGraphics"])` once first.

To draw locally (not in default CI):

```julia
using CairoMakie, AlgebraOfGraphics   # activates DRModelsMakieExt
pc = profile_curve(fit, 2)
fig = drm_figure(pc; kind = :profile)   # Confidence Eye on the profile interval
# or: plot_profile(fit, 2)
worm_plot(fit; seed = 1, nsim = 20)         # residual adequacy; qq_plot takes the same arguments
centile_chart(fit, data; covariate = :x)    # Gaussian and Student fits; `data` is the fitted table
```

### Profile tables from drmTMB

Two accepted differences concern raw profile tables
([#2035](https://github.com/itchyshin/DRModels.jl/issues/2035),
tracked in [#2138](https://github.com/itchyshin/DRModels.jl/issues/2138)).

1. Match column names exactly. R can use `profile_source_extra` for a
   caption when `profile_source` is absent. In Julia, only `profile_source`
   supplies that label.
2. Skip an interval when its `conf.status` is missing, even if both endpoints
   are finite. Keep the curve points and any valid intervals. R keeps an
   `NA` intercept in each interval layer for that missing status.

This version of [`plot_profile`](@ref) takes a fit and coefficient index.
The example shows how to apply the two decisions when inspecting an
imported table separately. Only the first row supplies interval guides.

```@example profile_table_2035
function profile_guides(t)
    source = get(t, :profile_source, missing)
    bounds = zip(t.var"conf.low", t.var"conf.high", t.var"conf.status")
    intervals = unique([(lo, hi) for (lo, hi, status) in bounds
                        if isequal(status, "profile") && isfinite(lo) && isfinite(hi)])
    return (; source, intervals)
end

table = (profile_source_extra = fill("unique source", 3),
         var"conf.low" = fill(-0.8, 3), var"conf.high" = fill(0.9, 3),
         var"conf.status" = ["profile", missing, missing])
profile_guides(table)
```
