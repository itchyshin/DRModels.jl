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

### Table forms return data and draw nothing

Two of these functions also accept a plain table (a `NamedTuple` of columns or a
Tables.jl table) instead of a fit:

- `plot_corpairs(; data = table)`
- `plot_parameter_surface(table, x)`

These forms **return the prepared plot data as a `NamedTuple` and draw nothing**,
with or without a Makie backend loaded. The drmTMB functions of the same names
draw a figure from such a table; pass the returned columns to a plotting package
of your choice to draw one. No DRModels function builds either table yet, so you
supply it with the columns listed in the docstrings below. The interval columns are
spelled `conf_low`, `conf_high` and `conf_status` (not `conf.low`, `conf.high` and
`conf.status` as in drmTMB), and the default correlation row label is `parameter`
alone (drmTMB uses `level | class | parameter`). The fit-based forms, `plot_corpairs(fit)` and
`plot_parameter_surface(fit, k1, k2)`, are unchanged and draw through the Makie
extension.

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
