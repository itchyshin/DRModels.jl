# Drawing-layer entry point. The METHOD lives in the `DRModelsMakieExt` package
# extension (`ext/DRModelsMakieExt.jl`), which loads only when `Makie` (e.g.
# `using CairoMakie`) and `AlgebraOfGraphics` are in scope — so `/src` stays
# dependency-free. Prepare-data remains in `visualization.jl`; this file is the
# stub + thin `plot_*` aliases. No engine computation happens here.

"""
    drm_figure(data; kind = <inferred>, kwargs...)

Draw a DRModels plotting-layer figure from a preparer `NamedTuple`
([`profile_curve`](@ref) / [`parameter_surface`](@ref) / [`corpairs_data`](@ref) /
[`worm_data`](@ref) / [`qq_data`](@ref) / [`centile_data`](@ref)).
**STUB:** the drawing method is provided by the `DRModelsMakieExt` package extension,
which activates only when a Makie backend and AlgebraOfGraphics are loaded
(`using CairoMakie, AlgebraOfGraphics` / `using GLMakie, AlgebraOfGraphics`).
Without them, calling this throws a `MethodError` asking you to load the
plotting weak dependencies.

Supported `kind`s:

- `:profile` ← [`profile_curve`](@ref) — profile deviance with Florence's
  **Confidence Eye** (pale compatibility region where deviance ≤ cutoff, darker
  outline, hollow point estimate)
- `:parameter_surface` ← [`parameter_surface`](@ref) — 2-D profile-deviance
  heatmap / surface
- `:corpairs` ← [`corpairs_data`](@ref) — residual `ρ12` summary (constant point
  or per-observation scatter)
- `:worm` ← [`worm_data`](@ref), `:qq` ← [`qq_data`](@ref) — randomized quantile
  residuals
- `:centile` ← [`centile_data`](@ref) — fitted response centiles over one covariate

Drawing only — no estimation, no engine computation. Default CI does **not**
load Makie; stub tests assert `isempty(methods(drm_figure))` without the weakdeps.
"""
function drm_figure end

"""
    plot_profile(fit, k; npoints = 41, span = 3.0, level = 0.95, kwargs...)

Thin drmTMB-named alias: [`profile_curve`](@ref) then [`drm_figure`](@ref)
(`kind = :profile`). Requires Makie + AlgebraOfGraphics (via `DRModelsMakieExt`).
"""
function plot_profile(fit, k; npoints::Int=41, span::Real=3.0, level::Real=0.95, kwargs...)
    return drm_figure(profile_curve(fit, k; npoints, span, level); kind=:profile, kwargs...)
end

"""
    plot_parameter_surface(fit, k1, k2; npoints = 25, span = 3.0, kwargs...)

Thin drmTMB-named alias: [`parameter_surface`](@ref) then [`drm_figure`](@ref)
(`kind = :parameter_surface`). Requires Makie + AlgebraOfGraphics (via `DRModelsMakieExt`).
"""
function plot_parameter_surface(fit, k1, k2; npoints::Int=25, span::Real=3.0, kwargs...)
    return drm_figure(parameter_surface(fit, k1, k2; npoints, span); kind=:parameter_surface, kwargs...)
end

"""
    plot_corpairs(fit; kwargs...)

Thin drmTMB-named alias: [`corpairs_data`](@ref) then [`drm_figure`](@ref)
(`kind = :corpairs`). Requires Makie + AlgebraOfGraphics (via `DRModelsMakieExt`).
"""
function plot_corpairs(fit; kwargs...)
    return drm_figure(corpairs_data(fit); kind=:corpairs, kwargs...)
end

"""
    worm_plot(fit; seed = nothing, nsim = 1, response = nothing, kwargs...)

drmTMB-named worm plot (detrended QQ plot) of randomized quantile residuals:
[`worm_data`](@ref) then [`drm_figure`](@ref) (`kind = :worm`). Hollow points,
dotted zero line, cubic trend; a pale envelope across realizations when `nsim > 1`.
Requires Makie + AlgebraOfGraphics (via `DRModelsMakieExt`).
"""
function worm_plot(fit; seed=nothing, nsim::Integer=1, response=nothing, kwargs...)
    return drm_figure(worm_data(fit; seed, nsim, response); kind=:worm, kwargs...)
end

"""
    qq_plot(fit; seed = nothing, nsim = 1, response = nothing, kwargs...)

drmTMB-named normal QQ plot of randomized quantile residuals: [`qq_data`](@ref) then
[`drm_figure`](@ref) (`kind = :qq`). Requires Makie + AlgebraOfGraphics.
"""
function qq_plot(fit; seed=nothing, nsim::Integer=1, response=nothing, kwargs...)
    return drm_figure(qq_data(fit; seed, nsim, response); kind=:qq, kwargs...)
end

"""
    centile_chart(fit, data; covariate, prob = [0.03, 0.15, 0.5, 0.85, 0.97],
                  dpar = nothing, n = 100, rule = :native, kwargs...)
    centile_chart(fit, covariate[, prob]; rule = :drmtmb, kwargs...)
    centile_chart(fit; covariate, rule = :drmtmb, kwargs...)

drmTMB-named model-conditional centile chart: [`centile_data`](@ref) then
[`drm_figure`](@ref) (`kind = :centile`). `data` is the fitted data (a DRModels fit
does not store it by default). Use `rule=:drmtmb` for response quantiles
beyond Gaussian and Student fits. The forms without a fitted table require
retained predictors. Requires Makie + AlgebraOfGraphics.

```julia
data = (; x=[0, 0, 1, 1], y=[1, 2, 3, 5])
fit = drm(bf(@formula(y ~ x)), Poisson(); data)
centile_chart(fit, data; covariate=:x, rule=:drmtmb)
```
"""
centile_chart(fit; rule=:drmtmb, kwargs...) =
    centile_chart(fit, nothing; rule, kwargs...)

centile_chart(fit, covariate::Union{AbstractString,Symbol}; kwargs...) =
    centile_chart(fit; covariate, kwargs...)

centile_chart(fit, covariate::Union{AbstractString,Symbol}, prob; kwargs...) =
    centile_chart(fit; covariate, prob, kwargs...)

function centile_chart(fit, data; covariate, prob=[0.03, 0.15, 0.5, 0.85, 0.97],
                       dpar=nothing, n::Integer=100, rule=:native, kwargs...)
    return drm_figure(centile_data(fit, data; covariate, prob, dpar, n, rule); kind=:centile, kwargs...)
end
