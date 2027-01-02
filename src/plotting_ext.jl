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
  or per-observation scatter); `:r_corpairs` ← correlation-pair table from
  [`plot_corpairs`](@ref)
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

const _UNAVAILABLE_CORPAIR_INTERVAL = (
    "", "clamp_limited", "profile_ready", "newdata_required",
    "derived_interval_unavailable", "wald_unavailable", "bootstrap_unavailable",
    "target_unavailable", "profile_unavailable", "not_requested",
)

function _corpairs_plot_columns(data, required)
    Tables.istable(data) || throw(ArgumentError("`data` must be a table"))
    columns = Tables.columntable(data)
    absent = [k for k in required if !haskey(columns, k)]
    isempty(absent) || throw(ArgumentError("missing plot columns: $(join(absent, ", "))"))
    lengths = [length(c) for c in values(columns)]
    if !isempty(lengths) && !all(==(first(lengths)), lengths)
        throw(ArgumentError("`data` columns must have equal lengths"))
    end
    return columns
end

function _corpairs_plot_column(columns, selector, argument)
    selector === nothing && return nothing
    (selector isa AbstractString || selector isa Symbol) && haskey(columns, Symbol(selector)) ||
        throw(ArgumentError("`$argument` must name a column in `data`"))
    return columns[Symbol(selector)]
end

function _corpairs_plot_numbers(values, label)
    all(v -> ismissing(v) || (v isa Real && !(v isa Bool)), values) ||
        throw(ArgumentError("`$label` must be numeric"))
    return Float64[ismissing(v) ? NaN : Float64(v) for v in values]
end

_corpairs_plot_labels(values) = String[ismissing(v) ? "NA" : string(v) for v in values]

function _corpairs_numeric_colour(values)
    values === nothing && return nothing
    all(v -> ismissing(v) || (v isa Real && !(v isa Bool)), values) || return nothing
    numbers = _corpairs_plot_numbers(values, "colour")
    return any(isfinite, numbers) ? numbers : nothing
end

function _corpairs_plot_facets(values, n::Int)
    values === nothing && return fill("", n)
    if all(v -> ismissing(v) || (v isa Real && !(v isa Bool)), values)
        return [ismissing(v) || isnan(v) ? missing : v for v in values]
    end
    return _corpairs_plot_labels(values)
end

function _corpairs_plot_intervals(columns, interval::Bool, n::Int)
    has_dot_lo = haskey(columns, Symbol("conf.low"))
    has_dot_hi = haskey(columns, Symbol("conf.high"))
    has_dot_lo == has_dot_hi ||
        throw(ArgumentError("supply both conf.low and conf.high or neither"))
    has_us_lo = haskey(columns, :conf_low)
    has_us_hi = haskey(columns, :conf_high)
    has_us_lo == has_us_hi ||
        throw(ArgumentError("supply both conf_low and conf_high or neither"))
    if has_dot_lo
        low = _corpairs_plot_numbers(columns[Symbol("conf.low")], "conf.low")
        high = _corpairs_plot_numbers(columns[Symbol("conf.high")], "conf.high")
    elseif has_us_lo
        low = _corpairs_plot_numbers(columns[:conf_low], "conf_low")
        high = _corpairs_plot_numbers(columns[:conf_high], "conf_high")
    else
        return (low=fill(NaN, n), high=fill(NaN, n), available=falses(n))
    end

    status = haskey(columns, Symbol("conf.status")) ? columns[Symbol("conf.status")] :
             haskey(columns, :conf_status) ? columns[:conf_status] : nothing
    source = haskey(columns, :interval_source) ? columns[:interval_source] : nothing

    available = BitVector(undef, n)
    for i in 1:n
        ok = interval && isfinite(low[i]) && isfinite(high[i])
        if ok && status !== nothing
            s = status[i]
            ok = !ismissing(s) && !(string(s) in _UNAVAILABLE_CORPAIR_INTERVAL)
        end
        if ok && source !== nothing
            src = source[i]
            ok = !ismissing(src) && !(string(src) in ("", "not_available"))
        end
        available[i] = ok
    end
    return (; low, high, available)
end

function _corpairs_table_data(
    data;
    colour="level",
    facet=nothing,
    label=nothing,
    interval=true,
    interval_style="eye",
)
    columns = _corpairs_plot_columns(data, (:level, :class, :parameter, :estimate, :modelled))
    colour_values = _corpairs_plot_column(columns, colour, :colour)
    facet_values = _corpairs_plot_column(columns, facet, :facet)
    label_values = _corpairs_plot_column(columns, label, :label)
    interval isa Bool || throw(ArgumentError("`interval` must be true or false"))
    if interval_style isa Union{Tuple,AbstractVector} && !isempty(interval_style)
        interval_style = first(interval_style)
    end
    style = interval_style isa Symbol ? string(interval_style) : interval_style
    style isa AbstractString && style in ("eye", "line") ||
        throw(ArgumentError("`interval_style` must be eye or line"))
    estimate = _corpairs_plot_numbers(columns.estimate, "estimate")
    n = length(estimate)
    labels = label_values === nothing ?
        String[
            string(l, " | ", c, " | ", p) for (l, c, p) in zip(
                _corpairs_plot_labels(columns.level),
                _corpairs_plot_labels(columns.class),
                _corpairs_plot_labels(columns.parameter),
            )
        ] : _corpairs_plot_labels(label_values)
    colour_name = colour === nothing ? nothing : string(colour)
    intervals = _corpairs_plot_intervals(columns, interval, n)
    return (;
        estimate,
        labels,
        colour=colour_name,
        interval_style=String(style),
        numeric_colour=_corpairs_numeric_colour(colour_values),
        colours=colour_values === nothing ? fill("", n) : _corpairs_plot_labels(colour_values),
        facets=_corpairs_plot_facets(facet_values, n),
        low=intervals.low,
        high=intervals.high,
        available=intervals.available,
    )
end

"""
    plot_corpairs(fit; kwargs...)
    plot_corpairs(data; colour="level", facet=nothing, label=nothing, interval=true,
                  interval_style="eye")
    plot_corpairs(; data, colour="level", facet=nothing, label=nothing, interval=true,
                  interval_style="eye")

Draw fitted between-response residual correlations from a `DrmFit` via
[`corpairs_data`](@ref), or draw a correlation-pair table (`level`, `class`,
`parameter`, `estimate`, `modelled`, and optional `conf.low` / `conf.high`)
with estimates and any available intervals. Pass the table positionally or via
the `data` keyword. Requires Makie + AlgebraOfGraphics (via `DRModelsMakieExt`).
"""
function plot_corpairs(fit; kwargs...)
    if !applicable(corpairs_data, fit) && Tables.istable(fit)
        return drm_figure(_corpairs_table_data(fit; kwargs...); kind=:r_corpairs)
    end
    return drm_figure(corpairs_data(fit); kind=:corpairs, kwargs...)
end

function plot_corpairs(; data, kwargs...)
    return drm_figure(_corpairs_table_data(data; kwargs...); kind=:r_corpairs)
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
                  dpar = nothing, n = 100, kwargs...)

drmTMB-named model-conditional centile chart: [`centile_data`](@ref) then
[`drm_figure`](@ref) (`kind = :centile`). `data` is the fitted data (a DRModels fit
does not store it). Requires Makie + AlgebraOfGraphics.
"""
function centile_chart(fit, data; covariate, prob=[0.03, 0.15, 0.5, 0.85, 0.97],
                       dpar=nothing, n::Integer=100, kwargs...)
    return drm_figure(centile_data(fit, data; covariate, prob, dpar, n); kind=:centile, kwargs...)
end
