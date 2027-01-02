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
                  dpar = nothing, n = 100, kwargs...)

drmTMB-named model-conditional centile chart: [`centile_data`](@ref) then
[`drm_figure`](@ref) (`kind = :centile`). `data` is the fitted data (a DRModels fit
does not store it). Requires Makie + AlgebraOfGraphics.
"""
function centile_chart(fit, data; covariate, prob=[0.03, 0.15, 0.5, 0.85, 0.97],
                       dpar=nothing, n::Integer=100, kwargs...)
    return drm_figure(centile_data(fit, data; covariate, prob, dpar, n); kind=:centile, kwargs...)
end

# -- D21 prototype: table routes for plot_corpairs / plot_parameter_surface -----
# drmTMB's plot_corpairs(data, ...) and plot_parameter_surface(data, x, ...) draw
# a SUPPLIED table; they do not fit, predict, or build grids. The routes below
# are opt-in call shapes that no existing call uses:
#   * plot_corpairs(; data, ...)           -- zero positional arguments
#   * plot_parameter_surface(data, x; ...) -- two positional arguments, where
#     data is a Tables.jl table or column NamedTuple (not a DrmFit). `data` is
#     untyped because Tables.jl tables share no supertype.
# They validate the table, apply R's row filters and interval-provenance rules,
# and RETURN prepared plot data (a NamedTuple of columns plus metadata). They do
# not draw: no Makie renderer for these tables exists yet. The existing
# fit-based methods are untouched.

# Date/time detection without depending on Dates (not a DRModels dependency).
_d21_timelike(v) = nameof(typeof(v)) in (:Date, :DateTime)
_d21_continuous_value(v) = (v isa Real && !(v isa Bool)) || _d21_timelike(v)
function _d21_continuous_x(xv)
    vals = [v for v in xv if v !== missing]
    return !isempty(vals) && all(_d21_continuous_value, vals)
end

const _D21_SUPPORTED_STATUS = ("wald", "profile", "bootstrap")

_d21_name(x, arg) = x isa Union{Symbol,AbstractString} && !isempty(string(x)) ? Symbol(x) :
    throw(ArgumentError("$arg must be a single column name (Symbol or String)"))

function _d21_columns(data, fname)
    data isa DrmFit && throw(ArgumentError("$fname: `data` must be a table, not a fit"))
    cols = try
        Tables.columntable(data)
    catch err
        err isa InterruptException && rethrow()
        throw(ArgumentError("$fname: `data` must be a Tables.jl table or a NamedTuple of columns"))
    end
    n = isempty(cols) ? 0 : length(first(cols))
    all(c -> length(c) == n, cols) ||
        throw(ArgumentError("$fname: `data` columns must have equal lengths"))
    n >= 1 || throw(ArgumentError("$fname: `data` must have at least one row"))
    return cols
end

function _d21_require(cols, names, fname, what)
    missing_cols = [n for n in names if !haskey(cols, n)]
    isempty(missing_cols) || throw(ArgumentError(
        "$fname: `data` is missing required $what column(s): " *
        join(string.(missing_cols), ", ")))
end

function _d21_column(cols, x, arg, fname; allow_nothing = true)
    x === nothing && allow_nothing && return nothing
    s = _d21_name(x, "`$arg`")
    haskey(cols, s) || throw(ArgumentError(
        "$fname: `$arg` must name a column in `data`: $s. Available columns: " *
        join(string.(keys(cols)), ", ")))
    return s
end

_d21_flag(x, arg, fname) = x isa Bool ? x :
    throw(ArgumentError("$fname: `$arg` must be `true` or `false`"))

function _d21_numeric(cols, name, fname)
    c = getproperty(cols, name)
    eltype(c) <: Union{Real,Missing} || all(v -> v isa Union{Real,Missing}, c) ||
        throw(ArgumentError("$fname: `data` column `$name` must be numeric"))
    return c
end

# Interval bounds: both conf_low and conf_high, or neither. R's conf.low /
# conf.high cannot be NamedTuple keys, so the Julia spelling uses underscores.
function _d21_bounds(cols, fname)
    lo, hi = haskey(cols, :conf_low), haskey(cols, :conf_high)
    lo == hi || throw(ArgumentError(
        "$fname: `data` must contain both `conf_low` and `conf_high` or neither"))
    lo || return nothing
    return (_d21_numeric(cols, :conf_low, fname), _d21_numeric(cols, :conf_high, fname))
end

_d21_str(v) = v === missing || v === nothing ? nothing : string(v)

# R: finite bounds, conf.status in {wald, profile, bootstrap}, interval_source
# present and not "not_available".
function _d21_interval_rows(bounds, status, source, n)
    bounds === nothing && return falses(n)
    lo, hi = bounds
    out = falses(n)
    for i in 1:n
        (lo[i] === missing || hi[i] === missing) && continue
        (isfinite(lo[i]) && isfinite(hi[i])) || continue
        st, so = _d21_str(status[i]), _d21_str(source[i])
        (st === nothing || so === nothing) && continue
        st in _D21_SUPPORTED_STATUS || continue
        (isempty(so) || so == "not_available") && continue
        out[i] = true
    end
    return out
end

function _d21_check_kwargs(kwargs, fname)
    isempty(kwargs) || throw(ArgumentError(
        "$fname: unsupported keyword(s): " * join(string.(keys(kwargs)), ", ")))
end

"""
    plot_corpairs(; data, colour = :level, facet = nothing, label = nothing,
                  interval = true, interval_style = :eye) -> NamedTuple

D21 prototype, table route. Validate a table laid out like the output of
drmTMB's `corpairs()` (`data`, a Tables.jl table or column `NamedTuple` with
columns `level`, `class`, `parameter`, `estimate`, `modelled`) and return
prepared plot data, following drmTMB's `plot_corpairs(data, ...)`. Nothing is
fitted, computed, or drawn. DRModels.jl's [`corpairs`](@ref) does not return this
layout, so you supply the table.

Returns `(; kind = :corpairs_table, data, row, y, label, colour, colour_by,
facet, facet_by, interval, interval_style, draw_interval, xlim)`, where `data`
is the input as a column `NamedTuple` in input row order, `y` places the first
row at the top (`n, n-1, ..., 1`, as in R), `label` is the `label` column or
`parameter`, and `draw_interval` marks rows with finite `conf_low`/`conf_high`
whose `conf_status` is `wald`, `profile`, or `bootstrap` and whose
`interval_source` is not `not_available`. Missing provenance columns mean
`not_requested` / `not_available`, so no intervals are drawn.

Two differences from drmTMB. The interval columns are spelled `conf_low`,
`conf_high` and `conf_status`: columns named `conf.low`, `conf.high` or
`conf.status` are ignored without a warning, so rename them first. The default
row label is `parameter` alone, whereas drmTMB uses `level | class | parameter`,
so rows can share a label; pass `label = <column>` to choose another.

The existing `plot_corpairs(fit; kwargs...)` is unchanged.
"""
function plot_corpairs(; data = nothing, colour = :level, facet = nothing,
                       label = nothing, interval = true, interval_style = :eye,
                       kwargs...)
    fname = "plot_corpairs"
    _d21_check_kwargs(kwargs, fname)
    data === nothing && throw(ArgumentError(
        "$fname: the table route needs `data = <corpairs table>`; " *
        "use `plot_corpairs(fit)` for a fit"))
    _d21_flag(interval, "interval", fname)
    style = interval_style isa Union{Symbol,AbstractString} ? Symbol(interval_style) : interval_style
    style in (:eye, :line) || throw(ArgumentError(
        "$fname: `interval_style` must be :eye or :line"))
    cols = _d21_columns(data, fname)
    _d21_require(cols, (:level, :class, :parameter, :estimate, :modelled), fname, "corpairs")
    _d21_numeric(cols, :estimate, fname)
    bounds = _d21_bounds(cols, fname)
    colour_by = _d21_column(cols, colour, "colour", fname)
    facet_by = _d21_column(cols, facet, "facet", fname)
    label_by = _d21_column(cols, label, "label", fname)
    n = length(cols.estimate)
    status = haskey(cols, :conf_status) ? cols.conf_status : fill("not_requested", n)
    source = haskey(cols, :interval_source) ? cols.interval_source : fill("not_available", n)
    draw = interval ? _d21_interval_rows(bounds, status, source, n) : falses(n)
    labels = string.(collect(label_by === nothing ? cols.parameter : getproperty(cols, label_by)))
    return (; kind = :corpairs_table, data = cols, row = collect(1:n),
            y = collect(n:-1:1), label = labels,
            colour = colour_by === nothing ? nothing : collect(getproperty(cols, colour_by)),
            colour_by, facet = facet_by === nothing ? nothing : collect(getproperty(cols, facet_by)),
            facet_by, interval = interval, interval_style = style,
            draw_interval = draw, xlim = (-1.0, 1.0))
end


"""
    plot_parameter_surface(data, x; colour = nothing, group = nothing, facet = :dpar,
                           dpar = nothing, type = nothing, line = true, point = true,
                           interval = true) -> NamedTuple

D21 prototype, table route. Validate a long prediction table (columns `dpar`,
`type`, `estimate`, `conf_status`, `interval_source` and `x`; you build it, as
[`predict_parameters`](@ref) does not return this layout), keep the rows selected by `dpar`
and `type`, and return prepared plot data for `estimate` against column `x`,
following drmTMB's `plot_parameter_surface(data, x, ...)`. Nothing is fitted,
predicted, or drawn. This is a different object from the existing
`plot_parameter_surface(fit, k1, k2; ...)`, which draws a profile-deviance
surface and is unchanged.

Returns `(; kind = :parameter_surface_table, data, x, x_by, estimate, group,
colour, colour_by, facet, facet_by, line, point, interval, draw_interval,
interval_style, y_label)`, with `interval_style` `:ribbon` for numeric or
date/time `x` and `:errorbar` otherwise.

The interval columns are spelled `conf_low`, `conf_high` and `conf_status`,
not `conf.low`, `conf.high` and `conf.status` as in drmTMB. A table without
`conf_status` is refused; `conf.low` and `conf.high` are ignored without a
warning.
"""
function plot_parameter_surface(data, x; colour = nothing, group = nothing, facet = :dpar,
                                dpar = nothing, type = nothing, line = true, point = true,
                                interval = true, kwargs...)
    fname = "plot_parameter_surface"
    _d21_check_kwargs(kwargs, fname)
    for (v, a) in ((line, "line"), (point, "point"), (interval, "interval"))
        _d21_flag(v, a, fname)
    end
    line || point || throw(ArgumentError("$fname: at least one of `line` or `point` must be `true`"))
    cols = _d21_columns(data, fname)
    _d21_require(cols, (:dpar, :type, :estimate, :conf_status, :interval_source), fname,
                 "prediction-table")
    _d21_numeric(cols, :estimate, fname)
    bounds = _d21_bounds(cols, fname)
    x_by = _d21_column(cols, x, "x", fname; allow_nothing = false)
    colour_by = _d21_column(cols, colour, "colour", fname)
    group_by = _d21_column(cols, group, "group", fname)
    facet_by = _d21_column(cols, facet, "facet", fname)

    n = length(cols.estimate)
    keep = trues(n)
    for (sel, col, what) in ((dpar, :dpar, "dpar"), (type, :type, "type"))
        sel === nothing && continue
        vals = sel isa Union{Symbol,AbstractString} ? (sel,) : sel
        vals isa Union{Tuple,AbstractVector} && !isempty(vals) &&
            all(v -> v isa Union{Symbol,AbstractString}, vals) || throw(ArgumentError(
            "$fname: `$what` must be a name or a nonempty collection of names"))
        want = string.(collect(vals))
        have = [_d21_str(v) for v in getproperty(cols, col)]
        unknown = [w for w in unique(want) if !(w in have)]
        isempty(unknown) || throw(ArgumentError(
            "$fname: unknown $what value(s): " * join(unknown, ", ") *
            ". Available: " * join(string.(unique(skipmissing(have))), ", ")))
        keep .&= [h in want for h in have]
    end
    idx = findall(keep)
    isempty(idx) && throw(ArgumentError("$fname: no rows remain after filtering"))
    sub = NamedTuple{keys(cols)}(map(c -> collect(c[idx]), values(cols)))

    xv = collect(sub[x_by])
    m = length(idx)
    grp = if group_by !== nothing
        string.(collect(sub[group_by]))
    else
        gv = Symbol[:dpar]
        colour_by === nothing || push!(gv, colour_by)
        facet_by === nothing || push!(gv, facet_by)
        unique!(gv)
        parts = [string.(collect(sub[g])) for g in gv]
        [join((p[i] for p in parts), ".") for i in 1:m]
    end
    sub_bounds = bounds === nothing ? nothing : (collect(bounds[1][idx]), collect(bounds[2][idx]))
    draw = interval ? _d21_interval_rows(sub_bounds, sub.conf_status, sub.interval_source, m) : falses(m)
    T = eltype(xv)
    ribbon = _d21_continuous_x(xv)
    dpars = unique(s for s in (_d21_str(v) for v in sub.dpar) if s !== nothing)
    types = unique(s for s in (_d21_str(v) for v in sub.type) if s !== nothing)
    ylab = length(dpars) != 1 ? "Estimate" :
           length(types) == 1 ? "$(dpars[1]) estimate ($(types[1]) scale)" :
           "$(dpars[1]) estimate"
    return (; kind = :parameter_surface_table, data = sub, x = xv, x_by,
            estimate = collect(sub.estimate), group = grp,
            colour = colour_by === nothing ? nothing : collect(sub[colour_by]), colour_by,
            facet = facet_by === nothing ? nothing : collect(sub[facet_by]), facet_by,
            line = line, point = point, interval = interval, draw_interval = draw,
            interval_style = ribbon ? :ribbon : :errorbar, y_label = ylab)
end
