# adequacy_plots.jl — Makie-free data for drmTMB's worm_plot() / qq_plot() /
# centile_chart() (R/adequacy-plots.R, R/adequacy.R, R/distributional-outputs.R).
# The drawing methods live in the `DRModelsMakieExt` extension via `drm_figure`;
# these functions return exactly the numbers the plots draw, so they are testable
# against drmTMB without Makie.

# R's stats::ppoints(m): a = 3/8 if m <= 10 else 1/2; (1:m - a) / (m + 1 - 2a).
function _ppoints(m::Integer)
    m >= 0 || throw(ArgumentError("_ppoints: sample size must be nonnegative (got $m)"))
    a = m <= 10 ? 3 / 8 : 1 / 2
    return [(i - a) / (m + 1 - 2a) for i in 1:m]
end

function _check_qq_rule(rule::Symbol, caller)
    rule in (:native, :drmtmb) || throw(ArgumentError(
        "$caller: `rule` must be :native or :drmtmb, got $(repr(rule))."))
    return rule
end

# Rank one residual realization for the Q–Q / worm tables.
# `:native` (default) drops every nonfinite residual, then assigns ppoints on the
# remaining finite sample. `:drmtmb` matches drmTMB: NaN has no rank, Inf is
# sorted with the others, ppoints is computed on that ranked length, and the
# same finite mask is then applied to rank, theoretical, and sample.
function _qq_rank_realization(z, rule::Symbol)
    zf = Float64.(z)
    N = Distributions.Normal()
    if rule === :native
        zz = sort(filter(isfinite, zf))
        m = length(zz)
        theoretical = m == 0 ? Float64[] :
            Distributions.quantile.(N, _ppoints(m))
        rank = collect(1:m)
        return (; rank, theoretical, sample = zz, deviation = zz .- theoretical)
    end
    ranked = sort(filter(!isnan, zf))
    m = length(ranked)
    theoretical_all = m == 0 ? Float64[] :
        Distributions.quantile.(N, _ppoints(m))
    keep = findall(isfinite, ranked)
    sample = ranked[keep]
    theoretical = theoretical_all[keep]
    rank = collect(1:m)[keep]
    return (; rank, theoretical, sample, deviation = sample .- theoretical)
end

# drmTMB's drm_quantile_residual_qq_data(): one row per (realization, rank) with the
# sorted finite residual, its N(0,1) order-statistic quantile qnorm(ppoints(m)) and
# their difference.
function _quantile_residual_qq_data(fit::DrmFit, seed, nsim::Integer, response, caller;
                                    rule::Symbol = :native)
    nsim >= 1 || throw(ArgumentError("$caller: `nsim` must be a positive integer (got $nsim)"))
    response === nothing || throw(ArgumentError(
        "$caller: `response` must be `nothing`; DRModels quantile residuals are univariate-only " *
        "(drmTMB's `response = 1 | 2` selects a biv_gaussian margin)"))
    _check_qq_rule(rule, caller)
    rng = seed === nothing ? Random.default_rng() : Random.MersenneTwister(seed)
    sim = Int[]; rank = Int[]; theoretical = Float64[]; sample = Float64[]
    for j in 1:nsim
        z = residuals(fit; type = :quantile, rng)
        ranked = _qq_rank_realization(z, rule)
        m = length(ranked.sample)
        append!(sim, fill(j, m))
        append!(rank, ranked.rank)
        append!(theoretical, ranked.theoretical)
        append!(sample, ranked.sample)
    end
    return (; sim, rank, theoretical, sample, deviation = sample .- theoretical)
end

# drmTMB's drm_adequacy_envelope(): per rank, the abscissa of the first realization that has it and
# the min and max of `y` over the realizations that have it (realizations can hold different
# numbers of finite residuals).
function _adequacy_envelope(d::NamedTuple, y::AbstractVector)
    length(d.rank) == length(d.theoretical) == length(y) || throw(DimensionMismatch(
        "adequacy envelope: rank, theoretical and y must have the same length"))
    ranks = sort(unique(d.rank))
    x = [Float64(d.theoretical[findfirst(==(r), d.rank)]) for r in ranks]
    lo = [minimum(y[d.rank .== r]) for r in ranks]
    hi = [maximum(y[d.rank .== r]) for r in ranks]
    return (; x, lo, hi)
end

"""
    worm_data(fit; seed = nothing, nsim = 1, response = nothing, rule = :native) -> NamedTuple

The numbers behind [`worm_plot`](@ref), mirroring drmTMB's `worm_plot()` data
(`drm_quantile_residual_qq_data()`). Returns `(sim, rank, theoretical, sample,
deviation, kind = :worm)`: one entry per (realization, rank), where `sample` is the
sorted finite randomized quantile residual ([`residuals`](@ref) with
`type = :quantile`), `theoretical` is `quantile(Normal(), ppoints(m))` with R's
`ppoints` rule, and `deviation = sample - theoretical` is what the worm plot draws.

`rule = :native` (the default) drops nonfinite residuals first and then assigns
plotting positions on the remaining finite sample. `rule = :drmtmb` assigns
plotting positions on the ranked sample, including infinite residuals, and only
then omits the nonfinite points, so the remaining theoretical coordinates match
drmTMB. NaN residuals have no rank under `:drmtmb`.

`nsim` realizations are drawn from one RNG seeded with `seed` (or the default RNG).
For continuous families without atoms every realization is identical. Random draws
for discrete families use Julia's RNG stream, so they match drmTMB only in
distribution, not draw for draw. `response` must be `nothing`: quantile residuals
are univariate-only here.

Fixed-effect adequacy only: a flat worm is "no detectable departure from N(0,1)",
not a validity or calibration claim.
"""
function worm_data(fit::DrmFit; seed = nothing, nsim::Integer = 1, response = nothing,
                   rule::Symbol = :native)
    return (; _quantile_residual_qq_data(fit, seed, nsim, response, "worm_data"; rule)...,
            kind = :worm)
end

"""
    qq_data(fit; seed = nothing, nsim = 1, response = nothing, rule = :native) -> NamedTuple

The numbers behind [`qq_plot`](@ref): the same table as [`worm_data`](@ref) (drmTMB's
`drm_quantile_residual_qq_data()`), tagged `kind = :qq`. The QQ plot draws `sample`
against `theoretical` with the `y = x` reference line. `rule` is the same plotting-
position switch as [`worm_data`](@ref): `:native` ranks finite residuals first;
`:drmtmb` keeps the full-sample theoretical grid when infinite residuals are omitted.
"""
function qq_data(fit::DrmFit; seed = nothing, nsim::Integer = 1, response = nothing,
                 rule::Symbol = :native)
    return (; _quantile_residual_qq_data(fit, seed, nsim, response, "qq_data"; rule)...,
            kind = :qq)
end

# Families whose response quantile follows from predict_parameters() alone.
_centile_dist(::Gaussian, p, i) = Distributions.Normal(p[:mu][i], p[:sigma][i])
_centile_dist(::Student, p, i) = p[:mu][i] + p[:sigma][i] * Distributions.TDist(p[:nu][i])
_centile_dist(fam, p, i) = throw(ArgumentError(
    "centile_data: $(nameof(typeof(fam))) is not supported yet (Gaussian and Student only)"))

# Does any parameter's formula carry `meta_V(...)`?
_has_meta_V(f::DrmFormula) = any(f.forms) do (_, rhs)
    any(t -> t isa FunctionTerm && t.f === meta_V, rhs isa Tuple ? rhs : (rhs,))
end

# drmTMB prediction_grid_auto_values() for a numeric focal predictor: the sorted unique
# finite values when there are at most n of them, else an n-point range over them.
function _centile_focal_values(x::AbstractVector, n::Integer)
    n >= 1 || throw(ArgumentError("centile_data: `n` must be a positive integer"))
    eltype(x) <: Union{Missing,Real} || throw(ArgumentError(
        "centile_data: `covariate` must be a numeric column"))
    finite = Float64[v for v in x if !ismissing(v) && isfinite(v)]
    isempty(finite) && throw(ArgumentError(
        "centile_data: `covariate` must contain at least one finite value"))
    all(isfinite, finite) || throw(ArgumentError(
        "centile_data: finite covariate values must be representable as finite Float64 values"))
    u = sort(unique(finite))
    length(u) <= n && return u
    # R's seq(min, max, length.out = 1) is the lower endpoint; `range(a, b; length = 1)` throws.
    n == 1 && return [first(u)]
    return collect(range(minimum(finite), maximum(finite); length = n))
end

# drmTMB prediction_grid_reference_value(): numeric mean, the first observed value of a
# logical column, otherwise the first level (sorted unique values, the StatsModels default
# level order).
function _centile_reference(x::AbstractVector{<:Union{Missing,Real}})
    values = skipmissing(x)
    isempty(values) && throw(ArgumentError(
        "centile_data: a numeric reference column must contain a non-missing value"))
    ref = mean(values)
    isfinite(ref) || throw(ArgumentError(
        "centile_data: a numeric reference column must have a finite mean"))
    return ref
end

function _centile_reference(x::AbstractVector{<:Union{Missing,Bool}})
    values = skipmissing(x)
    isempty(values) && throw(ArgumentError(
        "centile_data: a logical reference column must contain a non-missing value"))
    return _reference_scalar(x)
end

function _centile_reference(x::AbstractVector)
    levels = sort(unique(skipmissing(x)))
    isempty(levels) && throw(ArgumentError(
        "centile_data: a reference column must contain a non-missing level"))
    return first(levels)
end

# The rows of `data` that drmTMB keeps in `object\$data`. Under
# `miss_control(response = "include")` that is every row (a missing predictor is refused at
# fit time). Otherwise: no missing/NaN response and no missing predictor. A response column
# that is absent, or missing in every row, drops nothing.
function _centile_fitted_columns(fit, cols)
    haskey(fit.scales, :response_included) && return cols
    f = fit.formula
    n = Tables.rowcount(cols)
    used = trues(n)
    if haskey(cols, f.response)
        observed = .!_is_response_missing.(cols[f.response])
        any(observed) && (used .&= observed)
    end
    for c in _predictor_columns(f)
        haskey(cols, c) && (used .&= .!ismissing.(cols[c]))
    end
    return all(used) ? cols : _subset_rows_narrowed(cols, used)
end

"""
    centile_data(fit, data; covariate, prob = [0.03, 0.15, 0.5, 0.85, 0.97],
                 dpar = nothing, n = 100) -> NamedTuple

The numbers behind [`centile_chart`](@ref), mirroring drmTMB's `centile_chart()`:
fitted response quantiles over one numeric `covariate`, with every other predictor
held at a reference value (numeric predictors at their mean, logical
predictors at their first observed value, others at their first level), at the fixed-effect estimates ([`predict_parameters`](@ref)).

`data` is the data the model was fitted to; a DRModels fit does not store it (in
drmTMB it is `object\$data`). Reference values and the covariate grid use the rows of
`data` with an observed response and no missing predictor, that is, the rows the fit used.
A fit made with `miss_control(response = "include")` uses every row, including those with a
missing response, as drmTMB does.
The covariate grid follows drmTMB's
`prediction_grid(..., margin = "mean_reference", n = n)`: the sorted unique values
when there are at most `n`, otherwise `n` equally spaced points over the range.

Returns `(x, prob, value, covariate, reference)` in drmTMB's long layout (`x`
repeated for each `prob`); `reference` holds the values of the other predictors.
`dpar` must be `nothing` or `:mu` (univariate fits). Supported families: Gaussian
and Student. A `meta_V(v)` fit is refused: a new response there also needs its own
known sampling variance, which the grid does not have. Model-conditional plug-in
centiles, not a population reference standard.
"""
function centile_data(fit::DrmFit, data; covariate,
                      prob::AbstractVector{<:Real} = [0.03, 0.15, 0.5, 0.85, 0.97],
                      dpar = nothing, n::Integer = 100)
    covariate = Symbol(covariate)
    dpar === nothing || dpar === :mu || throw(ArgumentError(
        "centile_data: `dpar` must be `nothing` or :mu (univariate fits only)"))
    haskey(fit.means, :mu) || throw(ArgumentError("centile_data: univariate fits only"))
    _has_meta_V(fit.formula) && throw(ArgumentError(
        "centile_data: `meta_V(...)` fits are not supported. `sigma` leaves out the known sampling " *
        "variance, so centiles built from it would be too narrow"))
    isempty(prob) && throw(ArgumentError("centile_data: `prob` must hold one or more probabilities"))
    all(p -> 0 < p < 1, prob) || throw(ArgumentError("centile_data: `prob` must lie in (0, 1)"))
    n >= 1 || throw(ArgumentError("centile_data: `n` must be a positive integer"))
    cols = Tables.columntable(data)
    f = fit.formula
    # the columns of the right-hand sides only: in `cbind(y, trials - y)`, `trials` is no predictor
    predictors = setdiff(_formula_data_symbols!(Symbol[], map(last, f.forms)), [f.response, f.response2])
    covariate in predictors || throw(ArgumentError(
        "centile_data: `covariate` :$covariate is not a predictor of this fit " *
        "(predictors: $(join(predictors, ", ")))"))
    for k in predictors
        haskey(cols, k) || throw(ArgumentError(
            "centile_data: predictor :$k is missing from `data`"))
    end
    cols = _centile_fitted_columns(fit, cols)
    xs = _centile_focal_values(cols[covariate], n)
    reference = (; (k => _centile_reference(cols[k]) for k in predictors if k !== covariate)...)
    grid = prediction_grid(reference; (covariate => xs,)...)
    pars = _predict_parameters_zero_re(fit, grid)   # the grid is built here; its group column is a filler
    m = length(xs)
    value = Vector{Float64}(undef, m * length(prob))
    for (j, p) in enumerate(prob), i in 1:m
        value[(j - 1) * m + i] = Distributions.quantile(_centile_dist(fit.family, pars, i), p)
    end
    return (; x = repeat(xs, length(prob)), prob = repeat(Float64.(prob); inner = m), value,
            covariate, reference, kind = :centile)
end

# The curves `centile_chart` draws: one per distinct probability, in increasing order. A repeated
# `prob` repeats the same rows, and drawing them as one line would run it back to the first x.
function _centile_curves(d::NamedTuple)
    length(d.prob) == length(d.x) == length(d.value) || throw(DimensionMismatch(
        "centile curves: prob, x and value must have the same length"))
    return map(sort(unique(d.prob))) do p
        idx = unique(i -> d.x[i], findall(==(p), d.prob))
        (; prob = p, x = Float64.(d.x[idx]), value = Float64.(d.value[idx]))
    end
end

_centile_reference_text(v::Bool) = string(v)
_centile_reference_text(v::Real) = Printf.@sprintf("%.3g", v)
_centile_reference_text(v) = string(v)

# Caption naming the held-predictor reference values shown below `centile_chart`.
function _centile_caption(ref::NamedTuple)
    isempty(keys(ref)) && return "No other covariates in the model."
    items = ["$k = $(_centile_reference_text(v))" for (k, v) in pairs(ref)]
    return "Other covariates held at reference values: " * join(items, ", ") * "."
end
