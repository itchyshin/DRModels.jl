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

# drmTMB's drm_quantile_residual_qq_data(): one row per (realization, rank) with the
# sorted finite residual, its N(0,1) order-statistic quantile qnorm(ppoints(m)) and
# their difference.
function _quantile_residual_qq_data(fit::DrmFit, seed, nsim::Integer, response, caller)
    nsim >= 1 || throw(ArgumentError("$caller: `nsim` must be a positive integer (got $nsim)"))
    response === nothing || throw(ArgumentError(
        "$caller: `response` must be `nothing`; DRModels quantile residuals are univariate-only " *
        "(drmTMB's `response = 1 | 2` selects a biv_gaussian margin)"))
    rng = seed === nothing ? Random.default_rng() : Random.MersenneTwister(seed)
    sim = Int[]; rank = Int[]; theoretical = Float64[]; sample = Float64[]
    for j in 1:nsim
        z = residuals(fit; type = :quantile, rng)
        zz = sort(Float64.(filter(isfinite, z)))
        m = length(zz)
        append!(sim, fill(j, m))
        append!(rank, 1:m)
        append!(theoretical, Distributions.quantile.(Distributions.Normal(), _ppoints(m)))
        append!(sample, zz)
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
    worm_data(fit; seed = nothing, nsim = 1, response = nothing) -> NamedTuple

The numbers behind [`worm_plot`](@ref), mirroring drmTMB's `worm_plot()` data
(`drm_quantile_residual_qq_data()`). Returns `(sim, rank, theoretical, sample,
deviation, kind = :worm)`: one entry per (realization, rank), where `sample` is the
sorted finite randomized quantile residual ([`residuals`](@ref) with
`type = :quantile`), `theoretical` is `quantile(Normal(), ppoints(m))` with R's
`ppoints` rule, and `deviation = sample - theoretical` is what the worm plot draws.

`nsim` realizations are drawn from one RNG seeded with `seed` (or the default RNG).
For continuous families without atoms every realization is identical. Random draws
for discrete families use Julia's RNG stream, so they match drmTMB only in
distribution, not draw for draw. `response` must be `nothing`: quantile residuals
are univariate-only here.

Fixed-effect adequacy only: a flat worm is "no detectable departure from N(0,1)",
not a validity or calibration claim.
"""
function worm_data(fit::DrmFit; seed = nothing, nsim::Integer = 1, response = nothing)
    return (; _quantile_residual_qq_data(fit, seed, nsim, response, "worm_data")..., kind = :worm)
end

"""
    qq_data(fit; seed = nothing, nsim = 1, response = nothing) -> NamedTuple

The numbers behind [`qq_plot`](@ref): the same table as [`worm_data`](@ref) (drmTMB's
`drm_quantile_residual_qq_data()`), tagged `kind = :qq`. The QQ plot draws `sample`
against `theoretical` with the `y = x` reference line.
"""
function qq_data(fit::DrmFit; seed = nothing, nsim::Integer = 1, response = nothing)
    return (; _quantile_residual_qq_data(fit, seed, nsim, response, "qq_data")..., kind = :qq)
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
                 dpar = nothing, n = 100, rule = :native) -> NamedTuple
    centile_data(fit; covariate, rule = :drmtmb, ...) -> NamedTuple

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
The native rule supports univariate Gaussian and Student fits with
`dpar=nothing` or `:mu`. A `meta_V(v)` fit needs a known sampling variance for
each new response, which this grid lacks. These centiles describe the fitted
model. They do not establish a population reference standard.

With `rule=:drmtmb`, use the fitted response distribution, including its point
masses and truncation. For a bivariate Gaussian, `dpar=:mu1` (default) or
`:mu2` selects the margin. Binomial models need a `trials` predictor on the grid.
Use distinct probabilities. You can omit the table only if the fit already
carries a predictor snapshot.
"""
centile_data(fit::DrmFit; rule=:drmtmb, kwargs...) =
    centile_data(fit, nothing; rule, kwargs...)

function centile_data(fit::DrmFit, data; covariate,
                      prob = [0.03, 0.15, 0.5, 0.85, 0.97],
                      dpar = nothing, n::Integer = 100, rule=:native)
    rule === :drmtmb && return _centile_data_drmtmb(fit, data; covariate, prob, dpar, n)
    rule === :native || throw(ArgumentError("`rule` must be :native or :drmtmb"))
    data === nothing && throw(ArgumentError("supply the fitted table for the native centile rule"))
    prob isa AbstractVector{<:Real} ||
        throw(TypeError(:centile_data, "prob", AbstractVector{<:Real}, prob))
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
    return _centile_rows(xs, prob, value, covariate, reference)
end

function _centile_rows(xs, prob, value, covariate, reference)
    m = length(xs)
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

# Read the shared prediction-grid snapshot (ledger _GRID_REFERENCE_KEY).
# Ordinary fits on main retain only a predictor digest. Never cache the
# table here: use the caller's fitted rows and check them against that digest.
function _centile_grid_columns(fit, data, predictors)
    f = fit.formula
    if data === nothing
        stored = get(f.schema_cache[], :__r_prediction_grid_reference__, nothing)
        stored === nothing && throw(ArgumentError("supply the fitted data as the second argument"))
        return stored.reference
    end
    cols = Tables.columntable(data)
    if f isa DrmFormula
        cols = _centile_fitted_columns(fit, cols)
    elseif haskey(cols, f.response1) && haskey(cols, f.response2)
        mask = _used_row_masks(f, cols)
        keep = _partly_observed_fit(fit) ? mask.partial : mask.complete
        all(keep) || (cols = _subset_rows_narrowed(cols, keep))
    end
    digest = _predictor_digest(fit)
    for key in predictors
        haskey(cols, key) || throw(ArgumentError("centile_data: missing predictor $key"))
        if digest !== nothing && haskey(digest, key) && !haskey(fit.scales, :response_included)
            _column_digest(cols[key], eachindex(cols[key])) == digest[key] ||
                throw(ArgumentError("the fitted rows for predictor $key do not match"))
        end
    end
    return cols
end

function _centile_data_drmtmb(fit, data; covariate, prob, dpar, n)
    probs = prob isa Real ? (prob,) : prob
    probs isa Union{Tuple,AbstractVector} && !isempty(probs) &&
        all(p -> p isa Real && 0 < Float64(p) < 1, probs) ||
        throw(ArgumentError("centile_data: probabilities must lie strictly between 0 and 1"))
    probs = collect(Float64, probs)
    allunique(probs) || throw(ArgumentError("centile_data: duplicate centile labels"))
    covariate isa Union{AbstractString,Symbol} && !isempty(String(covariate)) ||
        throw(ArgumentError("centile_data: specify one predictor name"))
    covariate = Symbol(covariate)
    f = fit.formula
    f isa Union{DrmFormula,BivariateDrmFormula} ||
        throw(ArgumentError("centile_data: the fit must retain its formula"))
    f isa DrmFormula && _has_meta_V(f) && throw(ArgumentError(
        "centile_data: meta_V fits need a known sampling variance on the grid"))
    predictors = intersect(_predictor_columns(f), _formula_predictor_symbols(f))
    covariate in predictors || throw(ArgumentError("centile_data: $covariate is not a fitted predictor"))
    cols = _centile_grid_columns(fit, data, predictors)
    xs = _centile_focal_values(cols[covariate], n)
    reference = (; (k => _centile_reference(cols[k]) for k in predictors if k !== covariate)...)
    grid = prediction_grid(reference; (covariate => xs,)...)
    pars = _predict_parameters_zero_re(fit, grid)
    dpar isa Union{Nothing,Symbol,AbstractString} ||
        throw(ArgumentError("centile_data: specify one distributional parameter"))
    parameter = dpar === nothing ? (f isa BivariateDrmFormula ? :mu1 : :mu) : Symbol(dpar)
    if f isa BivariateDrmFormula
        fit.family isa Gaussian && parameter in (:mu1, :sigma1, :mu2, :sigma2) ||
            throw(ArgumentError("centile_data: select a Gaussian response margin with mu1 or mu2"))
        location, scale = parameter in (:mu1, :sigma1) ? (:mu1, :sigma1) : (:mu2, :sigma2)
        pars = Dict(:mu => pars[location], :sigma => pars[scale])
    elseif !haskey(pars, parameter)
        throw(ArgumentError("centile_data: unknown distributional parameter $parameter"))
    end
    if fit.family isa Union{Binomial,BetaBinomial}
        haskey(grid, :trials) && all(t -> isinteger(t) && t > 0, grid.trials) ||
            throw(ArgumentError("centile_data: the grid needs the number of trials for every new row"))
        pars[:trials] = grid.trials
    end
    value = Matrix{Float64}(undef, length(xs), length(probs))
    for i in eachindex(xs)
        q = _centile_quantile(fit, pars, i)
        value[i, :] .= q.(probs)
    end
    return _centile_rows(xs, probs, vec(value), covariate, reference)
end

# Build one inverse CDF per grid row. The ordinary component uses the same
# parameter conventions as the conditional quantile residuals.
function _centile_quantile(fit, pars, i)
    fam = fit.family
    mu = pars[:mu][i]
    if fam isa CumulativeLogit
        cumulative = _logistic.(fit.scales[:ordinal_cuts] .- mu)
        return p -> searchsortedfirst(cumulative, p)
    elseif fam isa SkewNormal
        return _centile_skew(mu, pars[:sigma][i], pars[:nu][i])
    elseif fam isa Tweedie
        return _centile_tweedie(mu, pars[:sigma][i], pars[:nu][i])
    end
    base = _conditional_dist(fam isa ZeroOneBeta ? Beta() : fam, i;
                             μ=pars[:mu], scales=pars, obs=nothing,
                             gamma_sigma_is_shape=_gamma_sigma_is_shape(fit))
    if fam isa ZeroOneBeta
        zoi, coi = pars[:zoi][i], pars[:coi][i]
        zero = zoi * (1 - coi)
        return p -> p <= zero ? 0.0 : p >= 1 - zoi * coi ? 1.0 :
            Distributions.quantile(base, clamp((p - zero) / (1 - zoi), 0.0, 1.0))
    elseif haskey(pars, :hu) || fam isa Union{TruncatedPoisson,TruncatedNegBinomial2}
        hu = haskey(pars, :hu) ? pars[:hu][i] : 0.0
        # Invert the positive tail directly so a tiny mean cannot round
        # the adjusted lower-tail probability to one.
        positive = Distributions.ccdf(base, 0)
        return function (p)
            p <= hu && return 0
            positive == 0 && return 1
            return max(1, Distributions.cquantile(base, positive * ((1-p)/(1-hu))))
        end
    elseif haskey(pars, :zi)
        zi = pars[:zi][i]
        return p -> p <= zi ? 0 : Distributions.quantile(base, (p - zi) / (1 - zi))
    end
    return p -> Distributions.quantile(base, p)
end

# Invert on the smaller tail, as in the shared distribution ledger.
function _centile_bisect(below, lo, hi)
    for _ in 1:56
        mid = (lo + hi) / 2
        if below(mid)
            lo = mid
        else
            hi = mid
        end
    end
    return (lo + hi) / 2
end

function _centile_skew(mu, sigma, nu)
    shift = sqrt(2 / π) * nu / hypot(1, nu)
    omega = sigma / sqrt(1 - shift^2)
    xi = mu - omega * shift
    # Integrate in standard units. Reflection avoids subtracting a tiny
    # upper-tail area from one on the right of the location.
    left, right = Distributions.SkewNormal(nu), Distributions.SkewNormal(-nu)
    area(d, z) = first(QuadGK.quadgk(x -> Distributions.pdf(d, x), -40.0, z; rtol=1e-10))
    return function (p)
        below(z) = z <= 0 ? area(left, z) < p : area(right, -z) > 1 - p
        return xi + omega * _centile_bisect(below, -40.0, 40.0)
    end
end

function _centile_tweedie(mu, sigma, nu)
    power = abs(nu - 1.5) <= 1e-4 ? 1.5 : nu
    rate = mu^(2 - power) / (sigma^2 * (2 - power))
    shape = (2 - power) / (power - 1)
    scale = sigma^2 * (power - 1) * mu^(power - 1)
    all(v -> isfinite(v) && v > 0, (rate, shape, scale)) ||
        throw(ArgumentError("centile_data: invalid Tweedie compound-Poisson parameters"))
    poisson = Distributions.Poisson(rate)
    atom = Distributions.pdf(poisson, 0)
    # Exclude the atom and omit at most 1e-14 Poisson mass on either side.
    lower = max(1, Distributions.quantile(poisson, 1e-14))
    upper = Distributions.quantile(poisson, 1 - 1e-14)
    upper - lower < 100_000 || throw(ArgumentError("too many Tweedie mixture components"))
    components = [(Distributions.pdf(poisson, k), Distributions.Gamma(k*shape, scale))
                  for k in lower:upper]
    return function (p)
        p <= atom && return 0.0
        below(y) = p > .5 ?
            sum(w * Distributions.ccdf(d, y) for (w, d) in components) > 1-p :
            atom + sum(w * Distributions.cdf(d, y) for (w, d) in components) < p
        hi = mu + 8 * sigma * mu^(power/2)
        while below(hi)
            hi *= 2
            isfinite(hi) || return Inf
        end
        return _centile_bisect(below, 0.0, hi)
    end
end
