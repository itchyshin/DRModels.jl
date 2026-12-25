using SpecialFunctions: loggamma

"Supertype of supported distributional-model prior specifications."
abstract type AbstractDrmPrior end

function _prior_name(x, field)
    x isa Union{Symbol,AbstractString} || throw(ArgumentError("prior $field must be a string or symbol"))
    s = String(x)
    !isempty(strip(s)) && !occursin('\0', s) || throw(ArgumentError("prior $field must be a nonempty valid name"))
    return s
end

function _prior_float(x, field)
    x isa Real && !(x isa Bool) && isfinite(x) || throw(ArgumentError("prior $field must be a finite real number"))
    y = Float64(x)
    isfinite(y) || throw(ArgumentError("prior $field is outside the Float64 range"))
    return y
end

function _prior_index(i)
    i isa Integer && !(i isa Bool) && 1 <= i <= typemax(Int) ||
        throw(ArgumentError("prior index must be a positive representable integer"))
    return Int(i)
end

@inline function _prior_theta(theta, index)
    i = _prior_index(index)
    theta isa AbstractVector && checkbounds(Bool, theta, i) ||
        throw(ArgumentError("prior index $i is outside the parameter vector"))
    x = theta[i]
    x isa Real && isfinite(x) || throw(ArgumentError("prior parameter at index $i must be finite"))
    return x
end

"A normal, Student-t, or ridge penalty on coefficients of one distributional predictor."
struct FixedPrior <: AbstractDrmPrior
    kind::Symbol
    dpar::Symbol
    coef::String
    intercept::Union{Nothing,Symbol}
    mean::Float64
    precision::Float64
    constant::Float64
    df::Union{Nothing,Float64}
    function FixedPrior(kind, dpar, coef, intercept, mean, precision, constant, df)
        kind isa Symbol && kind in (:normal, :ridge, :student_t) || throw(ArgumentError("unsupported fixed prior kind $kind"))
        d = Symbol(_prior_name(dpar, "dpar"))
        c = _prior_name(coef, "coefficient")
        inc = intercept === nothing ? nothing : Symbol(_prior_name(intercept, "intercept"))
        if c == "all"
            inc in (:include, :exclude) || throw(ArgumentError("coef = all requires intercept = include or exclude"))
        else
            inc === nothing || throw(ArgumentError("intercept is only valid with coef = all"))
        end
        m = _prior_float(mean, "mean")
        w = _prior_float(precision, "precision")
        k = _prior_float(constant, "constant")
        w >= 0 && (kind === :ridge || w > 0) || throw(ArgumentError("prior precision must be positive except for zero ridge penalties"))
        if kind === :student_t
            ν = _prior_float(df, "degrees of freedom")
            ν > 0 || throw(ArgumentError("Student-t degrees of freedom must be positive"))
        else
            df === nothing || throw(ArgumentError("degrees of freedom are only valid for a Student-t prior"))
            ν = nothing
        end
        new(kind, d, c, inc, m, w, k, ν)
    end
end

# Preserve the internal constructor used by existing normal/ridge and SD-prior
# paths; `df` is meaningful only for `kind === :student_t`.
FixedPrior(kind::Symbol, dpar::Symbol, coef::String, intercept::Union{Nothing,Symbol},
           mean::Float64, precision::Float64, constant::Float64) =
    FixedPrior(kind, dpar, coef, intercept, mean, precision, constant, nothing)

_is_coefficient_prior(p) = p isa FixedPrior

"A Gamma density with respect to a named random-intercept SD."
struct SDGammaPrior <: AbstractDrmPrior
    dpar::Symbol
    group::String
    coef::String
    shape::Float64
    rate::Float64
    function SDGammaPrior(dpar, group, coef, shape, rate)
        d = Symbol(_prior_name(dpar, "dpar"))
        g = _prior_name(group, "group")
        c = _prior_name(coef, "coefficient")
        d === :mu || throw(ArgumentError("SD Gamma prior requires dpar=mu"))
        c == "(Intercept)" || throw(ArgumentError("SD Gamma prior supports only coefficient (Intercept)"))
        a = _prior_float(shape, "SD Gamma shape")
        b = _prior_float(rate, "SD Gamma rate")
        a > 1 || throw(ArgumentError("SD Gamma prior shape must be greater than 1"))
        b > 0 || throw(ArgumentError("SD Gamma prior rate must be positive"))
        new(d, g, c, a, b)
    end
end

"A Gamma density with respect to the natural residual SD of a Gaussian model."
struct ResidualSDGammaPrior <: AbstractDrmPrior
    mean::Float64
    shape::Float64
    rate::Float64
    function ResidualSDGammaPrior(mean, shape, rate)
        μ = _prior_float(mean, "residual SD Gamma mean")
        a = _prior_float(shape, "residual SD Gamma shape")
        b = _prior_float(rate, "residual SD Gamma rate")
        μ > 0 || throw(ArgumentError("residual SD Gamma mean must be positive"))
        a > 1 || throw(ArgumentError("residual SD Gamma shape must be greater than 1"))
        b > 0 || throw(ArgumentError("residual SD Gamma rate must be positive"))
        new(μ, a, b)
    end
end

function _residual_sd_gamma_prior(mean, shape)
    mean isa Real && isfinite(mean) && mean > 0 ||
        throw(ArgumentError("residual SD Gamma mean must be finite and positive"))
    shape isa Real && isfinite(shape) && shape > 1 ||
        throw(ArgumentError("residual SD Gamma shape must be finite and greater than 1"))
    μ, a = _prior_float(mean, "residual SD Gamma mean"), _prior_float(shape, "residual SD Gamma shape")
    rate = a / μ
    isfinite(rate) && rate > 0 ||
        throw(ArgumentError("residual SD Gamma rate must be finite and positive"))
    ResidualSDGammaPrior(μ, a, rate)
end

""""`drm_prior_residual_sd_gamma(; dpar=:sigma, coef="(Intercept)", shape, rate)` specifies a Gamma density on the natural residual SD."""
function drm_prior_residual_sd_gamma(; dpar=:sigma, coef="(Intercept)", shape, rate)
    Symbol(_prior_name(dpar, "dpar")) === :sigma || throw(ArgumentError("residual SD Gamma prior requires dpar=sigma"))
    _prior_name(coef, "coefficient") == "(Intercept)" || throw(ArgumentError("residual SD Gamma prior supports only coef=(Intercept)"))
    rate isa Real && isfinite(rate) && rate > 0 || throw(ArgumentError("residual SD Gamma rate must be finite and positive"))
    shape isa Real && isfinite(shape) && shape > 1 || throw(ArgumentError("residual SD Gamma shape must exceed 1"))
    a, b = _prior_float(shape, "residual SD Gamma shape"), _prior_float(rate, "residual SD Gamma rate")
    mean = a / b
    isfinite(a) && a > 1 && isfinite(b) && b > 0 && isfinite(mean) && mean > 0 ||
        throw(ArgumentError("residual SD Gamma parameters are outside the representable range"))
    return ResidualSDGammaPrior(mean, a, b)
end

"""`drm_prior_sd_gamma(; dpar=:mu, group, coef="(Intercept)", shape, rate)` specifies a Gamma density on the natural random-intercept SD (shape > 1, rate > 0)."""
function drm_prior_sd_gamma(; dpar=:mu, group, coef="(Intercept)", shape, rate)
    d = Symbol(_prior_name(dpar, "dpar")); g = _prior_name(group, "group"); c = _prior_name(coef, "coefficient")
    d === :mu || throw(ArgumentError("SD Gamma prior requires dpar=mu"))
    isempty(g) && throw(ArgumentError("SD Gamma prior requires an exact group name"))
    c == "(Intercept)" || throw(ArgumentError("SD Gamma prior supports only coefficient (Intercept)"))
    shape isa Real && isfinite(shape) && shape > 1 || throw(ArgumentError("SD Gamma prior shape must be finite and greater than 1"))
    rate isa Real && isfinite(rate) && rate > 0 || throw(ArgumentError("SD Gamma prior rate must be finite and positive"))
    a = _prior_float(shape, "SD Gamma shape"); b = _prior_float(rate, "SD Gamma rate")
    isfinite(a) && isfinite(b) && a > 1 && b > 0 || throw(ArgumentError("SD Gamma prior parameters are outside the representable range"))
    return SDGammaPrior(d, g, c, a, b)
end

function _resolve_sd_prior(priors, grp, index)
    sds = filter(p -> p isa SDGammaPrior, priors)
    isempty(sds) && return nothing
    length(sds) == 1 || throw(ArgumentError("duplicate or ambiguous SD Gamma priors"))
    p = only(sds)
    p.dpar === :mu || throw(ArgumentError("SD Gamma prior requires dpar=mu"))
    p.coef == "(Intercept)" || throw(ArgumentError("SD Gamma prior supports only coefficient (Intercept)"))
    isempty(p.group) && throw(ArgumentError("SD Gamma prior requires an exact group name"))
    isfinite(p.shape) && p.shape > 1 || throw(ArgumentError("SD Gamma prior shape must be finite and greater than 1"))
    isfinite(p.rate) && p.rate > 0 || throw(ArgumentError("SD Gamma prior rate must be finite and positive"))
    grp !== nothing && p.group == _prior_name(grp, "group") || throw(ArgumentError("SD Gamma prior group $(p.group) does not match the unique Gaussian mean random intercept"))
    _prior_index(index)
    return (class=:random_effect_sd, dpar=:mu, group=p.group, block=:iid_intercept,
            coef=p.coef, scale=:sd, shape=p.shape, rate=p.rate, index=index)
end

# Resolve by group identity, not prior-list order. Reuse the single-target
# validator so constructor bypasses receive the same checks as the q1 route.
function _resolve_sd_priors(priors, groups, first_index)
    group_names = [_prior_name(g, "group") for g in groups]
    length(unique(group_names)) == length(group_names) || throw(ArgumentError("ambiguous repeated random-intercept group"))
    rows = NamedTuple[]
    seen = Set{String}()
    for p in priors
        p isa SDGammaPrior || continue
        p.group in seen && throw(ArgumentError("duplicate SD Gamma prior for $(p.group)"))
        push!(seen, p.group)
        i = findfirst(==(p.group), group_names)
        i === nothing && throw(ArgumentError("SD Gamma prior group $(p.group) does not match a Gaussian mean random intercept"))
        start = _prior_index(first_index)
        start <= typemax(Int) - (i - 1) || throw(ArgumentError("SD Gamma prior index overflows Int"))
        push!(rows, _resolve_sd_prior([p], group_names[i], start + (i - 1)))
    end
    rows
end

function _resolve_residual_correlation_prior(priors, index::Int)
    priors isa AbstractVector && all(p -> p isa CorrelationLKJPrior, priors) ||
        throw(ArgumentError("the bivariate residual route currently accepts only an LKJ prior on rho12"))
    length(priors) == 1 || throw(ArgumentError("the bivariate residual route requires exactly one rho12 LKJ prior"))
    p = only(priors)
    p.dpar === :rho12 && p.scale === :natural_correlation &&
        p.coef == "(Intercept)" && isempty(p.group) && isempty(p.from_coef) && isempty(p.to_coef) ||
        throw(ArgumentError("the bivariate residual route requires a constant rho12 natural-correlation LKJ target"))
    isfinite(p.eta) && p.eta > 1 || throw(ArgumentError("LKJ eta must be finite and greater than 1"))
    _prior_index(index)
    guard = DRM_RHO12_PRIOR_GUARD
    log_normalizer = _lkj_log_normalizer(p.eta, guard)
    return (class=:residual_correlation, dpar=:rho12, block=:bivariate_residual,
            coef="(Intercept)", scale=:natural_correlation, eta=p.eta,
            guard=guard, support_guard=guard, log_normalizer=log_normalizer,
            index=index)
end

function _residual_correlation_prior_value(row, theta)
    rho = row.guard * tanh(_prior_theta(theta, row.index))
    return _lkj_negative_log_prior(row.eta, rho, row.guard)
end

function _sd_prior_value(row, theta)
    x = _prior_theta(theta, row.index)
    row.shape isa Real && isfinite(row.shape) && row.shape > 1 || throw(ArgumentError("SD Gamma shape must be finite and greater than 1"))
    row.rate isa Real && isfinite(row.rate) && row.rate > 0 || throw(ArgumentError("SD Gamma rate must be finite and positive"))
    value = row.rate * exp(x) - (row.shape - 1) * x - row.shape * log(row.rate) + loggamma(row.shape)
    isnan(value) && throw(DomainError(x, "SD Gamma penalty is undefined at this parameter"))
    return value
end

function _fixed_prior(kind, dpar, coef, intercept, mean, precision, constant; df=nothing)
    d = Symbol(_prior_name(dpar, "dpar")); c = _prior_name(coef, "coefficient")
    inc = intercept === nothing ? nothing : Symbol(_prior_name(intercept, "intercept"))
    mean = _prior_float(mean, "mean")
    precision = _prior_float(precision, "precision")
    constant = _prior_float(constant, "constant")
    if c == "all"
        inc in (:include, :exclude) || throw(ArgumentError("coef = all requires intercept = include or exclude"))
    elseif inc !== nothing
        throw(ArgumentError("intercept is only valid with coef = all"))
    end
    isfinite(mean) && isfinite(precision) && precision >= 0 ||
        throw(ArgumentError("prior mean and precision must be finite; precision must be nonnegative"))
    if kind === :student_t
        df isa Real && isfinite(df) && df > 0 && precision > 0 && isfinite(constant) ||
            throw(ArgumentError("Student-t prior requires finite positive scale and degrees of freedom"))
    else
        df === nothing || throw(ArgumentError("degrees of freedom are only valid for a Student-t prior"))
    end
    return FixedPrior(kind, d, c, inc, Float64(mean), Float64(precision), Float64(constant),
                      df === nothing ? nothing : Float64(df))
end

"""`drm_prior_normal(; dpar, coef, mean=0, sd, intercept=nothing)` specifies a normal coefficient density."""
function drm_prior_normal(; dpar, coef, mean=0, sd, intercept=nothing)
    sd isa Real && isfinite(sd) && sd > 0 || throw(ArgumentError("normal prior sd must be finite and positive"))
    precision = inv(_prior_float(sd, "normal sd")^2)
    isfinite(precision) && precision > 0 || throw(ArgumentError("normal prior sd is outside the representable precision range"))
    _fixed_prior(:normal, dpar, coef, intercept, mean, precision, log(sd) + 0.5log(2π))
end

"""`drm_prior_ridge(; dpar, coef, lambda, intercept=nothing)` specifies `lambda * beta^2 / 2`."""
function drm_prior_ridge(; dpar, coef, lambda, intercept=nothing)
    _fixed_prior(:ridge, dpar, coef, intercept, 0, lambda, 0)
end

"""`drm_prior_student_t(; dpar, coef, location=0, scale, df, intercept=nothing)` specifies a normalized Student-t coefficient density."""
function drm_prior_student_t(; dpar, coef, location=0, scale, df, intercept=nothing)
    scale isa Real && isfinite(scale) && scale > 0 ||
        throw(ArgumentError("Student-t prior scale must be finite and positive"))
    df isa Real && isfinite(df) && df > 0 ||
        throw(ArgumentError("Student-t prior degrees of freedom must be finite and positive"))
    s = _prior_float(scale, "Student-t scale"); ν = _prior_float(df, "Student-t degrees of freedom")
    ν > 0 || throw(ArgumentError("Student-t degrees of freedom are outside the representable range"))
    precision = inv(s^2)
    isfinite(precision) && precision > 0 ||
        throw(ArgumentError("Student-t prior scale is outside the representable precision range"))
    location = _prior_float(location, "Student-t location")
    normalizer = log(s) + 0.5 * log(ν * π) + loggamma(ν / 2) - loggamma((ν + 1) / 2)
    isfinite(normalizer) || throw(ArgumentError("Student-t prior normalizer is not finite"))
    _fixed_prior(:student_t, dpar, coef, intercept, location, precision, normalizer; df=ν)
end

"""`drm_priors(p...)` collects fixed-effect and supported random-effect SD priors for `drm(...; priors=...)`."""
drm_priors(p::AbstractDrmPrior...) = collect(p)

function _resolve_fixed_priors(priors, names, intercepts)
    priors isa AbstractVector && all(_is_coefficient_prior, priors) || throw(ArgumentError("priors must be created by drm_priors"))
    blocks = Dict(names); offsets = Dict{Symbol,Int}(); offset = 0
    for (d, n) in names
        d isa Symbol || throw(ArgumentError("prior design dpar must be a symbol"))
        _prior_name(d, "dpar")
        haskey(offsets, d) && throw(ArgumentError("duplicate prior design block $d"))
        n isa AbstractVector || throw(ArgumentError("prior design coefficient names must be a vector"))
        for name in n
            _prior_name(name, "coefficient")
        end
        offsets[d] = offset; offset += length(n)
    end
    rows = NamedTuple[]; seen = Set{Tuple{Symbol,Int}}()
    for prior in priors
        haskey(blocks, prior.dpar) || throw(ArgumentError("unknown prior dpar $(prior.dpar)"))
        nms = [_prior_name(name, "coefficient") for name in blocks[prior.dpar]]
        iint = get(intercepts, prior.dpar, nothing)
        if iint !== nothing
            iint isa Integer && !(iint isa Bool) && 1 <= iint <= length(nms) ||
                throw(ArgumentError("invalid intercept index for $(prior.dpar)"))
        end
        idx = prior.coef == "all" ? [i for i in eachindex(nms) if prior.intercept === :include || i != iint] : findall(==(prior.coef), nms)
        isempty(idx) && throw(ArgumentError("prior selection $(prior.dpar):$(prior.coef) matched no coefficient"))
        prior.coef == "all" || length(idx) == 1 ||
            throw(ArgumentError("prior selection $(prior.dpar):$(prior.coef) matches $(length(idx)) columns with the same name; rename the columns so that the prior selects one"))
        for i in idx
            key = (prior.dpar, i)
            key in seen && throw(ArgumentError("overlapping prior selection for $(prior.dpar):$(nms[i])"))
            push!(seen, key)
            push!(rows, (class=:fixef, scale=:link, dpar=prior.dpar, coef=nms[i], index=offsets[prior.dpar]+i,
                         matrix_column=i, mean=prior.mean, sd=prior.precision == 0 ? Inf : inv(sqrt(prior.precision)), precision=prior.precision, constant=prior.constant,
                         kind=prior.kind, location=prior.mean,
                         scale_parameter=prior.kind === :student_t ? inv(sqrt(prior.precision)) : nothing,
                         df=prior.df, reason=prior.coef == "all" ? :all : :exact))
        end
    end
    rows
end

function _fixed_prior_value(rows, theta)
    theta isa AbstractVector || throw(ArgumentError("prior parameters must be a vector"))
    sum((_fixed_prior_row_value(r, theta) for r in rows); init=zero(eltype(theta)))
end

@inline function _fixed_prior_row_value(r, theta)
    r.kind === :residual_sd_gamma && return _sd_prior_value(r, theta)
    x = _prior_theta(theta, r.index)
    r.kind isa Symbol && r.kind in (:normal, :ridge, :student_t) || throw(ArgumentError("unsupported fixed prior kind $(r.kind)"))
    all(v -> v isa Real && !(v isa Bool) && isfinite(v), (r.mean, r.constant, r.precision)) &&
        (r.kind === :ridge ? r.precision >= 0 : r.precision > 0) ||
        throw(ArgumentError("fixed prior parameters must be finite with positive precision except for zero ridge penalties"))
    if r.kind === :student_t
        r.df isa Real && isfinite(r.df) && r.df > 0 && r.precision > 0 ||
            throw(ArgumentError("Student-t prior requires positive finite precision and degrees of freedom"))
        return r.constant + 0.5 * (r.df + 1) * log1p(r.precision * (x - r.mean)^2 / r.df)
    end
    # Skip the quadratic for zero ridge precision, even for very large finite x.
    return r.precision == 0 ? r.constant : 0.5 * r.precision * (x - r.mean)^2 + r.constant
end

function _resolve_residual_sd_prior(priors, names)
    targets = filter(p -> p isa ResidualSDGammaPrior, priors)
    isempty(targets) && return nothing
    length(targets) == 1 || throw(ArgumentError("duplicate or ambiguous residual SD Gamma priors"))
    blocks = Dict(names)
    haskey(blocks, :sigma) && blocks[:sigma] == ["(Intercept)"] ||
        throw(ArgumentError("residual SD Gamma priors require an intercept-only Gaussian sigma model"))
    offsets = Dict{Symbol,Int}(); offset = 0
    for (d, nms) in names
        haskey(offsets, d) && throw(ArgumentError("duplicate residual SD prior design block $d"))
        offsets[d] = offset
        offset += length(nms)
    end
    p = only(targets)
    row = (class=:residual_sd, kind=:residual_sd_gamma, dpar=:sigma,
           group="", block=:gaussian_residual, coef="(Intercept)", scale=:natural_sd, mean=p.mean,
           shape=p.shape, rate=p.rate, index=offsets[:sigma] + 1)
    return row
end

function _resolve_residual_sd_priors(priors, names, intercepts)
    row = _resolve_residual_sd_prior(priors, names)
    row === nothing && return NamedTuple[]
    i = get(intercepts, :sigma, nothing)
    i isa Integer && !(i isa Bool) && i == 1 || throw(ArgumentError("residual SD Gamma prior requires a sigma intercept"))
    return [row]
end

function _prior_gradient(row, theta)
    x = _prior_theta(theta, row.index)
    row.kind isa Symbol && row.kind in (:normal, :ridge, :student_t, :residual_sd_gamma) ||
        throw(ArgumentError("unsupported fixed prior kind $(row.kind)"))
    if row.kind === :student_t
        δ = x - row.mean
        return (row.df + 1) * row.precision * δ / (row.df + row.precision * δ^2)
    elseif row.kind === :residual_sd_gamma
        return row.rate * exp(x) - (row.shape - 1)
    end
    row.precision == 0 && return zero(x * row.precision)
    return row.precision * (x - row.mean)
end

# Inspect the applied StatsModels terms, rather than guessing intercepts from
# factor columns or substrings in their labels.
function _fixed_intercept_index(f, dpar, rhs, names; cache=f.schema_cache)
    applied = apply_schema(FormulaTerm(Term(f.response), rhs), cache[][dpar], StatisticalModel)
    StatsModels.hasintercept(applied) || return nothing
    i = findfirst(==("(Intercept)"), names)
    i === nothing && throw(ArgumentError("cannot identify the fitted intercept for $dpar"))
    return i
end

function _reject_sd_missing_predictors(f, data, priors)
    any(p -> p isa SDGammaPrior, priors) || return nothing
    Tables.istable(data) || return nothing
    cols = Tables.columntable(data)
    for c in _predictor_columns(f)
        haskey(cols, c) && any(ismissing, cols[c]) &&
            throw(ArgumentError("SD priors require complete predictors (missing in $c)"))
    end
    return nothing
end

include("prior_table.jl")

"""
    drm_resolve_priors(formula, family = Gaussian(); data, priors)
    drm_resolve_priors(formula, family, data, priors)

drmTMB-named prior preview (`drmTMB` `R/fixed-priors-workflow.R`, `drm_resolve_priors()`).
It forwards to [`resolve_priors`](@ref). As in drmTMB, `family` may be omitted,
and is then `Gaussian()`, when `data` and `priors` are named. The positional
four-argument form follows the R argument order.
"""
drm_resolve_priors(formula, family = Gaussian(); data, priors) =
    resolve_priors(formula, family; data = data, priors = priors)
drm_resolve_priors(formula, family, data, priors) =
    drm_resolve_priors(formula, family; data = data, priors = priors)

"""
    resolve_priors(formula, family; data, priors)

Preview the exact fitted columns and prior precision without optimizing. The
route covers complete-response Gaussian models with fixed effects and up to two
distinct mean random intercepts, and fixed-effect binomial logit models. Normal
coefficient priors also support a Gaussian phylogenetic mean intercept with a
matching phylogenetic SD regression. Preview checks group-level SD predictors
but tree-label matching requires fitting with a tree. Priors refer to predictor
coefficients and depend on units and coding. `priors` may also be a
Tables.jl-compatible prior table with `prior`, `class`, and `coef` columns;
see the prior guide for supported distributions, selectors, and scale conventions.
"""
function _resolve_priors_native(f, fam; data, priors)
    table_rows = Tables.istable(priors) ? _parse_prior_table(priors) : nothing
    table_rows !== nothing || (priors isa AbstractVector && all(p -> p isa AbstractDrmPrior, priors)) ||
        throw(ArgumentError("priors must be created by drm_priors or supplied as a prior table"))
    sd_intent = table_rows !== nothing && any(r -> r.class == "ranef_sd", table_rows)
    residual_sd_intent = table_rows === nothing ?
        (priors isa AbstractVector && any(p -> p isa ResidualSDGammaPrior, priors)) :
        any(r -> r.class == "residual_sd", table_rows)
    correlation_intent = table_rows === nothing ?
        (priors isa AbstractVector && any(p -> p isa CorrelationLKJPrior && p.dpar === :mu, priors)) :
        any(r -> r.class == "correlation" && r.dpar == "mu", table_rows)
    f isa DrmFormula && (fam isa Gaussian || (fam isa Binomial && fam.link === :logit)) ||
        throw(ArgumentError("resolve_priors supports Gaussian and fixed-effect binomial logit models"))
    residual_sd_intent && !(fam isa Gaussian) &&
        throw(ArgumentError("residual_sd priors require a Gaussian model"))
    _has_joint_mi(f) && throw(ArgumentError("resolve_priors does not support missing-predictor models"))
    normal_only = table_rows === nothing ?
        (priors isa AbstractVector && all(p -> p isa FixedPrior && p.kind === :normal, priors)) :
        all(r -> r.class == "fixef" && r.kind === :normal, table_rows)
    forms = Dict(f.forms)
    markers = haskey(forms, :mu) ? _collect_structured(forms[:mu]) : Tuple{Symbol,Symbol}[]
    phylo_preview = fam isa Gaussian && normal_only && length(f.forms) == 3 &&
        isempty(_sd_parts(f)) && length(_sdphylo_parts(f)) == 1 && length(markers) == 1 &&
        only(markers)[1] === :phylo && first(only(_sdphylo_parts(f))) === only(markers)[2]
    (isempty(_sd_parts(f)) && isempty(_sdphylo_parts(f))) || phylo_preview ||
        throw(ArgumentError("resolve_priors does not support SD formulas"))
    for response in _formula_responses(f)
        response === nothing && continue
        (sd_intent || residual_sd_intent || (table_rows === nothing && any(p -> p isa Union{SDGammaPrior,ResidualSDGammaPrior}, priors))) && any(ismissing, _response_column(data, response)) && throw(ArgumentError("SD priors require complete responses"))
        _complete_response(_response_column(data, response)) || throw(ArgumentError("resolve_priors requires complete responses"))
    end
    if sd_intent || residual_sd_intent
        cols = Tables.columntable(data)
        for c in _predictor_columns(f)
            haskey(cols, c) && any(ismissing, cols[c]) && throw(ArgumentError("SD priors require complete predictors (missing in $c)"))
        end
    elseif table_rows === nothing
        _reject_sd_missing_predictors(f, data, priors)
    end
    dat = fam isa Gaussian ? _drop_missing_predictor_rows(f, data) : data
    length(_table_column(dat, f.response)) == length(_table_column(data, f.response)) ||
        throw(ArgumentError("resolve_priors requires complete predictors"))
    if phylo_preview
        grp, sd_rhs = only(_sdphylo_parts(f))
        idx, n_groups = _group_index(_table_column(dat, grp); col=grp)
        _sd_group_design(f.response, sd_rhs, dat, idx, n_groups, grp)
    end
    forms = Dict(f.forms); dpars = fam isa Gaussian ? (:mu, :sigma) : (:mu,)
    names = Pair{Symbol,Vector{String}}[]; intercepts = Dict{Symbol,Union{Nothing,Int}}()
    cache = Ref(Dict{Symbol,Any}())
    sd_groups = Symbol[]
    sd_group_indices = Vector{Int}[]
    correlation_groups = String[]
    correlation_slope = nothing
    function re_kind_or_unsupported(term)
        try
            first(_re_kind(term))
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
            :unsupported
        end
    end
    for d in dpars
        rhs, re, meta, structured, structured_slope, temporal_term, structured_sd_slope = _split_ranef(forms[d]; allow_temporal=true)
        allowed_re = fam isa Gaussian && d === :mu && 1 <= length(re) <= 2 && all(r -> re_kind_or_unsupported(r[1]) === :intercept, re)
        allowed_q2 = correlation_intent && fam isa Gaussian && d === :mu && length(re) == 1 &&
            re_kind_or_unsupported(first(re)[1]) === :corr
        allowed_phylo = phylo_preview && d === :mu && structured == only(markers) && isempty(re)
        (isempty(re) || allowed_re || allowed_q2) && meta === nothing &&
            (structured === nothing || allowed_phylo) && structured_slope === nothing &&
            temporal_term === nothing && structured_sd_slope === nothing ||
            throw(ArgumentError("resolve_priors supports up to two distinct Gaussian mean random intercepts, one ordinary Gaussian q=2 intercept/slope correlation target, or one phylogenetic SD-regression route"))
        if d === :sigma && residual_sd_intent
            (isempty(re) && structured === nothing && isempty(_collect_structured(forms[d]))) ||
                throw(ArgumentError("residual SD Gamma prior supports only a constant Gaussian sigma model"))
        end
        if allowed_re
            for (_, grp) in re
                push!(sd_groups, grp)
                idx, _ = _group_index(_table_column(dat, grp); col=grp)
                push!(sd_group_indices, idx)
            end
            length(sd_group_indices) == 2 && sd_group_indices[1] == sd_group_indices[2] && throw(ArgumentError("two random-intercept groups have identical partitions and their SDs cannot be identified separately"))
        end
        if allowed_q2
            (rl, grp) = only(re)
            kind, var = _re_kind(rl)
            kind === :corr && var !== nothing || throw(ArgumentError("random-effect LKJ priors require one ordinary (1 + x | group) block"))
            all(v -> v isa Real && isfinite(v), _table_column(dat, f.response)) ||
                throw(ArgumentError("random-effect correlation priors require finite responses"))
            all(v -> v isa Real && isfinite(v), _table_column(dat, var)) ||
                throw(ArgumentError("random-effect correlation priors require finite slope predictors"))
            push!(correlation_groups, String(grp))
            correlation_slope = String(var)
        end
        rhs, _ = _extract_offset(rhs)
        _, X, nms = _design(f.response, rhs, dat; schema_cache=cache, schema_key=d)
        allowed_q2 && all(isfinite, X) || !allowed_q2 ||
            throw(ArgumentError("random-effect correlation priors require finite design predictors"))
        rank(X) == size(X, 2) || throw(ArgumentError("resolve_priors requires full-rank design matrices"))
        push!(names, d => nms)
        intercepts[d] = _fixed_intercept_index(f, d, rhs, nms; cache=cache)
    end
    table_rows === nothing || (priors = _prior_table_specs(table_rows, vcat(String.(sd_groups), correlation_groups)))
    priors isa AbstractVector && all(p -> p isa Union{FixedPrior,SDGammaPrior,ResidualSDGammaPrior,CorrelationLKJPrior}, priors) || throw(ArgumentError("priors must be created by drm_priors"))
    fixed = AbstractDrmPrior[p for p in priors if _is_coefficient_prior(p)]
    rows = _resolve_fixed_priors(fixed, names, intercepts)
    table_rows !== nothing && any(r -> r.coef == "all", rows) &&
        throw(ArgumentError("prior tables cannot select a coefficient literally named all"))
    sds = _resolve_sd_priors(priors, sd_groups, sum(length(last(n)) for n in names) + 1)
    residual_sds = _resolve_residual_sd_priors(priors, names, intercepts)
    any(r -> any(f -> f.index == r.index, rows), residual_sds) &&
        throw(ArgumentError("residual_sd prior overlaps a fixed-effect prior on sigma:(Intercept)"))
    any(p -> p isa CorrelationLKJPrior && p.dpar === :rho12, priors) &&
        throw(ArgumentError("a rho12 LKJ prior needs a bivariate Gaussian model; this univariate model has no residual correlation"))
    corr_specs = CorrelationLKJPrior[p for p in priors if p isa CorrelationLKJPrior && p.dpar === :mu]
    correlation_rows = NamedTuple[]
    if !isempty(corr_specs)
        length(corr_specs) == 1 || throw(ArgumentError("the Gaussian q=2 route accepts exactly one random-effect correlation LKJ prior"))
        p = only(corr_specs)
        length(correlation_groups) == 1 && p.group == only(correlation_groups) ||
            throw(ArgumentError("random-effect LKJ group $(p.group) does not match the unique ordinary Gaussian q=2 block"))
        p.from_coef == "(Intercept)" && p.to_coef == correlation_slope ||
            throw(ArgumentError("random-effect LKJ coefficient pair does not match the unique Gaussian q=2 block"))
        guard = DRM_Q2_CORRELATION_PRIOR_GUARD
        log_normalizer = _lkj_log_normalizer(p.eta, guard)
        push!(correlation_rows, (class=:random_effect_correlation, dpar=:mu,
            group=p.group, block=:gaussian_q2, from_coef=p.from_coef,
            to_coef=p.to_coef, scale=:natural_correlation, eta=p.eta,
            guard=guard, support_guard=guard, log_normalizer=log_normalizer,
            index=sum(length(last(n)) for n in names) + 1))
    elseif correlation_intent
        throw(ArgumentError("random-effect LKJ prior requires exactly one ordinary Gaussian q=2 intercept/slope block"))
    end
    vcat(rows, sds, residual_sds, correlation_rows)
end
