# objective_at — drmTMB's unpenalized NLL at a public coefficient point
# (man/objective_at.Rd). Labels use the same `fixef:<parameter>:<coef>`
# vocabulary as the R bridge. The fit is not mutated and nothing is refit.

"""
    objective_at(fit, at)
    objective_at(fit; at)

Unpenalized negative log-likelihood of a fitted model at `at`, without
refitting. `at` is a dictionary or named collection of public labels to
values, for example `Dict("fixef:mu:(Intercept)" => 0.2, "fixef:mu:x" => 0.5)`.
Labels that are omitted keep the fitted value. `at` must name at least one
label, and every value must be a finite number, as in drmTMB. The returned
number uses the same convention as `-loglik(fit)`, so at the fitted point
`objective_at(fit, at) == -loglik(fit)`. It is `Inf` where the likelihood
cannot be evaluated.

For a `marginal = :VA` fit, `loglik(fit)` is the evidence lower bound (ELBO), so
`objective_at` returns the negative ELBO, not a negative log-likelihood. Do not
compare it with the value from a fit with another `marginal`.

A fit whose stored objective does not reproduce `-loglik(fit)` at its own
estimates is refused with an `ArgumentError`. This happens, for example, for a
Gaussian `method = :REML` fit with two crossed random effects, which stores its
ML objective. A `method = :REML` fit also refuses labels of the mean (`mu`, `mu1`,
`mu2`), as drmTMB does: the restricted likelihood has no mean coefficients to set.

drmTMB's `sd:` and `cor:` labels are not accepted here: pass fixed-effect labels
`fixef:<parameter>:<coef>`. A MAP fit is evaluated on the unpenalized data
objective when that objective was retained.

This function is experimental.

# Example
```julia
data = (; y = [0.2, 0.5, 1.1, 1.4], x = [-1.0, -0.5, 0.0, 0.5])
fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
at = Dict(
    "fixef:mu:(Intercept)" => coef(fit, :mu)[1],
    "fixef:mu:x" => coef(fit, :mu)[2],
    "fixef:sigma:(Intercept)" => coef(fit, :sigma)[1],
)
objective_at(fit, at) ≈ -loglik(fit)
```
"""
function objective_at(fit::DrmFit, at)
    return _objective_at(fit, at)
end
function objective_at(fit::DrmFit; at)
    return _objective_at(fit, at)
end

function _objective_at(fit::DrmFit, at)
    specs = _objective_at_pairs(at)
    isempty(specs) && throw(ArgumentError(
        "objective_at: `at` is empty. Give at least one `fixef:<parameter>:<coef>` label; " *
        "at the fitted point the value is `-loglik(fit)`."))
    isempty(fit.theta) && throw(ArgumentError("objective_at: the fitted parameter vector is empty."))
    all(isfinite, fit.theta) || throw(ArgumentError("objective_at: the fitted parameters must be finite."))
    isfinite(fit.loglik) || throw(ArgumentError("objective_at: the fitted log-likelihood must be finite."))
    θ = copy(fit.theta)
    seen = Set{Int}()
    for (key, value) in specs
        key isa Union{AbstractString,Symbol} || throw(ArgumentError(
            "objective_at: each label must be a string or symbol (got $(repr(key)))."))
        label = String(key)
        x = _objective_at_value(label, value)
        i = _fixef_label_index(fit, label)
        i in seen && throw(ArgumentError("objective_at: duplicate label `$label`."))
        push!(seen, i)
        fit.estim_method === :REML && split(label, ':'; limit = 3)[2] in ("mu", "mu1", "mu2") &&
            throw(ArgumentError("objective_at: `$label` cannot be set on a REML fit, because the " *
                "restricted likelihood does not depend on the mean coefficients. " *
                "Use a `sigma` label or refit with `method = :ML`."))
        θ[i] = x
    end
    # Some routes store another objective than the one behind `loglik` (a crossed Gaussian
    # REML fit keeps its ML objective). Refuse those rather than return a wrong number.
    at_fit = _objective_at_nll(fit, fit.theta)
    isfinite(at_fit) && at_fit < 1e15 &&
        abs(at_fit + fit.loglik) <= 1e-6 * max(1.0, abs(fit.loglik)) || throw(ArgumentError(
        "objective_at: not available for this fit. Its stored objective is $at_fit at the " *
        "estimates, but -loglik(fit) is $(-fit.loglik), so it is not the objective behind " *
        "`loglik` (estimation method $(fit.estim_method))."))
    value = _objective_at_nll(fit, θ)
    return !isfinite(value) || value >= 1e15 ? Inf : value   # 1e18 is the engine's failed-evaluation marker
end

function _objective_at_value(label::AbstractString, value)
    value isa Real && !(value isa Bool) && isfinite(value) || throw(ArgumentError(
        "objective_at: the value for `$label` must be one finite number (got $(repr(value)))."))
    x = try
        Float64(value)
    catch e
        e isa Union{MethodError,InexactError,OverflowError} || rethrow()
        throw(ArgumentError("objective_at: the value for `$label` must be representable as a finite Float64."))
    end
    isfinite(x) || throw(ArgumentError(
        "objective_at: the value for `$label` must be representable as a finite Float64."))
    return x
end

function _objective_at_pairs(at::AbstractDict)
    return collect(pairs(at))
end
function _objective_at_pairs(at::NamedTuple)
    return [(string(k), v) for (k, v) in pairs(at)]
end
function _objective_at_pairs(at::AbstractVector{<:Pair})
    return at
end
function _objective_at_pairs(at)
    throw(ArgumentError(
        "objective_at: `at` must be a Dict, NamedTuple, or vector of pairs " *
        "of `fixef:<parameter>:<coef>` labels to values (got $(typeof(at)))."))
end

function _fixef_label_index(fit::DrmFit, label::AbstractString)
    parts = split(String(label), ':'; limit = 3)
    (length(parts) == 3 && parts[1] == "fixef" &&
        !isempty(strip(parts[2])) && !isempty(strip(parts[3])) &&
        !occursin('\0', label)) || throw(ArgumentError(
        "objective_at: unsupported label `$label`. Expected `fixef:<parameter>:<coef>` " *
        "(for example `fixef:mu:(Intercept)`)."))
    param = Symbol(parts[2])
    coefname = String(parts[3])
    names = nothing
    range = nothing
    for (p, nms) in fit.coefnames
        p === param || continue
        names === nothing || throw(ArgumentError("objective_at: ambiguous coefficient names for `$param`."))
        names = nms
    end
    for (p, r) in fit.blocks
        p === param || continue
        range === nothing || throw(ArgumentError("objective_at: ambiguous parameter block `$param`."))
        range = r
    end
    (names === nothing || range === nothing) && throw(ArgumentError(
        "objective_at: no parameter `$param` in this fit (have $(join(string.(first.(fit.blocks)), ", ")))."))
    i = findfirst(==(coefname), names)
    i === nothing && throw(ArgumentError(
        "objective_at: no coefficient `$coefname` on `$param` (have $(join(names, ", ")))."))
    findlast(==(coefname), names) == i || throw(ArgumentError(
        "objective_at: ambiguous coefficient `$coefname` on `$param`."))
    length(names) == length(range) || throw(ArgumentError(
        "objective_at: coefficient names and parameter indices disagree for `$param`."))
    k = range[i]
    checkbounds(Bool, fit.theta, k) || throw(ArgumentError(
        "objective_at: coefficient `$label` has an invalid fitted parameter index $k."))
    return k
end

function _objective_at_nll(fit::DrmFit, θ::AbstractVector)
    !isempty(θ) && length(θ) == length(fit.theta) || throw(ArgumentError(
        "objective_at: expected $(length(fit.theta)) nonempty fitted parameters, got $(length(θ))."))
    all(x -> x isa Real && !(x isa Bool) && isfinite(x), θ) || throw(ArgumentError(
        "objective_at: parameters must be finite real numbers."))
    if fit.estim_method === :MAP
        meta = fit.penalty
        meta isa NamedTuple && haskey(meta, :data_nll) && applicable(meta.data_nll, θ) || throw(ArgumentError(
            "objective_at: this MAP fit did not retain its unpenalized data objective"))
        return Float64(meta.data_nll(θ))
    end
    nll = fit.nll
    nll === nothing && throw(ArgumentError(
        "objective_at: this fit did not retain an objective"))
    # A REML fit stores the restricted objective on the wrapper and the ML
    # profile on the call. `-loglik` for that fit is the restricted value.
    if nll isa _FitObjectiveGradient && fit.estim_method === :REML
        return Float64(nll.objective(θ))
    end
    if nll isa LocScaleObjective
        # The engine order ends `[logL11, L21, logL22]`; `theta` ends `[logL11, logL22, L21]`.
        base = size(nll.Xμ, 2) + size(nll.Xψ, 2)
        length(θ) == base + 3 || throw(ArgumentError(
            "objective_at: the location-scale objective expects $(base + 3) parameters, got $(length(θ))."))
        return Float64(nll(θ[vcat(1:base, base + 1, base + 3, base + 2)]))
    end
    return Float64(_diagnostic_objective(nll)(θ))
end
