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
estimates is refused with an `ArgumentError`. A `method = :REML` fit also refuses
labels of the mean (`mu`, `mu1`, `mu2`), as drmTMB does: the restricted likelihood
has no mean coefficients to set. In a Gaussian REML fit the mean coefficients move to
their best values for the parameters in `at`.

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
    θ = copy(fit.theta)
    seen = Set{Int}()
    for (key, value) in specs
        key isa Union{AbstractString,Symbol} || throw(ArgumentError(
            "objective_at: each label must be a string or symbol (got $(repr(key)))."))
        label = String(key)
        value isa Real && isfinite(value) && isfinite(Float64(value)) || throw(ArgumentError(
            "objective_at: the value for `$label` must be one finite number (got $(repr(value)))."))
        i = _fixef_label_index(fit, label)
        i in seen && throw(ArgumentError("objective_at: duplicate label `$label`."))
        push!(seen, i)
        fit.estim_method === :REML && split(String(label), ':')[2] in ("mu", "mu1", "mu2") &&
            throw(ArgumentError("objective_at: `$label` cannot be set on a REML fit, because the " *
                "restricted likelihood does not depend on the mean coefficients. " *
                "Use a `sigma` label or refit with `method = :ML`."))
        θ[i] = Float64(value)
    end
    # A route may store another objective than the one behind `loglik` (the q = 4 REML fits).
    # Refuse those rather than return a wrong number.
    at_fit = _objective_at_nll(fit, fit.theta)
    abs(at_fit + fit.loglik) <= 1e-6 * max(1.0, abs(fit.loglik)) || throw(ArgumentError(
        "objective_at: not available for this fit. Its stored objective is $at_fit at the " *
        "estimates, but -loglik(fit) is $(-fit.loglik), so it is not the objective behind " *
        "`loglik` (estimation method $(fit.estim_method))."))
    value = _objective_at_nll(fit, θ)
    # The phylogenetic-sigma REML criterion integrates the sigma coefficients out, like the means.
    fit.estim_method === :REML && value == at_fit && θ != fit.theta && throw(ArgumentError(
        "objective_at: the coefficients in `at` are integrated out of the REML criterion of this fit, " *
        "so it can not be evaluated at them. Refit with `method = :ML`."))
    return !isfinite(value) || value >= 1e15 ? Inf : value   # 1e18 is the engine's failed-evaluation marker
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
    (length(parts) == 3 && parts[1] == "fixef") || throw(ArgumentError(
        "objective_at: unsupported label `$label`. Expected `fixef:<parameter>:<coef>` " *
        "(for example `fixef:mu:(Intercept)`)."))
    param = Symbol(parts[2])
    coefname = String(parts[3])
    names = nothing
    range = nothing
    for (p, nms) in fit.coefnames
        p === param && (names = nms)
    end
    for (p, r) in fit.blocks
        p === param && (range = r)
    end
    (names === nothing || range === nothing) && throw(ArgumentError(
        "objective_at: no parameter `$param` in this fit (have $(join(string.(first.(fit.blocks)), ", ")))."))
    i = findfirst(==(coefname), names)
    i === nothing && throw(ArgumentError(
        "objective_at: no coefficient `$coefname` on `$param` (have $(join(names, ", ")))."))
    return first(range) + i - 1
end

# A restricted objective that only `objective_at` and the convergence checks may read. The fit
# keeps it in the `nllgrad` slot with `nll === nothing`, so that profiles and derivatives, which
# would be wrong in the integrated-out coefficients, still see a fit with no objective (#2008).
# `gradient(θ)` has the length of θ. It is zero in the integrated-out coefficients, which are not
# optimised, and `nothing` when the joint mode cannot be found. `outer` indexes the others (#2166).
struct _IntegratedREMLObjective{F,D}
    objective::F
    gradient::D
    outer::UnitRange{Int}
end

function _objective_at_nll(fit::DrmFit, θ::AbstractVector)
    if fit.nllgrad isa _IntegratedREMLObjective && fit.family isa Gaussian
        return Float64(fit.nllgrad.objective(θ))
    end
    if fit.estim_method === :MAP
        meta = fit.penalty
        meta isa NamedTuple && haskey(meta, :data_nll) || throw(ArgumentError(
            "objective_at: this MAP fit did not retain its unpenalized data objective"))
        return Float64(meta.data_nll(θ))
    end
    nll = fit.nll
    nll === nothing && throw(ArgumentError(
        "objective_at: this fit did not retain an objective"))
    nll isa _Q2REMLObjective && return Float64(nll.f(θ, true))   # the means follow the variances
    # A REML fit stores the restricted objective on the wrapper and the ML
    # profile on the call. `-loglik` for that fit is the restricted value.
    if nll isa _FitObjectiveGradient && fit.estim_method === :REML
        return _restricted_at_gls(fit, nll.objective, θ)
    end
    if nll isa LocScaleObjective
        # The engine order ends `[logL11, L21, logL22]`; `theta` ends `[logL11, logL22, L21]`.
        base = size(nll.Xμ, 2) + size(nll.Xψ, 2)
        return Float64(nll(θ[vcat(1:base, base + 1, base + 3, base + 2)]))
    end
    objective = _diagnostic_objective(nll)
    return fit.estim_method === :REML ? _restricted_at_gls(fit, objective, θ) : Float64(objective(θ))
end

# A stored restricted objective may read the mean coefficients from θ. It is quadratic in them, so one
# Newton step puts them at the GLS values for the other parameters in θ, where it is minus the restricted
# log-likelihood of those alone. An objective with the mean already profiled out has zero curvature there.
function _restricted_at_gls(fit::DrmFit, objective, θ::AbstractVector)
    at_theta = Float64(objective(θ))
    isfinite(at_theta) || return Inf
    fit.family isa Gaussian && θ != fit.theta || return at_theta
    idx = Int[i for (p, r) in fit.blocks if p in (:mu, :mu1, :mu2) for i in r]
    along(b) = (t = Vector{Float64}(θ); t[idx] = b; Float64(objective(t)))
    b0 = θ[idx]; k = length(idx)
    # central differences are exact on a quadratic, and some objectives take no dual numbers
    h = [(v = fit.vcov[i, i]; isfinite(v) && v > 0 ? sqrt(v) : 1e-2 * max(abs(θ[i]), 1.0)) for i in idx]
    e(j) = (v = zeros(k); v[j] = h[j]; v)
    g = [(along(b0 + e(j)) - along(b0 - e(j))) / 2 for j in 1:k]
    H = [(along(b0 + e(j) + e(l)) - along(b0 + e(j) - e(l)) - along(b0 - e(j) + e(l)) + along(b0 - e(j) - e(l))) / 4 for j in 1:k, l in 1:k]
    all(isfinite, H) && all(isfinite, g) || return Inf
    maximum(abs, H) <= 1e-9 * (1 + abs(at_theta)) && return at_theta
    F = cholesky(Symmetric(H); check = false)
    issuccess(F) || return at_theta          # far from the fit rounding can hide the curvature
    moved = along(b0 - h .* (F \ g))
    return moved < at_theta ? moved : at_theta
end
