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
On a Gaussian REML fit the omitted mean is the GLS estimate at the queried
variance parameters, so changing `sigma` or a random-effect SD does not leave
the fitted mean from the original covariance in the restricted likelihood.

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
    for (label, value) in specs
        value isa Real && isfinite(value) || throw(ArgumentError(
            "objective_at: the value for `$label` must be one finite number (got $(repr(value)))."))
        i = _fixef_label_index(fit, String(label))
        fit.estim_method === :REML && split(String(label), ':')[2] in ("mu", "mu1", "mu2") &&
            throw(ArgumentError("objective_at: `$label` cannot be set on a REML fit, because the " *
                "restricted likelihood does not depend on the mean coefficients. " *
                "Use a `sigma` label or refit with `method = :ML`."))
        θ[i] = Float64(value)
    end
    # Some routes store another objective than the one behind `loglik` (a crossed Gaussian
    # REML fit keeps its ML objective). Refuse those rather than return a wrong number.
    at_fit = _objective_at_nll(fit, fit.theta)
    abs(at_fit + fit.loglik) <= 1e-6 * max(1.0, abs(fit.loglik)) || throw(ArgumentError(
        "objective_at: not available for this fit. Its stored objective is $at_fit at the " *
        "estimates, but -loglik(fit) is $(-fit.loglik), so it is not the objective behind " *
        "`loglik` (estimation method $(fit.estim_method))."))
    value = _objective_at_nll(fit, θ)
    return value >= 1e15 ? Inf : value   # 1e18 is the engine's failed-evaluation marker
end

# Mean-parameter blocks of a Gaussian model. REML integrates these out; ML does not.
const _OBJECTIVE_AT_MEAN_BLOCKS = (:mu, :mu1, :mu2)

function _objective_at_mean_indices(fit::DrmFit)
    idx = Int[]
    for (p, r) in fit.blocks
        p in _OBJECTIVE_AT_MEAN_BLOCKS && append!(idx, r)
    end
    return idx
end

# Callable restricted (or MAP / ML) objective in public `theta` order, without
# converting Duals to Float64. `_objective_at_nll` is the Float64 wrapper.
function _objective_at_callable(fit::DrmFit)
    if fit.estim_method === :MAP
        meta = fit.penalty
        meta isa NamedTuple && haskey(meta, :data_nll) || throw(ArgumentError(
            "objective_at: this MAP fit did not retain its unpenalized data objective"))
        return meta.data_nll
    end
    nll = fit.nll
    nll === nothing && throw(ArgumentError(
        "objective_at: this fit did not retain an objective"))
    if nll isa _FitObjectiveGradient && fit.estim_method === :REML
        return nll.objective
    end
    if nll isa LocScaleObjective
        base = size(nll.Xμ, 2) + size(nll.Xψ, 2)
        return θ -> nll(θ[vcat(1:base, base + 1, base + 3, base + 2)])
    end
    return _diagnostic_objective(nll)
end

function _theta_with_mean(θ::AbstractVector, idx::AbstractVector{<:Integer}, β::AbstractVector)
    T = promote_type(eltype(θ), eltype(β))
    t = Vector{T}(undef, length(θ))
    @inbounds for i in eachindex(θ)
        t[i] = θ[i]
    end
    @inbounds for j in eachindex(idx)
        t[idx[j]] = β[j]
    end
    return t
end

# Gaussian REML: β_μ(V) = (X′V⁻¹X)⁻¹ X′V⁻¹ y. Several stored REML closures still
# read the mean coefficients from `theta`, so a variance-only `objective_at`
# query would otherwise score the restricted likelihood at the fitted mean of
# the original covariance. One Newton step on the quadratic mean block is the
# GLS solve. Routes that already profile the mean out (fixed-effect Gaussian
# REML, bivariate residual REML) have a zero mean Hessian and are left unchanged.
function _profile_gaussian_reml_mean(fit::DrmFit, θ::AbstractVector)
    (fit.estim_method === :REML && fit.family isa Gaussian) || return θ
    idx = _objective_at_mean_indices(fit)
    isempty(idx) && return θ
    obj = _objective_at_callable(fit)
    nll_mu = β -> obj(_theta_with_mean(θ, idx, β))
    β = Float64[θ[i] for i in idx]
    H = ForwardDiff.hessian(nll_mu, β)
    all(isfinite, H) || return θ
    # Already profiled: the stored restricted objective does not depend on β.
    maximum(abs, H) <= 1e-12 && return θ
    g = ForwardDiff.gradient(nll_mu, β)
    all(isfinite, g) || return θ
    maximum(abs, g) <= 1e-12 * (1.0 + maximum(abs, β)) && return θ
    Hs = Symmetric(Matrix(H))
    F = cholesky(Hs; check = false)
    step = issuccess(F) ? (F \ g) : (Hs \ g)
    all(isfinite, step) || return θ
    β = β .- step
    # Quadratic in β, so a second Newton step only mops up rounding.
    g2 = ForwardDiff.gradient(nll_mu, β)
    if all(isfinite, g2) && maximum(abs, g2) > 1e-10 * (1.0 + maximum(abs, β))
        H2 = ForwardDiff.hessian(nll_mu, β)
        if all(isfinite, H2)
            F2 = cholesky(Symmetric(Matrix(H2)); check = false)
            step2 = issuccess(F2) ? (F2 \ g2) : (Symmetric(Matrix(H2)) \ g2)
            all(isfinite, step2) && (β = β .- step2)
        end
    end
    return _theta_with_mean(θ, idx, β)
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

function _objective_at_nll(fit::DrmFit, θ::AbstractVector)
    θ_eval = _profile_gaussian_reml_mean(fit, θ)
    return Float64(_objective_at_callable(fit)(θ_eval))
end
