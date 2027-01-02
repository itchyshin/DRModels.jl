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
fixed-effect labels of the mean (`fixef:mu:*`, `fixef:mu1:*`, `fixef:mu2:*`), as
drmTMB does: the restricted likelihood has no mean coefficients to set. In a
Gaussian REML fit the mean coefficients move to their best values for the
parameters in `at`.

Public random-effect labels match drmTMB's vocabulary on the natural scale:
`sd:<dpar>:<term>` (positive standard deviation, e.g. `"sd:mu:(1 | g)"`,
`"sd:sigma:(1 | g)"`, `"sd:mu:(1 + x | g):(Intercept)"`, `"sd:mu:(1 + x | g):x"`),
`cor:<dpar>:<term>` (correlation in `(-1, 1)`, e.g. `"cor:mu:cor((Intercept),x | g)"`),
and `phylo_sd:<axis>` (positive standard deviation for a structured intercept
on `fit`'s own `re_sd(fit)` scale, e.g. `"phylo_sd:mu"`, matching `drmTMB`
directly on unit-height trees and Gaussian/spatial/relmat/animal fits). A MAP
fit is evaluated on the unpenalized data objective when that objective was
retained.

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
        "objective_at: `at` is empty. Give at least one public label (e.g. `fixef:<parameter>:<coef>` or `sd:<parameter>:<term>`); " *
        "at the fitted point the value is `-loglik(fit)`."))
    θ = copy(fit.theta)
    recov_updates = Dict{UnitRange{Int},Dict{Symbol,Float64}}()
    for (raw_label, value) in specs
        label = String(raw_label)
        value isa Real && isfinite(value) || throw(ArgumentError(
            "objective_at: the value for `$label` must be one finite number (got $(repr(value)))."))
        val = Float64(value)
        if startswith(label, "fixef:")
            i = _fixef_label_index(fit, label)
            fit.estim_method === :REML && split(label, ':')[2] in ("mu", "mu1", "mu2") &&
                throw(ArgumentError("objective_at: `$label` cannot be set on a REML fit, because the " *
                    "restricted likelihood does not depend on the mean coefficients. " *
                    "Use a `sigma` or `sd:` label, or refit with `method = :ML`."))
            θ[i] = val
        elseif startswith(label, "sd:")
            _apply_objective_at_sd!(θ, recov_updates, fit, label, val)
        elseif startswith(label, "cor:")
            _apply_objective_at_cor!(recov_updates, fit, label, val)
        elseif startswith(label, "phylo_sd:")
            _apply_objective_at_phylo_sd!(θ, fit, label, val)
        else
            throw(ArgumentError(
                "objective_at: unsupported label `$label`. Expected `fixef:<parameter>:<coef>`, " *
                "`sd:<parameter>:<term>`, `cor:<parameter>:<term>`, or `phylo_sd:<axis>`."))
        end
    end
    _commit_objective_at_recov!(θ, recov_updates)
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
    return value >= 1e15 ? Inf : value   # 1e18 is the engine's failed-evaluation marker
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

function _objective_at_block_and_names(fit::DrmFit, blk::Symbol)
    range = nothing
    names = nothing
    for (p, r) in fit.blocks
        p === blk && (range = r)
    end
    for (p, nms) in fit.coefnames
        p === blk && (names = nms)
    end
    return range, names
end

function _objective_at_dpar_rhs(fit::DrmFit, dpar::Symbol)
    fit.formula === nothing && return nothing
    for (p, rhs) in fit.formula.forms
        p === dpar && return rhs
    end
    return nothing
end

# Extract ordinary random-effect terms on `dpar` as (term_label, group_sym, kind, var_or_nothing).
function _objective_at_ordinary_re_terms(fit::DrmFit, dpar::Symbol)
    rhs = _objective_at_dpar_rhs(fit, dpar)
    rhs === nothing && return Tuple{String,Symbol,Symbol,Any}[]
    _, re, _, _ = _split_ranef(rhs; unwrap_label = false)
    out = Tuple{String,Symbol,Symbol,Any}[]
    for (rl, grp) in re
        lbl = _gsl_re_label(rl)
        if lbl !== nothing
            tag, inner = lbl
            if inner isa ConstantTerm && inner.n == 1
                push!(out, ("(1 | $(tag) | $(grp))", grp, :intercept, nothing))
            end
        else
            k, v = _re_kind(rl)
            if k === :intercept
                push!(out, ("(1 | $(grp))", grp, :intercept, nothing))
            elseif k === :slope
                push!(out, ("(0 + $(v) | $(grp))", grp, :slope, v))
            elseif k === :corr
                push!(out, ("(1 + $(v) | $(grp))", grp, :corr, v))
            end
        end
    end
    return out
end

function _objective_at_resd_index(fit::DrmFit, dpar::Symbol, grp::Symbol;
                                  kind::Symbol = :intercept, var = nothing,
                                  allow_bare_slope::Bool = false)
    range, names = _objective_at_block_and_names(fit, :resd)
    if kind === :slope
        var === nothing && return nothing
        candidates = dpar === :sigma ?
            ("$(grp)_$(var)_logsigma", "$(grp):$(var)_logsigma") :
            ("$(grp):$(var)",)
        if range !== nothing && names !== nothing
            for cand in candidates
                i = findfirst(==(cand), names)
                i !== nothing && return first(range) + i - 1
            end
            # A single-term `(0 + x | g)` mean fit stores its log-SD under the
            # bare group name `"g"` (`gaussian_ranef.jl:1080`). Allow that
            # fallback only when no other ordinary or structured term on `dpar`
            # shares `grp`, so `(1 | g) + (0 + x | g)` can never collide.
            if allow_bare_slope && dpar === :mu
                i = findfirst(==(String(grp)), names)
                i !== nothing && return first(range) + i - 1
            end
        end
        return nothing
    end
    target_name = dpar === :sigma ? "$(grp)_logsigma" : String(grp)
    if range !== nothing && names !== nothing
        i = findfirst(==(target_name), names)
        i !== nothing && return first(range) + i - 1
    end
    if dpar === :sigma
        r_sig, n_sig = _objective_at_block_and_names(fit, :resd_sigma)
        if r_sig !== nothing && length(r_sig) == 1 &&
           (n_sig === nothing || first(n_sig) in (String(grp), "$(grp)_logsigma"))
            return first(r_sig)
        end
    end
    return nothing
end

function _objective_at_recov_range(fit::DrmFit, grp::Symbol)
    range, names = _objective_at_block_and_names(fit, :recov)
    (range !== nothing && names !== nothing && length(range) == 3) || return nothing
    names == ["$(grp):L11", "$(grp):L22", "$(grp):L21"] || return nothing
    return range
end

function _apply_objective_at_sd!(θ::Vector{Float64}, recov_updates, fit::DrmFit,
                                 label::AbstractString, val::Float64)
    parts = split(String(label), ':'; limit = 3)
    length(parts) == 3 || throw(ArgumentError(
        "objective_at: unsupported label `$label`. Expected `sd:<parameter>:<term>` " *
        "(for example `sd:mu:(1 | g)`)."))
    dpar = Symbol(parts[2])
    target = String(parts[3])
    val > 0 || throw(ArgumentError(
        "objective_at: `sd:` label `$label` must be a positive number (got $val)."))
    terms = _objective_at_ordinary_re_terms(fit, dpar)
    for (tlabel, grp, kind, var) in terms
        if kind === :corr
            r = _objective_at_recov_range(fit, grp)
            if r !== nothing
                if target == "$(tlabel):(Intercept)"
                    get!(recov_updates, r, Dict{Symbol,Float64}())[:sd1] = val
                    return nothing
                elseif target == "$(tlabel):$(var)"
                    get!(recov_updates, r, Dict{Symbol,Float64}())[:sd2] = val
                    return nothing
                end
            end
        elseif target == tlabel
            allow_bare_slope = false
            if kind === :slope && dpar === :mu
                rhs = _objective_at_dpar_rhs(fit, dpar)
                has_struct_same = rhs !== nothing && any(st -> st[2] === grp, _collect_structured(rhs))
                allow_bare_slope = !has_struct_same && count(t -> t[2] === grp, terms) == 1
            end
            idx = _objective_at_resd_index(fit, dpar, grp; kind = kind, var = var,
                                           allow_bare_slope = allow_bare_slope)
            if idx !== nothing
                θ[idx] = log(val)
                return nothing
            end
        end
    end
    throw(ArgumentError(
        "objective_at: unknown random-effect standard-deviation label `$label` for this fit."))
end

function _apply_objective_at_cor!(recov_updates, fit::DrmFit,
                                  label::AbstractString, val::Float64)
    parts = split(String(label), ':'; limit = 3)
    length(parts) == 3 || throw(ArgumentError(
        "objective_at: unsupported label `$label`. Expected `cor:<parameter>:<term>` " *
        "(for example `cor:mu:cor((Intercept),x | g)`)."))
    dpar = Symbol(parts[2])
    target = String(parts[3])
    (-1.0 < val < 1.0) || throw(ArgumentError(
        "objective_at: `cor:` label `$label` must lie strictly between -1 and 1 (got $val)."))
    terms = _objective_at_ordinary_re_terms(fit, dpar)
    for (_, grp, kind, var) in terms
        if kind === :corr && target == "cor((Intercept),$(var) | $(grp))"
            r = _objective_at_recov_range(fit, grp)
            if r !== nothing
                get!(recov_updates, r, Dict{Symbol,Float64}())[:cor] = val
                return nothing
            end
        end
    end
    throw(ArgumentError(
        "objective_at: unknown random-effect correlation label `$label` for this fit."))
end

function _apply_objective_at_phylo_sd!(θ::Vector{Float64}, fit::DrmFit,
                                       label::AbstractString, val::Float64)
    parts = split(String(label), ':'; limit = 2)
    length(parts) == 2 || throw(ArgumentError(
        "objective_at: unsupported label `$label`. Expected `phylo_sd:<axis>` (for example `phylo_sd:mu`)."))
    axis = Symbol(parts[2])
    val > 0 || throw(ArgumentError(
        "objective_at: `phylo_sd:` label `$label` must be a positive number (got $val)."))
    rhs = _objective_at_dpar_rhs(fit, axis)
    rhs === nothing && throw(ArgumentError(
        "objective_at: unknown structured standard-deviation label `$label` for this fit."))
    all_st = _collect_structured(rhs)
    length(all_st) == 1 || throw(ArgumentError(
        "objective_at: unknown structured standard-deviation label `$label` for this fit."))
    _, grp = all_st[1]
    idx = _objective_at_resd_index(fit, axis, grp)
    idx === nothing && throw(ArgumentError(
        "objective_at: unknown structured standard-deviation label `$label` for this fit."))
    θ[idx] = log(val)
    return nothing
end

function _commit_objective_at_recov!(θ::Vector{Float64}, recov_updates::Dict{UnitRange{Int},Dict{Symbol,Float64}})
    for (r, upd) in recov_updates
        l11 = exp(θ[r[1]])
        l22 = exp(θ[r[2]])
        l21 = θ[r[3]]
        s1 = l11
        s2 = hypot(l21, l22)
        rho = s2 > 0 ? clamp(l21 / s2, -1.0 + 1e-12, 1.0 - 1e-12) : 0.0
        s1 = get(upd, :sd1, s1)
        s2 = get(upd, :sd2, s2)
        rho = get(upd, :cor, rho)
        θ[r[1]] = log(s1)
        θ[r[3]] = rho * s2
        θ[r[2]] = log(s2) + 0.5 * log1p(-rho^2)
    end
    return nothing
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
