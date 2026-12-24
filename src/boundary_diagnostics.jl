# boundary_diagnostics.jl — variance-component boundary diagnostic for Gaussian
# fits with a structured / grouped random effect and a homoscedastic residual.
#
# Why this exists (#724, #697). With one observation per tip,
#     y ~ N(Xβ, σ_a² A + σ_e² I),
# the MLE very often sits ON a variance boundary: σ_e² = 0 (the structured term
# absorbs everything; geiger::carnivores, n = 16) or σ_a² = 0 (a near-star tree,
# where A ≈ h·I makes σ_a² and σ_e² indistinguishable). At such a point the
# likelihood is still *increasing* in the boundary variance (profile Δnll ≈ c·σ²
# with c ≈ 5.9 on the #724 repro), so the working-scale gradient d nll / d log σ
# = 2σ²·c vanishes quadratically as σ → 0 and an L-BFGS run on log σ stops wherever
# the gradient first drops under `g_tol`. The reported σ̂ (1e-5 … 1e-4) is therefore an
# optimiser-stopping artefact that differs between engines (drmTMB 4.3e-5,
# DRModels.jl 3.1e-4 on the issue's data) although μ̂, loglik and the structured SD
# agree to 1e-8. The right behaviour is to SAY the component is at its boundary,
# not to chase twin equality on it.
#
# CALIBRATION (2026-09-30, Julia 1.10.12 on Totoro; 48 simulated phylogenetic fits
# with n ∈ {16, 64}, true residual share 0 … 0.9, plus the full test suite — see
# docs/dev-log/2026-09-30-class3-boundary.md): boundary fits form a tight cluster
# σ̂_e/rms(BLUP) ≤ 4.4e-5 (σ̂_e itself 3e-5 … 6e-5, the optimiser's stopping level), and
# every interior fit has σ̂_e/rms(BLUP) ≥ 2.2e-2, a 2.7-order empty gap. The threshold
# 1e-3 is the geometric middle of that gap, and it is the same 1e-3 relative cut used
# for the σ_b → 0 restart in `gaussian_ranef.jl`.

using Printf: @sprintf

"""
Relative scale below which a variance component counts as "at the boundary":
its SD, as a fraction of the SD of everything else in the model (see
`_variance_boundary`).
"""
const _VARIANCE_BOUNDARY_RATIO = 1e-3

# Task-local switch so bootstrap / profile REFITS (which routinely land on the same
# boundary as the base fit) do not repeat the warning B times. Base's scoped form
# restores both the old value and an originally absent key, even on exceptions.
function _without_boundary_warnings(f)
    return task_local_storage(() -> f(), :drm_quiet_boundary, true)
end

# RMS of a BLUP vector, or `nothing` when it is not a plain finite numeric vector.
# Scale before squaring: neither integer abs2 nor a sum of raw floating-point
# squares is safe, even when the final RMS is perfectly representable.
function _blup_rms(b)
    b isa AbstractVector{<:Real} || return nothing
    isempty(b) && return nothing
    scale = 0.0
    ssq = 0.0
    for x in b
        x isa Bool && return nothing
        isfinite(x) || return nothing
        # Convert before abs (typemin(Int) has no positive Int counterpart).
        # Widen low-precision inputs before division and squaring, not just
        # when accumulating the normalized sum.
        y = float(x)
        a = abs(y isa Union{Float16,Float32} ? Float64(y) : y)
        if a > scale
            ssq = 1.0 + ssq * (scale / a)^2
            scale = a
        elseif !iszero(a)
            ssq += (a / scale)^2
        end
    end
    # Roundoff in the normalized sum must not turn floatmax into Inf.
    result = scale * sqrt(min(ssq / length(b), 1.0))
    isfinite(result) || return nothing
    # Keep the floating element type for homogeneous floating-point inputs.
    return eltype(b) <: AbstractFloat && isconcretetype(eltype(b)) ?
           convert(eltype(b), result) : result
end

function _variance_boundary_ratio(ratio::Real)
    !(ratio isa Bool) && isfinite(ratio) && ratio > 0 || throw(ArgumentError(
        "_variance_boundary: ratio must be a finite positive real number, not Bool"))
    return ratio
end

# numerator / norm([base; rms excluding omitted]). Compute the denominator
# directly, not as total² - component²: the latter loses the entire residual
# when one component dominates. Normalize the denominator before summation so
# even a norm larger than floatmax can give a finite, meaningful ratio.
function _boundary_scale_ratio(numerator::Float64, base::Float64,
                               rms::AbstractVector{Float64}, omitted)
    scale = base
    for i in eachindex(rms)
        i == omitted && continue
        scale = max(scale, rms[i])
    end
    iszero(scale) && return Inf
    ssq = (base / scale)^2
    for i in eachindex(rms)
        i == omitted && continue
        ssq += (rms[i] / scale)^2
    end
    root = sqrt(ssq)
    # Divide matching tiny scales directly. Rearrange only when the first
    # quotient overflows but division by root could still rescue the result.
    relative = numerator / scale
    return isfinite(relative) ? relative / root : (numerator / root) / scale
end

# Keep the numerical decision independent of fit plumbing. An unavailable or
# invalid component set is not a clean bill of health.
function _variance_boundary_summary(σe::Real, comps::AbstractVector{Symbol},
                                    rms::AbstractVector{Float64},
                                    ngroups::AbstractVector{<:Integer}, nobs::Integer;
                                    ratio::Real = _VARIANCE_BOUNDARY_RATIO)
    cut = _variance_boundary_ratio(ratio)
    isempty(comps) && return nothing
    length(comps) == length(rms) == length(ngroups) || return nothing
    σe isa Bool && return nothing
    isfinite(σe) && σe >= 0 || return nothing
    residual = Float64(σe)
    isfinite(residual) && !(iszero(residual) && !iszero(σe)) || return nothing
    all(x -> isfinite(x) && x >= 0, rms) || return nothing
    all(n -> !(n isa Bool) && n > 0, ngroups) || return nothing
    resid_ratio = _boundary_scale_ratio(residual, 0.0, rms, nothing)
    sratios = Dict{Symbol,Float64}()
    for (c, i) in zip(comps, eachindex(rms))
        sratios[c] = _boundary_scale_ratio(rms[i], residual, rms, i)
    end
    return (
        residual_at_boundary = isfinite(resid_ratio) && resid_ratio < cut,
        residual_ratio = resid_ratio,
        structured_at_boundary = Symbol[c for c in comps if sratios[c] < cut],
        structured_ratios = sratios,
        one_obs_per_group = any(==(nobs), ngroups),
    )
end

"""
    _variance_boundary(fit; ratio = 1e-3) -> Union{Nothing,NamedTuple}

Boundary diagnostic for a Gaussian fit with at least one grouped / structured
random effect (`phylo`, `relmat`, `animal`, `spatial`, `(1 | g)`) and a
HOMOSCEDASTIC residual (`sigma ~ 1`). Random intercepts on the scale
(`sigma ~ (1 | g)`, reported as `<group>_logsigma`) are not structured components;
when present, the residual reference is the marginal `sqrt(E[σ²])`. Returns `nothing` when the fit has no such
structure (covariate-dependent `sigma`, `sd(group) ~ …`, no random effect, no stored
BLUPs): the diagnostic is then not defined, not "clean". The threshold `ratio`
must be finite and positive. Equality with the threshold is not a boundary.

Scale reference. The structured scale of component `k` is `rms(BLUP_k)` — the
root-mean-square of its conditional modes, which are stored in response units on
every route (so the raw-branch-length versus correlation-scale convention of
`sd_phylo` does not matter). `rms(BLUP_k) ≤ ` the marginal SD of the component, so the
ratios below can only be too LARGE, i.e. the diagnostic errs towards NOT flagging.

Fields of the result:

- `residual_at_boundary` — `σ̂_e < ratio · sqrt(Σ_k rms_k²)`: the residual variance
  share is below `ratio² ≈ 1e-6`. σ̂_e is then an optimiser-stopping artefact.
- `residual_ratio` — `σ̂_e / sqrt(Σ_k rms_k²)`.
- `structured_at_boundary` — component names with
  `rms_k < ratio · sqrt(σ̂_e² + Σ_{j≠k} rms_j²)` (the structured SD has collapsed to 0).
- `structured_ratios` — those ratios, one per component.
- `one_obs_per_group` — some component has exactly one BLUP per observation, so
  σ_a and σ_e are separated only by the off-diagonal structure of the covariance matrix `A`, not by replicates.
"""
function _variance_boundary(fit::DrmFit; ratio::Real = _VARIANCE_BOUNDARY_RATIO)
    _variance_boundary_ratio(ratio)
    fit.family isa Gaussian || return nothing
    have = Dict(p => r for (p, r) in fit.blocks)
    # Residual log σ: homoscedastic only (`sigma ~ 1`, or the dedicated :resid block).
    rblock = haskey(have, :resid) ? have[:resid] : get(have, :sigma, nothing)
    (rblock !== nothing && length(rblock) == 1) || return nothing
    haskey(have, :resd) || return nothing                      # structured SDs live here
    _has_sd_regression_block(fit) && return nothing
    fit.ranef isa AbstractDict || return nothing
    ci = findfirst(cn -> cn[1] === :resd, fit.coefnames)
    ci === nothing && return nothing
    nms = fit.coefnames[ci][2]
    # A `sigma ~ (1 | g)` random intercept is stored under `<group>_logsigma`: its
    # modes are on the log-σ scale, not in response units, so it is never a
    # structured component here. It does make the residual SD vary by group; the
    # residual reference is then the marginal sqrt(E[σ²]) = exp(b₀ + Σ_k ω_k²), as
    # in `repeatability`. A log scale of -Inf represents an exact zero SD.
    logσ = fit.theta[first(rblock)]
    logσ < Inf || return nothing
    logω = [fit.theta[have[:resd][j]] for (j, nm) in enumerate(nms) if _is_logsigma_re(fit, nm)]
    all(w -> w < Inf, logω) || return nothing
    σe = exp(logσ + sum(exp(2w) for w in logω; init = 0.0))
    isfinite(σe) || return nothing

    comps = Symbol[]
    rms = Float64[]
    ngroups = Int[]
    for nm in nms
        _is_logsigma_re(fit, nm) && continue
        b = get(fit.ranef, Symbol(nm), nothing)
        r = b === nothing ? nothing : _blup_rms(b)
        r === nothing && continue
        scale = Float64(r)
        # An out-of-range arbitrary-precision scale is not a zero BLUP, nor
        # should it inject an infinite denominator into the other diagnostics.
        isfinite(scale) && !(iszero(scale) && !iszero(r)) || continue
        push!(comps, Symbol(nm)); push!(rms, scale); push!(ngroups, length(b))
    end
    return _variance_boundary_summary(σe, comps, rms, ngroups, fit.nobs; ratio = ratio)
end

# A boundary diagnostic must never break a fit, but a failure inside it must not
# read as a clean fit either (#1003): rethrow interrupts, otherwise say which
# diagnostic failed and why, then let the caller carry on with `nothing`.
function _boundary_diagnostic_failed(name::AbstractString, err)
    err isa InterruptException && rethrow(err)
    @warn "drm: the $(name) diagnostic failed and was skipped, so this fit has NOT " *
          "been checked for that boundary (absence of a warning is not a clean bill)." error =
        sprint(showerror, err)
    return nothing
end

# ---------------------------------------------------------------------------
# #959 (owner decision 2026-10-11, option a): several likelihoods clamp a scale
# parameter INSIDE the objective, so past the clamp the value is flat and the
# optimiser can stop there with `converged = true`. The clamps stay; a fit that
# ends at one is reported, as drmTMB's `drm_logsigma_clamp_active` does.
# ---------------------------------------------------------------------------
const _CLAMP_ACTIVE_TOL = 1e-3   # on the clamped (log / logit) scale

"""
    _warn_at_clamp(route, checks) -> Vector{String}

`checks` is a list of `label => (values, lo, hi)`: the fitted values of a
parameter (or linear predictor) that the objective clamps to `[lo, hi]`. Warns
once, naming every check whose values reach a bound (within
`_CLAMP_ACTIVE_TOL`), and returns those labels. Silent inside bootstrap /
profile refits (`_without_boundary_warnings`).
"""
function _warn_at_clamp(route::AbstractString, checks)
    hits = String[]
    for (label, (vals, lo, hi)) in checks
        v = filter(isfinite, collect(Float64, vals))
        isempty(v) && continue
        at_lo = minimum(v) <= lo + _CLAMP_ACTIVE_TOL
        at_hi = maximum(v) >= hi - _CLAMP_ACTIVE_TOL
        (at_lo || at_hi) || continue
        push!(hits, string(label, " at its ", at_lo ? "lower" : "upper", " clamp ",
                           at_lo ? lo : hi, " (fitted range ", round(minimum(v); sigdigits = 4),
                           " to ", round(maximum(v); sigdigits = 4), ")"))
    end
    isempty(hits) && return hits
    get(task_local_storage(), :drm_quiet_boundary, false) === true && return hits
    @warn "drm ($route): a scale parameter ended at a clamp inside the likelihood. Past the " *
          "clamp the objective is flat, so the reported value is the clamp, not an estimate, " *
          "and its standard error is not meaningful (DRModels.jl #959). " * join(hits, "; ") *
          ". Consider rescaling the response, a simpler scale model, or `marginal = :Laplace` " *
          "(unclamped) where available."
    return hits
end

# #1072: NB2 with no overdispersion. The likelihood increases in the size
# r = 1/sigma^2 without bound, so the MLE is the Poisson limit and the reported
# log sigma is an optimiser-stopping value, not an estimate. `converged` is left as
# the optimiser reported it (a valid boundary MLE); this only says what the fit is.
# `fit.scales[:sigma]` is exp(Xσ β̂σ) per row. An underflowed zero is a valid
# limiting scale; a negative, non-finite, or absent scale is not evidence for it.
function _boundary_logsigma(scales)
    scales isa AbstractVector{<:Real} || return nothing
    isempty(scales) && return nothing
    all(x -> !(x isa Bool) && isfinite(x) && x >= 0, scales) || return nothing
    # Read through the input's own indices, but collect into a conventional
    # one-based vector without requiring allocation support for offset axes.
    return [log(float(scales[i])) for i in eachindex(scales)]
end

function _nb2_at_poisson_limit(fit::DrmFit)
    fit.family isa NegBinomial2 && haskey(fit.scales, :sigma) || return false
    logsigma = _boundary_logsigma(fit.scales[:sigma])
    return logsigma !== nothing && _nb2_at_poisson_limit(logsigma)
end

# Warn when an NB2 fit is at the Poisson limit (silent inside bootstrap / profile refits).
# `clamp = nothing`: an unclamped route (fixed effects, GHQ `(1 | g)`), where the limit is
# log sigma < -8. `clamp = c`: a route whose likelihood clamps log sigma at `c` (the
# sparse-Laplace routes, c = -4, via `_warn_laplace_clamp`); there the limit is every
# row's log sigma at that clamp and `logsigma` is the fitted per-row log sigma.
function _warn_nb2_poisson_limit(fit; logsigma = nothing, clamp::Union{Nothing,Real} = nothing)
    fit isa DrmFit || return fit
    fit.family isa NegBinomial2 || return fit
    if logsigma === nothing
        haskey(fit.scales, :sigma) || return fit
        logsigma = _boundary_logsigma(fit.scales[:sigma])
        logsigma === nothing && return fit
    end
    isempty(logsigma) && return fit
    limit = clamp === nothing ? _NB2_POISSON_LIMIT_LOGSIGMA : clamp + _CLAMP_ACTIVE_TOL
    _nb2_at_poisson_limit(logsigma; limit = limit) || return fit
    get(task_local_storage(), :drm_quiet_boundary, false) === true && return fit
    fitted = round(maximum(logsigma); sigdigits = 4)
    advice = "Prefer `Poisson()` for the location effects; test overdispersion with the " *
             "0.5 chi2_0 + 0.5 chi2_1 mixture, not a Wald test on sigma"
    if clamp === nothing
        @warn "drm (NegBinomial2): the data show no overdispersion, so the fit is at the Poisson " *
              "limit (sigma -> 0, size -> Inf; fitted log sigma $(fitted)). The location estimates " *
              "and logLik are those of the Poisson fit, but the reported sigma is an optimiser-stopping " *
              "value, not an estimate, and its Wald standard error is not meaningful. $(advice) " *
              "(DRModels.jl #1072)." converged = fit.converged
    else
        @warn "drm (NegBinomial2): the data show no overdispersion that this route can resolve. It " *
              "caps the size at exp($(round(-2 * clamp; sigdigits = 4))) through a clamp at log sigma = " *
              "$(clamp) inside the likelihood, and the dispersion ran to that clamp on every row " *
              "(fitted log sigma $(fitted)): this route's Poisson limit. Past the clamp the objective " *
              "is flat but its dispersion gradient is not, so the reported sigma is wherever the " *
              "optimiser stopped at or beyond the clamp, not an estimate; the other estimates and the " *
              "logLik approximate those of NB2 at the capped size (not those of a `Poisson()` fit) and " *
              "can stop short of them (`converged` may be false); and Wald standard errors can be NaN " *
              "(for the location effects too, on some routes) or meaningless. $(advice) " *
              "(DRModels.jl #1072, #959)." converged = fit.converged
    end
    return fit
end

# The sparse-Laplace (`marginal = :LA`) structured / crossed routes clamp every
# random-effect log-SD (`:resd`) to [-8, 3] and the dispersion through
# `clamp(-2 log σ, -8, 8)`, i.e. log σ in [-4, 4]. `logsigma` is the fitted
# log-σ (the coefficient, or the per-row linear predictor `Xσ β̂σ`).
function _warn_laplace_clamp(fit::DrmFit; logsigma = nothing)
    checks = Pair{String,Tuple{Vector{Float64},Float64,Float64}}[]
    if any(p -> first(p) === :resd, fit.blocks)
        push!(checks, "random-effect log SD" =>
              (fit.theta[_block_range(fit, :resd)], -8.0, 3.0))
    end
    # #1072: an NB2 dispersion at its lower clamp on every row is this route's Poisson
    # limit. It gets its own warning, which says what that means and what to do, in place
    # of the generic clamp line.
    logvalues = logsigma === nothing ? nothing : collect(Float64, logsigma)
    nb2_limit = logvalues !== nothing && !isempty(logvalues) && fit.family isa NegBinomial2 &&
                _nb2_at_poisson_limit(logvalues; limit = _nb2_laplace_poisson_limit())
    (logvalues === nothing || nb2_limit) ||
        push!(checks, "dispersion log sigma" => (logvalues, -4.0, 4.0))
    hits = _warn_at_clamp("sparse Laplace", checks)
    if any(hit -> startswith(hit, "random-effect log SD at its "), hits)
        r = _block_range(fit, :resd)
        wall = [x for x in fit.theta[r]
                if x <= -8.0 + _CLAMP_ACTIVE_TOL || x >= 3.0 - _CLAMP_ACTIVE_TOL]
        if !isempty(wall)
            # Record this mapped outer-optimizer bound separately from the
            # inner conditional-mode wall, which has no outer theta index.
            # exp(-8) is above the generic SD cutoff, so the explicit bound
            # marker is needed to classify it as a boundary fit.
            append!(get!(fit.scales, :optimizer_logsd_bound, Float64[]), wall)
        end
    end
    nb2_limit && _warn_nb2_poisson_limit(fit; logsigma = logvalues,
                                         clamp = _NB2_LAPLACE_LOGSIGMA_CLAMP)
    return fit
end

# Fit-time advisory. Silent on a clean fit, on fits the diagnostic does not cover,
# and inside bootstrap refits (`_without_boundary_warnings`).
function _warn_variance_boundary(fit)
    fit isa DrmFit || return fit
    get(task_local_storage(), :drm_quiet_boundary, false) === true && return fit
    # #952: a fit that ended on the failed-objective sentinel used to come back
    # silently (only `loglik = -1e18` and `converged = false` said so). The
    # `converged` field printed is `is_converged`, as `show` and `check_drm` print:
    # the raw optimiser flag can read `true` on the sentinel plateau.
    _sentinel_loglik(fit) && @warn "drm: the fit FAILED -- the optimiser ended on the " *
        "failed-objective sentinel (logLik = $(fit.loglik)), so the estimates are not an " *
        "optimum (often still the start values). Try rescaling the response or the tree " *
        "(see `phylo_tree_height`), or a simpler model." converged = is_converged(fit)
    _is_temporal_fit(fit) && return _warn_temporal_boundary(fit)   # temporal(): its own rules
    vb = try
        _variance_boundary(fit)
    catch err
        _boundary_diagnostic_failed("variance-boundary", err)
    end
    vb === nothing && return fit
    msg = _variance_boundary_message(vb)
    msg === nothing || @warn msg
    return fit
end

function _variance_boundary_message(vb)
    (vb.residual_at_boundary || !isempty(vb.structured_at_boundary)) || return nothing
    io = IOBuffer()
    if vb.residual_at_boundary
        println(io, "Residual σ is at its lower boundary (σ̂ is ", @sprintf("%.1e", vb.residual_ratio),
                " × the SD of the random-effect BLUPs; boundary cut 1e-3): the structured term absorbs ",
                "essentially all the variance (variance share ≈ 1).")
        println(io, "The MLE is σ² = 0. The likelihood is still increasing in σ² there, so the gradient on ",
                "log σ vanishes like σ² and the optimiser stops wherever it first falls under `g_tol`: ",
                "the reported σ̂ is an optimiser-stopping artefact, NOT an estimate, and it will differ ",
                "between engines (e.g. drmTMB vs DRModels.jl) while μ̂, loglik and the structured SD agree. ",
                "Its Wald SE is not meaningful. Compare μ, loglik and the structured SD, not σ.")
    end
    if !isempty(vb.structured_at_boundary)
        println(io, "Structured SD at its lower boundary for ", join(string.(vb.structured_at_boundary), ", "),
                ": the grouped / phylogenetic variance is estimated as 0 relative to the residual, so its ",
                "SE (and any heritability / repeatability built on it) is not meaningful.")
    end
    if vb.one_obs_per_group
        println(io, "This design has ONE observation per group, so the structured variance σ_a² and the ",
                "residual σ_e² are separated only by the off-diagonal structure of the covariance matrix ",
                "A (relatedness), not by replicates; when A is nearly diagonal (a near-star tree, weak ",
                "signal) they are not separately identified and one collapses to the boundary. Add ",
                "within-group replicates, or report σ_a² + σ_e² and use `confint(fit; method = :profile)`.")
    end
    return rstrip(String(take!(io)))
end
