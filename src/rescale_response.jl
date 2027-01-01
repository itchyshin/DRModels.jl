# rescale_response.jl: fit the simple Gaussian / Student-t model on y / sd(y) (#936).
#
# The unit-dependent flags in `convergence_status` / `is_converged` (absolute SD
# boundary, inflated-SE screen, singular-Hessian ratio) read the response's units, so
# the same fit of `y` and `1e6 * y` could differ in status. Owner ruling
# SHINICHI-0900-1119 (same as drmTMB #1751 / PR #1786): rescale the response inside
# the fitter. First slice, as in drmTMB: Gaussian and Student, fixed effects plus at
# most one ordinary `(1 | g)` on the mean, ML, default controls, and sd(y) outside
# [0.01, 100]. Every other route is untouched and never refused. One control case is on
# the slice too: `maxit` / `start` / `multi_start` on the Gaussian `(1 | g)` model (#1508).
#
# Fit y* = y / s (s = sd(y)); the original-scale fit follows from y = s y*:
#   beta_mu      = s * beta_mu*                 (every mean coefficient)
#   beta_sigma_0 = beta_sigma_0* + log(s)       (intercept column only)
#   log_sd_g     = log_sd_g* + log(s)           (the `:resd` block, log SD of (1 | g))
#   beta_nu      = beta_nu*                     (Student df is unit-free)
#   u_g          = s * u_g*;  mean, sigma, conditional eta scale with s
#   vcov         = M V* M,  M = diag(s on the mean block, 1 elsewhere)
#   logLik       = logLik* - n log(s)           (original-scale density)
#   nll(theta)   = nll*(theta*) + n log(s),  theta* the inverse map above

const _RESCALE_WINDOW = (1e-2, 1e2)
const _RESCALE_SCALE_KEYS = (:sigma, :nu, :eta_nu, :cond_fit_eta_re, :clamp_sigma)

# Plans and recorded layouts ultimately operate on Float64 coefficients.
# Reject a scale that is finite in its source type but not representable here.
function _y_rescale_scale(s)
    (s isa Real && !(s isa Bool)) || return nothing
    x = Float64(s)
    return isfinite(x) && x > 0 ? x : nothing
end

# Preserve the ordinary std path and its window-boundary behaviour. For
# extreme magnitudes, centre first and compute the spread in bounded units.
# Subtracting an anchor also avoids losing a small spread to a rounded mean.
function _y_rescale_spread(y)
    length(y) >= 3 && all(v -> v isa Real && isfinite(v), y) || return nothing
    # Compute the span in Float64, not in the source integer or Float32 type.
    if !(eltype(y) <: Float64)
        y = Float64.(y)
        all(isfinite, y) || return nothing
    end
    lo, hi = extrema(y)
    lo == hi && return nothing
    a = max(abs(lo), abs(hi))
    span = hi - lo
    if isfinite(span) && span >= sqrt(floatmin(Float64)) &&
       a <= sqrt(floatmax(Float64) / length(y)) && span > sqrt(eps(Float64)) * a
        s = std(y)
        isfinite(s) && s > 0 && return s
    end
    # A finite span permits subtraction before division, even for adjacent
    # large floats. Opposite extreme signs can overflow the subtraction.
    if isfinite(span)
        z = (y .- lo) ./ span
        return _y_rescale_scale(std(z) * span)
    end
    return _y_rescale_scale(std(y ./ a) * a)
end

# Validate the two disjoint coordinate sets before an indexed transformation.
function _y_rescale_indices_ok(mu_idx, shift_idx, p)
    seen = falses(p)
    for idx in (mu_idx, shift_idx)
        idx isa AbstractVector{<:Integer} && !(eltype(idx) <: Bool) || return false
        for j in idx
            (!(j isa Bool) && 1 <= j <= p && !seen[j]) || return false
            seen[j] = true
        end
    end
    return true
end

# A custom band follows the response units unless the user supplied starts.
# The existing single-intercept start controls keep their #1508 mapping.
function _y_rescale_scope_ok(scope, fam)
    fam isa Gaussian && scope.weights === nothing || return false
    c = scope.control
    c.logsigma_clamp_set && return c.logsigma_clamp !== nothing && c.start === nothing
    return c.optimizer === :default && _ctl_starts_requested(c)
end

# The `(1 | g)` fitter reports where its theta holds the mean block (`mu_idx`, scaled by s)
# and the sigma intercept and log SD of the group effect (`shift_idx`, shifted by log(s)).
function _y_rescale_layout!(mu_idx, shift_idx)
    sc = _active_control_scope()
    (sc === nothing || sc.rescale === nothing) && return nothing
    sc.rescale = merge(sc.rescale, (; mu_idx = collect(Int, mu_idx), shift_idx = collect(Int, shift_idx)))
    return nothing
end

# A user `start` (original scale, `coef(fit)` order) on the scale the optimiser works on.
# The same map as `to_int` in `_y_rescale_restore`. Always a fresh vector.
function _y_rescale_start(sc, start)
    r = sc.rescale
    r === nothing && return copy(start)
    haskey(r, :mu_idx) || error("drm: internal error: `start` reached a fitter that did not " *
                                "report its layout for the rescaled response")
    haskey(r, :shift_idx) || error("drm: internal error: incomplete rescaled response layout")
    s = _y_rescale_scale(r.s)
    s === nothing && throw(ArgumentError("drm: response scale must be finite and positive"))
    x = Vector{Float64}(start)
    _y_rescale_indices_ok(r.mu_idx, r.shift_idx, length(x)) ||
        throw(DimensionMismatch("drm: rescaled response layout does not match start"))
    x[r.shift_idx] .-= log(s)
    for j in r.mu_idx
        v = x[j]
        x[j] = v / s
        (isfinite(x[j]) && (iszero(v) || !iszero(x[j]))) ||
            throw(ArgumentError("drm: mean start is not representable on the rescaled response scale"))
    end
    return x
end

# Run `body` (the fit on y / s and its `_y_rescale_restore`) for `plan`. Without a control
# scope this is `body()`. With one, the scope is told the scale first, and afterwards its
# record is put on the original scale: start objectives gain n log(s), and recorded starts
# are mapped back (a user `start` is recorded as given). When the fit cannot be mapped back,
# the record is cleared and `nothing` is returned, so the caller fits the original data
# under the same scope, as the default call does.
function _y_rescale_scoped(body, plan)
    s = _y_rescale_scale(plan.s)
    s === nothing && return nothing
    sc = _active_control_scope()
    sc === nothing && return body()
    sc.rescale = (; s)
    try
        fit_r = body()
        r = sc.rescale
        if fit_r !== nothing && haskey(r, :mu_idx) && _y_rescale_layout_matches(fit_r, r)
            nls = fit_r.nobs * log(s)
            ustart = sc.control.start
            sc.start_nll = sc.start_nll .+ nls
            for (i, run) in enumerate(sc.optimizer_runs)
                x = collect(run.start)
                x[r.mu_idx] .*= s
                x[r.shift_idx] .+= log(s)
                given = ustart !== nothing && run.stage === :start && run.start_index == 1
                sc.optimizer_runs[i] = merge(run, (; start = Tuple(given ? ustart : x),
                                                   objective = run.objective + nls))
            end
            return fit_r
        end
        sc.used_optim = false; sc.used_se = false; sc.used_weights = false
        sc.start_nll = Float64[]; sc.kept = 0; empty!(sc.optimizer_runs)
        sc.selected_optimizer_stage = :none
        return nothing
    finally
        sc.rescale = nothing
    end
end

# Did the fitter report the layout that `_y_rescale_restore` read off the fit?
function _y_rescale_layout_matches(fit, r)
    haskey(r, :mu_idx) && haskey(r, :shift_idx) || return false
    layout = _y_rescale_restore_layout(fit)
    layout !== nothing || return false
    _y_rescale_indices_ok(r.mu_idx, r.shift_idx, length(fit.theta)) || return false
    return r.mu_idx == layout.mu_idx && r.shift_idx == layout.shift_idx
end

# The data with `y / s` and the scale, or `nothing` when the slice does not apply.
function _y_rescale_plan(f::DrmFormula, fam, kwargs, allowed::Tuple)
    try
        scope = _active_control_scope()
        scope === nothing || _y_rescale_scope_ok(scope, fam) || return nothing
        f.response2 === nothing || return nothing
        all(k -> k in allowed, keys(kwargs)) || return nothing
        haskey(kwargs, :data) || return nothing
        get(kwargs, :method, :ML) === :ML || return nothing
        get(kwargs, :marginal, :LA) === :LA || return nothing
        all(p -> first(p) in (:mu, :sigma, :nu), f.forms) || return nothing
        any(p -> first(p) === :mu, f.forms) || return nothing
        nbar = 0
        for (p, rhs) in f.forms
            terms = rhs isa Tuple ? collect(rhs) : Any[rhs]
            for t in terms
                if t isa FunctionTerm && t.f === (|)
                    (p === :mu && t.args[1] isa ConstantTerm && t.args[1].n == 1 &&
                     t.args[2] isa Term) || return nothing
                    nbar += 1
                elseif !(t isa Term || t isa ConstantTerm || t isa InteractionTerm)
                    return nothing                  # offset, meta_V, sd(), phylo(), log(x), ...
                end
            end
        end
        nbar <= 1 || return nothing
        scope === nothing || nbar == 1 || scope.control.logsigma_clamp_set || return nothing
        data = kwargs[:data]
        raw = _table_column(data, f.response)
        (raw isa AbstractVector && all(v -> v isa Real && isfinite(v), raw) && length(raw) >= 3) ||
            return nothing
        yv = Float64.(raw)
        # The conversion itself can erase a finite, nonzero wider observation.
        any(i -> !iszero(raw[i]) && iszero(yv[i]), eachindex(raw, yv)) && return nothing
        s = _y_rescale_spread(yv)
        s === nothing && return nothing
        _RESCALE_WINDOW[1] <= s <= _RESCALE_WINDOW[2] && return nothing
        scaled = yv ./ s
        # Never silently turn a finite observation into Inf or erase a
        # nonzero observation through underflow in the scale-only map.
        all(isfinite, scaled) || return nothing
        any(i -> !iszero(yv[i]) && iszero(scaled[i]), eachindex(yv, scaled)) && return nothing
        return (; s, data = _replace_table_column(data, f.response, scaled))
    catch _e
        _e isa InterruptException && rethrow()
        return nothing
    end
end

# Check the complete coefficient layout before indexing theta or vcov. A
# duplicated or overlapping block must not silently transform a coordinate twice.
function _y_rescale_restore_layout(fit)
    p = length(fit.theta)
    size(fit.vcov) == (p, p) || return nothing
    blocks = Dict(fit.blocks); names = Dict(fit.coefnames)
    length(blocks) == length(fit.blocks) || return nothing
    length(names) == length(fit.coefnames) || return nothing
    haskey(blocks, :mu) && haskey(blocks, :sigma) && haskey(names, :sigma) || return nothing
    seen = falses(p)
    for (k, rng) in fit.blocks
        k in (:mu, :sigma, :nu, :resd) || return nothing
        haskey(names, k) && length(names[k]) != length(rng) && return nothing
        for j in rng
            (j isa Integer && !(j isa Bool) && 1 <= j <= p && !seen[j]) || return nothing
            seen[j] = true
        end
    end
    all(seen) || return nothing
    haskey(blocks, :resd) && length(blocks[:resd]) != 1 && return nothing
    j0 = findfirst(==("(Intercept)"), names[:sigma])
    j0 === nothing && return nothing
    count(==("(Intercept)"), names[:sigma]) == 1 || return nothing
    mu_idx = collect(blocks[:mu])
    shift_idx = Int[blocks[:sigma][j0]]
    haskey(blocks, :resd) && push!(shift_idx, first(blocks[:resd]))
    return (; mu_idx, shift_idx)
end

# Apply the two diagonal factors separately. Forming s^2 first can overflow
# or underflow even when the final covariance is representable (including 0).
_y_rescale_covariance(V, mscale) = (V .* mscale) .* transpose(mscale)

# Existing NaN covariance entries are intentional for aliased coordinates.
# A multiplicative map must also preserve nonzero values. Additive log-scale
# shifts, in contrast, may legitimately produce an exact zero.
function _y_rescale_representable(before, after; multiplicative = true)
    axes(before) == axes(after) || return false
    return all(eachindex(before, after)) do i
        a, b = before[i], after[i]
        !isfinite(a) || (isfinite(b) && (!multiplicative || iszero(a) || !iszero(b)))
    end
end

# The original-scale fit built from the fit on y / s, or `nothing` when its layout is
# not the expected one (the caller then fits the original data as before).
function _y_rescale_restore(fit, plan)
    fit isa DrmFit || return nothing
    # The rows fitted, not the rows given: a row with a missing predictor is dropped.
    s = _y_rescale_scale(plan.s)
    s === nothing && return nothing
    n = fit.nobs
    n >= 0 || return nothing
    ls = log(s)
    layout = _y_rescale_restore_layout(fit)
    layout === nothing && return nothing
    all(k -> k in _RESCALE_SCALE_KEYS, keys(fit.scales)) || return nothing
    all(==(:mu), keys(fit.means)) && all(==(:mu), keys(fit.obs)) || return nothing
    (fit.ranef === nothing || (fit.ranef isa AbstractDict &&
        all(v -> v isa AbstractVector{<:Real}, values(fit.ranef)))) || return nothing
    (fit.estim_method === :ML && fit.nllgrad === nothing) || return nothing

    p = length(fit.theta)
    mu_idx, shift_idx = layout.mu_idx, layout.shift_idx
    mscale = ones(p); mscale[mu_idx] .= s            # theta = M theta* (on the mean block) ...
    to_orig(θs) = begin
        θ = collect(θs) .* mscale
        θ[shift_idx] .+= ls
        θ
    end
    to_int(θ) = begin
        length(θ) == p || throw(DimensionMismatch("drm: expected $p rescaled coefficients"))
        # Division promotes integer inputs while retaining AD scalar types.
        θs = collect(θ) ./ mscale
        θs[shift_idx] .-= ls
        θs
    end
    nll_s = fit.nll
    nll = nll_s === nothing ? nothing : (θ -> nll_s(to_int(θ)) + n * ls)
    θ = to_orig(fit.theta)
    _y_rescale_representable(fit.theta, θ; multiplicative = false) || return nothing
    _y_rescale_representable(view(fit.theta, mu_idx), view(θ, mu_idx)) || return nothing
    V = _derived_vcov(v -> _y_rescale_covariance(v, mscale), fit.vcov, 1:p)
    _y_rescale_representable(fit.vcov, V) || return nothing
    scl(d) = Dict{Symbol,Vector{Float64}}(k => ((k === :nu || k === :eta_nu) ? copy(v) : v .* s) for (k, v) in d)
    means = Dict{Symbol,Vector{Float64}}(k => v .* s for (k, v) in fit.means)
    obs = Dict{Symbol,Vector{Float64}}(k => v .* s for (k, v) in fit.obs)
    ranef = fit.ranef === nothing ? nothing :
            Dict{Symbol,Vector{Float64}}(k => v .* s for (k, v) in fit.ranef)
    scales = scl(fit.scales)
    if haskey(fit.scales, :clamp_sigma)
        lo, hi, margin = fit.scales[:clamp_sigma]
        # drmTMB discards a standardized optimum outside the identity band.
        # Returning nothing retries in the original units with a widened band.
        any(x -> x < exp(lo) || x > exp(hi), fit.scales[:sigma]) && return nothing
        scales[:clamp_sigma] = [lo + ls, hi + ls, margin]
    end
    for (before, after) in ((fit.means, means), (fit.obs, obs), (fit.scales, scales), (fit.ranef, ranef))
        before === nothing && continue
        all(k -> k === :clamp_sigma || _y_rescale_representable(before[k], after[k]), keys(before)) || return nothing
    end
    loglik = fit.loglik - n * ls
    ml_loglik = fit.ml_loglik - n * ls
    isfinite(fit.loglik) && !isfinite(loglik) && return nothing
    isfinite(fit.ml_loglik) && !isfinite(ml_loglik) && return nothing
    out = DrmFit(fit.family, fit.blocks, fit.coefnames, θ, V, loglik, fit.nobs,
        fit.converged, means, obs, scales, fit.formula, nll, fit.nllgrad, ranef,
        fit.estim_method, fit.reml_loglik, ml_loglik, fit.marginal,
        fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale, fit.control_info,
        fit.uncertainty, fit.geometry)
    # The rank finding is keyed by `theta`, which is a new vector here.
    found = _design_rank_findings(fit)
    found === nothing || _register_design_rank!(out, found)
    return out
end
