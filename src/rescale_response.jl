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
const _RESCALE_SCALE_KEYS = (:sigma, :nu, :eta_nu, :cond_fit_eta_re)

# A control scope keeps the ordinary path, with one exception (#1508): `maxit`, `start` or
# `multi_start` on a Gaussian model with one `(1 | g)`, no weights and no explicit optimizer.
# The default call fits that model on y / s, and the first start of `multi_start` has to be
# the default fit, so the scoped fit runs on y / s as well. `_y_rescale_scoped` maps back what
# the scope recorded. Weights, `optimizer`, `se = false` alone and the fixed-effect routes
# keep the ordinary path under a scope, as before.
_y_rescale_scope_ok(scope, fam) = fam isa Gaussian && scope.weights === nothing &&
    scope.control.optimizer === :default && _ctl_starts_requested(scope.control)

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
    x = Vector{Float64}(start)
    x[r.shift_idx] .-= log(r.s)
    x[r.mu_idx] ./= r.s
    return x
end

# Run `body` (the fit on y / s and its `_y_rescale_restore`) for `plan`. Without a control
# scope this is `body()`. With one, the scope is told the scale first, and afterwards its
# record is put on the original scale: start objectives gain n log(s), and recorded starts
# are mapped back (a user `start` is recorded as given). When the fit cannot be mapped back,
# the record is cleared and `nothing` is returned, so the caller fits the original data
# under the same scope, as the default call does.
function _y_rescale_scoped(body, plan)
    sc = _active_control_scope()
    sc === nothing && return body()
    sc.rescale = (; s = plan.s)
    try
        fit_r = body()
        r = sc.rescale
        if fit_r !== nothing && haskey(r, :mu_idx) && _y_rescale_layout_matches(fit_r, r)
            nls = fit_r.nobs * log(plan.s)
            ustart = sc.control.start
            sc.start_nll = sc.start_nll .+ nls
            for (i, run) in enumerate(sc.optimizer_runs)
                x = collect(run.start)
                x[r.mu_idx] .*= plan.s
                x[r.shift_idx] .+= log(plan.s)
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
    blocks = Dict(fit.blocks); names = Dict(fit.coefnames)
    haskey(blocks, :resd) || return false
    j0 = findfirst(==("(Intercept)"), names[:sigma])
    j0 === nothing && return false
    return r.mu_idx == collect(blocks[:mu]) &&
           r.shift_idx == [first(blocks[:sigma]) + j0 - 1, first(blocks[:resd])]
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
        scope === nothing || nbar == 1 || return nothing   # control on a fixed-effect fit: ordinary path
        data = kwargs[:data]
        raw = _table_column(data, f.response)
        (raw isa AbstractVector && all(v -> v isa Real && isfinite(v), raw) && length(raw) >= 3) ||
            return nothing
        yv = Float64.(raw)
        s = std(yv)
        (isfinite(s) && s > 0) || return nothing
        _RESCALE_WINDOW[1] <= s <= _RESCALE_WINDOW[2] && return nothing
        return (; s, data = _replace_table_column(data, f.response, yv ./ s))
    catch _e
        _e isa InterruptException && rethrow()
        return nothing
    end
end

# The original-scale fit built from the fit on y / s, or `nothing` when its layout is
# not the expected one (the caller then fits the original data as before).
function _y_rescale_restore(fit, plan)
    fit isa DrmFit || return nothing
    # The rows fitted, not the rows given: a row with a missing predictor is dropped.
    s, n = plan.s, fit.nobs
    ls = log(s)
    names = Dict(fit.coefnames)
    blocks = Dict(fit.blocks)
    haskey(blocks, :mu) || return nothing
    all(b -> first(b) in (:mu, :sigma, :nu, :resd), fit.blocks) || return nothing
    haskey(blocks, :sigma) && haskey(names, :sigma) || return nothing
    j0 = findfirst(==("(Intercept)"), names[:sigma])
    j0 === nothing && return nothing
    all(k -> k in _RESCALE_SCALE_KEYS, keys(fit.scales)) || return nothing
    all(==(:mu), keys(fit.means)) && all(==(:mu), keys(fit.obs)) || return nothing
    (fit.ranef === nothing || (fit.ranef isa AbstractDict &&
        all(v -> v isa AbstractVector{<:Real}, values(fit.ranef)))) || return nothing
    (haskey(blocks, :resd) ? length(blocks[:resd]) == 1 : true) || return nothing
    (fit.estim_method === :ML && fit.nllgrad === nothing && length(fit.theta) == length(fit.vcov[:, 1])) ||
        return nothing

    p = length(fit.theta)
    mu_idx = collect(blocks[:mu])
    shift_idx = Int[first(blocks[:sigma]) + j0 - 1]
    haskey(blocks, :resd) && push!(shift_idx, first(blocks[:resd]))
    mscale = ones(p); mscale[mu_idx] .= s            # theta = M theta* (on the mean block) ...
    to_orig(θs) = begin
        θ = collect(θs) .* mscale
        θ[shift_idx] .+= ls
        θ
    end
    to_int(θ) = begin
        θs = collect(θ)
        θs[shift_idx] .-= ls
        θs ./ mscale
    end
    nll_s = fit.nll
    nll = nll_s === nothing ? nothing : (θ -> nll_s(to_int(θ)) + n * ls)
    θ = to_orig(fit.theta)
    V = _derived_vcov(v -> v .* (mscale * mscale'), fit.vcov, 1:p)
    scl(d) = Dict{Symbol,Vector{Float64}}(k => ((k === :nu || k === :eta_nu) ? copy(v) : v .* s) for (k, v) in d)
    means = Dict{Symbol,Vector{Float64}}(k => v .* s for (k, v) in fit.means)
    obs = Dict{Symbol,Vector{Float64}}(k => v .* s for (k, v) in fit.obs)
    ranef = fit.ranef === nothing ? nothing :
            Dict{Symbol,Vector{Float64}}(k => v .* s for (k, v) in fit.ranef)
    out = DrmFit(fit.family, fit.blocks, fit.coefnames, θ, V, fit.loglik - n * ls, fit.nobs,
        fit.converged, means, obs, scl(fit.scales), fit.formula, nll, fit.nllgrad, ranef,
        fit.estim_method, fit.reml_loglik, fit.ml_loglik - n * ls, fit.marginal,
        fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale, fit.control_info,
        fit.uncertainty, fit.geometry)
    # The rank finding is keyed by `theta`, which is a new vector here.
    found = _design_rank_findings(fit)
    found === nothing || _register_design_rank!(out, found)
    return out
end
