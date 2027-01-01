# truncated_poisson.jl — zero-truncated Poisson family and the hurdle Poisson.
# Twin of drmTMB's `truncated_poisson()`: without `hu` it fits strictly-positive
# counts; with `hu` it is the hurdle Poisson. `Poisson()` + `hu` stays refused.

"""
    TruncatedPoisson()

Zero-truncated Poisson family for strictly-positive counts (≥ 1) — litter sizes,
group sizes given presence. Log link on the mean `λ`, no dispersion parameter,
conditioned on `y ≥ 1`: `P(k) = Poisson(k; λ) / (1 − e^{-λ})`. Mirrors
`drmTMB`'s `truncated_poisson()`.

```julia
fit = drm(bf(@formula(y ~ x)), TruncatedPoisson(); data = dat)
```

For one ordinary random intercept or independent numeric mean slope,
`sd(group) ~ z` models its log SD using predictors constant within group. Select
the random-slope coefficient explicitly with `coef(x)`:

```julia
fit = drm(bf(@formula(y ~ x + (1 | site)), @formula(sd(site) ~ habitat)),
          TruncatedPoisson(); data = dat)

fit_slope = drm(bf(@formula(y ~ x + (0 + x | site)),
                   @formula(sd(site, coef(x)) ~ habitat)),
                TruncatedPoisson(); data = dat)
```

This route uses adaptive one-dimensional quadrature. Correlated, structured and
other random-effect blocks are not yet supported for TruncatedPoisson SD
regression. For a slope, the returned SD describes the random coefficient
multiplied by the row-level value of `x` in the linear predictor.
Missing or `NaN` responses are dropped with a warning, following the package's
observed-row policy; missing predictors still error.

Adding a `hu` part fits the hurdle Poisson, as `truncated_poisson()` with `hu`
does in `drmTMB`: `P(0) = logistic(X_huᵀβ)` and the positive counts follow this
zero-truncated Poisson. Zeros are then allowed in the response, and at least one
count must be positive. `offset(...)` is not supported with `hu`. `Poisson()`
with `hu` is refused; this is the only spelling of the hurdle Poisson.

```julia
fit = drm(bf(@formula(y ~ x), @formula(hu ~ w)), TruncatedPoisson(); data = dat)
```
"""
struct TruncatedPoisson end

@inline function _truncated_poisson_logmass(y, eta, lf)
    λ = exp(eta)
    if λ < 0.001
        # Factor λ out of expm1(λ) before taking logs. Expand
        # log(expm1(λ)/λ) through λ^4 to preserve the score at y = 1.
        correction = λ/2 + λ^2 * (1/24 - λ^2/2880)
        return (y - 1) * eta - lf - correction
    end
    return y * eta - λ - lf - _log1mexp(-λ)
end

@drm_entry function drm(f::DrmFormula, fam::TruncatedPoisson; data, g_tol::Real = 1e-8,
             se::Bool = true, nAGQ::Union{Nothing,Int} = nothing)
    _drm_entry_guard(f, fam, data)   # #1027 #1022
    missing_fit = _fit_observed_response_rows(f, data) do data_observed
        drm(f, fam; data = data_observed, g_tol = g_tol, se = se, nAGQ = nAGQ)
    end
    missing_fit !== nothing && return missing_fit

    if !isempty(_sd_parts(f)) || !isempty(_sdphylo_parts(f))
        nodes = nAGQ === nothing ? _SD_IID_AGHQ_K : nAGQ
        nodes >= 1 || throw(ArgumentError("nAGQ must be ≥ 1; got $nodes"))
        return _drm_truncated_poisson_sd_regression(f, fam; data, g_tol, se,
                                                    nAGQ = nodes)
    end

    nAGQ === nothing || throw(ArgumentError(
        "nAGQ is currently supported for TruncatedPoisson random-effect SD regression only."))

    _lss_only_gaussian_guard(f, fam)   # #544: refuse, never silently drop, sd() parts
    rhs = Dict(f.forms)
    for (_, r) in f.forms
        _, re, mv, st = _split_ranef(r)
        (isempty(re) && mv === nothing && st === nothing) ||
            error("TruncatedPoisson() currently supports fixed effects only")
    end
    # Refuse, never silently drop, a formula part this family does not consume.
    # `bf()` fills in a default `sigma ~ 1`; Poisson has no dispersion, so that
    # intercept-only default is accepted (and ignored, as `Poisson()` does) but any
    # real `sigma` model is refused.
    for (pname, rhs_p) in f.forms
        pname === :sigma && rhs_p isa ConstantTerm && continue
        pname in (:mu, :hu) ||
            error("TruncatedPoisson() supports `mu` and an optional `hu` hurdle " *
                  "part (no dispersion parameter); got an unsupported formula part `$pname`. A `zi` " *
                  "zero-inflation part belongs to Poisson(), whose count " *
                  "component is untruncated -- a different model, not a spelling.")
    end
    mu_fixed, offset_term = _extract_offset(rhs[:mu])   # #938: offset(z), coefficient fixed at 1
    y, Xμ, nmμ = _design(f.response, mu_fixed, data)
    if haskey(rhs, :hu)                                   # hurdle Poisson
        offset_term === nothing || throw(ArgumentError(
            "TruncatedPoisson() with `hu` (hurdle Poisson) does not support `offset(...)`."))
        all(yi -> yi ≥ 0 && isinteger(yi), y) ||
            error("TruncatedPoisson() with `hu` requires non-negative integer counts as the response")
        any(>(0), y) ||
            error("TruncatedPoisson() with `hu` needs at least one positive count")
        _, Xhu, nmhu = _design(f.response, rhs[:hu], data)
        return _withformula(_fit_hurdle_poisson(fam, y, Xμ, Xhu, nmμ, nmhu, g_tol; se), f)
    end
    all(yi -> yi ≥ 1 && isinteger(yi), y) ||
        error("TruncatedPoisson() requires positive integer counts (≥ 1) as the response")
    return _withformula(_fit_truncated_poisson(fam, y, Xμ, nmμ, g_tol; se, offset = _offset_for_fit(fam, offset_term, data, size(Xμ, 1))), f)
end

# Predictor-dependent SD for one ordinary random intercept or independent mean
# slope. The positive-count likelihood, including its zero-truncation
# normalizer, stays inside each row's contribution to the group integral.
function _drm_truncated_poisson_sd_regression(f::DrmFormula,
                                               fam::TruncatedPoisson;
                                               data, g_tol::Real = 1e-8,
                                               se::Bool = true,
                                               nAGQ::Int = _SD_IID_AGHQ_K)
    targets = _sd_target_parts(f)
    length(targets) == 1 || throw(ArgumentError(
        "TruncatedPoisson random-effect SD regression requires exactly one `sd(group) ~ …` formula."))
    target = only(targets)
    descriptor, grp, sd_rhs = target.target, target.target.group, target.rhs
    (descriptor.level === :iid && descriptor.dpar === :mu &&
     descriptor.block === nothing &&
     (descriptor.member === nothing || descriptor.member isa Symbol)) ||
        throw(ArgumentError(
            "TruncatedPoisson SD regression targets one ordinary mean random-effect coefficient."))
    rhs = Dict(f.forms)
    fixed_mu, re, mv, st = _split_ranef(rhs[:mu])
    mv === nothing && st === nothing && length(re) == 1 || throw(ArgumentError(
        "TruncatedPoisson `sd($grp)` currently requires one ordinary random intercept."))
    kind, slope = _re_kind(re[1][1])
    kind in (:intercept, :slope) || throw(ArgumentError(
        "TruncatedPoisson `sd($grp)` supports one ordinary intercept or one independent numeric slope; correlated and structured effects are not implemented."))
    member = kind === :intercept ? :intercept : slope
    descriptor.member in (nothing, member) || throw(ArgumentError(
        "TruncatedPoisson SD target `coef($(descriptor.member))` does not match random-effect coefficient `$(member)`."))
    (kind === :intercept || descriptor.member === member) || throw(ArgumentError(
        "TruncatedPoisson random slopes require an explicit `coef($slope)` SD target."))
    re[1][2] === grp || throw(ArgumentError(
        "TruncatedPoisson `sd($grp)` must target random-effect grouping variable `$(re[1][2])`."))
    sigma_rhs = get(rhs, :sigma, ConstantTerm(1))
    sigma_rhs isa ConstantTerm && sigma_rhs == ConstantTerm(1) || throw(ArgumentError(
        "TruncatedPoisson `sd($grp)` has no residual dispersion model and requires `sigma ~ 1`."))
    haskey(rhs, :hu) && throw(ArgumentError(
        "TruncatedPoisson random-effect SD regression cannot yet be combined with `hu`."))
    for (pname, _) in f.forms
        (pname in (:mu, :sigma, target.key) || haskey(f.sd_targets, pname)) && continue
        throw(ArgumentError(
            "TruncatedPoisson `sd($grp)` supports `mu`, fixed `sigma ~ 1`, and one `sd($grp)` formula."))
    end
    fixed_mu, offset_term = _extract_offset(fixed_mu)
    offset_term === nothing || throw(ArgumentError(
        "TruncatedPoisson random-effect SD regression does not yet support `offset(...)`."))
    y, Xmu, nmmu = _design(f.response, fixed_mu, data)
    all(yi -> yi >= 1 && isinteger(yi), y) || throw(ArgumentError(
        "TruncatedPoisson() requires positive integer counts (≥ 1) as the response"))
    gidx, G = _group_index(getproperty(data, grp))
    Zg, nmsd = _sd_group_design(f.response, sd_rhs, data, gidx, G, grp;
                                schema_cache = f.schema_cache, schema_key = target.key)
    size(Zg, 2) <= G && rank(Zg) == size(Zg, 2) || throw(ArgumentError(
        "TruncatedPoisson `sd($grp)` group-level design is rank deficient; use predictors that vary independently across groups."))
    loading = if kind === :intercept
        nothing
    else
        hasproperty(data, slope) || throw(ArgumentError(
            "TruncatedPoisson random-slope predictor `$slope` is absent from data."))
        raw = getproperty(data, slope)
        raw isa AbstractVector{<:Real} && length(raw) == length(y) && all(isfinite, raw) ||
            throw(ArgumentError(
                "TruncatedPoisson random-slope predictor `$slope` must contain one finite numeric value per response."))
        any(x -> !iszero(x), raw) || throw(ArgumentError(
            "TruncatedPoisson random-slope predictor `$slope` must contain at least one non-zero value."))
        Float64.(raw)
    end
    return _withformula(_fit_truncated_poisson_sd_regression(
        fam, y, Xmu, Zg, loading, gidx, G, nmmu, nmsd, grp, g_tol; se, nAGQ), f)
end

function _fit_truncated_poisson_sd_regression(fam::TruncatedPoisson, y, Xmu,
        Zg, loading, gidx, G, nmmu, nmsd, grp, g_tol; se::Bool = true,
        nAGQ::Int = _SD_IID_AGHQ_K)
    nAGQ >= 1 || throw(ArgumentError("nAGQ must be ≥ 1; got $nAGQ"))
    n = length(y); pmu, psd = size(Xmu, 2), size(Zg, 2)
    members = [Int[] for _ in 1:G]
    for i in 1:n
        push!(members[gidx[i]], i)
    end
    lf = [_logfactorial(round(Int, yi)) for yi in y]
    rule = _AGHQRule(1, nAGQ)
    Zre = loading === nothing ? ones(Float64, n, 1) : reshape(loading, n, 1)
    bcache = zeros(1, G)
    function nll(theta)
        beta = @view theta[1:pmu]
        alpha = @view theta[(pmu+1):(pmu+psd)]
        eta0 = Xmu * beta
        sdgroup = exp.(Zg * alpha)
        ll = (i, eta) -> begin
            etac = clamp(eta, -30.0, 30.0)
            lambda = exp(etac)
            y[i] * etac - lambda - lf[i] - _log1mexp(-lambda)
        end
        total = zero(eltype(theta))
        for gi in 1:G
            Lg = reshape([sdgroup[gi]], 1, 1)
            value, bhat = _aghq_group_logint(ll, members[gi], eta0,
                Zre, Lg, rule, @view(bcache[:, gi]))
            bcache[1, gi] = isfinite(bhat[1]) ? bhat[1] : 0.0
            total += value
        end
        return -total
    end
    theta0 = zeros(pmu + psd)
    theta0[1] = log(max(mean(y) * 0.6, 0.1))
    theta0[(pmu+1):end] .= Zg \ fill(log(0.5), G)
    res = Optim.optimize(nll, theta0, Optim.LBFGS(),
        Optim.Options(g_tol = g_tol); autodiff = :forward)
    theta_hat = Optim.minimizer(res); capped = _optim_capped(res)
    # The Hessian feeds the covariance and the converged flag: skip it when the fit is capped and SEs are off.
    H = (capped && !se) ? nothing : ForwardDiff.hessian(nll, theta_hat)
    V = se ? _vcov_from_hessian(H) :
             fill(NaN, length(theta_hat), length(theta_hat))
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = !capped && _unitfree_converged(H, ForwardDiff.gradient(nll, theta_hat))
    blocks = [:mu => 1:pmu, :sd => (pmu+1):(pmu+psd)]
    names = [:mu => nmmu, :sd => nmsd]
    sdgroup = exp.(Zg * theta_hat[(pmu+1):end])
    means = Dict(:mu => exp.(Xmu * theta_hat[1:pmu]))
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:sd_group => sdgroup, :sd => sdgroup[gidx],
                  :sd_group_index => Float64.(gidx),
                  :aghq_nodes => [Float64(nAGQ)])
    return _withiterations(_withnll(DrmFit(fam, blocks, names, theta_hat,
        V, -nll(theta_hat), n, opt_converged, means, obs, scales), nll),
        Optim.iterations(res))
end

function _fit_truncated_poisson(fam::TruncatedPoisson, y, Xμ, nmμ, g_tol;
                                se::Bool = true, offset = nothing)
    n = length(y); pμ = size(Xμ, 2)
    pμ == 0 && _refuse_empty_mean("TruncatedPoisson()"; random = false)   # #1612
    lf = [_logfactorial(round(Int, yi)) for yi in y]
    w = _ctl_weights(n)                  # prior weights: row log-lik multipliers (#931)
    function nll(θ)
        ημ = _eta_with_offset(Xμ, θ, offset)
        s = zero(eltype(θ))
        @inbounds for i in 1:n
            iszero(w[i]) && continue  # avoid 0 * Inf when exp(η) overflows
            s -= w[i] * _truncated_poisson_logmass(y[i], ημ[i], lf[i])
        end
        return s
    end
    θ0 = zeros(pμ)
    θ0[1] = log(sum(y) / n + eps())
    θ0[1:pμ] .= _offset_start(θ0[1:pμ], Xμ, offset)   # #938
    res = _ctl_optimize((x0, opts, method) -> Optim.optimize(nll, x0, method, opts; autodiff = :forward),
                       θ0; g_tol = g_tol, objective = nll)   # control: maxit / start / multi_start (#948 #994)
    θ̂ = Optim.minimizer(res); capped = _optim_capped(res)
    # The Hessian feeds the covariance and the converged flag: skip it when the fit is capped and SEs are off.
    H = (capped && !_ctl_merge_se(se)) ? nothing : ForwardDiff.hessian(nll, θ̂)
    V = se ? _ctl_se(() -> _vcov_from_hessian(H), θ̂) :
             fill(NaN, length(θ̂), length(θ̂))
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = !capped && _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    blocks = [:mu => 1:pμ]
    names = [:mu => nmμ]
    means = Dict(:mu => exp.(_eta_with_offset(Xμ, θ̂, offset))); obs = Dict(:mu => Vector{Float64}(y))   # untruncated Poisson mean λ̂
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, opt_converged, means, obs, Dict{Symbol,Vector{Float64}}()), nll),
        Optim.iterations(res))
end

# Hurdle Poisson: P(0) = π, P(k>0) = (1-π)·Poisson(k; λ)/(1-e^{-λ}) [zero-truncated],
# with π = logistic(Xhuᵀβ) the hurdle (zero) probability and λ = exp(Xμᵀβ). All
# zeros are structural; the positive part is the zero-truncated Poisson.
function _fit_hurdle_poisson(fam::TruncatedPoisson, y, Xμ, Xhu, nmμ, nmhu, g_tol; se::Bool = true)
    n = length(y); pμ, ph = size(Xμ, 2), size(Xhu, 2)
    pμ == 0 && _refuse_empty_mean("TruncatedPoisson()"; random = false)   # #1612
    lf = [_logfactorial(round(Int, yi)) for yi in y]
    iszero_y = y .== 0
    w = _ctl_weights(n)                  # prior weights: row log-lik multipliers (#931)
    function nll(θ)
        ημ = clamp.(Xμ * θ[1:pμ], -30.0, 30.0); ηh = Xhu * θ[pμ+1:pμ+ph]   # `hu` logit unclipped (#1794)
        s = zero(eltype(θ))
        @inbounds for i in 1:n
            if iszero_y[i]
                s -= w[i] * _log_hurdle(ηh[i])                          # log π
            else
                λ = exp(ημ[i])
                lpos = y[i] * ημ[i] - λ - lf[i]                # log Poisson(k; λ)
                s -= w[i] * (_log1m_hurdle(ηh[i]) + lpos - _log1mexp(-λ))   # − log(1 − e^{-λ})
            end
        end
        return s
    end
    pos = y[y.>0]
    θ0 = zeros(pμ + ph)
    θ0[1] = log(sum(pos) / length(pos))   # λ from non-zeros
    res = _ctl_optimize((x0, opts, method) -> Optim.optimize(nll, x0, method, opts; autodiff = :forward),
                       θ0; g_tol = g_tol, objective = nll)   # control: maxit / start / multi_start (#948 #994)
    θ̂ = Optim.minimizer(res); capped = _optim_capped(res)
    # The Hessian feeds the covariance and the converged flag: skip it when the fit is capped and SEs are off.
    H = (capped && !_ctl_merge_se(se)) ? nothing : ForwardDiff.hessian(nll, θ̂)
    V = se ? _ctl_se(() -> _vcov_from_hessian(H), θ̂) :
             fill(NaN, length(θ̂), length(θ̂))
    converged = !capped && _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    blocks = [:mu => 1:pμ, :hu => (pμ+1):(pμ+ph)]
    names = [:mu => nmμ, :hu => nmhu]
    means = Dict(:mu => exp.(Xμ * θ̂[1:pμ])); obs = Dict(:mu => Vector{Float64}(y))   # untruncated mean λ̂
    scales = Dict(:hu => _logistic.(Xhu * θ̂[(pμ+1):(pμ+ph)]))
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, converged, means, obs, scales), nll),
        Optim.iterations(res))
end
