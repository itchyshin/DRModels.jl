# One ordinary correlated `(1 + x | g)` block on the mean of Gamma and ZeroOneBeta,
# with or without a coefficient-specific `sd(g, coef(.)) ~ w` formula per
# coefficient (twin of itchyshin/drmTMB#2230). TMB-convention Laplace, so the
# objective is the one drmTMB maximises.
#
#   eta_i = X_i beta + b0_g + x_i b1_g,       (u0_g, u1_g) ~ N(0, I) iid over groups,
#   b0_g  = s0_g u0_g,
#   b1_g  = s1_g (rho u0_g + sqrt(1 - rho^2) u1_g),    rho = 0.99999999 tanh(eta_cor),
#   s_kg  = exp(clamp(W_g alpha_k)) with an SD formula, exp(alpha_k) without one.
#
# The block is non-centred: the penalty is ||u_g||^2 / 2 and no Jacobian enters.
# Groups are independent, so the Hessian in u is block diagonal,
#
#   H_g = L_g' Z_g' D_g Z_g L_g + I_2,   L_g = [s0 0; s1 rho  s1 sqrt(1 - rho^2)],
#   -log L = sum_g { sum_{i in g} v_i(eta_i) + ||u_g||^2 / 2 + log det(H_g) / 2 }
#
# at each group's inner mode u_g (the 2 pi constants of the prior and of the
# Laplace normaliser cancel), and the 2 x 2 determinant is closed form.
#
# D_g holds the OBSERVED weights d2(v_i)/d eta_i^2, as TMB's exact Hessian does. The
# expected (Fisher) weights give a different approximation, off by about 1e-3 nat.
# Beta weights can be negative. Where that leaves H_g indefinite, the group uses
# its Fisher weights (H_g is then positive definite by construction) and is flagged in
# `fit.scales[:inner_status]`, so the log-likelihood stays finite.
#
# Written from the published model; no drmTMB (GPL) source is used.

const _CSLOPE_RHO_BOUND = 0.99999999
_cslope_rho(eta_cor) = _CSLOPE_RHO_BOUND * tanh(eta_cor)

# drmTMB's default soft clamp on a modelled log SD: identity on [-12, 12], margin 3.
_cslope_logsd(eta) = _softclamp(eta, -12.0, 12.0, 3.0)

# Codes of `fit.scales[:inner_status]`, one per group.
const _CSLOPE_OK = 0        # observed-weight curvature at a converged mode
const _CSLOPE_FISHER = 1    # observed H_g not positive definite: Fisher weights used
const _CSLOPE_FAILED = 2    # no inner mode found

# (v, dv/deta, observed weight, Fisher weight) for one row, v = -log f. `aux` holds the
# row's distributional linear predictors (`lsigma`, and `lzoi`, `lcoi` for ZeroOneBeta).
@inline function _cslope_obs(::Gamma, y, eta, aux, i)
    _, g, w, wE = _indep_obs_terms(Val(:gamma), y, eta, aux.lsigma[i], nothing)
    return -_gamma_row_logpdf(y, eta, aux.lsigma[i]), g, w, wE
end
@inline function _cslope_obs(::ZeroOneBeta, y, eta, aux, i)
    z = zero(eta)
    # An exact 0 or 1 carries no information on the Beta mean: zero weight.
    y == 0 && return -(_log_logistic(aux.lzoi[i]) + _log1m_logistic(aux.lcoi[i])) + z, z, z, z
    y == 1 && return -(_log_logistic(aux.lzoi[i]) + _log_logistic(aux.lcoi[i])) + z, z, z, z
    v, g, w, wE = _indep_obs_terms(Val(:beta), y, eta, aux.lsigma[i], nothing)
    return v - _log1m_logistic(aux.lzoi[i]), g, w, wE
end

# Penalised negative log joint of one group at u, its gradient, and its Hessian
# with observed and with Fisher weights; each Hessian is `(h11, h21, h22)`.
function _cslope_group(fam, y, x, eta0, aux, idx, s0, s1, rho, u1, u2)
    c = sqrt((1 - rho) * (1 + rho))
    T = promote_type(eltype(eta0), eltype(aux.lsigma), typeof(s0), typeof(s1), typeof(c), typeof(u1))
    f = zero(T); g1 = zero(T); g2 = zero(T)
    a = zero(T); b = zero(T); d = zero(T)
    aE = zero(T); bE = zero(T); dE = zero(T)
    @inbounds for i in idx
        l1 = s0 + x[i] * s1 * rho          # row i of Z_g L_g
        l2 = x[i] * s1 * c
        v, g, w, wE = _cslope_obs(fam, y[i], eta0[i] + l1 * u1 + l2 * u2, aux, i)
        f += v; g1 += l1 * g; g2 += l2 * g
        a += w * l1^2; b += w * l1 * l2; d += w * l2^2
        aE += wE * l1^2; bE += wE * l1 * l2; dE += wE * l2^2
    end
    return (f + (u1^2 + u2^2) / 2, g1 + u1, g2 + u2, (a + 1, b, d + 1), (aE + 1, bE, dE + 1))
end

_cslope_det(h) = h[1] * h[3] - h[2]^2
_cslope_pd(h) = (p = _aghq_primal.(h); all(isfinite, p) && p[1] > 0 && _cslope_det(p) > 0)
_cslope_solve(h, g1, g2) = (D = _cslope_det(h); ((h[3] * g1 - h[2] * g2) / D, (h[1] * g2 - h[2] * g1) / D))

# The curvature to use for a group: the observed one when it is positive definite,
# otherwise the Fisher one, with the status code that records the choice.
_cslope_curvature(hobs, hfisher) =
    _cslope_pd(hobs) ? (hobs, _CSLOPE_OK) : (hfisher, _CSLOPE_FISHER)

# Inner mode of one group in Float64: Newton with step halving from u = 0. An indefinite
# observed Hessian gives way to the Fisher one for that step only.
function _cslope_mode(fam, y, x, eta0, aux, idx, s0, s1, rho; maxiter::Int = 200)
    u1 = u2 = 0.0
    f, g1, g2, hobs, hE = _cslope_group(fam, y, x, eta0, aux, idx, s0, s1, rho, u1, u2)
    for _ in 1:maxiter
        isfinite(f) || return u1, u2, false
        h, _ = _cslope_curvature(hobs, hE)
        _cslope_pd(h) || return u1, u2, false
        d1, d2 = _cslope_solve(h, g1, g2)
        # Once the predicted decrease is below what `f` resolves, step halving would only compare
        # rounding errors: take the full Newton step and stop (the caller polishes twice more).
        g1 * d1 + g2 * d2 <= 1e-12 * (1 + abs(f)) && return u1 - d1, u2 - d2, true
        step, moved = 1.0, false
        while step >= 1e-10
            t1, t2 = u1 - step * d1, u2 - step * d2
            new = _cslope_group(fam, y, x, eta0, aux, idx, s0, s1, rho, t1, t2)
            if isfinite(new[1]) && new[1] <= f
                u1, u2 = t1, t2
                f, g1, g2, hobs, hE = new
                moved = true
                break
            end
            step /= 2
        end
        moved || return u1, u2, false
    end
    return u1, u2, false
end

# Laplace value of one group in the caller's number type. The mode is found on the primal
# values; two exact Newton steps in dual arithmetic then make its first and second
# derivatives in theta exact (the device of adaptive_ghq.jl). Returns `(value, status, u1, u2)`.
function _cslope_group_laplace(fam, y, x, eta0, aux, eta0p, auxp, idx, s0, s1, rho)
    p = _aghq_primal
    m1, m2, ok = _cslope_mode(fam, y, x, eta0p, auxp, idx, p(s0), p(s1), p(rho))
    T = promote_type(eltype(eta0), eltype(aux.lsigma), typeof(s0), typeof(s1), typeof(rho))
    ok || return T(Inf), _CSLOPE_FAILED, m1, m2
    u1, u2 = T(m1), T(m2)
    for _ in 1:2
        _, g1, g2, hobs, _ = _cslope_group(fam, y, x, eta0, aux, idx, s0, s1, rho, u1, u2)
        _cslope_pd(hobs) || break
        d1, d2 = _cslope_solve(hobs, g1, g2)
        u1 -= d1; u2 -= d2
    end
    f, _, _, hobs, hE = _cslope_group(fam, y, x, eta0, aux, idx, s0, s1, rho, u1, u2)
    h, status = _cslope_curvature(hobs, hE)
    _cslope_pd(h) || return T(Inf), _CSLOPE_FAILED, m1, m2
    return f + log(_cslope_det(h)) / 2, status, p(u1), p(u2)
end

# Data and parameter layout of one fit; calling it returns the Laplace negative log-likelihood.
# theta = [beta_mu; beta_sigma; (beta_zoi; beta_coi;) alpha_0; alpha_1; eta_cor].
struct _CorrelatedSlopeNll{F} <: Function
    fam::F
    y::Vector{Float64}
    x::Vector{Float64}
    X::Vector{Matrix{Float64}}            # mu, sigma (, zoi, coi)
    W::NTuple{2,Matrix{Float64}}          # group-level SD designs, intercept then slope
    modelled::NTuple{2,Bool}              # does the coefficient have an SD formula (soft clamp)?
    members::Vector{Vector{Int}}
    ranges::Vector{UnitRange{Int}}
end

function _cslope_unpack(o::_CorrelatedSlopeNll, theta)
    r, q = o.ranges, length(o.X)
    lin = [o.X[k] * theta[r[k]] for k in 1:q]
    sds = ntuple(2) do k
        eta = o.W[k] * theta[r[q + k]]
        exp.(o.modelled[k] ? _cslope_logsd.(eta) : eta)
    end
    lsigma = clamp.(lin[2], -15.0, 15.0)
    aux = q == 2 ? (; lsigma) :
        (; lsigma, lzoi = clamp.(lin[3], -30.0, 30.0), lcoi = clamp.(lin[4], -30.0, 30.0))
    return lin[1], aux, sds, _cslope_rho(theta[end])
end

# Value, per-group status and per-group modes (2 x G) at theta.
function _cslope_evaluate(o::_CorrelatedSlopeNll, theta)
    eta0, aux, sds, rho = _cslope_unpack(o, theta)
    eta0p, auxp = _aghq_primal.(eta0), map(v -> _aghq_primal.(v), aux)
    G = length(o.members)
    total = zero(eltype(theta))
    status = zeros(Int, G)
    modes = zeros(2, G)
    for g in 1:G
        v, status[g], modes[1, g], modes[2, g] = _cslope_group_laplace(
            o.fam, o.y, o.x, eta0, aux, eta0p, auxp, o.members[g], sds[1][g], sds[2][g], rho)
        total += v
    end
    return total, status, modes
end

function (o::_CorrelatedSlopeNll)(theta)
    all(t -> isfinite(_aghq_primal(t)), theta) || return eltype(theta)(1e18)
    value = first(_cslope_evaluate(o, theta))
    return isfinite(_aghq_primal(value)) ? value : eltype(theta)(1e18)
end

# ---------------------------------------------------------------------------
# Front end
# ---------------------------------------------------------------------------

_cslope_has_block(rhs) = any(_rhs_terms(rhs)) do t
    t isa FunctionTerm && t.f === (|) || return false
    lhs = t.args[1]
    lhs isa FunctionTerm && lhs.f === (|) && (lhs = lhs.args[1])     # labelled `(1 + x | p | g)`
    _laplace_lhs_kind(_implicit_re_intercept(lhs)) === :corr
end

# Does this model belong here? ZeroOneBeta has no other route for a correlated block. Gamma
# without an SD formula keeps its default quadrature route and comes here on `:Laplace` only.
function _correlated_slope_route(f::DrmFormula, fam, marginal::Symbol)
    _cslope_has_block(get(Dict(f.forms), :mu, nothing)) || return false
    fam isa ZeroOneBeta && return true
    return _scalar_laplace_requested(marginal) || !isempty(_sd_target_parts(f)) || !isempty(_sdphylo_parts(f))
end

function _drm_correlated_slope(f::DrmFormula, fam::Union{Gamma,ZeroOneBeta}; data, tree, K, A, coords,
                               g_tol::Real, se::Bool, marginal::Symbol)
    who = "$(nameof(typeof(fam)))() correlated `(1 + x | group)` block"
    refuse(msg) = throw(ArgumentError("$who: $msg"))
    marginal === :LA || _scalar_laplace_requested(marginal) || refuse(
        "`marginal = :$marginal` is not available; the block is fitted by the Laplace approximation " *
        "(`marginal = :LA` and `marginal = :Laplace` are the same fit here).")
    rhs = Dict(f.forms)

    # The block must be the only random effect of the model.
    is_bar(t) = t isa FunctionTerm && t.f === (|)
    terms = _rhs_terms(rhs[:mu])
    bars = filter(is_bar, terms)
    fixed_terms = Tuple(filter(!is_bar, terms))
    fixed_rhs = isempty(fixed_terms) ? ConstantTerm(1) :
        length(fixed_terms) == 1 ? only(fixed_terms) : fixed_terms
    length(bars) == 1 || refuse("it must be the only random-effect term. Remove the other term, " *
        "or use independent terms `(1 | group) + (0 + x | group)` where the family admits them.")
    lhs, group_term = only(bars).args
    lhs isa FunctionTerm && lhs.f === (|) && refuse(
        "a covariance label `(1 + x | p | group)` is not supported; write `(1 + x | group)`.")
    lhs = _implicit_re_intercept(lhs)
    vars = [t.sym for t in lhs.args if t isa Term]
    length(vars) == 1 || refuse("exactly one slope is supported (got $(join(vars, ", "))).")
    slope, group = only(vars), group_term.sym
    fixed_mu, _, metav, structured = _split_ranef(fixed_rhs)
    structured === nothing || refuse("it cannot be combined with a structured random effect.")
    metav === nothing || refuse("it cannot be combined with `meta_V()`.")
    all(isnothing, (tree, K, A, coords)) || refuse(
        "it is an ordinary block; do not supply `tree`, `K`, `A` or `coords`.")
    fixed_mu, offset_term = _extract_offset(fixed_mu)
    offset_term === nothing || _refuse_offset_route(fam, "a correlated `(1 + x | group)` block")

    # SD formulas: at most one per coefficient of this block.
    targets = _sd_target_parts(f)
    isempty(_sdphylo_parts(f)) || refuse("a phylogenetic `sd()` formula does not match this block.")
    for item in targets
        t = item.target
        t.level === :iid && t.dpar === :mu && t.block === nothing && t.group === group || refuse(
            "every `sd()` formula must target a coefficient of this block on `mu`, " *
            "`sd($group, coef(intercept))` or `sd($group, coef($slope))`.")
        t.member === nothing && refuse("`sd($group)` does not say which coefficient it models. Under " *
            "`marginal = :LA` and `marginal = :Laplace` alike, write `sd($group, coef(intercept)) ~ ...` " *
            "or `sd($group, coef($slope)) ~ ...`.")
        t.member in (:intercept, slope) || refuse(
            "`coef($(t.member))` is not a coefficient of `(1 + $slope | $group)`.")
    end
    members = (:intercept, slope)
    chosen = [item.target.member for item in targets]
    allunique(chosen) || refuse("each coefficient takes at most one `sd()` formula.")

    dpars = fam isa Gamma ? (:sigma,) : (:sigma, :zoi, :coi)
    for (p, r) in f.forms
        (p === :mu || any(item -> item.key === p, targets)) && continue
        p in dpars || refuse("a `$p` formula is not supported.")
        _, re2, mv2, st2 = _split_ranef(r)
        isempty(re2) && mv2 === nothing && st2 === nothing || refuse(
            "it cannot be combined with a random effect on `$p`.")
    end

    all(_formula_response_observed_mask(f, data)) || refuse(
        "missing responses are not supported; remove the incomplete rows before fitting.")
    y, Xmu, nmmu = _design(f.response, fixed_mu, data)
    if fam isa Gamma
        all(>(0), y) || throw(ArgumentError("Gamma() requires strictly positive responses"))
    else
        all(yi -> 0 <= yi <= 1, y) || throw(ArgumentError(
            "ZeroOneBeta() requires responses in the closed interval [0, 1]"))
    end
    X, names = [Matrix{Float64}(Xmu)], Pair{Symbol,Vector{String}}[:mu => nmmu]
    for p in dpars
        _, Xp, nmp = _design(f.response, get(rhs, p, ConstantTerm(1)), data)
        push!(X, Matrix{Float64}(Xp)); push!(names, p => nmp)
    end
    _require_finite_data_column(data, slope)
    x = Float64.(getproperty(data, slope))
    gidx, G = _group_index(getproperty(data, group); col = group)
    groups = [Int[] for _ in 1:G]
    foreach(i -> push!(groups[gidx[i]], i), eachindex(gidx))
    any(idx -> length(unique(@view x[idx])) > 1, groups) || refuse(
        "it needs within-group variation in the slope predictor. `$slope` is constant within every " *
        "level of `$group`, so the slope SD and the correlation are not identified.")

    # Without SD formulas the two log SDs are plain parameters, named as on the Poisson and
    # NegBinomial2 `marginal = :Laplace` blocks so that `re_sd` and `vc` read them the same way.
    W = Matrix{Float64}[]
    for m in members
        hit = findfirst(==(m), chosen)
        if hit === nothing
            push!(W, ones(G, 1))
            push!(names, (m === :intercept ? :sd_intercept : :sd_slope) => ["$(group):log_sd_$m"])
            continue
        end
        item = targets[hit]
        # Refuses a predictor that varies within a group.
        Wg, nmsd = _sd_group_design(f.response, item.rhs, data, gidx, G, group;
            schema_cache = f.schema_cache, schema_key = item.key)
        size(Wg, 2) <= G && rank(Wg) == size(Wg, 2) || refuse(
            "the group-level design of `sd($group, coef($m))` is rank deficient.")
        push!(W, Matrix{Float64}(Wg))
        push!(names, _sd_target_block(item.target; disambiguate = true) => nmsd)
    end
    push!(names, :recov => ["$(group):atanh_rho"])
    modelled = Tuple(m in chosen for m in members)
    fit = _fit_correlated_slope(fam, Vector{Float64}(y), x, X, Tuple(W), modelled, groups, gidx,
                                names, g_tol; se)
    return _withformula(_withmarginal(fit, :Laplace), f)
end

function _fit_correlated_slope(fam, y, x, X, W, modelled, groups, gidx, names, g_tol; se::Bool = true)
    n, q = length(y), length(X)
    ends = cumsum(length.(last.(names)))
    ranges = [(k == 1 ? 1 : ends[k-1] + 1):ends[k] for k in eachindex(ends)]
    nll = _CorrelatedSlopeNll(fam, y, x, X, W, modelled, groups, ranges)

    # Start: the fixed-effect fit, moderate SDs and no correlation.
    nm = last.(names)
    start = _starting_fit() do
        fam isa Gamma ? _fit_gamma(fam, y, X[1], X[2], nm[1], nm[2], g_tol) :
            _fit_zeroonebeta(fam, y, X..., nm[1:4]..., g_tol)
    end
    theta0 = zeros(ends[end])
    theta0[1:ends[q]] .= start.theta
    theta0[ranges[q+1]] .= W[1] \ fill(log(0.3), size(W[1], 1))
    theta0[ranges[q+2]] .= W[2] \ fill(log(0.3 / max(std(x), 1e-8)), size(W[2], 1))

    opts = Optim.Options(g_tol = g_tol, iterations = 1000)
    run(th) = Optim.optimize(nll, th, Optim.BFGS(linesearch = Optim.LineSearches.BackTracking()),
                             opts; autodiff = :forward)
    res = run(theta0)
    for _ in 1:3                          # a stalled line search restarts with a fresh metric
        Optim.converged(res) && break
        again = run(Optim.minimizer(res))
        Optim.minimum(again) < Optim.minimum(res) || break
        res = again
    end
    theta = Optim.minimizer(res)
    value, status, modes = _cslope_evaluate(nll, theta)
    H = ForwardDiff.hessian(nll, theta)
    V = se ? _vcov_from_hessian(H; context = "correlated intercept-slope Laplace") : fill(NaN, size(H))
    converged = isfinite(value) && !_optim_capped(res) && !any(==(_CSLOPE_FAILED), status) &&
        _unitfree_converged(H, ForwardDiff.gradient(nll, theta))
    any(==(_CSLOPE_FISHER), status) && @warn "The observed curvature was not positive definite in " *
        "$(count(==(_CSLOPE_FISHER), status)) group(s) at the fitted parameters. Fisher weights were used " *
        "there, so the log-likelihood is not the exact Laplace value; see `fit.scales[:inner_status]`."

    _, aux, sds, rho = _cslope_unpack(nll, theta)
    eta = X[1] * theta[ranges[1]]
    scales = Dict{Symbol,Vector{Float64}}(
        :sigma => exp.(aux.lsigma), :eta_cor_mu => [theta[end]], :rho_mu_re => [rho],
        :inner_status => Float64.(status))
    for k in 1:2
        modelled[k] || continue
        block = first(names[q+k])
        scales[block] = sds[k][gidx]
        scales[Symbol(block, "_group")] = sds[k]
    end
    if fam isa Gamma
        mean = exp.(eta)
    else
        mu, zoi, coi = _logistic.(eta), _logistic.(aux.lzoi), _logistic.(aux.lcoi)
        scales[:beta_mu], scales[:zoi], scales[:coi] = mu, zoi, coi
        mean = (1 .- zoi) .* mu .+ zoi .* coi
    end
    if any(==(_CSLOPE_FAILED), status)
        _mark_cond_failed!(scales)
    else
        b0 = sds[1] .* modes[1, :]
        b1 = sds[2] .* (rho .* modes[1, :] .+ sqrt((1 - rho) * (1 + rho)) .* modes[2, :])
        _attach_conditional_structured!(scales, b0[gidx] .+ x .* b1[gidx], b0, b1)
    end
    _warn_at_clamp(string(nameof(typeof(fam))), ["log sigma" => (X[2] * theta[ranges[2]], -15.0, 15.0)])
    blocks = Pair{Symbol,UnitRange{Int}}[first(names[k]) => ranges[k] for k in eachindex(names)]
    fit = DrmFit(fam, blocks, names, theta, V, -nll(theta), n, converged, Dict(:mu => mean),
                 Dict(:mu => copy(y)), scales)
    return _withiterations(_withnll(fit, nll), Optim.iterations(res))
end

# New random effects with the fitted SDs and correlation, then a response draw.
function _correlated_slope_simulator(fit::DrmFit, data)
    block = _ordinary_q2_block(Dict(fit.formula.forms)[:mu])
    for col in (block.group, block.slope)
        hasproperty(data, col) || throw(ArgumentError("bootstrap: data are missing the column `$col`"))
    end
    x = Float64.(getproperty(data, block.slope))
    gidx, G = _group_index(getproperty(data, block.group); col = block.group)
    length(gidx) == length(x) == fit.nobs || throw(ArgumentError(
        "bootstrap: the grouping and slope columns do not match the fitted response rows"))
    o = fit.nll
    # The fitted group order is first seen, which is the order `_group_index` returns.
    G == length(o.members) || throw(ArgumentError("bootstrap: `$(block.group)` does not have the fitted levels"))
    _, _, sds, rho = _cslope_unpack(o, fit.theta)
    eta = o.X[1] * coef(fit, :mu)
    c = sqrt((1 - rho) * (1 + rho))
    return function (rng)
        u = randn(rng, 2, G)
        b0 = sds[1] .* u[1, :]
        b1 = sds[2] .* (rho .* u[1, :] .+ c .* u[2, :])
        mu = _mean_response(fit.family, eta .+ b0[gidx] .+ x .* b1[gidx])
        fit.family isa Gamma && return _simulate_once(fit, rng; mu)
        # `_simulate_once` draws ZeroOneBeta from the stored population mean, not from `mu`.
        sc = fit.scales
        return Float64[_rand_zeroonebeta(rng, mu[i], sc[:sigma][i]^-2, sc[:zoi][i], sc[:coi][i]) for i in eachindex(mu)]
    end
end
