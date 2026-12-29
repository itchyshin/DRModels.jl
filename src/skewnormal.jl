# skewnormal.jl — Skew-normal family: location–scale–shape regression with an
# asymmetric (skewed) Gaussian. A formula per parameter — μ (location, identity),
# σ (scale, log link, the `sigma` slot), ν (slant / shape, identity, the `nu`
# slot). The density is Azzalini's skew-normal in internal (ξ, ω, α) form,
#   f(y) = 2·φ((y−ξ)/ω)·Φ(α(y−ξ)/ω) / ω,
# but the PUBLIC parameterisation is the moment form (mirroring drmTMB's
# `skew_normal`): μ is the MEAN of y, σ is the SD of y, and ν is the slant α.
# The internal location/scale are recovered from the moments via
#   δ = α/√(1+α²),  ω = σ/√(1 − 2δ²/π),  ξ = μ − ω·δ·√(2/π).
# As ν → 0 the family collapses to the symmetric Gaussian (and the slant becomes
# weakly identified — see the docstring note). Fixed effects, maximum likelihood.
# `Distributions.Normal` is used qualified for the stable log-pdf / log-cdf of φ/Φ.

import Distributions

@doc """
    SkewNormal()

Skew-normal response family for continuous, asymmetric data: identity link on
the location `μ`, log link on the scale `σ` (the `sigma` slot), and identity link
on the slant `ν` (the `nu` slot). The public parameterisation is the **moment**
form mirroring `drmTMB`'s `skew_normal`: `μ` is the **mean** of `y`, `σ` is the
**SD** of `y`, and `ν` is Azzalini's slant `α`. These are mapped internally to
the location–scale–slant `(ξ, ω, α)` of the density
`f(y) = 2·φ((y−ξ)/ω)·Φ(α(y−ξ)/ω)/ω`.

`ν = 0` recovers the symmetric [`Gaussian`](@ref); `ν > 0` skews right, `ν < 0`
skews left.

```julia
fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1)), SkewNormal(); data = dat)
coef(fit, :mu)[1]           # mean of y (identity)
exp(coef(fit, :sigma)[1])   # SD of y
coef(fit, :nu)[1]           # estimated slant α (identity)
predict_parameters(fit, dat)[:nu]   # same slant (identity; not exp(η))

# Predictor-dependent SD for an ordinary random intercept
fit_sd = drm(bf(@formula(y ~ x + (1 | site)), @formula(sigma ~ 1),
                @formula(nu ~ 1), @formula(sd(site) ~ habitat)),
             SkewNormal(); data = dat)
predict_parameters(fit_sd, dat)[:sd]  # fitted random-intercept SD by site

# Predictor-dependent SD for one independent mean slope
fit_slope_sd = drm(bf(@formula(y ~ x + (0 + x | site)), @formula(sigma ~ 1),
                      @formula(nu ~ 1), @formula(sd(site, coef(x)) ~ habitat)),
                   SkewNormal(); data = dat, nAGQ = 9)
```

!!! note
    Near `ν = 0` the model is (locally) symmetric Gaussian and the slant is only
    weakly identified — its standard error inflates and recovery is loose. The
    fitter starts `ν` at a small nonzero value seeded by the sample-skewness sign
    to break this symmetry. The information matrix is singular at `ν = 0`, so the
    Wald SE for `nu` is unreliable there. [`check_drm`](@ref) reports
    `skew_normal_nu_wald` and warns when every fitted |ν̂| < 0.5 OR a 95% joint
    Wald χ² test that the `nu` block is 0 does not reject (the shared drmTMB rule,
    drmTMB#1540). The 0.5 cutoff is an uncalibrated heuristic (#1060).

    The likelihood in the slant can have two or three local optima, mainly with
    small samples, weakly skewed data or a covariate on `nu`. A fixed-effect fit
    therefore also runs from four fixed extra starts (the default start with the
    slant sign reversed, the first optimum with the slant coefficients negated,
    and slant intercepts of +8 and -8). An extra start replaces the fit so far only
    if all three hold: the run is not iteration-capped and every estimate is finite;
    its log-likelihood, from a plain evaluation at the estimate, is higher by more
    than 1e-5; and the estimate passes the unit-free convergence test and is an
    interior optimum (positive definite Hessian, finite standard errors, none
    inflated out of proportion). So a restart never gives a
    lower log-likelihood, an unconverged fit or a degenerate one, whether or not
    the default fit converged, and a fit whose default start is already best is
    returned unchanged. There are no random numbers. The extra starts multiply the
    run time of a fit by about 8 at n = 100 and n = 1000 and by 6 to 10 at
    n = 10000 (milliseconds up to about 0.4 s); the time goes into the four extra
    optimiser runs, which start far from the optimum. It is a multi-start, not a
    global search: a still better optimum can exist.
    A slant estimate that is large (say above 20 in absolute value) with a standard
    error of similar size signals a flat likelihood (a ridge toward the half-normal
    limit): the data do not pin the slant down. It happens with or without the
    restarts. `fit.scales[:q2_restarts]` records
    `[ran, winning start (0 = default), log-likelihood gain, converged flag changed]`.
    The restarts are skipped when `control = DRMControl(start, multi_start, maxit,
    optimizer)` takes over the optimiser. The random-effect SD route does not
    restart.
    Predictor-dependent SD supports one ordinary mean
    intercept or independent numeric slope and uses one-dimensional adaptive
    Gauss–Hermite quadrature. The residual log SD can have fixed predictors
    (e.g. `sigma ~ 1 + x`). The slant is constant. Both default to intercepts.
    Use `nAGQ = 1` for the Laplace approximation used by drmTMB. This route
    requires complete responses and a full-rank group-level SD design.
    Correlated and structured random effects are not supported on this route.
    Interval coverage calibration is deferred.
""" SkewNormal

@drm_entry function drm(f::DrmFormula, fam::SkewNormal; data, g_tol::Real = 1e-8,
             nAGQ::Union{Nothing,Int} = nothing,
             marginal::Union{Nothing,Symbol} = nothing)
    _drm_entry_guard(f, fam, data)   # #1027 #1022
    # `marginal` exists only so that `update` / `bootstrap` can repeat a fit of the one-`(1 | g)`
    # Laplace route (its fit is tagged `:Laplace`); it is refused everywhere else, never ignored.
    marginal === nothing || marginal === :Laplace || throw(ArgumentError(
        "SkewNormal() accepts `marginal = :Laplace` only (its random-intercept route); " *
        "got `marginal = :$marginal`."))
    if !isempty(_sd_parts(f)) || !isempty(_sdphylo_parts(f))
        marginal === nothing ||
            _refuse_unsupported_kwargs((:marginal,), f, fam, (:control, :data, :g_tol, :nAGQ, :weights))
        nodes = nAGQ === nothing ? _RANEF1D_AGHQ_K : nAGQ
        nodes >= 1 || throw(ArgumentError("nAGQ must be ≥ 1; got $nodes"))
        return _drm_skewnormal_sd_regression(f, fam; data, g_tol, nAGQ = nodes)
    end
    nAGQ === nothing || throw(ArgumentError(
        "nAGQ is currently supported for SkewNormal random-effect SD regression only."))
    # #1123: drop missing/NaN-response rows (warned), like every other univariate fitter.
    missing_fit = _fit_observed_response_rows(f, data) do data_observed
        drm(f, fam; data = data_observed, g_tol = g_tol, marginal = marginal)
    end
    missing_fit !== nothing && return missing_fit

    _lss_only_gaussian_guard(f, fam)   # #544: refuse, never silently drop, sd() parts
    rhs = Dict(f.forms)
    _, re, mv, st = _split_ranef(rhs[:mu])
    (mv === nothing && st === nothing) ||
        error("SkewNormal() does not support meta_V / structured markers")
    # One ordinary `(1 | g)` on the mean: drmTMB's Laplace objective (`zi_re_laplace.jl`); every
    # other random-effect shape stays refused (the route re-checks and names it).
    isempty(re) || return _drm_zi_re_laplace(f, fam; data = data, g_tol = g_tol)
    marginal === nothing ||
        _refuse_unsupported_kwargs((:marginal,), f, fam, (:control, :data, :g_tol, :nAGQ, :weights))
    for (pname, r) in f.forms          # no parameter may carry a random effect
        pname === :mu && continue
        _, re2, mv2, st2 = _split_ranef(r)
        (isempty(re2) && mv2 === nothing && st2 === nothing) ||
            error("SkewNormal() supports fixed effects only")
    end
    # #1089: drop rows with a missing predictor or response (R's na.omit), with a count.
    data = _drop_missing_response_rows(f, _drop_missing_predictor_rows(f, data))
    mu_fixed, offset_term = _extract_offset(rhs[:mu])   # #938: offset(z), coefficient fixed at 1
    y, Xμ, nmμ = _design(f.response, mu_fixed, data)
    _, Xσ, nmσ = _design(f.response, get(rhs, :sigma, ConstantTerm(1)), data)
    _, Xν, nmν = _design(f.response, get(rhs, :nu, ConstantTerm(1)), data)
    return _withformula(_fit_skewnormal(fam, y, Xμ, Xσ, Xν, nmμ, nmσ, nmν, g_tol; offset = _offset_for_fit(fam, offset_term, data, size(Xμ, 1))), f)
end

# One ordinary mean intercept or independent mean slope with a
# predictor-dependent coefficient SD. The family uses moment parameters, so the
# latent coefficient shifts the conditional mean while leaving the response SD
# and slant unchanged.
function _drm_skewnormal_sd_regression(f::DrmFormula, fam::SkewNormal;
                                       data, g_tol::Real = 1e-8,
                                       nAGQ::Int = _RANEF1D_AGHQ_K)
    sdp = _sd_target_parts(f)
    length(sdp) == 1 || throw(ArgumentError(
        "SkewNormal random-effect SD regression requires exactly one `sd(group) ~ …` formula."))
    target = only(sdp)
    grp, sd_rhs = target.target.group, target.rhs
    (target.target.level === :iid && target.target.dpar === :mu &&
     target.target.block === nothing) || throw(ArgumentError(
        "SkewNormal SD regression currently targets one ordinary mean intercept or independent slope."))
    rhs = Dict(f.forms)
    fixed_mu, re, mv, st = _split_ranef(rhs[:mu])
    mv === nothing && st === nothing && length(re) == 1 || throw(ArgumentError(
        "SkewNormal `sd($grp)` currently requires one ordinary intercept or independent numeric slope."))
    kind, re_term = _re_kind(re[1][1])
    member = kind === :intercept ? :intercept : kind === :slope ? re_term : nothing
    kind in (:intercept, :slope) || throw(ArgumentError(
        "SkewNormal SD regression supports `(1 | group)` or one independent numeric `(0 + x | group)` term."))
    target.target.member in (nothing, member) || throw(ArgumentError(
        "SkewNormal SD target `coef($(target.target.member))` does not match the fitted random-effect coefficient `$(member)`."))
    re[1][2] === grp || throw(ArgumentError(
        "SkewNormal `sd($grp)` must name the random-effect grouping variable `$(re[1][2])`."))
    sigma_rhs = get(rhs, :sigma, ConstantTerm(1))
    _, sigma_re, sigma_mv, sigma_st = _split_ranef(sigma_rhs)
    isempty(sigma_re) && sigma_mv === nothing && sigma_st === nothing ||
        throw(ArgumentError("SkewNormal `sd($grp)` requires fixed effects on `sigma`."))
    _, sigma_offset = _extract_offset(sigma_rhs)
    sigma_offset === nothing || throw(ArgumentError(
        "SkewNormal `sd($grp)` does not support an offset on `sigma`."))
    nu_rhs = get(rhs, :nu, ConstantTerm(1))
    nu_rhs isa ConstantTerm && nu_rhs == ConstantTerm(1) || throw(ArgumentError(
        "SkewNormal `sd($grp)` currently requires `nu ~ 1`."))
    for (pname, _) in f.forms
        (pname in (:mu, :sigma, :nu, Symbol("sd_", grp)) ||
         haskey(f.sd_targets, pname)) && continue
        throw(ArgumentError("SkewNormal `sd($grp)` supports only `mu`, fixed `sigma`, " *
                            "fixed `nu ~ 1`, and one `sd($grp)` formula."))
    end
    fixed_mu, offset_term = _extract_offset(fixed_mu)
    offset_term === nothing || throw(ArgumentError(
        "SkewNormal random-effect SD regression does not yet support `offset(...)`."))
    all(_formula_response_observed_mask(f, data)) || throw(ArgumentError(
        "SkewNormal random-effect SD regression currently requires complete responses."))
    y, Xmu, nmmu = _design(f.response, fixed_mu, data)
    _, Xsigma, nmsigma = _design(f.response, sigma_rhs, data)
    _, Xnu, nmnu = _design(f.response, nu_rhs, data)
    gidx, G = _group_index(getproperty(data, grp))
    re_design = if kind === :intercept
        ones(Float64, length(gidx))
    else
        hasproperty(data, re_term) || throw(ArgumentError(
            "SkewNormal random-slope predictor `$re_term` is absent from the data."))
        raw = getproperty(data, re_term)
        raw isa AbstractVector{<:Real} && length(raw) == length(gidx) &&
            all(isfinite, raw) || throw(ArgumentError(
                "SkewNormal random-slope predictor `$re_term` must be numeric, finite, and have one value per response."))
        any(value -> !iszero(value), raw) || throw(ArgumentError(
            "SkewNormal random-slope predictor `$re_term` must contain at least one nonzero value."))
        Float64.(raw)
    end
    Zg, nmsd = _sd_group_design(f.response, sd_rhs, data, gidx, G, grp;
                                schema_cache = f.schema_cache, schema_key = target.key)
    size(Zg, 2) <= G && rank(Zg) == size(Zg, 2) || throw(ArgumentError(
        "SkewNormal `sd($grp)` group-level design is rank deficient."))
    return _withformula(_fit_skewnormal_sd_regression(fam, y, Xmu, Xsigma, Xnu,
        re_design, Zg, gidx, G, nmmu, nmsigma, nmnu, nmsd, grp, g_tol; nAGQ), f)
end

function _skewnormal_logpdf_moment(y, mu, log_sigma, alpha)
    sigma = exp(log_sigma)
    delta = alpha / sqrt(1 + alpha^2)
    omega = sigma / sqrt(1 - 2 * delta^2 / π)
    xi = mu - omega * delta * sqrt(2 / π)
    z = (y - xi) / omega
    return log(2.0) + Distributions.logpdf(Distributions.Normal(), z) +
           Distributions.logcdf(Distributions.Normal(), alpha * z) - log(omega)
end

# Work near zero on the log scale even when y has very small or large
# units. Without a constant column the constraint must stay on the original
# scale, so apply the unit conversion as a fixed offset in the integral.
function _skewnormal_sd_offset!(shift, X, logunit)
    intercept = findfirst(col -> all(isone, col), eachcol(X))
    intercept === nothing && return logunit
    shift[intercept] = logunit
    return 0.0
end

function _fit_skewnormal_sd_regression(fam::SkewNormal, y, Xmu, Xsigma, Xnu,
        re_design, Zg, gidx, G, nmmu, nmsigma, nmnu, nmsd, grp, g_tol; nAGQ::Int)
    n = length(y)
    pmu, psigma, pnu, psd = size(Xmu, 2), size(Xsigma, 2), size(Xnu, 2), size(Zg, 2)
    members = [Int[] for _ in 1:G]
    for i in eachindex(gidx)
        push!(members[gidx[i]], i)
    end
    # Keep the mode search in residual-SD units and equilibrate the mean
    # design so a change in predictor units cannot blow up the line search.
    xscale = [max(norm(col) / sqrt(n), eps()) for col in eachcol(Xmu)]
    X = Xmu ./ xscale'
    beta_mu0 = X \ y
    resid = y - X * beta_mu0
    resid_sd = std(resid)
    unit = isfinite(resid_sd) && resid_sd > 0 ? resid_sd : 1.0
    logunit = log(unit)
    y_scaled = y ./ unit
    i_sigma = pmu + psigma
    i_nu = i_sigma + pnu
    i_sd = i_nu + psd
    shift = zeros(i_sd)
    sigma_offset = _skewnormal_sd_offset!(@view(shift[(pmu+1):i_sigma]), Xsigma, logunit)
    group_offset = _skewnormal_sd_offset!(@view(shift[(i_nu+1):i_sd]), Zg, logunit)
    rule = _AGHQRule(1, nAGQ)
    # Intercepts use one; an independent slope uses its numeric x_i.
    Zre = reshape(Float64.(re_design), n, 1)
    bcache = [zeros(1, G) for _ in 1:Threads.maxthreadid()]
    function scaled_nll(theta)
        beta_mu = @view theta[1:pmu]
        beta_sigma = @view theta[(pmu+1):i_sigma]
        beta_nu = @view theta[(i_sigma+1):i_nu]
        alpha_sd = @view theta[(i_nu+1):i_sd]
        eta_mu = X * beta_mu
        eta_sigma = Xsigma * beta_sigma .- sigma_offset
        eta_nu = Xnu * beta_nu
        sd_group = exp.(Zg * alpha_sd .- group_offset)
        cache = bcache[Threads.threadid()]
        ll = (i, eta) -> _skewnormal_logpdf_moment(y_scaled[i], eta, eta_sigma[i], eta_nu[i])
        total = zero(eltype(theta))
        for gi in 1:G
            Lg = reshape([sd_group[gi]], 1, 1)
            value, bhat = _aghq_group_logint(ll, members[gi], eta_mu, Zre,
                Lg, rule, @view(cache[:, gi]))
            cache[1, gi] = isfinite(bhat[1]) ? bhat[1] : 0.0
            total += value
        end
        return -total
    end
    # The pooled residuals can have the opposite skew to the conditional
    # errors. Project out each group's intercept or slope for the slant start.
    within = resid ./ unit
    for rows in members
        loading = @view re_design[rows]
        r = @view within[rows]
        ss = sum(abs2, loading)
        ss > 0 && (r .-= loading .* (dot(loading, r) / ss))
    end
    alpha0 = sum(t -> t^3, within) < 0 ? -2.0 : 2.0
    theta0 = zeros(i_sd)
    theta0[1:pmu] .= beta_mu0 ./ unit
    theta0[(pmu+1):i_sigma] .= Xsigma \ fill(sigma_offset + log(0.8), n)
    theta0[i_sigma+1] = alpha0
    theta0[(i_nu+1):end] .= Zg \ fill(group_offset + log(0.4), G)
    res = Optim.optimize(scaled_nll, theta0, Optim.LBFGS(),
        Optim.Options(g_tol = g_tol); autodiff = :forward)
    optimum = Optim.minimizer(res)
    H = ForwardDiff.hessian(scaled_nll, optimum)
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = !_optim_capped(res) &&
        _unitfree_converged(H, ForwardDiff.gradient(scaled_nll, optimum))
    # The log-SD shifts leave their standard errors unchanged. Restore
    # both axes of the covariance and the density Jacobian in public units.
    jac = ones(i_sd)
    jac[1:pmu] .= unit ./ xscale
    theta_hat = optimum .* jac .+ shift
    V = _vcov_from_hessian(H)
    V .*= jac .* jac'
    nll(theta) = scaled_nll((theta .- shift) ./ jac) + n * logunit
    loglik = -nll(theta_hat)
    modes = unit .* bcache[Threads.threadid()][1, :]
    sd_group = exp.(Zg * theta_hat[(i_nu+1):i_sd])
    blocks = [:mu => 1:pmu, :sigma => (pmu+1):i_sigma,
              :nu => (i_sigma+1):i_nu, :sd => (i_nu+1):i_sd]
    names = [:mu => nmmu, :sigma => nmsigma, :nu => nmnu, :sd => nmsd]
    means = Dict(:mu => Xmu * theta_hat[1:pmu])
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:sigma => exp.(Xsigma * theta_hat[(pmu+1):i_sigma]),
                  :nu => Xnu * theta_hat[(i_sigma+1):i_nu],
                  :sd_group => sd_group, :sd_group_index => Float64.(gidx),
                  :aghq_nodes => Float64[nAGQ])
    fit = DrmFit(fam, blocks, names, theta_hat, V, loglik, n,
        opt_converged, means, obs, scales)
    return _withiterations(_withranef(_withnll(fit, nll), Dict(grp => modes)),
                           Optim.iterations(res))
end

# Slant restarts. The skew-normal likelihood in the slant ν has two or three local optima on
# some data sets (small n, weakly skewed or symmetric data, a covariate on the slant), and the
# single default start (slant ±2 from the sample-skewness sign) can stop at a worse one than
# drmTMB. The fit therefore also runs L-BFGS from four fixed starts (no random numbers):
#   :flip    the default start with the sign of the slant intercept reversed
#   :mirror  the first optimum with every slant coefficient negated
#   :plus, :minus   the default start with slant intercept +8 and -8
# A start at slant exactly 0 is not used: the moment-form score is flat there and L-BFGS stops
# after a few steps at the Gaussian fit.
#
# The skip rule below (`start`, `multi_start`, `maxit`, `optimizer` in `control`) is the one of
# `_beta_newton_polish`; the Binomial and Gamma restart routes have no control-based skip.
#
# Rule (`_skewnormal_slant_restarts`). A restart replaces the incumbent (the default fit, then the
# best restart so far) only if ALL of these hold, checked in this order:
#   1. the run is not iteration-capped and every estimate is finite;
#   2. its objective, evaluated by a plain call of `nll` at the returned estimate, is lower than
#      the incumbent's by more than `_SKEWNORMAL_RESTART_GAIN` (1e-5). The plain call is used
#      because the objective Optim stores comes from dual numbers and is not trustworthy on a
#      ridge to infinity (it can differ by thousands of nats there);
#   3. the estimate passes unit-free stationarity and is an interior optimum
#      (`_skewnormal_interior_ok`: positive definite Hessian, finite standard errors,
#      none inflated out of proportion).
# So a restart never replaces a fit by an unconverged or degenerate one, and never by one with a
# lower log-likelihood, whether or not the default fit itself converged. The runs this keeps out
# push the slant to 1e3 .. 1e14 (the half-normal limit): a higher objective, but coefficients and
# standard errors that mean nothing (6 of 360 simulated sets with Optim's flag alone). The rule
# is stricter than `_q2_boundary_restarts`, the helper of the Binomial and Gamma routes, which
# can swap one unconverged fit for another on noise, so this route has its own loop.
const _SKEWNORMAL_RESTARTS = (:flip, :mirror, :plus, :minus)
const _SKEWNORMAL_RESTART_SLANT = 8.0
const _SKEWNORMAL_RESTART_GAIN = 1e-5

# Interior optimum: rules 3 to 5 of `convergence_status` (a positive definite Hessian, finite
# standard errors, none inflated out of proportion). Stationarity is checked separately.
function _skewnormal_interior_ok(nll, θ; se_scale = 1.0)
    H = try
        ForwardDiff.hessian(nll, θ)
    catch e
        e isa InterruptException && rethrow()
        return false
    end
    return _skewnormal_interior_ok(H; se_scale)
end

function _skewnormal_interior_ok(H; se_scale = 1.0)
    all(isfinite, H) || return false
    F = cholesky(Symmetric(Matrix(H)); check = false)
    issuccess(F) || return false
    V = inv(F)
    se = _twin_standard_errors(V)
    return _twin_vcov_positive_definite(V) && all(isfinite, se) &&
           !_twin_inflated_se(se ./ se_scale)          # #1453: unit-free
end

# Returns (result, winner, gain, flipped): the Optim result to keep, which start won (0 = the
# default fit, k = k-th of `_SKEWNORMAL_RESTARTS`), the objective gain of the winner over the
# default fit (plain `nll` calls), and whether the converged status changed.
function _skewnormal_slant_restarts(nll, res0, θ0, iα, g_tol; se_scale = 1.0)
    # #1050: positive curvature alone does not establish stationarity at a kink.
    # Check uncapped runs for both conditions, sharing the Hessian between them.
    function stationary_interior(θ)
        H, g = try
            ForwardDiff.hessian(nll, θ), ForwardDiff.gradient(nll, θ)
        catch e
            e isa InterruptException && rethrow()
            return false
        end
        return _unitfree_converged(H, g) && _skewnormal_interior_ok(H; se_scale)
    end

    best, winner = res0, 0
    f0 = nll(Optim.minimizer(res0))
    f_best = isfinite(f0) ? f0 : Inf
    for (k, kind) in enumerate(_SKEWNORMAL_RESTARTS)
        th = copy(θ0)
        if kind === :flip
            th[iα] = -θ0[iα]
        elseif kind === :mirror          # the first optimum, slant coefficients negated
            th = copy(Optim.minimizer(res0)); th[iα:end] .*= -1
        else
            th[iα] = kind === :plus ? _SKEWNORMAL_RESTART_SLANT : -_SKEWNORMAL_RESTART_SLANT
        end
        r = try
            Optim.optimize(nll, th, Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
        catch e
            e isa InterruptException && rethrow()
            nothing                      # a restart that errors is never preferred
        end
        r === nothing && continue
        θr = Optim.minimizer(r)
        (!_optim_capped(r) && all(isfinite, θr)) || continue
        f = nll(θr)
        f_best - f > _SKEWNORMAL_RESTART_GAIN || continue     # also false for NaN
        stationary_interior(θr) || continue
        best, f_best, winner = r, f, k
    end
    winner == 0 && return (res0, 0, 0.0, false)
    θfirst = Optim.minimizer(res0)
    first_ok = !_optim_capped(res0) && all(isfinite, θfirst) &&
        stationary_interior(θfirst)
    return (best, winner, f0 - f_best, !first_ok)
end

# Skew-normal location–scale–shape fit by maximum likelihood. θ = [βμ; βσ; βν]:
# μ = Xμ βμ (mean, identity), log σ = Xσ βσ (SD, log link), ν = Xν βν (slant α,
# identity). Per observation the public (μ, σ, α) are mapped to internal (ξ, ω, α)
# and scored against Azzalini's log-density log 2 + logφ((y−ξ)/ω) + logΦ(α(y−ξ)/ω)
# − log ω. Stable in the tail via Distributions' logpdf/logcdf on Normal().
# O(n) per eval, fully ForwardDiff-differentiable. Mirrors the Student/LogNormal
# fixed fitters.
function _fit_skewnormal(fam::SkewNormal, y, Xμ, Xσ, Xν, nmμ, nmσ, nmν, g_tol; offset = nothing)
    n = length(y)
    pμ, pσ, pν = size(Xμ, 2), size(Xσ, 2), size(Xν, 2)
    rt2_π = sqrt(2.0 / π)
    w = _ctl_weights(n)                  # prior weights: row log-lik multipliers (#931)
    function nll(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]; βν = θ[pμ+pσ+1:pμ+pσ+pν]
        ημ = _eta_with_offset(Xμ, βμ, offset); ησ = Xσ * βσ; ην = Xν * βν      # ημ = mean, ησ = log σ, ην = slant α
        s = zero(eltype(θ))
        @inbounds for i in 1:n
            μ = ημ[i]; σ = exp(ησ[i]); α = ην[i]
            δ = α / sqrt(1 + α^2)
            ω = σ / sqrt(1 - 2 * δ^2 / π)              # δ²<1 ⇒ 1−2δ²/π ∈ (1−2/π, 1] > 0
            ξ = μ - ω * δ * rt2_π
            z = (y[i] - ξ) / ω
            # log f = log2 + logφ(z) + logΦ(α z) − log ω
            s -= w[i] * (log(2.0) + Distributions.logpdf(Distributions.Normal(), z) +
                         Distributions.logcdf(Distributions.Normal(), α * z) - log(ω))
        end
        return s
    end
    yo = _add_offset(y, offset === nothing ? nothing : -offset)   # #938: start from y - offset
    βμ0 = Xμ \ yo
    resid = yo - Xμ * βμ0
    sd0 = std(resid) + eps()
    # Seed the slant from the sample-skewness sign so the α=0 symmetry is broken.
    γ1 = sum(((resid ./ sd0) .^ 3)) / n               # moment skewness estimate
    α0 = clamp(2.0 * sign(γ1 == 0 ? 1.0 : γ1), -4.0, 4.0)   # small, signed, nonzero
    θ0 = zeros(pμ + pσ + pν)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(sd0)                                # σ init (SD scale)
    θ0[pμ+pσ+1] = α0                                   # slant init (identity)
    res = _ctl_optimize((x0, opts, method) -> Optim.optimize(nll, x0, method, opts; autodiff = :forward),
                       θ0; g_tol = g_tol, objective = nll)   # control: maxit / start / multi_start (#948 #994)
    # Slant restarts (see `_SKEWNORMAL_RESTARTS`). Skipped when the user took control of the
    # optimiser (`start`, `multi_start`, `maxit`, `optimizer`): their explicit choice stands.
    restart_info = nothing
    scope = _active_control_scope()
    if scope === nothing || !_ctl_optim_requested(scope.control)
        se_scale = vcat(fill(sd0, pμ), ones(pσ + pν))    # #1453: μ SEs in units of y
        res, winner, gain, flipped = _skewnormal_slant_restarts(nll, res, θ0, pμ + pσ + 1, g_tol;
                                                                se_scale)
        restart_info = (winner = winner, gain = gain, flipped = flipped)
    end
    θ̂ = Optim.minimizer(res); capped = _optim_capped(res)
    # The Hessian feeds the covariance and the converged flag: skip it when the fit is capped and SEs are off.
    H = (capped && !_ctl_merge_se(true)) ? nothing : ForwardDiff.hessian(nll, θ̂)
    V = _ctl_se(() -> _vcov_from_hessian(H), θ̂)
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = !capped && _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ), :nu => (pμ+pσ+1):(pμ+pσ+pν)]
    names = [:mu => nmμ, :sigma => nmσ, :nu => nmν]
    means = Dict(:mu => _eta_with_offset(Xμ, θ̂[1:pμ], offset)); obs = Dict(:mu => Vector{Float64}(y))   # μ = response-scale mean
    scales = Dict(:sigma => exp.(Xσ * θ̂[(pμ+1):(pμ+pσ)]),
                  :nu => Xν * θ̂[(pμ+pσ+1):(pμ+pσ+pν)])
    # bookkeeping as on the other restart routes: [ran, winning start (0 = default, k = k-th of
    # `_SKEWNORMAL_RESTARTS`), logLik gain over the default start, converged status flipped]
    restart_info === nothing || (scales[:q2_restarts] =
        [1.0, Float64(restart_info.winner), Float64(restart_info.gain), restart_info.flipped ? 1.0 : 0.0])
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, opt_converged, means, obs, scales), nll),
        Optim.iterations(res))
end

# #1060: the skew-normal information matrix is singular at ν = 0 (the family
# collapses to the Gaussian, so the slant's score is identically zero there), so
# the Wald SE for ν is not trustworthy in a neighbourhood of 0 — drmTMB#1336
# measured type-I 0.236 for the nominal-0.05 Wald test.
#
# Rule (Shinichi, 25 Oct 2026, drmTMB#1540; reconfirmed SHINICHI-2142-1120): the
# note fires when EITHER
#   (a) every fitted |ν̂ᵢ| < `cut` (0.5), OR
#   (b) a `level` (95%) joint Wald χ² test that the whole `nu` coefficient block
#       is 0 does NOT reject, W = θ̂ᵥ' V̂ᵥ⁻¹ θ̂ᵥ ~ χ²(pᵥ).
# A Wald statistic that cannot be formed (non-finite or singular `nu` covariance
# block) cannot reject either, so (b) holds. The 0.5 cutoff is an uncalibrated
# heuristic. Returns `nothing` for any other family.
const _SKEWNORMAL_NU_WALD_CUT = 0.5
const _SKEWNORMAL_NU_WALD_LEVEL = 0.95

function _skew_normal_nu_wald_rule(ν::AbstractVector, θν::AbstractVector, Vν::AbstractMatrix;
                                   cut::Real = _SKEWNORMAL_NU_WALD_CUT,
                                   level::Real = _SKEWNORMAL_NU_WALD_LEVEL)
    νf = filter(isfinite, ν)
    min_abs = isempty(νf) ? NaN : minimum(abs, νf)
    max_abs = isempty(νf) ? NaN : maximum(abs, νf)
    # "every fitted |ν̂ᵢ| < cut" must hold for ALL rows: a non-finite slant is not evidence of
    # being near 0, so it cannot be dropped to make the remaining rows look all-below.
    all_below = !isempty(νf) && length(νf) == length(ν) && max_abs < cut
    df = length(θν)
    stat = NaN
    if df > 0 && size(Vν) == (df, df) && all(isfinite, θν) && all(isfinite, Vν)
        stat = try
            # A Wald statistic needs a positive-definite covariance; an indefinite or
            # singular block (cholesky throws) gives no valid test, not a rejection.
            C = cholesky(Symmetric(Matrix{Float64}(Vν)))
            float(θν' * (C \ θν))
        catch e
            e isa InterruptException && rethrow()
            NaN                     # non-PD / singular nu-block covariance: no Wald statistic
        end
    end
    pval = (isfinite(stat) && stat >= 0) ? Distributions.ccdf(Distributions.Chisq(df), stat) : NaN
    wald_rejects = isfinite(pval) && pval < 1 - level
    return (near_zero = all_below || !wald_rejects, all_below = all_below,
            wald_rejects = wald_rejects, wald_stat = stat, wald_df = df,
            wald_pvalue = pval, level = float(level),
            min_abs_nu = min_abs, max_abs_nu = max_abs, cut = float(cut))
end

function _skew_normal_nu_wald(fit::DrmFit; cut::Real = _SKEWNORMAL_NU_WALD_CUT,
                              level::Real = _SKEWNORMAL_NU_WALD_LEVEL)
    fit.family isa SkewNormal || return nothing
    haskey(fit.scales, :nu) || return nothing
    i = findfirst(b -> first(b) === :nu, fit.blocks)
    r = i === nothing ? (1:0) : last(fit.blocks[i])
    θν = fit.theta[r]
    hi = isempty(r) ? 0 : last(r)
    Vν = (size(fit.vcov, 1) >= hi && size(fit.vcov, 2) >= hi) ? fit.vcov[r, r] :
         fill(NaN, length(r), length(r))
    return _skew_normal_nu_wald_rule(fit.scales[:nu], θν, Vν; cut = cut, level = level)
end

function _skew_normal_nu_wald_message(r)
    # No Wald statistic and not every |ν̂| below the cutoff: nothing shows the slant is near 0,
    # so say only that the check could not be run (drmTMB#1540 review).
    if !r.all_below && !isfinite(r.wald_pvalue)
        return "SkewNormal slant ν̂ (largest |ν̂| = $(round(r.max_abs_nu; digits = 3))): the " *
            "Wald check of ν = 0 could not be run because the `nu` covariance is missing or " *
            "not positive definite (for example with standard errors switched off). The " *
            "information matrix is singular at ν = 0, so consider a likelihood-ratio test of " *
            "ν = 0 or a profile / bootstrap interval."
    end
    why = String[]
    r.all_below && push!(why, "every fitted |ν̂| < $(r.cut) (largest |ν̂| = " *
                              "$(round(r.max_abs_nu; digits = 3)))")
    if !r.wald_rejects
        push!(why, isfinite(r.wald_pvalue) ?
            "a $(round(Int, 100 * r.level))% Wald test does not reject ν = 0 " *
            "(χ²($(r.wald_df)) = $(round(r.wald_stat; digits = 3)), p = $(round(r.wald_pvalue; digits = 3)))" :
            "a Wald test of ν = 0 could not be formed (non-finite, singular or indefinite `nu` covariance)")
    end
    return "SkewNormal slant ν̂ is near 0 (" * join(why, "; and ") * "): the information " *
        "matrix is singular at ν = 0 (the model collapses to the Gaussian), so the Wald SE / " *
        "CI / test for `nu` is unreliable (anti-conservative; drmTMB#1336). Prefer a " *
        "likelihood-ratio test of ν = 0 or a profile / bootstrap interval."
end
