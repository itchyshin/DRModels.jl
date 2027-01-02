# zeroonebeta.jl — Zero-one-inflated beta family for responses on the CLOSED
# interval [0,1] (proportions that can be exactly 0 or 1). A three-part mixture
# (drmTMB's `zero_one_beta`): with probability `zoi` the value is a boundary
# (P(1|boundary) = `coi`); otherwise a Beta(μ, φ) on (0,1).
#
#   P(y=0)        = zoi·(1-coi)
#   P(y=1)        = zoi·coi
#   f(y∈(0,1))    = (1-zoi)·Beta(y; μφ, (1-μ)φ)
#
# Parameters: mu (logit) / sigma (log, φ=1/σ²) / zoi (logit) / coi (logit). Fixed
# effects, ML. `Distributions.Beta` is used qualified.

import Distributions

"""
    ZeroOneBeta()

Zero-one-inflated beta family for proportions on the closed interval `[0,1]`
with at least one observed value strictly between 0 and 1.
Parameters: `mu` (logit; beta mean on the
interior), `sigma` (log; precision `φ = 1/σ²`), `zoi` (logit; probability the
value is a boundary 0/1), `coi` (logit; probability of 1 given a boundary).
Mirrors `drmTMB`'s `zero_one_beta`. `fitted` returns the unconditional mean
`(1-zoi)·μ + zoi·coi`. `predict` / `predict_parameters(..., type = :response)[:mu]`
return the interior beta mean `logistic(Xβ̂)` (the same quantity drmTMB
returns for the `mu` dpar), not the mixture mean.

A random intercept on the mean, `(1 | g)`, is admitted the same way `Beta()`
admits it: `b_g ~ N(0, σ_b²)` on the logit mean is integrated out per group by
32-node Gauss–Hermite quadrature (mirrors drmTMB's ordinary RI on `zero_one_beta()`'s
`mu`, #723); `sigma`, `zoi`, `coi` stay fixed-effects-only.

A correlated random intercept and slope on the mean, `(1 + x | g)`, is fitted by
the Laplace approximation with observed curvature, as in drmTMB. Each coefficient
may have its own group-level SD formula, `sd(g, coef(intercept)) ~ w` and
`sd(g, coef(x)) ~ w`; a coefficient without one keeps a constant SD. The
correlation is `only(fit.scales[:rho_mu_re])`, and `fit.scales[:inner_status]`
is 0 for each group whose curvature was positive definite, 1 where expected
(Fisher) weights replaced it, and 2 where the group search failed. The block must
be the only random effect; ML only, complete responses only.

A phylogenetic/relatedness random intercept on the mean, `phylo(1 | species)` /
`relmat(1 | id)` (with `K = C`) / `animal(1 | id)` (`A = C`) / `spatial(1 | id)`
(`K = C`), uses the sparse-Laplace mean-phylo engine (#739): `sigma`, `zoi ~ 1`,
`coi ~ 1` (intercept-only) stay fixed effects; `zoi`/`coi` are estimated by
their closed-form Bernoulli MLEs (the atom/coi mixture is completely separable
from the mean/dispersion/phylo likelihood — see `_zeroonebeta_laplace_setup`),
and the Beta interior likelihood on the mean uses the same verified
`:beta_fixed`-derived phylo/relmat spine as `Beta()`.

```julia
fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(zoi ~ 1), @formula(coi ~ 1)), ZeroOneBeta(); data = dat)
fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(zoi ~ 1), @formula(coi ~ 1)), ZeroOneBeta(); data = dat)
fit_slope = drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1), @formula(sd(g, coef(x)) ~ w)),
                ZeroOneBeta(); data = dat)
fit_phy = drm(bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1),
                 @formula(zoi ~ 1), @formula(coi ~ 1)),
              ZeroOneBeta(); data = dat, tree = tr, se = false)
```
"""
struct ZeroOneBeta end

function _zeroonebeta_require_interior(y)
    any(yi -> 0 < yi < 1, y) || throw(ArgumentError(
        "ZeroOneBeta() requires at least one interior response (0 < y < 1) to estimate mu and sigma."))
end

# `marginal` on `ZeroOneBeta`: `:LA` (the default, any case) keeps every route as it was; `:Laplace` is admitted
# for a correlated `(1 + x | g)` block (correlated_slope_laplace.jl; handled before this function's result is used)
# and for exactly one ordinary random intercept `(1 | g)` on the mean (fixed-effect `sigma`, `zoi` and `coi` formulas
# may be present) and is fitted as the adaptive quadrature at one node, which is the Laplace approximation drmTMB
# uses. Returns `true` for `:Laplace`; anything else is refused by name.
function _zeroonebeta_marginal(marginal::Symbol)
    t = Symbol(uppercase(String(marginal)))
    t === :LA && return false
    t === :LAPLACE && return true
    throw(ArgumentError(
        "drm (ZeroOneBeta): `marginal = :$marginal` is not available for ZeroOneBeta(). " *
        "Use the default `marginal = :LA` or `marginal = :Laplace` (one random intercept `(1 | g)`)."))
end

_zeroonebeta_laplace_reject(what) = throw(ArgumentError(
    "marginal = :Laplace is not available for ZeroOneBeta() with $what. This route covers exactly one " *
    "ordinary random intercept `(1 | g)` on the mean. Omit `marginal` (the default `:LA`) for other models."))

# FX3b: `se = false` is recorded on the fit (`DrmFit.uncertainty`), so
# `convergence_status` does not read the skipped (NaN) covariance as a failure.
@drm_entry function drm(f::DrmFormula, fam::ZeroOneBeta; se::Bool = true, kwargs...)
    return _withuncertainty(_drm_zeroonebeta_fit(f, fam; se = se, kwargs...), se)
end

function _drm_zeroonebeta_fit(f::DrmFormula, fam::ZeroOneBeta; data, tree = nothing, K = nothing,
             A = nothing, coords = nothing, g_tol::Real = 1e-8, se::Bool = true, ids = nothing,
             nAGQ::Union{Nothing,Int} = nothing, marginal::Symbol = :LA)
    laplace = _zeroonebeta_marginal(marginal)
    _drm_entry_guard(f, fam, data; tree = tree, K = K, A = A, coords = coords)   # #1027 #1022 #1010
    if _correlated_slope_route(f, fam, marginal)     # (1 + x | g), with or without SD formulas
        nAGQ === nothing || nAGQ == 1 || throw(ArgumentError(
            "ZeroOneBeta() fits a correlated `(1 + x | group)` block by the Laplace approximation " *
            "(one node); `nAGQ = $nAGQ` is not available for it."))
        return _drm_correlated_slope(f, fam; data, tree, K, A, coords, g_tol, se, marginal)
    end
    missing_fit = _fit_observed_response_rows(f, data) do data_observed
        laplace ? drm(f, fam; data = data_observed, tree = tree, K = K, A = A,
                      coords = coords, g_tol = g_tol, se = se, nAGQ = nAGQ, ids = ids, marginal = :Laplace) :
                  drm(f, fam; data = data_observed, tree = tree, K = K, A = A,
                      coords = coords, g_tol = g_tol, se = se, nAGQ = nAGQ, ids = ids)
    end
    missing_fit !== nothing && return missing_fit
    A = _resolve_relatedness_labels(f, data, A, ids)   # #957: match `A` by label

    rhs = Dict(f.forms)
    fixed_mu, re, mv, st = _split_ranef(rhs[:mu])
    fixed_mu, offset_term = _extract_offset(fixed_mu)   # #938: offset(z), coefficient fixed at 1
    offset_term === nothing || _refuse_offset_unless_ordinary_intercept!(fam, re, st, mv)   # one `(1 | g)` takes the offset (#1337 design)
    mv === nothing ||
        error("ZeroOneBeta() does not support meta_V markers")
    sd_targets = _sd_target_parts(f)
    # the `sd(group)` route builds its own design from the stripped formula and applies no offset
    offset_term === nothing || isempty(sd_targets) || _refuse_offset_route(fam, "an `sd()` variance part")
    if laplace
        isempty(sd_targets) || _zeroonebeta_laplace_reject("an `sd(group) ~ ...` formula")
        st === nothing || _zeroonebeta_laplace_reject("a phylogenetic/structured random effect")
        nAGQ === nothing || _zeroonebeta_laplace_reject("`nAGQ`")
        length(re) == 1 || _zeroonebeta_laplace_reject(isempty(re) ? "no random effect (there is nothing to integrate)" :
                                                       "crossed or multiple random effects")
        _re_kind(re[1][1])[1] === :intercept || _zeroonebeta_laplace_reject("a random slope or correlated block")
    end
    if !isempty(sd_targets)
        nodes = nAGQ === nothing ? _SD_IID_AGHQ_K : nAGQ
        nodes >= 1 || throw(ArgumentError("nAGQ must be ≥ 1; got $nodes"))
        return _drm_zeroonebeta_sd_regression(f, fam; data, tree, K, A,
            coords, g_tol, se, rhs, fixed_mu, re, mv, st, nAGQ = nodes)
    end
    nAGQ === nothing || throw(ArgumentError(
        "nAGQ is currently supported for ZeroOneBeta random-effect SD regression only."))
    _lss_only_gaussian_guard(f, fam)   # #544: refuse, never silently drop, sd() parts
    for (pname, r) in f.forms          # only the mean may carry a random effect
        pname === :mu && continue
        _, re2, mv2, st2 = _split_ranef(r)
        (isempty(re2) && mv2 === nothing && st2 === nothing) ||
            error("ZeroOneBeta(): only the mean formula may carry a random effect")
    end
    y, Xμ, nmμ = _design(f.response, fixed_mu, data)
    _, Xσ, nmσ = _design(f.response, get(rhs, :sigma, ConstantTerm(1)), data)
    _, Xz, nmz = _design(f.response, get(rhs, :zoi, ConstantTerm(1)), data)
    _, Xc, nmc = _design(f.response, get(rhs, :coi, ConstantTerm(1)), data)
    all(yi -> 0 <= yi <= 1, y) ||
        error("ZeroOneBeta() requires responses in the closed interval [0, 1]")
    _zeroonebeta_require_interior(y)
    if st !== nothing
        isempty(re) ||
            error("ZeroOneBeta() phylo structured effects cannot be combined with ordinary random effects yet")
        size(Xσ, 2) == 1 && all(x -> x == 1.0, @view Xσ[:, 1]) ||
            error("ZeroOneBeta() phylo/relmat route currently supports a constant `sigma ~ 1` formula")
        size(Xz, 2) == 1 && all(x -> x == 1.0, @view Xz[:, 1]) ||
            error("ZeroOneBeta() phylo/relmat route currently supports a constant `zoi ~ 1` formula")
        size(Xc, 2) == 1 && all(x -> x == 1.0, @view Xc[:, 1]) ||
            error("ZeroOneBeta() phylo/relmat route currently supports a constant `coi ~ 1` formula")
        kind, grp = st
        labels = getproperty(data, grp)
        if kind === :phylo
            tree === nothing && error("phylo(1 | $grp) needs `tree = ...`")
            return _withformula(
                _fit_zeroonebeta_phylo_laplace(fam, y, Xμ, nmμ, nmσ, nmz, nmc, labels, tree, grp, g_tol; se = se), f)
        elseif kind === :relmat || kind === :animal || kind === :spatial
            C = _poisson_structured_cov(kind, grp, K, A, coords)
            return _withformula(
                _fit_zeroonebeta_relmat_laplace(fam, y, Xμ, nmμ, nmσ, nmz, nmc, C, labels, grp, g_tol; se = se,
                    normalize = kind === :spatial), f)
        else
            error("ZeroOneBeta() supports phylo/relmat/animal/spatial(1 | group) among structured markers")
        end
    end
    if !isempty(re)                    # random effect on the logit mean → GHQ (#723)
        length(re) == 1 ||
            error("ZeroOneBeta() supports a single random intercept `(1 | g)` on the mean")
        (rk, _) = _re_kind(re[1][1]); grp = re[1][2]
        rk === :intercept ||
            error("ZeroOneBeta() supports `(1 | g)` on the mean, not `(0 + x | g)` or `(1 + x | g)`")
        gidx, G = _group_index(getproperty(data, grp); col = grp)
        laplace && return _withformula(_withmarginal(
            _fit_zeroonebeta_ranef(fam, y, Xμ, Xσ, Xz, Xc, gidx, G, nmμ, nmσ, nmz, nmc, grp, g_tol; nq = 1,
                                   offset = _offset_for_fit(fam, offset_term, data, length(y))), :Laplace), f)
        return _withformula(
            _fit_zeroonebeta_ranef(fam, y, Xμ, Xσ, Xz, Xc, gidx, G, nmμ, nmσ, nmz, nmc, grp, g_tol;
                                   offset = _offset_for_fit(fam, offset_term, data, length(y))), f)
    end
    return _withformula(_fit_zeroonebeta(fam, y, Xμ, Xσ, Xz, Xc, nmμ, nmσ, nmz, nmc, g_tol; offset = _offset_for_fit(fam, offset_term, data, size(Xμ, 1))), f)
end

function _drm_zeroonebeta_sd_regression(f::DrmFormula, fam::ZeroOneBeta;
                                        data, tree, K, A, coords, g_tol, se,
                                        rhs, fixed_mu, re, mv, st,
                                        nAGQ::Int = _SD_IID_AGHQ_K)
    (tree === nothing && K === nothing && A === nothing && coords === nothing) ||
        throw(ArgumentError("ZeroOneBeta `sd(group) ~ …` currently supports one ordinary mean random intercept; structured covariance inputs are not used."))
    mv === nothing || throw(ArgumentError("ZeroOneBeta SD regression cannot use meta_V()."))
    st === nothing || throw(ArgumentError("ZeroOneBeta SD regression does not support structured random effects."))
    targets = _sd_target_parts(f)
    length(targets) == 1 || throw(ArgumentError(
        "ZeroOneBeta random-effect SD regression requires exactly one `sd(group) ~ …` formula."))
    target = only(targets)
    descriptor = target.target
    (descriptor.level === :iid && descriptor.dpar === :mu &&
     descriptor.block === nothing) || throw(ArgumentError(
        "ZeroOneBeta SD regression targets one ordinary mean random intercept or independent numeric slope."))
    length(re) == 1 || throw(ArgumentError(
        "ZeroOneBeta `sd($(descriptor.group))` requires exactly one ordinary random-effect coefficient."))
    kind, slope = _re_kind(only(re)[1])
    member = kind === :intercept ? :intercept : kind === :slope ? slope : nothing
    kind in (:intercept, :slope) || throw(ArgumentError(
        "ZeroOneBeta `sd($(descriptor.group))` supports `(1 | $(descriptor.group))` or one independent numeric slope `(0 + x | $(descriptor.group))`; correlated blocks are not implemented on this route."))
    descriptor.member in (nothing, member) || throw(ArgumentError(
        "ZeroOneBeta SD target `coef($(descriptor.member))` does not match the fitted random-effect coefficient `$(member)`."))
    grp = only(re)[2]
    grp === descriptor.group || throw(ArgumentError(
        "ZeroOneBeta `sd($(descriptor.group))` must name the random-effect grouping variable `$grp`."))
    for pname in (:sigma, :zoi, :coi)
        dpar_rhs = get(rhs, pname, ConstantTerm(1))
        dpar_rhs isa ConstantTerm && dpar_rhs == ConstantTerm(1) ||
            throw(ArgumentError("ZeroOneBeta `sd($grp)` currently requires fixed `$(pname) ~ 1`."))
    end
    for (pname, _) in f.forms
        (pname in (:mu, :sigma, :zoi, :coi, target.key) ||
         haskey(f.sd_targets, pname)) && continue
        throw(ArgumentError(
            "ZeroOneBeta `sd($grp)` supports only `mu`, fixed `sigma ~ 1`, `zoi ~ 1`, `coi ~ 1`, and one `sd($grp)` formula."))
    end
    all(_formula_response_observed_mask(f, data)) || throw(ArgumentError(
        "ZeroOneBeta random-effect SD regression requires observed responses; remove incomplete rows before fitting."))
    y, Xμ, nmμ = _design(f.response, fixed_mu, data)
    _, Xσ, nmσ = _design(f.response, get(rhs, :sigma, ConstantTerm(1)), data)
    _, Xz, nmz = _design(f.response, get(rhs, :zoi, ConstantTerm(1)), data)
    _, Xc, nmc = _design(f.response, get(rhs, :coi, ConstantTerm(1)), data)
    all(yi -> 0 <= yi <= 1, y) || throw(ArgumentError(
        "ZeroOneBeta() requires responses in the closed interval [0, 1]"))
    _zeroonebeta_require_interior(y)
    gidx, G = _group_index(getproperty(data, grp))
    Zg, nmsd = _sd_group_design(f.response, target.rhs, data, gidx, G, grp;
        schema_cache = f.schema_cache, schema_key = target.key)
    size(Zg, 2) <= G && rank(Zg) == size(Zg, 2) || throw(ArgumentError(
        "ZeroOneBeta `sd($grp)` group-level design is rank deficient; use predictors that vary independently across groups."))
    re_design = if kind === :intercept
        ones(length(y))
    else
        hasproperty(data, slope) || throw(ArgumentError(
            "ZeroOneBeta random-slope predictor `$slope` is absent from data."))
        raw = getproperty(data, slope)
        raw isa AbstractVector{<:Real} && length(raw) == length(y) && all(isfinite, raw) ||
            throw(ArgumentError(
                "ZeroOneBeta random-slope predictor `$slope` must contain one finite numeric value per response."))
        Float64.(raw)
    end
    return _withformula(_fit_zeroonebeta_sd_regression(fam, y, Xμ, Xσ, Xz, Xc,
        Zg, re_design, kind === :intercept, gidx, G, nmμ, nmσ, nmz, nmc,
        nmsd, grp, g_tol; se, K = nAGQ), f)
end

function _fit_zeroonebeta(fam::ZeroOneBeta, y, Xμ, Xσ, Xz, Xc, nmμ, nmσ, nmz, nmc, g_tol; offset = nothing)
    n = length(y)
    pμ, pσ, pz, pc = size(Xμ, 2), size(Xσ, 2), size(Xz, 2), size(Xc, 2)
    i1 = pμ + pσ; i2 = i1 + pz; i3 = i2 + pc
    w = _ctl_weights(n)                  # prior weights: row log-lik multipliers (#931)
    function nll(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:i1]; βz = θ[i1+1:i2]; βc = θ[i2+1:i3]
        ημ = clamp.(_eta_with_offset(Xμ, βμ, offset), -30.0, 30.0); ησ = clamp.(Xσ * βσ, -15.0, 15.0)
        ηz = clamp.(Xz * βz, -30.0, 30.0); ηc = clamp.(Xc * βc, -30.0, 30.0)
        s = zero(eltype(θ))
        @inbounds for i in 1:n
            lzoi = _log_logistic(ηz[i]); l1mzoi = _log1m_logistic(ηz[i])
            if y[i] == 0
                s -= w[i] * (lzoi + _log1m_logistic(ηc[i]))      # log zoi + log(1-coi)
            elseif y[i] == 1
                s -= w[i] * (lzoi + _log_logistic(ηc[i]))        # log zoi + log coi
            else
                μ = _logistic(ημ[i]); φ = exp(-2 * ησ[i])
                s -= w[i] * (l1mzoi + Distributions.logpdf(Distributions.Beta(μ * φ, (1 - μ) * φ), y[i]))
            end
        end
        return s
    end
    # initialisations from the empirical mixture
    isb = (y .== 0) .| (y .== 1)
    cont = y[.!isb]; p̄ = isempty(cont) ? 0.5 : clamp(sum(cont) / length(cont), 1e-3, 1 - 1e-3)
    fb = clamp(sum(isb) / n, 1e-3, 1 - 1e-3)
    nb = sum(isb); co0 = nb == 0 ? 0.5 : clamp(sum(y .== 1) / nb, 1e-3, 1 - 1e-3)
    θ0 = zeros(i3)
    θ0[1] = log(p̄ / (1 - p̄))                 # logit μ
    θ0[pμ+1] = -0.5 * log(10.0)               # σ (φ ≈ 10)
    θ0[i1+1] = log(fb / (1 - fb))             # logit zoi
    θ0[i2+1] = log(co0 / (1 - co0))           # logit coi
    θ0[1:pμ] .= _offset_start(θ0[1:pμ], Xμ, offset)   # #938
    res = _ctl_optimize((x0, opts, method) -> Optim.optimize(nll, x0, method, opts; autodiff = :forward),
                       θ0; g_tol = g_tol, objective = nll)   # control: maxit / start / multi_start (#948 #994)
    θ̂ = Optim.minimizer(res); capped = _optim_capped(res)
    # The Hessian feeds the covariance and the converged flag: skip it when the fit is capped and SEs are off.
    H = (capped && !_ctl_merge_se(true)) ? nothing : ForwardDiff.hessian(nll, θ̂)
    V = _ctl_se(() -> _vcov_from_hessian(H), θ̂)
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = !capped && _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):i1, :zoi => (i1+1):i2, :coi => (i2+1):i3]
    names = [:mu => nmμ, :sigma => nmσ, :zoi => nmz, :coi => nmc]
    μ̂ = _logistic.(_eta_with_offset(Xμ, θ̂[1:pμ], offset))
    zoî = _logistic.(Xz * θ̂[(i1+1):i2]); coî = _logistic.(Xc * θ̂[(i2+1):i3])
    means = Dict(:mu => (1 .- zoî) .* μ̂ .+ zoî .* coî)   # unconditional mean (drmTMB fitted)
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:beta_mu => μ̂,
                  :sigma => exp.(Xσ * θ̂[(pμ+1):i1]),
                  :zoi => zoî,
                  :coi => coî)
    _record_clamps!(scales; sigma = (-15.0, 15.0))
    _warn_at_clamp("zero-one beta", ["log sigma" => (Xσ * θ̂[(pμ+1):i1], -15.0, 15.0)])   # #959
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, opt_converged, means, obs, scales), nll),
        Optim.iterations(res))
end

# Predictor-dependent SD for one ordinary mean random coefficient. Intercept
# and independent numeric-slope loadings multiply the same group-specific SD.
function _fit_zeroonebeta_sd_regression(fam::ZeroOneBeta, y, Xμ, Xσ, Xz, Xc,
        Zg, re_design, is_intercept::Bool, gidx, G, nmμ, nmσ, nmz, nmc, nmsd, grp, g_tol;
        se::Bool = true, K::Int = _SD_IID_AGHQ_K)
    n = length(y)
    pμ, pσ, pz, pc, psd = size(Xμ, 2), size(Xσ, 2), size(Xz, 2),
                              size(Xc, 2), size(Zg, 2)
    i1 = pμ + pσ; i2 = i1 + pz; i3 = i2 + pc
    members = [Int[] for _ in 1:G]
    for i in 1:n
        push!(members[gidx[i]], i)
    end
    rule = _AGHQRule(1, K)
    Zre = reshape(Float64.(re_design), n, 1)
    bcache = zeros(1, G)
    function nll(θ)
        βμ = @view θ[1:pμ]
        βσ = @view θ[(pμ+1):i1]
        βz = @view θ[(i1+1):i2]
        βc = @view θ[(i2+1):i3]
        α = @view θ[(i3+1):(i3+psd)]
        η0 = Xμ * βμ
        ησ = clamp.(Xσ * βσ, -15.0, 15.0)
        ηz = clamp.(Xz * βz, -30.0, 30.0)
        ηc = clamp.(Xc * βc, -30.0, 30.0)
        τgroup = exp.(Zg * α)
        ll = function (i, η)
            lzoi = _log_logistic(ηz[i])
            if y[i] == 0
                return lzoi + _log1m_logistic(ηc[i])
            elseif y[i] == 1
                return lzoi + _log_logistic(ηc[i])
            end
            μ = _logistic(clamp(η, -30.0, 30.0))
            φ = exp(-2 * ησ[i])
            return _log1m_logistic(ηz[i]) +
                Distributions.logpdf(Distributions.Beta(μ * φ,
                    (1 - μ) * φ), y[i])
        end
        total = zero(eltype(θ))
        for (gi, idx) in enumerate(members)
            isempty(idx) && continue
            L = reshape([τgroup[gi]], 1, 1)
            logint, bhat = _aghq_group_logint(ll, idx, η0, Zre, L, rule,
                @view(bcache[:, gi]))
            if all(isfinite, bhat)
                bcache[:, gi] .= bhat
            else
                bcache[:, gi] .= 0.0
            end
            total += logint
        end
        return -total
    end
    isb = (y .== 0) .| (y .== 1)
    cont = y[.!isb]
    p̄ = isempty(cont) ? 0.5 : clamp(sum(cont) / length(cont), 1e-3, 1 - 1e-3)
    fb = clamp(sum(isb) / n, 1e-3, 1 - 1e-3)
    nb = sum(isb)
    co0 = nb == 0 ? 0.5 : clamp(sum(y .== 1) / nb, 1e-3, 1 - 1e-3)
    θ0 = zeros(i3 + psd)
    θ0[1] = log(p̄ / (1 - p̄))
    θ0[pμ+1] = -0.5 * log(10.0)
    θ0[i1+1] = log(fb / (1 - fb))
    θ0[i2+1] = log(co0 / (1 - co0))
    θ0[(i3+1):end] .= Zg \ fill(log(0.5), G)
    res = Optim.optimize(nll, θ0, Optim.LBFGS(),
                         Optim.Options(g_tol = g_tol); autodiff = :forward)
    θ̂ = Optim.minimizer(res); capped = _optim_capped(res)
    # The Hessian feeds the covariance and the converged flag: skip it when the fit is capped and SEs are off.
    H = (capped && !se) ? nothing : ForwardDiff.hessian(nll, θ̂)
    V = se ? _vcov_from_hessian(H) :
             fill(NaN, length(θ̂), length(θ̂))
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = !capped && _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):i1, :zoi => (i1+1):i2,
              :coi => (i2+1):i3, :sd => (i3+1):(i3+psd)]
    names = [:mu => nmμ, :sigma => nmσ, :zoi => nmz, :coi => nmc,
             :sd => nmsd]
    μ̂ = _logistic.(Xμ * θ̂[1:pμ])
    zoî = _logistic.(Xz * θ̂[(i1+1):i2])
    coî = _logistic.(Xc * θ̂[(i2+1):i3])
    τgroup = exp.(Zg * θ̂[(i3+1):(i3+psd)])
    means = Dict(:mu => (1 .- zoî) .* μ̂ .+ zoî .* coî)
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:beta_mu => μ̂,
                  :sigma => exp.(Xσ * θ̂[(pμ+1):i1]),
                  :zoi => zoî, :coi => coî,
                  :sd_group => τgroup, :sd => τgroup[gidx],
                  :sd_group_index => Float64.(gidx),
                  :aghq_nodes => [Float64(K)])
    _record_clamps!(scales; sigma = (-15.0, 15.0))
    _warn_at_clamp("zero-one beta", ["log sigma" =>
        (Xσ * θ̂[(pμ+1):i1], -15.0, 15.0)])
    return _withiterations(_withnll(DrmFit(fam, blocks, names, θ̂, V,
        -nll(θ̂), n, opt_converged, means, obs, scales), nll),
        Optim.iterations(res))
end

# ZeroOneBeta with a random intercept (1|g) on the logit mean (#723). Mirrors
# `_fit_beta_ranef` (beta.jl): b_g ~ N(0,σ_b²) integrated out per group by
# adaptive Gauss–Hermite quadrature at each group's conditional mode
# (`_SD_IID_AGHQ_K` nodes; the earlier non-adaptive prior-scale 32-node grid was
# up to 0.34 nat off the exact marginal); sigma/zoi/coi stay fixed effects (they do
# not depend on the group random effect, so only the Beta-interior term inside
# the quadrature sum changes with δ = √2·σ_b·z_k — the atom log-probabilities
# (log zoi + log(1-coi) / log zoi + log coi) are added at every node unchanged).
function _fit_zeroonebeta_ranef(fam::ZeroOneBeta, y, Xμ, Xσ, Xz, Xc, gidx, G, nmμ, nmσ, nmz, nmc, grp, g_tol;
                                nq::Int = _SD_IID_AGHQ_K, offset = nothing)
    n = length(y)
    pμ, pσ, pz, pc = size(Xμ, 2), size(Xσ, 2), size(Xz, 2), size(Xc, 2)
    i1 = pμ + pσ; i2 = i1 + pz; i3 = i2 + pc
    members = [Int[] for _ in 1:G]
    for i in 1:n
        push!(members[gidx[i]], i)
    end
    rule = _AGHQRule(1, nq); Zre = ones(n, 1); bcache = zeros(1, G)   # per-group AGHQ
    function nll(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:i1]; βz = θ[i1+1:i2]; βc = θ[i2+1:i3]
        σb = exp(θ[i3+1])
        η0 = _eta_with_offset(Xμ, βμ, offset); ησ = clamp.(Xσ * βσ, -15.0, 15.0)
        ηz = clamp.(Xz * βz, -30.0, 30.0); ηc = clamp.(Xc * βc, -30.0, 30.0)
        ll = function (i, η)
            lzoi = _log_logistic(ηz[i])
            y[i] == 0 && return lzoi + _log1m_logistic(ηc[i])
            y[i] == 1 && return lzoi + _log_logistic(ηc[i])
            μ = _logistic(clamp(η, -30.0, 30.0)); φ = exp(-2 * ησ[i])
            return _log1m_logistic(ηz[i]) +
                Distributions.logpdf(Distributions.Beta(μ * φ, (1 - μ) * φ), y[i])
        end
        return -_aghq_marginal_loglik(ll, members, η0, Zre, reshape([σb], 1, 1), rule, bcache)
    end
    # initialisations from the empirical mixture (as in `_fit_zeroonebeta`), plus a
    # moderate random-intercept SD start.
    isb = (y .== 0) .| (y .== 1)
    cont = y[.!isb]; p̄ = isempty(cont) ? 0.5 : clamp(sum(cont) / length(cont), 1e-3, 1 - 1e-3)
    fb = clamp(sum(isb) / n, 1e-3, 1 - 1e-3)
    nb = sum(isb); co0 = nb == 0 ? 0.5 : clamp(sum(y .== 1) / nb, 1e-3, 1 - 1e-3)
    θ0 = zeros(i3 + 1)
    θ0[1] = log(p̄ / (1 - p̄))                 # logit μ
    θ0[1:pμ] .= _offset_start(θ0[1:pμ], Xμ, offset)   # #938
    θ0[pμ+1] = -0.5 * log(10.0)               # σ (φ ≈ 10)
    θ0[i1+1] = log(fb / (1 - fb))             # logit zoi
    θ0[i2+1] = log(co0 / (1 - co0))           # logit coi
    θ0[i3+1] = log(0.5)                        # log σ_b
    res = Optim.optimize(nll, θ0, Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
    θ̂ = Optim.minimizer(res); capped = _optim_capped(res)
    # The Hessian feeds the covariance and the converged flag: skip it when the fit is capped and SEs are off.
    H = (capped && !_ctl_merge_se(true)) ? nothing : ForwardDiff.hessian(nll, θ̂)
    V = _ctl_se(() -> _vcov_from_hessian(H), θ̂)
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = !capped && _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):i1, :zoi => (i1+1):i2, :coi => (i2+1):i3,
              :resd => (i3+1):(i3+1)]
    names = [:mu => nmμ, :sigma => nmσ, :zoi => nmz, :coi => nmc, :resd => [String(grp)]]
    μ̂ = _logistic.(_eta_with_offset(Xμ, θ̂[1:pμ], offset))   # fixed-effect (b=0) conditional mean, as `_fit_beta_ranef` reports
    zoî = _logistic.(Xz * θ̂[(i1+1):i2]); coî = _logistic.(Xc * θ̂[(i2+1):i3])
    means = Dict(:mu => (1 .- zoî) .* μ̂ .+ zoî .* coî)   # unconditional mean (drmTMB fitted)
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:beta_mu => μ̂,
                  :sigma => exp.(Xσ * θ̂[(pμ+1):i1]),
                  :zoi => zoî,
                  :coi => coî)
    _record_clamps!(scales; sigma = (-15.0, 15.0))
    _warn_at_clamp("zero-one beta", ["log sigma" => (Xσ * θ̂[(pμ+1):i1], -15.0, 15.0)])   # #959
    _record_cond_fit_aghq!(scales, nll, θ̂, bcache, gidx, Zre)   # fitted-row modes for `fitted(fit)`
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, opt_converged, means, obs, scales), nll),
        Optim.iterations(res))
end

# ---- Phylo/relmat structured random intercept on the mean (#739) -----------
# `zoi`/`coi` (intercept-only, `zoi ~ 1` / `coi ~ 1`) are completely separable
# from the mean/dispersion/phylo likelihood: their log-likelihood contribution
# (`log zoi`/`log(1-zoi)` for the atom/interior split, `log coi`/`log(1-coi)`
# for the 1-vs-0 split among atoms) does not depend on η, φ, or the phylo
# random effect at all, so their joint MLE is exactly the closed-form Bernoulli
# MLE computed here — no separate optimization axis is needed in the
# nuisance-Laplace spine (`Val(:zeroonebeta_fixed)`, sparse_laplace_glmm.jl,
# treats them as fixed `aux` fields). This mirrors `_beta_laplace_setup` for
# the mean/dispersion piece, restricted to the interior (non-atom) rows.
function _zeroonebeta_laplace_setup(y, Xμ)
    yv = Float64.(y)
    isatom = (yv .== 0) .| (yv .== 1)
    n = length(yv)
    nb = sum(isatom)
    zoi = clamp(nb / n, 1e-6, 1 - 1e-6)
    coi = nb == 0 ? 0.5 : clamp(sum(yv .== 1) / nb, 1e-6, 1 - 1e-6)
    ylogit = [isatom[i] ? 0.0 : (log(yv[i]) - log1p(-yv[i])) for i in 1:n]
    function aux_from(logsigma)
        φ = exp(clamp(-2 * logsigma, -8.0, 8.0))
        return (y = yv, precision = φ, ylogit = ylogit,
                lgammaφ = loggamma(φ), digammaφ = digamma(φ),
                zoi = zoi, coi = coi, isatom = isatom)
    end
    cont = yv[.!isatom]
    ȳ = isempty(cont) ? 0.5 : clamp(sum(cont) / length(cont), 1e-4, 1 - 1e-4)
    v = length(cont) > 1 ? sum(abs2, cont .- ȳ) / (length(cont) - 1) : 0.1
    φ0 = max(ȳ * (1 - ȳ) / max(v, eps()) - 1, 0.5)
    θβ0 = zeros(size(Xμ, 2))
    θβ0[1] = log(ȳ / (1 - ȳ))
    return aux_from, θβ0, -0.5 * log(φ0), zoi, coi
end

# Append the closed-form zoi/coi block (Bernoulli MLEs, asymptotic variance
# 1/(n·p·(1-p)) on the logit scale, independent of the phylo/dispersion block
# by the separability above) onto a `_fit_phylo_mean_laplace_nuisance` /
# `_fit_general_mean_laplace_nuisance` fit (`:mu`/`:sigma`/`:resd` blocks).
function _augment_zeroonebeta_fit(fit::DrmFit, zoi, coi, nmz, nmc, y, n, nb)
    p0 = length(fit.theta)
    θ̂ = vcat(fit.theta, log(zoi / (1 - zoi)), log(coi / (1 - coi)))
    V = _derived_vcov(fit.vcov, 1:p0) do v
        out = zeros(p0 + 2, p0 + 2)
        out[1:p0, 1:p0] .= v
        out[p0+1, p0+1] = 1 / (n * zoi * (1 - zoi))
        out[p0+2, p0+2] = nb == 0 ? NaN : 1 / (nb * coi * (1 - coi))
        out
    end
    blocks = vcat(fit.blocks, [:zoi => (p0+1):(p0+1), :coi => (p0+2):(p0+2)])
    names = vcat(fit.coefnames, [:zoi => nmz, :coi => nmc])
    μ̂ = fit.means[:mu]                              # `:beta_fixed`-kind fixed-effect (b=0) conditional mean
    means = merge(fit.means, Dict(:mu => (1 - zoi) .* μ̂ .+ zoi * coi))   # unconditional mean (drmTMB fitted)
    obs = merge(fit.obs, Dict(:mu => Vector{Float64}(y)))
    scales = merge(fit.scales, Dict(:beta_mu => μ̂, :zoi => fill(zoi, n), :coi => fill(coi, n)))
    return DrmFit(fit.family, blocks, names, θ̂, V, fit.loglik, fit.nobs, fit.converged,
                  means, obs, scales, fit.formula, fit.nll, fit.nllgrad, fit.ranef,
                  fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal,
                  fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale,
                  fit.uncertainty, fit.geometry)
end

"""
    _fit_zeroonebeta_phylo_laplace(fam, y, Xμ, nmμ, nmσ, nmz, nmc, labels, tree, grp, g_tol; se)

`ZeroOneBeta()` sparse-Laplace fit with a phylogenetic random intercept
`phylo(1 | grp)` on the logit mean (#739). `zoi ~ 1` / `coi ~ 1` are fixed by
their closed-form Bernoulli MLEs (`_zeroonebeta_laplace_setup`); the interior
Beta likelihood on the mean reuses the verified `:beta_fixed`-derived
`_fit_phylo_mean_laplace_nuisance` spine via the additive `:zeroonebeta_fixed`
kernel (atom rows contribute zero η-derivatives; sparse_laplace_glmm.jl).
"""
function _fit_zeroonebeta_phylo_laplace(fam, y, Xμ, nmμ, nmσ, nmz, nmc, labels,
                                        tree, grp, g_tol; se::Bool = true,
                                        polish_iterations::Int = 0)
    n = length(y)
    nb = sum((Float64.(y) .== 0) .| (Float64.(y) .== 1))
    aux_from, θβ0, θσ0, zoi, coi = _zeroonebeta_laplace_setup(y, Xμ)
    fit = _fit_phylo_mean_laplace_nuisance(
        fam, Val(:zeroonebeta_fixed), aux_from, n, Xμ, labels, tree, nmμ, nmσ,
        grp, g_tol; θβ0 = θβ0, θσ0 = θσ0, sigma_scale = _sparse_scored_sigma,
        se = se, polish_iterations = polish_iterations
    )
    return _augment_zeroonebeta_fit(fit, zoi, coi, nmz, nmc, y, n, nb)
end

"""
    _fit_zeroonebeta_relmat_laplace(fam, y, Xμ, nmμ, nmσ, nmz, nmc, C, labels, grp, g_tol; se)

`ZeroOneBeta()` sparse-Laplace fit with a general user-supplied PD covariance
`C` on the logit-mean random intercept (`relmat`/`animal`/`spatial(1 | grp)`;
#739). Reuses the phylo nuisance spine via `_general_cov_setup`, exactly as
`_fit_beta_relmat_laplace` does for `Beta()`.
"""
function _fit_zeroonebeta_relmat_laplace(fam, y, Xμ, nmμ, nmσ, nmz, nmc, C,
                                         labels, grp, g_tol; se::Bool = true,
                                         polish_iterations::Int = 0,
                                         normalize::Bool = false)
    n = length(y)
    nb = sum((Float64.(y) .== 0) .| (Float64.(y) .== 1))
    Q, leaf_node = _general_cov_setup(C, labels; normalize)
    aux_from, θβ0, θσ0, zoi, coi = _zeroonebeta_laplace_setup(y, Xμ)
    fit = _fit_general_mean_laplace_nuisance(
        fam, Val(:zeroonebeta_fixed), aux_from, n, Xμ, Q, leaf_node, nmμ, nmσ,
        grp, g_tol; θβ0 = θβ0, θσ0 = θσ0, sigma_scale = _sparse_scored_sigma,
        se = se, polish_iterations = polish_iterations
    )
    return _augment_zeroonebeta_fit(fit, zoi, coi, nmz, nmc, y, n, nb)
end
