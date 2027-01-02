# heritability.jl — user-facing comparative-biology derived quantities WITH CIs
# for the structured-Gaussian fits (`phylo`/`relmat`/`animal`/`spatial` random
# intercepts, single- and two-component). The headline ratios are
#
#   * phylogenetic heritability / signal   h² = σ²_a / (Σ_k σ²_k + σ²_resid)
#   * repeatability / ICC                  R  = σ²_g / (σ²_g + σ²_resid)
#
# These are smooth nonlinear maps g(θ) of the WORKING-scale variance parameters
# (each component lives on log σ, so σ²_k = exp(2·θ_k)). We reuse the merged
# epsilon-method / generalized-delta infrastructure (`bias_correct`) to get a
# point estimate + bias-corrected estimate + delta-method SE + Wald CI, with the
# EXACT gradient/Hessian threaded through the log → variance map by ForwardDiff.
# Optionally a TRUE profile-likelihood CI on the derived ratio (a constrained
# re-fit: at each fixed ratio, re-maximise the stored NLL over ALL nuisance
# parameters — not a substitution/ELR profile that freezes them at the MLE) is
# available via `method = :profile`.
#
# All ratios are bounded in [0, 1] by construction (a sum of one nonnegative
# variance over the sum of all). The Wald CI is CLAMPED to [0, 1]; the point
# estimate is exact in [0, 1]; the bias-corrected value can stray marginally
# outside under heavy curvature and is reported as-is (honest) but the CI is
# always clamped.
#
# Scope: the closed-form / sparse structured-Gaussian models where the variance
# components are clean named quantities (`re_sd`/`vc` populate them), plus the
# Gaussian location-scale phylo route (`phylo(1 | g)` on both `mu` and `sigma`;
# coupled and separate blocks, see `_glsp_ratio_layout`). We do NOT reach into the
# non-Gaussian Laplace routes or the q4 PLSM here — there the "variance components"
# are a 4×4 Λ and the decomposition is not a single scalar ratio (tracked separately).

using LinearAlgebra: dot
import ForwardDiff
using Distributions: Normal, quantile, Chisq
using Optim: Optim

# #1803: the dispersion of another family is not a Gaussian residual SD, so squaring it
# gives no variance ratio. drmTMB refuses such fits too.
_require_gaussian_ratio(fit::DrmFit) = fit.family isa Gaussian ||
    error("heritability/repeatability: these ratios need a Gaussian fit, and this fit has " *
        "family $(nameof(typeof(fit.family))). Its dispersion parameter is not a residual " *
        "standard deviation, so the ratio is not defined.")

# ---------------------------------------------------------------------------
# Variance-component bookkeeping: map each grouping factor to the WORKING-scale
# θ index that carries its log σ, plus the residual log σ index. Returns
#   (comps::Vector{Pair{Symbol,Int}}, resid_idx::Int, omega::Vector{Int},
#    omega_raw::Vector{Int}, logc::Float64)
# Works for both two-structured paths (:resid + :resd) and the single-structured
# closed-form path (:sigma intercept + :resd), guarding the heteroscedastic case.
# `omega_raw` and `logc` are only set by the location-scale phylo route
# (`_glsp_ratio_layout`); every other route returns `Int[]` and `0.0`, which leave
# the ratio exactly as before.
#
# A random intercept on the SCALE (`sigma ~ (1 | g)`) also lands in :resd, under
# `<group>_logsigma`, but its SD ω lives on the log-σ axis: it is NOT a variance
# component of the response and never enters `comps`. Its θ indices are returned
# in `omega`; the residual entry of every denominator then becomes the marginal
# residual variance E[σ²] = exp(2 b₀ + 2 Σ_k ω_k²) (see `_vc_var`), as drmTMB's
# R/heritability.R does.
# ---------------------------------------------------------------------------
function _variance_component_indices(fit::DrmFit)
    _require_gaussian_ratio(fit)
    # `phylo(1 | g)` on both mu and sigma: the SDs live in `:recov` / `:resd_mu` /
    # `:resd_sigma`, not `:resd` (see `_glsp_ratio_layout`).
    glsp = _glsp_ratio_layout(fit)
    glsp === nothing || return glsp
    # Location-scale-scale fits (#544): group-varying RE SD makes "the" variance
    # component ill-defined, exactly like the heteroscedastic-residual rejection below.
    _split_logsd_decode(fit) === nothing && _has_sd_regression_block(fit) &&
        error("heritability/repeatability: this fit models the random-effect SD with " *
            "covariates (`sd(group) ~ ...`), so a single variance component is not defined. " *
            "The estimand is covariate-CONDITIONAL, R(z) = σ_b(z)² / (σ_b(z)² + σ_e(z)²) " *
            "(h²(z) = σ_a(z)² / (σ_a(z)² + σ_e(z)²) for `sd(g, phylogenetic)`): pass the " *
            "covariate values you want, e.g. `repeatability(fit, (; sex = [0.0, 1.0]))`.")
    # Poisson / NegBinomial2 `:Laplace` (1 + x | g): a random slope is a 2 x 2 covariance, not one
    # variance component, so no single R or h2 is defined (the layout is not an SD regression).
    _split_logsd_decode(fit) === nothing ||
        error("heritability/repeatability: this fit has a random intercept and slope " *
            "`(1 + x | g)`, so a single variance component is not defined. Use `vc(fit)` " *
            "for the 2 x 2 covariance.")
    comps = Pair{Symbol,Int}[]
    omega = Int[]
    resid_idx = nothing
    have = Dict(p => r for (p, r) in fit.blocks)

    # Structured component SDs live in the :resd block, named per grouping factor.
    # `<group>_logsigma` entries are scale-axis random intercepts (log ω), kept apart.
    if haskey(have, :resd)
        r = have[:resd]
        nms = first(cn[2] for cn in fit.coefnames if cn[1] === :resd)
        for (j, nm) in enumerate(nms)
            if _is_logsigma_re(fit, nm)
                push!(omega, r[j])
            else
                push!(comps, Symbol(nm) => r[j])
            end
        end
    end

    # Residual log σ. The two-structured paths expose it as a dedicated :resid
    # block (homoscedastic, length 1). The single-structured closed-form path
    # carries it in the :sigma block; it is a clean scalar residual variance only
    # when sigma ~ 1 (a single intercept) — reject a heteroscedastic σ predictor.
    if haskey(have, :resid)
        rr = have[:resid]
        length(rr) == 1 || error("heritability/repeatability: residual block has " *
            "length $(length(rr)); expected a single homoscedastic residual log σ")
        resid_idx = first(rr)
    elseif haskey(have, :sigma)
        rs = have[:sigma]
        length(rs) == 1 || error("heritability/repeatability needs a homoscedastic " *
            "residual (`sigma ~ 1`); this fit has a σ predictor with $(length(rs)) " *
            "coefficients, so σ²_resid is not a single scalar")
        # One coefficient is not enough: `sigma ~ 0 + x` has a residual SD per row (#1803).
        nmσ = first(cn[2] for cn in fit.coefnames if cn[1] === :sigma)
        nmσ == ["(Intercept)"] || error("heritability/repeatability needs a homoscedastic " *
            "residual (`sigma ~ 1`); the only σ coefficient of this fit is `$(only(nmσ))`, " *
            "not an intercept, so σ²_resid is not a single scalar")
        resid_idx = first(rs)
    end

    isempty(comps) && !isempty(omega) && error("heritability/repeatability: this fit " *
        "has random effects only on the scale (`sigma ~ (1 | g)` or a `sigma` slope). Their SDs live on " *
        "the log σ scale and are not variance components of the response, so there is " *
        "no mean random-effect variance to put in the ratio. Add a mean random " *
        "intercept (e.g. `y ~ x + (1 | g)`), as drmTMB requires too.")
    # A slope SD on log σ makes E[σ²] depend on the covariate (#1803).
    slope_nm = findfirst(nm -> _is_logsigma_slope(fit, nm), _resd_names(fit))
    slope_nm === nothing || error("heritability/repeatability: this fit has a random slope on " *
        "`sigma` (`$(_resd_names(fit)[slope_nm])`), so the residual variance depends on the " *
        "covariate and σ²_resid is not a single scalar")
    isempty(comps) && error("heritability/repeatability: no structured variance " *
        "components found in this fit (need phylo/relmat/animal/spatial random " *
        "intercepts; have blocks $(first.(fit.blocks)))")
    resid_idx === nothing && error("heritability/repeatability: no residual scale " *
        "found in this fit")
    return comps, resid_idx, omega, Int[], 0.0
end

# ---------------------------------------------------------------------------
# The Gaussian location-scale phylo route (`_fit_gaussian_locscale_phylo`):
# `y ~ … + phylo(1 | g)`, `sigma ~ 1 + phylo(1 | g)`. One 2-D phylo field
# (a_g, b_g) on the tree, a_g on the mean and b_g on log σ, with
# Cov(a, b) = Λ ⊗ C. The route stores Λ in one of three layouts:
#
#   coupled   (`phylo_coupled = true`, the model drmTMB fits for this formula):
#             `:recov` = [log L11, log L22, L21] with L = [L11 0; L21 L22],
#             Λ = L Lᵀ, so σ_a² = L11² and ω² = Λ22 = L21² + L22²;
#   separate  (the default): `:resd_mu` = log σ_a, `:resd_sigma` = log ω;
#   asymmetric (`y ~ x`, `sigma ~ phylo(1 | g)`): `:resd_sigma` only — no mean
#             component, refused like any scale-only fit.
#
# σ_a² is the response-scale component; ω² is the variance of log σ, which makes
# the residual entry the marginal E[σ²] = exp(2 b₀ + 2 ω²) (drmTMB's definition).
# The ratio is a function of (log L11, log L22, L21, b₀) jointly, so the delta
# method runs through all of them with the full covariance — L21 included, which
# is what carries the covariance between the two SDs in this parameterisation.
#
# Tree scale: the route reports SDs on the raw branch-length scale (#952). A tip of
# an ultrametric tree of height c then has variance c·σ² (drmTMB's SD, on
# `vcv(tree, corr = TRUE)`, is the tip SD). The route records c as
# `scales[:phylo_tree_height]` when it is not 1; `logc = log c` lifts both σ_a² and
# ω² to the tip scale. Returns the `_variance_component_indices` tuple, or
# `nothing` for any other fit.
# ---------------------------------------------------------------------------
function _glsp_ratio_kind(fit::DrmFit)
    bl = first.(fit.blocks)
    :resd_mu in bl && :resd_sigma in bl && return :separate
    :resd_sigma in bl && return :asymmetric
    if :recov in bl && haskey(fit.scales, :lambda_cor)
        nms = _block_coefnames(fit, :recov)
        (nms !== nothing && length(nms) == 3 && endswith(nms[1], ":L11") &&
         endswith(nms[2], ":L22") && endswith(nms[3], ":L21")) && return :coupled
    end
    return nothing
end

# Tip variance of a unit-SD field on the fitted tree (its height); 1 when absent.
function _glsp_tree_height(fit::DrmFit)
    h = get(fit.scales, :phylo_tree_height, nothing)
    (h isa AbstractVector && length(h) >= 1 && isfinite(h[1]) && h[1] > 0) || return 1.0
    return Float64(h[1])
end

function _glsp_ratio_layout(fit::DrmFit)
    kind = _glsp_ratio_kind(fit)
    kind === nothing && return nothing
    kind === :asymmetric && error("heritability/repeatability: this fit has a " *
        "phylogenetic random effect only on the scale (`sigma ~ phylo(1 | g)`). Its SD " *
        "lives on the log σ scale and is not a variance component of the response, so " *
        "there is no mean random-effect variance to put in the ratio. Add " *
        "`phylo(1 | g)` to the mean as well (e.g. `y ~ x + phylo(1 | g)`), as drmTMB requires too.")
    have = Dict(p => r for (p, r) in fit.blocks)
    haskey(have, :sigma) || error("heritability/repeatability: no residual scale " *
        "found in this fit")
    nmσ = _block_coefnames(fit, :sigma)
    (length(have[:sigma]) == 1 && nmσ == ["(Intercept)"]) ||
        error("heritability/repeatability: the fixed part of `sigma` in this " *
            "location-scale phylo fit has the coefficients $(nmσ). The ratio needs an " *
            "intercept only (`sigma ~ 1 + phylo(1 | g)`); with covariates E[σ²] depends " *
            "on them and is not a single scalar.")
    resid_idx = first(have[:sigma])
    logc = log(_glsp_tree_height(fit))
    if kind === :coupled
        r = have[:recov]                          # [log L11, log L22, L21]
        nm = first(_block_coefnames(fit, :recov))
        grp = Symbol(chop(String(nm); tail = length(":L11")))
        return [grp => r[1]], resid_idx, [r[2]], [r[3]], logc
    else                                          # :separate
        nm = first(_block_coefnames(fit, :resd_mu))
        grp = Symbol(endswith(nm, ":sd_mu") ? chop(String(nm); tail = length(":sd_mu")) : nm)
        return [grp => first(have[:resd_mu])], resid_idx, [first(have[:resd_sigma])],
               Int[], logc
    end
end

# `method = :profile` refusals on the location-scale phylo route.
#
# (1) A REML fit keeps the ML likelihood as its stored profile objective
# (`_glsp_attach_reml_diagnostics`), and the REML estimates do not minimise it, so a
# likelihood-ratio interval around them would mix two surfaces.
#
# (2) A coupled fit whose mean-scale phylo correlation sits on drmTMB's bound
# (|rho| = `_GLSP_COR_CAP`; `convergence_status` `:boundary`). The stored objective
# has no bound on rho, and the profile re-fits leave the bound towards the singular
# |rho| -> 1 edge, where the inner solve fails, so the arms come back unresolved.
# drmTMB has no profile interval for these ratios at all. The delta method works
# there (`_glsp_bound_ratio_vcov`).
function _refuse_glsp_profile(fit::DrmFit, method::Symbol, what::String)
    (method === :profile && _glsp_ratio_kind(fit) !== nothing) || return nothing
    fit.estim_method === :REML && throw(ArgumentError("$what(method = :profile) is not " *
        "available for a REML location-scale phylo fit (`phylo(1 | g)` on mu and sigma): " *
        "the stored objective is the ML likelihood, which the REML estimates do not " *
        "maximise. Use `method = :delta`, or refit with `method = :ML` for a profile interval."))
    _glsp_on_cor_bound(fit) && throw(ArgumentError("$what(method = :profile) is not " *
        "available for this coupled location-scale phylo fit: the mean-scale phylogenetic " *
        "correlation is on its bound (|cor| = $(_GLSP_COR_CAP); `convergence_status(fit)` is " *
        ":boundary), and the profile re-fits cannot keep to that bound. Use `method = :delta` " *
        "(as drmTMB does), whose standard error holds the correlation at the bound."))
    return nothing
end

# Is this a coupled location-scale phylo fit with |cor(mu, sigma)| on drmTMB's bound?
function _glsp_on_cor_bound(fit::DrmFit)
    _glsp_ratio_kind(fit) === :coupled || return false
    r = get(fit.scales, :lambda_cor, Float64[])
    return length(r) >= 1 && isfinite(r[1]) && abs(r[1]) >= _GLSP_COR_CAP - 1e-9
end

# The covariance the delta method uses for a coupled ML fit on the correlation bound.
# Its Wald `vcov` is NaN throughout (no interior curvature in the correlation), so
# the route keeps the covariance with the correlation held at the bound,
# `scales[:phylo_vcov_cor_fixed]` (`_glsp_coupled_edge_vcov`, which explains why this
# is the block of drmTMB's `sdreport` covariance its delta method reads). In drmTMB's
# coordinates (log SDs, beta_sigma, eta_cor) the ratio does not involve the
# correlation, so this delta SE is drmTMB's. `nothing` for every
# other fit, and whenever the fit has a finite Wald covariance of its own, which then
# wins; the caller then uses `vcov(fit)` as before.
function _glsp_bound_ratio_vcov(fit::DrmFit)
    _glsp_ratio_kind(fit) === :coupled || return nothing
    v = get(fit.scales, :phylo_vcov_cor_fixed, nothing)
    v === nothing && return nothing
    p = length(fit.theta)
    length(v) == p * p || return nothing
    any(isfinite, vcov(fit)) && return nothing
    V = reshape(Vector{Float64}(v), p, p)
    all(isfinite, V) || return nothing
    return V
end

# Is the `:resd` entry `nm` a random effect on log σ? The routes name an intercept
# `<group>_logsigma` (#322) and a slope `<group>_<slope>_logsigma`, but a mean grouping
# column could carry that suffix too, so the name only counts when the `sigma` formula
# really has a random term on `<group>` (and, for a slope name, on that slope). A fit
# without a retained formula falls back to the suffix.
function _is_logsigma_re(fit::DrmFit, nm)
    s = String(nm)
    endswith(s, "_logsigma") || return false
    f = fit.formula
    f isa DrmFormula || return true
    i = findfirst(p -> first(p) === :sigma, f.forms)
    i === nothing && return false
    base = s[1:end-length("_logsigma")]
    rhs = replace(string(last(f.forms[i])), r"\s+" => " ")
    occursin("| $base)", rhs) && return true
    return base in _sigma_re_stored_names(last(f.forms[i]))
end

_resd_names(fit::DrmFit) = String[String(nm) for (b, nms) in fit.coefnames if b === :resd for nm in nms]

# Is it the SD of a random slope on log σ (`<group>_<slope>_logsigma`)?
function _is_logsigma_slope(fit::DrmFit, nm)
    _is_logsigma_re(fit, nm) && fit.formula isa DrmFormula || return false
    rhs = last(fit.formula.forms[findfirst(p -> first(p) === :sigma, fit.formula.forms)])
    return String(nm)[1:end-length("_logsigma")] in _sigma_re_stored_names(rhs)
end

# The SD names a `sigma` random-effect formula can store a slope under: `<group>_<slope>` for
# `(0 + x | g)` and for the slope half of `(1 + x | g)`. Empty when the term cannot be parsed
# (a structured or labelled term): the intercept check above is then the only rule.
function _sigma_re_stored_names(rhs)
    out = String[]
    try
        _, sre = _split_ranef(rhs)
        for t in sre
            kind, sym = _re_kind(t[1])
            kind === :intercept || push!(out, string(t[2], "_", sym))
        end
    catch e
        e isa InterruptException && rethrow()
    end
    return out
end

# Variance contributed by θ index `idx` to a ratio. A component's variance is
# c·exp(2 θ_idx) (c = exp(logc), the tip variance of a unit-SD phylo field; 1
# outside the location-scale phylo route). The residual entry (`idx == resid`) is
# exp(2 b₀) for a constant scale and, when the scale carries random effects, the
# marginal residual variance E[σ²] = exp(2 b₀ + 2 ω²) (log σ ~ N(b₀, ω²) ⇒
# E[exp(2 log σ)] = exp(2 b₀ + 2 ω²)), where
#   ω² = c · ( Σ_k exp(2 θ[omega_k]) + Σ_j θ[omega_raw_j]² ):
# `omega` holds log SDs, `omega_raw` raw Cholesky loadings onto the scale axis (the
# coupled block's L21, so that ω² = L21² + L22²).
const _NO_RATIO_IDX = Int[]

@inline function _vc_logvar(θ, idx::Int, resid::Int, omega::Vector{Int},
                            omega_raw::Vector{Int}, logc::Real)
    idx == resid || return 2 * θ[idx] + logc
    (isempty(omega) && isempty(omega_raw)) && return 2 * θ[idx]
    ω² = zero(θ[idx])
    @inbounds for w in omega
        ω² += exp(2 * θ[w])
    end
    @inbounds for l in omega_raw
        ω² += θ[l]^2
    end
    return 2 * θ[idx] + 2 * exp(logc) * ω²
end
@inline _vc_logvar(θ, idx::Int, resid::Int, omega::Vector{Int}) =
    _vc_logvar(θ, idx, resid, omega, _NO_RATIO_IDX, 0.0)
@inline _vc_var(θ, idx::Int, resid::Int, omega::Vector{Int}, omega_raw::Vector{Int},
                logc::Real) = exp(_vc_logvar(θ, idx, resid, omega, omega_raw, logc))
@inline _vc_var(θ, idx::Int, resid::Int, omega::Vector{Int}) = exp(_vc_logvar(θ, idx, resid, omega))

# σ²_k(θ) = exp(2 θ_k) on the working scale. Kept as a one-liner so ForwardDiff
# differentiates exactly through it.
@inline _var_from_log(θ, idx) = exp(2 * θ[idx])

# Build g(θ) = σ²_focal / (Σ_{k ∈ denom} σ²_k), the ratio whose ∇/H bias_correct
# differentiates. `focal` is one θ index; `denom` is the list of θ indices in the
# denominator (the focal index plus the others that share variance). A tiny floor
# keeps the denominator strictly positive so the map is smooth at the σ→0 boundary
# (the ratio still tends to its correct limit).
function _ratio_closure(focal::Int, denom::Vector{Int}; resid::Int = 0,
                        omega::Vector{Int} = Int[], omega_raw::Vector{Int} = Int[],
                        logc::Real = 0.0)
    lc = Float64(logc)
    return θ -> begin
        # Normalise by the largest log variance before exponentiating, so equal very large
        # or very small variances give the ratio, not Inf/Inf or 0/0 (W15D-01-F5).
        lnum = 2 * θ[focal] + lc            # the focal entry is always a component
        m = lnum
        @inbounds for idx in denom
            m = max(m, _vc_logvar(θ, idx, resid, omega, omega_raw, lc))
        end
        if !isfinite(m)                     # an infinite log variance: keep the plain ratio
            pden = zero(lnum)
            @inbounds for idx in denom
                pden += exp(_vc_logvar(θ, idx, resid, omega, omega_raw, lc))
            end
            return exp(lnum) / pden
        end
        den = zero(lnum)
        @inbounds for idx in denom
            den += exp(_vc_logvar(θ, idx, resid, omega, omega_raw, lc) - m)
        end
        exp(lnum - m) / den
    end
end

# Clamp a Wald CI to [0, 1] (heritability / repeatability are bounded ratios).
_clamp01(x) = clamp(x, 0.0, 1.0)
function _clamp01_ci(ci)
    return (lower = _clamp01(ci.lower), upper = _clamp01(ci.upper))
end

# ---------------------------------------------------------------------------
# Delta / epsilon-method ratio with CI, via the merged bias_correct infra.
# ---------------------------------------------------------------------------
function _ratio_delta(fit::DrmFit, focal::Int, denom::Vector{Int}; level::Real,
                      resid::Int = 0, omega::Vector{Int} = Int[],
                      omega_raw::Vector{Int} = Int[], logc::Real = 0.0)
    g = _ratio_closure(focal, denom; resid = resid, omega = omega,
                       omega_raw = omega_raw, logc = logc)
    Vb = _glsp_bound_ratio_vcov(fit)
    bc = Vb === nothing ? bias_correct(fit, g; level = level) :
                          bias_correct(coef(fit), Vb, g; level = level)
    # #1007: a non-finite SE means "no uncertainty estimate". Clamping its (-Inf, Inf)
    # interval would report a finite, valid-looking (0, 1), so the interval is NaN.
    # D11: the Wald interval is centred on the PLUG-IN estimate (drmTMB's construction),
    # not on the bias-corrected value; `corrected` is still returned separately.
    z = -quantile(Normal(), (1 - bc.level) / 2)
    ci = isfinite(bc.se) ?
         _clamp01_ci((lower = bc.estimate - z * bc.se, upper = bc.estimate + z * bc.se)) :
         (lower = NaN, upper = NaN)
    return (estimate = bc.estimate, corrected = bc.corrected, bias = bc.bias,
            se = bc.se, ci = ci, level = bc.level)
end

# ---------------------------------------------------------------------------
# TRUE profile-likelihood CI on the derived RATIO. We hold the ratio r = g(θ)
# fixed at a trial value v and RE-MAXIMISE the likelihood over ALL nuisance
# parameters (not just substitute the focal SD), then invert the LRT: the (1−α)
# interval is {v : 2[NLL_v − NLL̂] ≤ χ²_{1,1−α}}.
#
# The ratio r = σ²_focal / Σ_{k∈denom} σ²_k = v is enforced by SUBSTITUTION on the
# focal log σ, with S_others RE-COMPUTED from the CURRENT nuisance values at every
# inner iteration:
#   θ_focal = ½ log( v/(1−v) · S_others(θ_free) ),  S_others = Σ_{k∈others} σ²_k.
# Everything else (the other variance components, residual, and mean coefficients)
# is optimised freely inside `nll`. Because the co-components can absorb variance as
# v moves away from r̂, the profiled deviance rises at the correct (shallower) rate,
# so the interval has the intended profile-likelihood coverage — unlike an ELR /
# substitution profile that freezes S_others at the MLE (which is anti-conservative
# when the components trade off; this package deliberately does NOT use ELR).
#
# Cost: one inner Nelder-Mead re-optimisation per trial v (a handful of variance +
# mean parameters). Falls back to the substitution profile only if the stored NLL
# is missing (handled by the caller error) — otherwise the true profile is used.
# ---------------------------------------------------------------------------
function _ratio_profile(fit::DrmFit, focal::Int, denom::Vector{Int}; level::Real,
                        resid::Int = 0, omega::Vector{Int} = Int[],
                        omega_raw::Vector{Int} = Int[], logc::Real = 0.0)
    nll = fit.nll
    nll === nothing && error("profile ratio CI needs the stored NLL closure " *
        "(fit.nll); this fit does not carry one")
    nll = _public_order_objective(nll)   # #1660
    θ̂ = copy(coef(fit))
    others = [idx for idx in denom if idx != focal]
    lc = Float64(logc)
    g = _ratio_closure(focal, denom; resid = resid, omega = omega,
                       omega_raw = omega_raw, logc = lc)
    r̂ = g(θ̂)
    nllhat = nll(θ̂)

    # Free (nuisance) parameters re-optimised at each fixed ratio: everything
    # except the focal log σ, which is pinned by the ratio constraint.
    free = setdiff(1:length(θ̂), focal)

    # Random-effect log-SDs that the fit put at or near zero: the `:resd` block, the
    # location-scale phylo route's `:resd_mu` / `:resd_sigma`, and the scale-axis log
    # SDs in `omega` (the coupled block's log L22). Raw loadings (L21) are not log SDs.
    logsd_idx = union(Int[i for (p, r) in fit.blocks if p in (:resd, :resd_mu, :resd_sigma)
                          for i in r], omega)
    sd_floor = [i for i in logsd_idx if i != focal && θ̂[i] <= log(1e-4)]

    # Map a free-parameter vector `z` (in `free` order) + trial ratio `v` to the
    # full θ, deriving θ[focal] from the ratio and the CURRENT (re-optimised) others.
    function build_θ(z, v)
        θ = copy(θ̂)
        @inbounds for (k, idx) in enumerate(free)
            θ[idx] = z[k]
        end
        if v <= 0
            θ[focal] = -50.0                       # σ²_focal → 0 (log σ → −∞ proxy)
        elseif v >= 1
            θ[focal] = 50.0                        # σ²_focal → ∞ (all-variance limit)
        else
            S_others = sum(_vc_var(θ, idx, resid, omega, omega_raw, lc) for idx in others;
                           init = 0.0)
            σ²focal = v / (1 - v) * (S_others <= 0 ? eps() : S_others)
            # The focal variance is exp(2 θ_focal + logc), so invert that map.
            θ[focal] = σ²focal <= 0 ? -50.0 : 0.5 * (log(σ²focal) - lc)
        end
        return θ
    end

    # Profiled NLL at ratio v: minimise `nll` over the free nuisance parameters,
    # warm-started from the MLE. Nelder-Mead is derivative-free (the stored NLL may
    # not be dual-safe) and robust on the small nuisance block here.
    z0 = θ̂[free]
    function nll_at_ratio(v)
        v >= 1 && return Inf
        obj(z) = nll(build_θ(z, v))
        res = try
            Optim.optimize(obj, copy(z0), Optim.NelderMead(),
                           Optim.Options(iterations = 2000, g_tol = 1e-8))
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
            return NaN                             # failed inner solve (NOT Inf)
        end
        # Evaluate at the minimizer, not the possibly stale Optim.minimum, and flag
        # a sentinel / non-finite value or a non-converged solve as FAILED (NaN).
        val = try
            _objective_at_minimizer(obj, res)
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
            return NaN
        end
        (Optim.converged(res) && !_profile_eval_failed(val)) || return NaN
        # A random-effect SD solved down to the floor leaves a flat log-SD direction
        # (the objective moves with exp(2 log sd), so Nelder--Mead sees nothing), even
        # where an interior SD gives a lower objective at this ratio: the profiled
        # deviance is then overstated and the arm falls short. Solve once more from
        # the minimiser with those log-SDs moved to -2 and keep the lower objective.
        zmin = Optim.minimizer(res)
        zsd = [t for (t, idx) in enumerate(free) if idx in sd_floor && zmin[t] <= log(1e-4)]
        if !isempty(zsd)
            zr = copy(zmin)
            zr[zsd] .= -2.0
            res2 = try
                Optim.optimize(obj, zr, Optim.NelderMead(),
                               Optim.Options(iterations = 2000, g_tol = 1e-8))
            catch err
                err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
                nothing
            end
            if res2 !== nothing && Optim.converged(res2)
                val2 = try
                    _objective_at_minimizer(obj, res2)
                catch err
                    err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
                    NaN
                end
                !_profile_eval_failed(val2) && val2 < val - 1e-10 && (val = val2)
            end
        end
        return val
    end

    half = quantile(Chisq(1), level) / 2          # LRT half-width on the NLL scale
    target = nllhat + half

    # Bracket-and-bisect each side of r̂ in ratio space (monotone-enough profile).
    lower = _profile_side(nll_at_ratio, r̂, target, -1)
    upper = _profile_side(nll_at_ratio, r̂, target, +1)
    return (estimate = r̂, ci = (lower = _clamp01(lower), upper = _clamp01(upper)),
            level = float(level))
end

# A profile evaluation FAILED if it is NaN, -Inf, or a barrier sentinel (>= 1e16).
# `+Inf` is deliberate (the ratio-1 edge) and is NOT a failure.
_profile_eval_failed(f) = isnan(f) || f == -Inf || (isfinite(f) && f >= 1e16)

# Search one direction (dir = ±1) for the ratio v where the profile NLL crosses
# `target`. Returns the boundary (clamped to [0,1] at the caller), or `NaN` when the
# arm is UNRESOLVED: a failed evaluation (NaN / sentinel / non-converged inner
# solve) is never read as "above target", so a failed region cannot masquerade as
# the crossing. On a failure the search shrinks toward the last good point; if the
# failed region is reached without a genuine crossing, the arm is flagged NaN.
function _profile_side(fobj, v0, target, dir)
    lo = v0
    step = 0.05
    hi = clamp(v0 + dir * step, 0.0, 1.0)
    f_hi = fobj(hi)
    hi_failed = _profile_eval_failed(f_hi)
    # Expand until we bracket the threshold, fail, or hit the [0,1] edge.
    it = 0
    while !hi_failed && f_hi < target && hi > 0.0 && hi < 1.0 && it < 60
        step *= 1.6
        hi = clamp(v0 + dir * step, 0.0, 1.0)
        f_hi = fobj(hi)
        hi_failed = _profile_eval_failed(f_hi)
        it += 1
    end
    # If we never cross before the edge, the bound is the edge (one-sided / open).
    if !hi_failed && f_hi < target
        return hi
    end
    # Bisect between lo (good, below target) and hi (at/above target, or failed).
    # A failed midpoint shrinks toward lo (it is not evidence of a crossing).
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        fmid = fobj(mid)
        if _profile_eval_failed(fmid)
            hi = mid; hi_failed = true
        elseif fmid < target
            lo = mid
        else
            hi = mid; hi_failed = false
        end
        abs(hi - lo) < 1e-6 && break
    end
    if hi_failed
        @warn "heritability profile CI arm unresolved: the profile evaluation failed " *
              "(sentinel / non-finite / non-converged) before the LRT threshold was " *
              "crossed; returning NaN for this bound." dir
        return NaN
    end
    return 0.5 * (lo + hi)
end

# ---------------------------------------------------------------------------
# Public accessors.
# ---------------------------------------------------------------------------
"""
    heritability(fit; component = nothing, level = 0.95, method = :delta) -> NamedTuple

Phylogenetic heritability / signal (a.k.a. `λ` / `H²`) of a structured-Gaussian
fit: the share of the total variance carried by one structured component,

    h² = σ²_component / ( Σ_k σ²_k + σ²_resid ),

where the sum runs over **all** structured variance components plus the residual.
This is the comparative-biology "phylogenetic signal" — for a single `phylo(1 |
species)` component it is Pagel/Lynch's phylogenetic heritability; with a second
structured component (e.g. `+ animal(1 | id)`) the denominator includes it too.

`component` selects which grouping factor is the numerator (a `Symbol`, e.g.
`:species`); if omitted and the fit has exactly one structured component, that one
is used. `method` is `:delta` (epsilon-method / generalized-delta via
[`bias_correct`](@ref), the default) or `:profile` (a **true** profile-likelihood
CI on the ratio: at each fixed ratio the likelihood is re-maximised over ALL
nuisance parameters — the other variance components, residual, and mean
coefficients — so the co-components can absorb variance and the profiled deviance
rises at the correct rate; it is NOT a substitution/ELR profile that freezes the
nuisance variances at the MLE). For the dense phylogenetic correlation-scale
parameterisation, fit with `algorithm = :gls` before using delta-method Wald
intervals; the default sparse all-node phylogenetic route stores only partial
covariance information in this slice, so profile intervals are the safer
uncertainty path there.

For an active fixed-effect prior fit, variance-ratio intervals are not qualified;
`heritability`, `icc`, and `repeatability` refuse both interval methods.

Returns a `NamedTuple`:

- `estimate`  — the plug-in ratio `g(θ̂)` (exactly in `[0, 1]`);
- `corrected` — the bias-corrected estimate `g(θ̂) + ½·tr(H_g·V)` (delta only);
- `se`        — the delta-method standard error (delta only);
- `ci`        — the `(lower, upper)` CI — for `method = :delta`, the Wald
  interval `estimate ± z·se` centred on the plug-in `estimate` (not on
  `corrected`; this is drmTMB's construction; `:profile` is unchanged),
  **clamped to `[0, 1]`** (when the
  delta-method SE is not finite the bounds are `(NaN, NaN)` (an all-NaN covariance
  or a finite but non-positive-definite one that gives a negative variance); read
  `status`, which is then `:vcov_unavailable`);
- `level`     — the confidence level;
- `method`    — the method used;
- `status`    — `:ok`, or the first applicable caveat: `:not_converged`
  (the optimiser did not stop normally, or the optimum is degenerate, which
  includes a sentinel log-likelihood; a variance component on its boundary,
  [`convergence_status`](@ref) `:boundary`, is not flagged here),
  `:penalized_map` (a MAP fit, whose variance components are deliberately
  shrunk), `:vcov_unavailable` (delta SE not finite), `:profile_edge` (a profile
  bound is the `0`/`1` edge, i.e. one-sided, not a likelihood-ratio crossing) or
  `:profile_unresolved` (a profile bound is `NaN`). Every caveat except `:ok`
  also warns.

The gradient and Hessian of the ratio are threaded EXACTLY through the
log σ → variance map by automatic differentiation. At a variance boundary
(`σ_component → 0` ⇒ `h² ≈ 0`, or `σ_resid → 0` ⇒ `h² ≈ 1`) the Wald SE can be
degenerate; the profile method gives a more honest (possibly one-sided) interval
there.

# Example

```julia
fit = drm(bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1)),
          Gaussian(); data, tree, algorithm = :gls)
h = heritability(fit)             # single component ⇒ no `component` needed
h.estimate, h.ci
```

# Location–scale–scale fits

With `sd(g) ~ z` / `sd(g, phylogenetic) ~ z` and `sigma ~ z` the ratio depends on the
covariates, so this form refuses. Use `heritability(fit, newdata; level = 0.95)`
(phylogenetic `sd`) or [`repeatability`](@ref)`(fit, newdata)` (iid `sd`), which return
the covariate-conditional `R(z) = σ_b(z)² / (σ_b(z)² + σ_e(z)²)` per row of `newdata`
with a Wald-on-logit interval; see [`repeatability`](@ref) for the definition.

A random intercept on `sigma` is not a component: it turns `σ²_resid` into the
marginal residual variance `E[σ²]`; see [`repeatability`](@ref).

# Phylogenetic location–scale fits

For `bf(@formula(y ~ x + phylo(1 | g)), @formula(sigma ~ phylo(1 | g)))` the mean
field `a_g` (SD `σ_a`) is the component and the scale field `b_g` on log σ (SD `ω`)
makes the residual entry the marginal `E[σ²] = exp(2 b₀ + 2 ω²)`:

    h² = σ_a² / ( σ_a² + exp(2 b₀ + 2 ω²) ).

With `phylo_coupled = true` (the mean–scale phylo correlation is estimated, as in
drmTMB) `σ_a² = Λ₁₁` and `ω² = Λ₂₂` of the 2 × 2 phylo covariance `Λ = L Lᵀ`; the
default separate block fixes that correlation at 0. The delta-method gradient runs
through every working parameter the ratio depends on (`log L11`, `log L22`, `L21`
and `b₀`) with their full covariance, so `heritability`, `icc` and `repeatability`
agree (one component). The SDs are taken at the tips: on an ultrametric tree that is
not of unit height the fitted SDs (on raw branch lengths) are multiplied by `√height`
first, which is drmTMB's correlation-scale SD. `method = :profile` re-maximises the ML
likelihood (ML fits only; a REML fit refuses it, because its stored objective is the
ML likelihood, which the REML estimates do not maximise). A `sigma` formula with
fixed covariates, or `phylo(1 | g)` on `sigma` only, is refused.

When the fitted mean–scale correlation is on drmTMB's bound `|cor| = 0.999999`
(`convergence_status(fit)` is `:boundary`), `vcov(fit)` is `NaN` and stays so. The
delta-method SE then uses the covariance of the other parameters with the correlation
held at the bound, which is the part of drmTMB's covariance its delta method reads, so
the SE and interval match drmTMB's. `method = :profile` is refused on such a fit.

`heritability`, `icc` and `repeatability` stop with an error for a family other than
`Gaussian()`, for a `sigma` formula that is not an intercept (this includes
`sigma ~ 0 + x`; the two-argument form allows covariates), and for a random slope on `sigma`.
"""
function heritability(fit::DrmFit; component::Union{Symbol,Nothing} = nothing,
                      level::Real = 0.95, method::Symbol = :delta)
    level = _validate_ci_level(level; what="heritability")
    return _signal_ratio(fit; component = component, level = level, method = method,
                         what = "heritability")
end

"""
    icc(fit; component = nothing, level = 0.95, method = :delta) -> NamedTuple

Intraclass correlation / repeatability for one grouping factor,

    ICC = σ²_component / ( σ²_component + σ²_resid ),

the share of variance at the grouping level relative to that component plus the
residual (the classic two-component repeatability). When the fit has more than
one structured component this is the **focal-vs-residual** repeatability for the
chosen `component`; use [`heritability`](@ref) for the full-variance share that
also nets out the other components. Same return shape and `method` options as
[`heritability`](@ref); the CI is clamped to `[0, 1]`.

For location–scale–scale fits (`sd(g) ~ z`) this form refuses; use
`icc(fit, newdata)` — the covariate-conditional repeatability documented under
[`repeatability`](@ref).

A random intercept on `sigma` is not a component: it turns `σ²_resid` into the
marginal residual variance `E[σ²]`; see [`repeatability`](@ref).
"""
function icc(fit::DrmFit; component::Union{Symbol,Nothing} = nothing,
             level::Real = 0.95, method::Symbol = :delta)
    level = _validate_ci_level(level; what="icc")
    comps, resid_idx, omega, omega_raw, logc = _variance_component_indices(fit)
    focal = _resolve_component(comps, component, "icc")
    _refuse_glsp_profile(fit, method, "icc")
    denom = [focal, resid_idx]
    return _emit_ratio(fit, focal, denom; level = level, method = method,
                       resid = resid_idx, omega = omega, omega_raw = omega_raw,
                       logc = logc)
end

"""
    repeatability(fit; component = nothing, level = 0.95, method = :delta) -> NamedTuple
    repeatability(fit, newdata; level = 0.95) -> NamedTuple

Alias for [`icc`](@ref): the adjusted repeatability `R = σ²_g / (σ²_g + σ²_resid)`
for the chosen grouping factor. With a single structured component and no other
components, repeatability and [`heritability`](@ref) coincide.

# A random intercept on the scale

A random intercept on `sigma` (`sigma ~ (1 | g)`, SD reported as
`re_sd(fit)[:g_logsigma]`) lives on the log σ scale. It is not a variance
component of the response, so it is never a `component` and never enters the
numerator. It makes the residual variance vary by group, so the residual entry of
the denominator becomes the marginal residual variance

    E[σ²] = exp(2 b₀ + 2 Σ_k ω_k²),

where `b₀` is the `sigma` intercept and `ω_k` the log-σ random-intercept SDs (not
the squared median `exp(2 b₀)`); the delta-method gradient runs through `ω_k` too.
This is drmTMB's definition. A fit whose only random effect is on `sigma` has no
mean component and is refused.

# Location–scale–scale fits: the estimand is conditional on covariates

When the between-individual SD and the residual SD both depend on covariates
(`sd(id) ~ z`, `sigma ~ z`),

    y_ij ~ N(μ_ij, σ_e(z_i)²),   b_i ~ N(0, σ_b(z_i)²),
    log σ_b(z) = α'z,            log σ_e(z) = γ'z,

repeatability is a FUNCTION of the covariates, not a number:

    R(z) = σ_b(z)² / (σ_b(z)² + σ_e(z)²) = logistic( 2 (α'z − γ'z) ),

the correlation between two observations of an individual whose covariates are `z`.
No single scalar is the repeatability of such a model — any one number is a choice of
covariate distribution (and the ratio of average variances is NOT the average of the
ratios) — so `repeatability(fit)` / `icc(fit)` / `heritability(fit)` **refuse** these
fits rather than pick one silently. Use the two-argument form: `newdata` is a
column table holding every predictor of the `sd(g)` and `sigma` formulas
(categorical predictors must contain all levels, in the training coding, so the
design matches). A grouping column is not used and its levels are not checked. It
returns, per row of `newdata`,

- `estimate` — `R(z)`;
- `se_logit` — the Wald SE of `logit R(z) = 2(α'z − γ'z)`, which is LINEAR in the
  coefficients, so it is exact up to the usual Wald approximation (uses the joint
  `vcov` of the `sd` and `sigma` blocks, so the covariance between them counts);
- `lower`, `upper` — the Wald interval on the logit scale mapped back to `(0, 1)`;
- `level`, `method = :wald_logit`.

```julia
fit = drm(bf(@formula(y ~ sex + (1 | id)), @formula(sigma ~ sex),
             @formula(sd(id) ~ sex)), Gaussian(); data)
repeatability(fit, (; sex = [0.0, 1.0]))   # R for females, R for males
```

`sd(g, phylogenetic) ~ z` fits are handled by the same call to
[`heritability`](@ref): `heritability(fit, newdata)` returns
`h²(z) = σ_a(z)² / (σ_a(z)² + σ_e(z)²)`, the tip-level share of variance that is
phylogenetic.
"""
repeatability(fit::DrmFit; component::Union{Symbol,Nothing} = nothing,
              level::Real = 0.95, method::Symbol = :delta) =
    icc(fit; component = component, level = level, method = method)

# Covariate-conditional ratio for location-scale-scale fits (#694). `kind` = :iid
# (`sd(g) ~ z`, block :sd, ratio = repeatability) or :phylo (`sd(g, phylogenetic) ~ z`,
# block :sd_phylo, ratio = phylogenetic h²(z)). logit R(z) = 2(η_sd − η_σ) is linear in
# the coefficients, so the Wald SE on that scale is c'Vc with c = (2 x_sd, −2 x_σ).
function _conditional_ratio(fit::DrmFit, newdata; kind::Symbol, level::Real, what::String)
    level = _validate_ci_level(level; what=what)
    f = fit.formula
    f isa DrmFormula || error("$what: this fit did not retain its formula")
    _require_gaussian_ratio(fit)
    numblk = kind === :iid ? :sd : :sd_phylo
    have = Dict(fit.blocks)
    (haskey(have, numblk) && haskey(have, :sigma)) ||
        error("$what(fit, newdata): this fit has no `" *
              (kind === :iid ? "sd(group) ~ …" : "sd(group, phylogenetic) ~ …") *
              "` submodel, so repeatability is a single number — call `$what(fit)` instead")
    pre = kind === :iid ? "sd_" : "sdphy_"
    parts = kind === :iid ?
        [item.key => item.rhs for item in _sd_target_parts(f)] :
        [k => r for (k, r) in f.forms if startswith(String(k), pre)]
    length(parts) == 1 ||
        error("$what(fit, newdata): found $(length(parts)) `sd()` submodels of this kind; " *
              "the conditional ratio is implemented for exactly one")
    any(p -> first(p) in (:sd, :sd_phylo) && first(p) !== numblk, fit.blocks) &&
        error("$what(fit, newdata): multi-component location–scale–scale fits have no single " *
              "two-component ratio")
    nd = _predict_prepare_newdata(f, newdata; context = what)
    nrows = _predict_table_nrows(nd)
    ndr = _predict_data(nd, f.response)
    _, Xsd, _ = _design(f.response, last(parts[1]), ndr)
    fixed_sigma, _, _, _ = _split_ranef(Dict(f.forms)[:sigma])
    _, Xσ, _ = _design(f.response, fixed_sigma, ndr; schema_cache = f.schema_cache, schema_key = :sigma)
    isd, isg = have[numblk], have[:sigma]
    (size(Xsd, 2) == length(isd) && size(Xσ, 2) == length(isg)) ||
        throw(DimensionMismatch("$what(fit, newdata): `newdata` builds a design with " *
            "$(size(Xsd, 2)) `sd` and $(size(Xσ, 2)) `sigma` columns but the fit has " *
            "$(length(isd)) and $(length(isg)); a categorical predictor in `newdata` must " *
            "contain all its training levels"))
    α = fit.theta[isd]; γ = fit.theta[isg]
    V = fit.vcov
    d = 2 .* (Xsd * α .- Xσ * γ)
    est = 1 ./ (1 .+ exp.(-d))
    se = similar(d)
    # A coordinate the fit flagged as a boundary has NaN variance in `V`. `0 * NaN` is NaN,
    # so a row whose gradient is zero there would lose its standard error. Drop the flagged
    # coordinates for such a row; if the row depends on one, the NaN stays.
    flagged = findall(i -> isnan(V[i, i]), 1:length(fit.theta))
    keep = setdiff(1:length(fit.theta), flagged)
    for i in 1:nrows
        c = zeros(length(fit.theta))
        c[isd] .= 2 .* Xsd[i, :]
        c[isg] .= -2 .* Xσ[i, :]
        if !isempty(flagged) && all(iszero, c[flagged])
            ck = c[keep]
            se[i] = sqrt(max(dot(ck, V[keep, keep] * ck), 0.0))
        else
            se[i] = sqrt(max(dot(c, V * c), 0.0))
        end
    end
    z = quantile(Normal(), 1 - (1 - level) / 2)
    lo = 1 ./ (1 .+ exp.(-(d .- z .* se)))
    hi = 1 ./ (1 .+ exp.(-(d .+ z .* se)))
    # #1007 (review): the same fit-level guards as the one-argument form.
    st = _ratio_status(fit, all(isfinite, se) ? :ok : :vcov_unavailable)
    return (estimate = est, se_logit = se, lower = lo, upper = hi, level = level,
            method = :wald_logit, status = st)
end

repeatability(fit::DrmFit, newdata; level::Real = 0.95) =
    _conditional_ratio(fit, newdata; kind = :iid, level = level, what = "repeatability")
icc(fit::DrmFit, newdata; level::Real = 0.95) =
    _conditional_ratio(fit, newdata; kind = :iid, level = level, what = "icc")
heritability(fit::DrmFit, newdata; level::Real = 0.95) =
    _conditional_ratio(fit, newdata; kind = :phylo, level = level, what = "heritability")

# Shared body for the full-variance "signal" ratio (heritability / phylogenetic
# signal): numerator one component, denominator ALL components + residual.
function _signal_ratio(fit::DrmFit; component, level, method, what)
    comps, resid_idx, omega, omega_raw, logc = _variance_component_indices(fit)
    focal = _resolve_component(comps, component, what)
    _refuse_glsp_profile(fit, method, what)
    denom = vcat([idx for (_, idx) in comps], resid_idx)
    return _emit_ratio(fit, focal, denom; level = level, method = method,
                       resid = resid_idx, omega = omega, omega_raw = omega_raw,
                       logc = logc)
end

# Resolve the focal grouping factor to its θ index; default to the sole component.
function _resolve_component(comps::Vector{Pair{Symbol,Int}},
                            component::Union{Symbol,Nothing}, what::String)
    if component === nothing
        length(comps) == 1 ||
            error("$what: this fit has $(length(comps)) structured components " *
                  "($(first.(comps))); pass `component = :name` to choose one")
        return comps[1].second
    end
    for (nm, idx) in comps
        nm === component && return idx
    end
    error("$what: no structured component `$component` in fit " *
          "(have $(first.(comps)))")
end

# Dispatch to the requested CI method and assemble the public NamedTuple.
function _emit_ratio(fit::DrmFit, focal::Int, denom::Vector{Int}; level, method,
                     resid::Int = 0, omega::Vector{Int} = Int[],
                     omega_raw::Vector{Int} = Int[], logc::Real = 0.0)
    _is_fixed_prior_fit(fit) && fit.estim_method === :MAP && throw(ArgumentError(
        "variance-ratio intervals are not qualified for $(_prior_kind_label(fit)) MAP fits; covariance is local curvature"))
    if method === :delta
        r = _ratio_delta(fit, focal, denom; level = level, resid = resid, omega = omega,
                         omega_raw = omega_raw, logc = logc)
        st = _ratio_status(fit, isfinite(r.se) ? :ok : :vcov_unavailable)
        return (estimate = r.estimate, corrected = r.corrected, bias = r.bias,
                se = r.se, ci = r.ci, level = r.level, method = :delta, status = st)
    elseif method === :profile
        r = _ratio_profile(fit, focal, denom; level = level, resid = resid, omega = omega,
                           omega_raw = omega_raw, logc = logc)
        lo, hi = r.ci.lower, r.ci.upper
        ci_st = (isnan(lo) || isnan(hi)) ? :profile_unresolved :
                (lo <= 1e-6 || hi >= 1 - 1e-6) ? :profile_edge : :ok   # nll_at_ratio(1) = Inf, so the upper arm ends near 1 - 5e-7
        st = _ratio_status(fit, ci_st)
        return (estimate = r.estimate, corrected = r.estimate, bias = 0.0,
                se = NaN, ci = r.ci, level = r.level, method = :profile, status = st)
    else
        throw(ArgumentError("method must be :delta or :profile, got $method"))
    end
end

# #1007: the ratio accessors used to ignore the fit's own status, so a stalled,
# degenerate or penalized fit returned a ratio that looked like any other. Fit-level
# caveats take precedence over interval-level ones; every caveat warns once.
function _ratio_status(fit::DrmFit, ci_status::Symbol)
    st = !_converged_nondegenerate(fit) ? :not_converged :
         fit.estim_method === :MAP ? :penalized_map : ci_status
    st === :not_converged && @warn "variance ratio: the fit is not converged (or is " *
        "degenerate / at the failed-objective sentinel; see `convergence_status`), so the ratio " *
        "and its interval are not trustworthy." status = st
    st === :penalized_map && @warn "variance ratio: penalized (MAP) fit -- the variance " *
        "components are deliberately shrunk, so this is not a likelihood-based ratio." status = st
    st === :vcov_unavailable && @warn "variance ratio: the delta-method standard error is " *
        "not finite (no usable covariance), so the interval is NaN. " *
        "Use `method = :profile`." status = st
    st === :profile_edge && @warn "variance ratio: a profile bound is the 0/1 edge, not a " *
        "likelihood-ratio crossing (one-sided interval)." status = st
    return st
end
