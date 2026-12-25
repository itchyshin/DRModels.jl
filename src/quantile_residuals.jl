# =============================================================================
# Quantile residuals (Dunn–Smyth randomized quantile residuals, à la DHARMa /
# glmmTMB) — per-family conditional-distribution dispatch.
#
# This file is included from DRModels.jl *after* every family type is defined
# (gaussian, student, poisson, negbinomial, beta, betabinomial, binomial,
# gamma, lognormal, zeroonebeta, tweedie, cumulative). The `_conditional_dist`
# / `_is_continuous_family` methods dispatch on those family types, so they must
# be defined here rather than in gaussian_core.jl (which loads before the family
# files and would otherwise hit `UndefVarError: Student not defined`).
#
# Entry point: `_quantile_residuals(fit, rng)`, called by
# `residuals(fit; type = :quantile)` in gaussian_core.jl.
# =============================================================================

# ---- per-family conditional distribution (the parameter→Distributions map) ----
#
# `_conditional_dist(fam, i; μ, scales, obs)` returns the fitted per-observation
# response distribution `F_i` as a `Distributions.Distribution`. This is the one
# place the working-scale parameters (μ on the response scale; the `scales` Dict)
# are mapped to the `Distributions.jl` constructor, so it is reusable by
# `residuals(type=:quantile)` and any future `simulate`/PIT/predictive checks.
#
# Scale conventions (verified against the family kernels and `simulate`):
#   • Gaussian     Normal(μ, σ),                  σ = scales[:sigma]
#   • Student      μ + σ·TDist(ν)  (LocationScale), σ = scales[:sigma], ν = scales[:nu]
#   • LogNormal    LogNormal(meanlog, sdlog), meanlog = log(μ̂) (μ̂ stored = exp(η_μ),
#                  the response-scale median), sdlog = σ = scales[:sigma]
#   • Gamma        Gamma(α, μ/α),                 α = σ⁻²  (shape; scales[:sigma]⁻²)
#                  BUT for a coupled location–scale Gamma fit the sigma slot holds
#                  the SHAPE α directly (α = exp ψ), not σ — see the note below the
#                  Gamma method and `_gamma_sigma_is_shape`.
#   • Beta         Beta(μφ, (1−μ)φ),              φ = σ⁻²  (precision)
#   • Poisson      Poisson(μ)
#   • NegBinomial2 NegativeBinomial(φ, φ/(φ+μ)),  φ = σ⁻²  (size; scales[:sigma] = σ)
#   • TruncNB2     truncated(NegativeBinomial(φ, p); lower = 0)   (support ≥ 1)
#   • Binomial     Binomial(n, p),  p = μ (success prob), n = scales[:trials]
#   • BetaBinomial BetaBinomial(n, μφ, (1−μ)φ),  φ = σ⁻², n = scales[:trials]
# ZeroOneBeta and CumulativeLogit are mixtures / need cut intervals and are handled
# by the atomic / ordinal drivers below rather than returning a single Distribution.
# Validate only the parameters consumed by a family. In particular, unrelated
# scale entries can contain metadata rather than one value per observation.
function _qr_finite(x, name)
    x isa Real && isfinite(x) || throw(ArgumentError("quantile residuals: `$name` must be a finite real value"))
    return x
end

function _qr_positive(x, name)
    _qr_finite(x, name)
    x > 0 || throw(DomainError(x, "quantile residuals: `$name` must be positive"))
    return x
end

function _qr_probability(x, name)
    _qr_finite(x, name)
    0 <= x <= 1 || throw(DomainError(x, "quantile residuals: `$name` must be in [0, 1]"))
    return x
end

function _qr_row(v, i, name)
    (v isa AbstractVector || v isa Tuple) || throw(ArgumentError(
        "quantile residuals: `$name` must be a vector or tuple"))
    v isa AbstractVector && Base.require_one_based_indexing(v)
    i isa Integer && !(i isa Bool) && 1 <= i <= length(v) || throw(ArgumentError(
        "quantile residuals: invalid row $i for `$name` of length $(length(v))"))
    return _qr_finite(v[i], name)
end

function _qr_scale(scales, key, i, n)
    haskey(scales, key) || throw(ArgumentError("quantile residuals: missing scale `$key`"))
    v = scales[key]
    (v isa AbstractVector || v isa Tuple) && length(v) == n || throw(ArgumentError(
        "quantile residuals: `$key` must have one value per observation (expected $n)"))
    return _qr_positive(_qr_row(v, i, key), key)
end

function _qr_trials(scales, i, n)
    t = _qr_scale(scales, :trials, i, n)
    isinteger(t) && t <= typemax(Int) || throw(DomainError(t,
        "quantile residuals: `trials` must be a positive integer representable as Int"))
    return round(Int, t)
end

function _qr_precision(scales, i, n)
    σ = _qr_scale(scales, :sigma, i, n)
    return _qr_positive(1 / (float(σ)^2), :precision)
end

function _conditional_dist(fam::Gaussian, i; μ, scales, obs, kwargs...)
    m = _qr_row(μ, i, :mu)
    return Distributions.Normal(m, _qr_scale(scales, :sigma, i, length(μ)))
end
function _conditional_dist(fam::Student, i; μ, scales, obs, kwargs...)
    m = _qr_row(μ, i, :mu)
    σ = _qr_scale(scales, :sigma, i, length(μ))
    ν = _qr_scale(scales, :nu, i, length(μ))
    return m + σ * Distributions.TDist(ν)
end
# The stored LogNormal location is the response-scale median exp(η). Recover η as log(median),
# flooring only at floatmin so a median that underflowed to 0 stays finite. An eps() floor
# (about 2.2e-16) recentred every valid median below that, i.e. η < -36, at log(eps()).
function _lognormal_meanlog(μ)
    _qr_finite(μ, :mu)
    μ >= 0 || throw(DomainError(μ, "LogNormal median must be nonnegative"))
    return log(max(μ, floatmin(Float64)))
end
function _conditional_dist(fam::LogNormal, i; μ, scales, obs, kwargs...)
    m = _qr_row(μ, i, :mu)
    return Distributions.LogNormal(_lognormal_meanlog(m), _qr_scale(scales, :sigma, i, length(μ)))
end
# Gamma sigma-slot convention differs by fit route (see `_gamma_sigma_is_shape`):
# the plain / ranef fits store scales[:sigma] = σ (shape α = σ⁻²); the coupled
# location–scale fit stores scales[:sigma] = α (the shape itself, α = exp ψ). The
# caller passes `gamma_sigma_is_shape` so the same Gamma(α, μ/α) is rebuilt either
# way. Getting this wrong makes the PIT use α = σ⁻² = 1/α², inverting the shape.
function _conditional_dist(fam::Gamma, i; μ, scales, obs, gamma_sigma_is_shape::Bool = false, kwargs...)
    m = _qr_positive(_qr_row(μ, i, :mu), :mu)
    α = gamma_sigma_is_shape ? _qr_scale(scales, :sigma, i, length(μ)) : _qr_precision(scales, i, length(μ))
    return Distributions.Gamma(α, _qr_positive(m / α, :gamma_scale))
end
function _conditional_dist(fam::Beta, i; μ, scales, obs, kwargs...)
    m = clamp(_qr_probability(_qr_row(μ, i, :mu), :mu), eps(), 1 - eps())
    φ = _qr_precision(scales, i, length(μ))
    return Distributions.Beta(_qr_positive(m * φ, :alpha), _qr_positive((1 - m) * φ, :beta))
end
function _qr_count_mean(μ)
    _qr_finite(μ, :mu)
    μ >= 0 || throw(DomainError(μ, "quantile residuals: count mean must be nonnegative"))
    return μ
end
function _conditional_dist(fam::Poisson, i; μ, scales, obs, kwargs...)
    return Distributions.Poisson(max(_qr_count_mean(_qr_row(μ, i, :mu)), 0.0))
end
function _conditional_dist(fam::TruncatedPoisson, i; μ, scales, obs, kwargs...)
    return Distributions.Poisson(max(_qr_count_mean(_qr_row(μ, i, :mu)), 0.0))
end
# NB2 with size φ and mean μ. Past φ > 1e10·max(μ, 1) the NB2 and Poisson CDFs
# differ by less than ~μ/φ < 1e-10, while p = φ/(φ+μ) has begun to quantise in
# float64 (at φ ~ 1e17, μ ~ 150 the implied mean is off by ~5%, #998): use the
# Poisson limit there instead of the quantised NB2.
function _nb2_conditional(φ, μ)
    _qr_positive(φ, :size)
    _qr_count_mean(μ)
    φ > 1e10 * max(μ, 1.0) && return Distributions.Poisson(max(μ, 0.0))
    size_f, mean_f = promote(float(φ), float(μ))
    total = size_f + mean_f
    p = isfinite(total) ? size_f / total : inv(1 + mean_f / size_f)
    return Distributions.NegativeBinomial(φ, _qr_positive(p, :nb_probability))
end
function _qr_nb2_dist(scales, i, n, m)
    _qr_count_mean(m)
    σ = _qr_scale(scales, :sigma, i, n)
    φ = inv(float(σ)^2)
    # A finite positive dispersion can imply an unrepresentably large size.
    # Preserve the existing NB2 Poisson limit rather than rejecting that fit.
    isinf(φ) && return Distributions.Poisson(max(m, 0.0))
    return _nb2_conditional(φ, m)
end
function _conditional_dist(fam::NegBinomial2, i; μ, scales, obs, kwargs...)
    m = _qr_row(μ, i, :mu)
    return _qr_nb2_dist(scales, i, length(μ), m)
end
# TruncatedNegBinomial2 returns the *base* (untruncated) NB2; the zero-truncation
# F(k) = (NB.cdf(k) − NB.cdf(0)) / (1 − NB.cdf(0)) for k ≥ 1 is applied in the
# discrete driver (avoids the `truncated` discrete-lower-bound convention).
function _conditional_dist(fam::TruncatedNegBinomial2, i; μ, scales, obs, kwargs...)
    m = _qr_row(μ, i, :mu)
    return _qr_nb2_dist(scales, i, length(μ), m)
end
function _conditional_dist(fam::Binomial, i; μ, scales, obs, kwargs...)
    m = _qr_probability(_qr_row(μ, i, :mu), :mu)
    n = _qr_trials(scales, i, length(μ))
    return Distributions.Binomial(n, clamp(m, eps(), 1 - eps()))
end
function _conditional_dist(fam::BetaBinomial, i; μ, scales, obs, kwargs...)
    m = clamp(_qr_probability(_qr_row(μ, i, :mu), :mu), eps(), 1 - eps())
    φ = _qr_precision(scales, i, length(μ))
    n = _qr_trials(scales, i, length(μ))
    return Distributions.BetaBinomial(n, _qr_positive(m * φ, :alpha), _qr_positive((1 - m) * φ, :beta))
end

# Does this fit store the Gamma SHAPE (α) in the sigma slot instead of σ? True only
# for the coupled location–scale Gamma route, whose kernel sets α = exp ψ and whose
# frontend stores scales[:sigma] = exp(Xψ β) = α (`locscale_frontend.jl`), unlike
# the plain / ranef Gamma fits that store scales[:sigma] = σ with α = σ⁻²
# (`gamma.jl`). Keyed off the `LocScaleObjective{Val{:gamma}}` the location–scale
# frontend attaches to the fit — the one structural marker that distinguishes the
# two routes. Any non-Gamma or non-location–scale fit returns `false`.
function _gamma_sigma_is_shape(fit::DrmFit)
    fit.family isa Gamma || return false
    obj = fit.nll
    return obj isa LocScaleObjective && obj.kind isa Val{:gamma}
end

# Families whose conditional distribution is continuous (PIT = F(y), no RNG) vs
# discrete (randomized PIT u ~ Uniform[F(y⁻), F(y)]).
_is_continuous_family(::Gaussian)   = true
_is_continuous_family(::Student)    = true
_is_continuous_family(::LogNormal)  = true
_is_continuous_family(::Gamma)      = true
_is_continuous_family(::Beta)       = true
_is_continuous_family(::Poisson)    = false
_is_continuous_family(::NegBinomial2) = false
_is_continuous_family(::TruncatedNegBinomial2) = false
_is_continuous_family(::TruncatedPoisson) = false
_is_continuous_family(::Binomial)   = false
_is_continuous_family(::BetaBinomial) = false

# The observed value the PIT is evaluated at. Binomial/BetaBinomial store the
# observed proportion in obs[:mu]; the count is proportion × trials.
function _pit_obs(::Union{Binomial,BetaBinomial}, i; obs, scales)
    haskey(obs, :mu) || throw(ArgumentError("quantile residuals: missing observed `mu`"))
    y = obs[:mu]
    p = _qr_probability(_qr_row(y, i, :mu), :mu)
    n = _qr_trials(scales, i, length(y))
    return p == 1 ? n : round(Int, p * n)
end
_pit_obs(::Any, i; obs, scales)          = obs[:mu][i]

# Probit / cloglog link of a fitted probability, with the same eps() clip as the logit
# branch. `_binomial_start` clips at 1e-6, which is only good enough for a starting value.
function _binomial_exact_link(fam::Binomial, p)
    m = clamp(_qr_probability(p, :probability), eps(), 1 - eps())
    fam.link === :probit && return Distributions.quantile(Distributions.Normal(), m)
    fam.link === :cloglog && return log(-log1p(-m))
    fam.link === :logit && return log(m / (1 - m))
    throw(ArgumentError("quantile residuals: unsupported Binomial link `$(fam.link)`"))
end

# ---- marginalising an ordinary random intercept `(1 | g)` on the mean (#760) ----
#
# `residuals(fit; type = :quantile)` on a mixed fit used to judge each row
# against `fitted(fit)` at the random intercept fixed at 0 (the population/
# fixed-effect mean stored in `means[:mu]` — see the `_fit_*_ranef` routes in
# beta.jl/binomial.jl/etc.), i.e. against the WRONG reference distribution.
# On a correctly specified GLMM that inflates the PIT residuals' spread — the
# fitted model is not misspecified, the reference distribution is. `ranef()`
# (drmTMB-style conditional modes) is not yet available for a non-Gaussian GLMM
# (`ranef()`'s docstring, gaussian_ranef.jl), so the reference this fixes on is
# the MARGINAL distribution: b_g ~ N(0, σ_b²) integrated out of the conditional
# response distribution by the same 32-node Gauss–Hermite quadrature the ranef
# fitters themselves use to integrate the random intercept out of the
# likelihood — the natural "what does the rest of the package already compute
# with this σ_b" answer, and what drmTMB/DHARMa call the population-level PIT.
# A future `type = :quantile, marginal = false` (or conditional-mode) variant is
# tracked separately once #759 wires non-Gaussian `ranef()`.
#
# Only the SINGLE ordinary random intercept ON THE MEAN is marginalised (a lone
# `:resd` block with exactly one grouping name — the shape every `_fit_*_ranef`
# GLMM produces, and also an ultrametric-tree phylo/relmat random intercept
# whose per-tip marginal variance equals σ_b² when the tree height is 1, the
# convention this package documents elsewhere). Crossed `(1|g)+(1|h)`,
# correlated `(1+x|g)` (`:recov`), mean + sigma `(1|g)` pairs (two names), and
# families with no verified link mapping below keep the previous
# fixed-effect-only reference rather than risk a wrong marginalisation;
# `_ranef_link` returning `nothing` is exactly that guard.
#
# A lone random intercept on log σ (`sigma ~ 1 + (1 | g)`) also stores one
# `:resd` block, named `<g>_logsigma` (#322). It is NOT a mean intercept
# (#923). For a Gaussian fit it is integrated out of the SCALE instead,
# σ_i e^b with b ~ N(0, τ²), on the same 32 nodes. drmTMB's quantile residual
# for this model conditions on the fitted log-σ modes instead (its
# `predict(dpar = "sigma")` adds them); DRModels.jl keeps the population-level
# reference it uses for the mean intercept.
#
# Random-effect SD-regression fits (`sdtarget_*` blocks: the predictor-dependent
# SD routes, including the q2 intercept-plus-slope, q3/q4, phylo / spatial q2, the
# Gamma/NB2 two-field routes and the joint mean + sigma routes) store no `:resd`
# block, so they are not σ_b-marginalised. Their residuals condition on the
# Laplace modes at θ̂, as drmTMB's do: each route records the per-row link-scale
# mode contribution `scales[:cond_eta_re]` (see `_attach_conditional_structured!`)
# and `_conditional_mean_at_modes` shifts the mean by it. The joint mean + sigma
# routes store the conditional mean and conditional `sigma` directly in
# `fit.means[:mu]` / `fit.scales[:sigma]`. `fitted(fit)` is conditional by default (`re = :zero` is population level)
# (except the joint routes). Conditional residuals are not marginally N(0, 1): their
# SD is below 1 (about 0.8-1 on the test fixtures), as for any residual evaluated at
# posterior modes.
_ranef_link(::Poisson) = (μ -> log(max(μ, eps())), exp)
_ranef_link(::NegBinomial2) = (μ -> log(max(μ, eps())), exp)
_ranef_link(::TruncatedNegBinomial2) = (μ -> log(max(μ, eps())), exp)
_ranef_link(::Gamma) = (μ -> log(max(μ, eps())), exp)
_ranef_link(::LogNormal) = (_lognormal_meanlog, exp)
_ranef_link(fam::Binomial) = fam.link === :logit ?
    (μ -> (m = clamp(μ, eps(), 1 - eps()); log(m / (1 - m))), _logistic) :
    (p -> _binomial_exact_link(fam, p), η -> _binomial_mean(fam, η))
_ranef_link(::Beta) = (μ -> (m = clamp(μ, eps(), 1 - eps()); log(m / (1 - m))), _logistic)
_ranef_link(::BetaBinomial) = (μ -> (m = clamp(μ, eps(), 1 - eps()); log(m / (1 - m))), _logistic)
_ranef_link(::ZeroOneBeta) = (μ -> (m = clamp(μ, eps(), 1 - eps()); log(m / (1 - m))), _logistic)
_ranef_link(::Gaussian) = (identity, identity)
_ranef_link(::Student) = (identity, identity)
_ranef_link(fam) = nothing

# Link pair (g, g⁻¹) of the component mean for the conditional `fitted(fit)`, or `nothing`
# when the conditional value is not defined on the route (see `_fitted_component_mu`).
# Binomial uses its own link (logit, probit or cloglog); ZeroOneBeta stores the mixture mean,
# so it is not a link pair of `means[:mu]`.
_fitted_link(fam) = _ranef_link(fam)
_fitted_link(::ZeroOneBeta) = nothing
_fitted_link(::Tweedie) = (μ -> log(max(μ, floatmin())), exp)   # no floor at eps(): the mode can offset a low Xβ (#1794)

# A single length-n Dict sliced down to a length-1 Dict at row `i`, so the
# per-family `_conditional_dist(fam, 1; μ, scales, obs, …)` builder can be
# reused unchanged to construct one quadrature node's conditional distribution.
_at_index(d::Dict, i) = Dict(k => (v isa AbstractVector ? [v[i]] : v) for (k, v) in d)

# The single ordinary `(1 | g)` block and the axis its intercept is on (`:mu`,
# or `:sigma` for a `<g>_logsigma` block that the sigma formula actually puts
# on `g`, per `_is_logsigma_re`; a MEAN grouping column that happens to be
# named `*_logsigma` stays `:mu`), or `nothing`. Deliberately excludes crossed
# and mean + sigma pairs (two names) and correlated-slope (`:recov`) blocks.
function _ordinary_resd_block(fit::DrmFit)
    for (p, r) in fit.blocks
        (p === :resd && length(r) == 1) || continue
        nm = last(first(cn for cn in fit.coefnames if first(cn) === :resd))[1]
        axis = _is_logsigma_re(fit, nm) ? :sigma : :mu
        # A sigma-axis block of the constant-SD sigma routes (a slope `(0 + x | g)`, a correlated
        # `(1 + x | g)`, two groups, mean + sigma on different groups; `_sigma_blocks_shape`)
        # is not an ordinary random intercept: the intercept-only quadrature below does not
        # apply to a slope. Those fits keep their stored population mean and sigma.
        axis === :sigma && fit.formula isa DrmFormula &&
            _sigma_blocks_shape(fit.formula, fit.family) !== nothing && return nothing
        # A lone mean random SLOPE `(0 + x | g)` stores the same single `:resd` block as
        # `(1 | g)`, but it is not an intercept: its variance on row i is `x_i^2 sd^2`, and
        # the fit does not keep `x`. Treating it as an intercept gave residuals that were
        # silently wrong, so it keeps the stored population mean (random effect set to 0).
        axis === :mu && _mean_re_has_slope(fit) && return nothing
        return (range = r, axis = axis)
    end
    return nothing
end

# Does the retained mean formula carry a random slope (`(0 + x | g)`, `(1 + x | g)`)?
# A fit without a parseable formula is treated as an intercept, the old rule.
function _mean_re_has_slope(fit::DrmFit)
    f = fit.formula
    f isa DrmFormula || return false
    return try
        re = _split_ranef(Dict(f.forms)[:mu]; allow_phylo_slope = true, allow_temporal = true)[2]
        any(t -> first(_re_kind(t[1])) !== :intercept, re)
    catch e
        e isa InterruptException && rethrow()
        false
    end
end

# Is the lone mean `:resd` block a STRUCTURED random effect (phylo / relmat /
# animal / spatial marker on the mean formula, or a companion parameter block
# such as a spatial `:range`) rather than an ordinary `(1 | g)`? Read off the
# retained formula; a fit without one is treated as ordinary (the old rule).
function _structured_mean_re(fit::DrmFit)
    any(p -> first(p) in (:range, :temporal_phi, :temporal_decay, :temporal_pac), fit.blocks) &&
        return true
    f = fit.formula
    f isa DrmFormula || return false
    st = try
        _split_ranef(Dict(f.forms)[:mu]; allow_phylo_slope = true, allow_temporal = true)[4]
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    return st !== nothing
end

# #1104: the dense `algorithm = :gls` Gaussian `phylo(1 | g)` route stores
# `fitted = Xβ̂` exactly and fits the tip CORRELATION (`phylo_scale ===
# :correlation`, C_ii = 1), so the σ_b-marginal PIT is already correct there and
# the structured warning below is a false positive. The sparse / EM routes carry
# a `LocOnlyRanef` and are handled exactly in `_ranef_marginal_mix`.
function _dense_gls_phylo_pit_exact(fit::DrmFit)
    fit.family isa Gaussian && fit.phylo_scale === :correlation || return false
    fit.ranef isa LocOnlyRanef && return false
    any(p -> first(p) in (:range, :temporal_phi, :temporal_decay, :temporal_pac), fit.blocks) &&
        return false
    f = fit.formula
    f isa DrmFormula || return false
    st = try
        _split_ranef(Dict(f.forms)[:mu]; allow_phylo_slope = true, allow_temporal = true)[4]
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    return st !== nothing && st[1] === :phylo
end

# #995 / #996 / #981: the σ_b-marginal PIT is exact for an ordinary `(1 | g)`.
# For a structured effect it is calibrated only when (i) `fitted(fit)` is the
# population-level mean and (ii) every unit's random-effect variance is σ_b².
# Gaussian sparse / EM `phylo(1 | g)` fits (`LocOnlyRanef`) and non-Gaussian
# `phylo(1 | g)` Laplace fits (`PhyloTipVariance`, #996) are handled exactly
# in `_ranef_marginal_mix` (fixed-effect centre, per-tip σ_b² C_ii) and never
# reach this warning. Every other structured route still may violate (i) or
# (ii) — a raw-branch-length tree gives tip variance σ_b²·C_ii (σ_b²·h on an
# ultrametric tree of height h) — so say so instead of returning residuals that
# look calibrated.
function _warn_structured_pit()
    @warn "residuals(type = :quantile): this fit's random intercept is a structured " *
          "(phylo / relmat / animal / spatial) effect. The σ_b-marginal reference used " *
          "here assumes a population-level fitted mean and a random-effect variance of " *
          "σ_b² for every unit (tree height 1, or a unit-diagonal relatedness / spatial " *
          "matrix). Fits that store BLUP-conditional fitted means and raw-branch-length " *
          "trees (unit variances σ_b²·C_ii) can give mis-calibrated residuals " *
          "(DRModels.jl #995, #996)." maxlog = 1
    return nothing
end

# Precomputed marginalisation context for `_cdf_value`, or `nothing` when the
# fit has no single ordinary random intercept, or the family has no verified
# mapping for its axis: the links above for the mean, Gaussian only for log σ.
# A random effect on sigma of any other family (LogNormal, Gamma, NB2 and
# BetaBinomial `sigma ~ ... + (1 | g)`) and the sigma slopes get no mixture:
# their residuals use the stored population mean and sigma.
function _ranef_marginal_mix(fit::DrmFit, fam, μ)
    blk = _ordinary_resd_block(fit)
    blk === nothing && return nothing
    σb = exp(fit.theta[blk.range[1]])
    z, w = _gauss_hermite(32)
    if blk.axis === :sigma
        fam isa Gaussian || return nothing
        return (axis = :sigma, rt2σb = sqrt(2.0) * σb, z = z, wk = w ./ sqrt(π))
    end
    linkpair = _ranef_link(fam)
    linkpair === nothing && return nothing
    # #995 / #996: a Gaussian sparse / EM `phylo(1 | g)` fit stores the CONDITIONAL
    # mean in `fit.means` (BLUPs included), so centre on the fixed-effect mean
    # `Xβ̂` it also carries, and give tip i its prior variance σ_b² C_ii (raw
    # branch-length scale). The marginal N(x_i'β̂, σ_e² + σ_b² C_ii) is closed
    # form, so `_cdf_value` evaluates it directly: the 32-node quadrature is off
    # by 6e-3 in the residual at σ_b √C_ii / σ_e = 4 and by 0.12 at 10. Nothing
    # is double-counted, so no warning.
    if fit.ranef isa LocOnlyRanef && fam isa Gaussian
        return (axis = :mu_gaussian, eta0 = fit.ranef.mu_fixed,
                vb = σb^2 .* _loconly_row_tip_variance(fit.ranef))
    end
    # #1102: a LogNormal `phylo(1 | g)` fit is the Gaussian fit on log(y) with its
    # `means` exponentiated, so the same closed form holds on the log scale:
    # Φ((log y − x'β̂) / √(σ_e² + σ_b² C_ii)).
    if fit.ranef isa LocOnlyRanef && fam isa LogNormal
        return (axis = :mu_lognormal, eta0 = fit.ranef.mu_fixed,
                vb = σb^2 .* _loconly_row_tip_variance(fit.ranef))
    end
    # #1103: an ordinary Gaussian `(1 | g)` on the mean has the same closed-form
    # marginal N(μ, σ² + σ_b²), with `μ` the fixed-effect mean, so skip the
    # quadrature (6e-3 off at σ_b/σ = 4, 0.12 at 10). Structured effects keep
    # the mixture and its warning.
    if fam isa Gaussian && !_structured_mean_re(fit)
        return (axis = :mu_gaussian, eta0 = μ, vb = fill(σb^2, length(μ)))
    end
    link, invlink = linkpair
    eta0 = [link(μ[i]) for i in eachindex(μ)]
    # #996: a non-Gaussian `phylo(1 | g)` Laplace fit stores the population-level
    # mean and the tree diagonal, so tip i's random effect is N(0, σ_b² C_ii) and
    # the mixture is exact: no warning. `rt2σb` is then per row.
    if fit.ranef isa PhyloTipVariance
        return (axis = :mu, invlink = invlink, eta0 = eta0,
                rt2σb = sqrt(2.0) * σb .* sqrt.(fit.ranef.tipvar), z = z, wk = w ./ sqrt(π))
    end
    _structured_mean_re(fit) && !_dense_gls_phylo_pit_exact(fit) && _warn_structured_pit()
    return (axis = :mu, invlink = invlink, eta0 = eta0, rt2σb = sqrt(2.0) * σb,
            z = z, wk = w ./ sqrt(π))
end

# `rt2σb` is a scalar (ordinary random intercept) or one value per row (the tree
# diagonal of a non-Gaussian phylo fit, #996).
_mix_rt2σb(mix, i) = mix.rt2σb isa Real ? mix.rt2σb : mix.rt2σb[i]

# CDF at `yval` for observation `i`: the plain per-family conditional
# distribution (`mix === nothing`), or the mixture over the random intercept's
# 32 Gauss–Hermite nodes, on the mean (#760) or on log σ (#923).
function _cdf_value(fam, i, yval; μ, scales, obs, gsis, mix, upper::Bool = false)
    # upper = true returns the upper-tail probability P(Y > yval) from the
    # distribution's own ccdf, not 1 - cdf, so tail-aware PIT inversion keeps its
    # precision when the CDF rounds to 1 (W16D-02-F4).
    tail = upper ? Distributions.ccdf : Distributions.cdf
    if mix === nothing
        d = _conditional_dist(fam, i; μ = μ, scales = scales, obs = obs, gamma_sigma_is_shape = gsis)
        return tail(d, yval)
    end
    if mix.axis === :mu_gaussian   # closed-form Gaussian marginal (#995 / #996)
        return tail(Distributions.Normal(mix.eta0[i],
                                     sqrt(scales[:sigma][i]^2 + mix.vb[i])), yval)
    end
    if mix.axis === :mu_lognormal  # closed-form LogNormal marginal (#1102)
        return yval > 0 ? tail(Distributions.Normal(mix.eta0[i],
                                     sqrt(scales[:sigma][i]^2 + mix.vb[i])), log(yval)) : (upper ? 1.0 : 0.0)
    end
    acc = 0.0
    scales_i = _at_index(scales, i); obs_i = _at_index(obs, i)
    if mix.axis === :sigma
        σ0 = scales_i[:sigma][1]
        @inbounds for k in eachindex(mix.z)
            scales_i[:sigma][1] = σ0 * exp(mix.rt2σb * mix.z[k])
            d = _conditional_dist(fam, 1; μ = [μ[i]], scales = scales_i, obs = obs_i, gamma_sigma_is_shape = gsis)
            acc += mix.wk[k] * tail(d, yval)
        end
        return acc
    end
    @inbounds for k in eachindex(mix.z)
        μk = mix.invlink(mix.eta0[i] + _mix_rt2σb(mix, i) * mix.z[k])
        d = _conditional_dist(fam, 1; μ = [μk], scales = scales_i, obs = obs_i, gamma_sigma_is_shape = gsis)
        acc += mix.wk[k] * tail(d, yval)
    end
    return acc
end

# Zero-truncated Poisson PIT interval [F_t(y−1), F_t(y)], y ≥ 1, with
# F_t(k) = P(1 ≤ Y ≤ k) / (1 − P(0)), in log space (running `_logaddexp` of the
# pmf terms; `_log1mexp(-λ)` for the divisor) so a tiny λ cannot make it 0/0.
# Used by `TruncatedPoisson()`.
function _qr_positive_count(yi)
    _qr_positive(yi, :count)
    isinteger(yi) && yi <= typemax(Int) || throw(DomainError(yi,
        "zero-truncated PIT requires a positive integer count representable as Int"))
    return Int(yi)
end

function _ztpois_pit_interval(λ, yi)
    _qr_positive(λ, :lambda)
    yi = _qr_positive_count(yi)
    log1mF0 = _log1mexp(-λ)
    lpmf(j) = j * log(λ) - λ - _logfactorial(j)
    loga = -Inf
    for j in 1:(yi - 1)
        loga = _logaddexp(loga, lpmf(j))
    end
    logb = _logaddexp(loga, lpmf(yi))
    return exp(loga - log1mF0), exp(logb - log1mF0)
end

# Zero-truncated NB2 PIT interval [F_t(y−1), F_t(y)], y ≥ 1, size r, mean μ.
# F_t(k) = (NB.cdf(k) − NB.cdf(0)) / (1 − NB.cdf(0)), k ≥ 1 — but built from
# `_nb2_logpmf` / `_log1mexp` (negbinomial.jl, poisson.jl) rather than
# `Distributions.cdf`. At extreme dispersion (r = 1/σ² ≫ μ, log σ ≲ -20) or
# extreme small μ (μ/r underflows to exactly 0),
# `Distributions.NegativeBinomial(r, r/(r+μ)).cdf` rounds to EXACTLY 1.0 for every
# k (r+μ rounds to r in float64, so p rounds to 1): both the numerator
# (NB.cdf(k) − F0) and the denominator (1 − F0) evaluate to 0.0, giving
# 0/0 = NaN (same cancellation #866/#874 fixed in the likelihood). Working
# entirely in log space avoids ever forming that degenerate p: log(1 − F0) via
# `_log1mexp(_nb2_logpmf(r, μ, 0))`, and log(NB.cdf(k) − F0) = log P(1 ≤ Y ≤ k)
# via a running `_logaddexp` sum of `_nb2_logpmf(r, μ, j)` terms, both finite for
# any r as long as μ > 0. Shared by `TruncatedNegBinomial2()` and the positive
# part of a hurdle NB2 fit.
function _ztnb2_pit_interval(r, μi, yi)
    _qr_positive(r, :size)
    _qr_count_mean(μi)
    yi = _qr_positive_count(yi)
    μi == 0 && return yi == 1 ? (0.0, 1.0) : (1.0, 1.0)
    log1mF0 = _log1mexp(_nb2_logpmf(r, μi, 0))
    if isinf(log1mF0)
        # μ underflowed to ~0 in float64: the untruncated model puts
        # (numerically) all its mass at 0, so the zero-truncated law puts all
        # its mass at 1. For y = 1 the PIT interval is therefore [0, 1]; only
        # for y > 1 is the tail probability ~1. Saturate rather than divide
        # 0/0. The caller's `lo`/`hi` clamp still maps this to a finite
        # residual, matching every other branch in this file.
        return yi <= 1 ? (0.0, 1.0) : (1.0, 1.0)
    end
    loga = -Inf
    for j in 1:(yi - 1)
        loga = _logaddexp(loga, _nb2_logpmf(r, μi, j))
    end
    logb = yi >= 1 ? _logaddexp(loga, _nb2_logpmf(r, μi, yi)) : loga
    return exp(loga - log1mF0), exp(logb - log1mF0)
end

# Marginal zero-truncated NB2 PIT interval [E_b F_t(y−1), E_b F_t(y)] for row i,
# averaging the per-node log-space intervals of the nodes of the mean-axis
# random-intercept mixture with their Gauss-Hermite weights.
function _ztnb2_marginal_pit_interval(fit::DrmFit, i, yi; mix)
    r = 1 / (fit.scales[:sigma][i]^2)
    a = 0.0; b = 0.0
    @inbounds for k in eachindex(mix.z)
        μk = mix.invlink(mix.eta0[i] + _mix_rt2σb(mix, i) * mix.z[k])
        ak, bk = _ztnb2_pit_interval(r, μk, yi)
        a += mix.wk[k] * ak
        b += mix.wk[k] * bk
    end
    return a, b
end

# PIT interval [F(y−1), F(y)] of a zero-inflated Poisson / NB2 (`scales[:zi]`) or
# hurdle NB2 (`scales[:hu]`) fit, from the FULL mixture CDF (#922). Both
# probabilities are stored on the probability scale (logit link) by
# `_fit_poisson_zi` / `_fit_negbin2_zi` / `_fit_negbin2_hu`,
# and `μ` is the COUNT-component mean (`means[:mu]`):
#   zero-inflated: F(y) = π + (1 − π)·F_c(y),               y ≥ 0;
#   hurdle:        F(0) = p0, F(y) = p0 + (1 − p0)·F_t(y),   y ≥ 1,
# with F(−1) = 0, F_c the count CDF and F_t its zero-truncated CDF (the
# log-space helpers above, so a hurdle NB2 at extreme dispersion cannot go 0/0).
# `drm()` refuses `zi`/`hu` combined with any random or structured effect, so
# `mix` is always `nothing` here; the zero-inflated branch would marginalise a
# future `(1 | g)` through `_cdf_value`, and the hurdle branch refuses one rather
# than silently judging it at b = 0.
function _zi_hurdle_pit_interval(fit::DrmFit, fam, i, yi; μ, gsis, mix)
    if haskey(fit.scales, :zi)
        πi = fit.scales[:zi][i]
        Fc(k) = _cdf_value(fam, i, k; μ = μ, scales = fit.scales, obs = fit.obs, gsis = gsis, mix = mix)
        a = yi <= 0 ? 0.0 : πi + (1 - πi) * Fc(yi - 1)
        return a, πi + (1 - πi) * Fc(yi)
    end
    mix === nothing || throw(ArgumentError("residuals(type=:quantile): a hurdle fit " *
        "with a random effect has no σ_b-marginal PIT yet"))
    p0 = fit.scales[:hu][i]
    yi <= 0 && return 0.0, p0
    # Floor μ at eps() for BOTH count families, so a count mean that underflowed
    # to 0 gives the same zero-truncated limit (all mass at y = 1) for NB2 as for
    # Poisson.
    μi = max(μ[i], eps())
    at, bt = fam isa NegBinomial2 ?
        _ztnb2_pit_interval(1 / (fit.scales[:sigma][i]^2), μi, yi) :
        _ztpois_pit_interval(μi, yi)
    return p0 + (1 - p0) * at, p0 + (1 - p0) * bt
end

# μ shifted to the conditional mean at the recorded Laplace modes (see
# `_attach_conditional_structured!`): g⁻¹(g(μ_pop) + η_re). Unchanged when the fit
# recorded none, when a σ_b-marginal mixture applies, or when the family has no
# verified link pair.
function _conditional_mean_at_modes(fit::DrmFit, fam, μ, mix)
    mix === nothing || return μ
    haskey(fit.scales, :cond_eta_re) || return μ
    lk = _ranef_link(fam)
    lk === nothing && return μ
    ηre = fit.scales[:cond_eta_re]
    length(ηre) == length(μ) || return μ
    return [lk[2](lk[1](μ[i]) + ηre[i]) for i in eachindex(μ)]
end

# Smallest probability the continuous PIT may use before it counts as underflow.
# Below it the tail probability is 0 or subnormal in Float64, so the normal
# quantile has nothing to invert and the residual is clipped at
# quantile(Normal(), floatmin(Float64)), about -37.5.
const _PIT_UNDERFLOW = floatmin(Float64)

# Tail-aware normal quantile of a continuous PIT value, from BOTH tail
# probabilities F = P(Y <= y) and S = P(Y > y) (W16D-02-F4). The smaller tail is
# inverted directly, so a representable tail probability such as 7.6e-24 or
# 1 - 1e-20 is not rounded into the (eps, 1 - eps) band and capped at about
# +-8.13. The residual is clipped only when that tail probability underflows.
function _pit_normal_quantile(F::Real, S::Real)
    # Missing responses deliberately propagate NaN. Quadrature can put the
    # larger tail a few ulps above one; never clip a representable small tail.
    (isnan(F) || isnan(S)) && return NaN
    tol = 64 * eps(Float64)
    (isfinite(F) && isfinite(S) && -tol <= F <= 1 + tol && -tol <= S <= 1 + tol) ||
        throw(DomainError((F, S), "PIT tail probabilities must be finite and in [0, 1]"))
    N = Distributions.Normal()
    return F <= S ?
        Distributions.quantile(N, max(F, _PIT_UNDERFLOW)) :
        -Distributions.quantile(N, max(S, _PIT_UNDERFLOW))
end

# Randomized quantile residuals r_i = Φ⁻¹(u_i) (Dunn & Smyth; DHARMa / glmmTMB).
# Continuous families use u = F(y); discrete families randomize within the jump
# interval [F(y⁻), F(y)]; ZeroOneBeta / CumulativeLogit use the atomic / ordinal
# drivers (point-mass mixtures); zero-inflated / hurdle count fits randomize
# within the full mixture CDF (`_zi_hurdle_pit_interval`, #922). The per-family
# parameter map lives in `_conditional_dist`. A fit with a single ordinary
# random intercept `(1 | g)` on the mean (#760), or a Gaussian one on log σ
# (#923), judges every row against the σ_b-MARGINAL distribution, not the
# fixed-effect-only (b = 0) distribution — see `_ranef_marginal_mix`.
# Gaussian and LogNormal closed-form marginals (#1103 / #1102) return the
# exact z-score and skip Φ⁻¹(Φ(z)), which otherwise loses upper-tail
# precision and caps |r| at about 8.13. A fixed-effect or
# plug-in Gaussian fit returns the exact z-score too, and every other continuous
# family inverts its smaller tail probability (_pit_normal_quantile), clipping
# only when that probability underflows (W16D-02-F4).
function _qr_reference_rng(reference, rng)
    (reference === :marginal || reference === :plugin) || throw(ArgumentError(
        "residuals(type=:quantile): quantile_reference must be :marginal or :plugin"))
    rng isa Random.AbstractRNG || throw(ArgumentError(
        "residuals(type=:quantile): rng must be an AbstractRNG"))
    return nothing
end

function _qr_row_lengths(y, μ, scales, keys)
    y isa AbstractVector && μ isa AbstractVector || throw(ArgumentError(
        "quantile residuals: observations and fitted means must be vectors"))
    Base.require_one_based_indexing(y, μ)
    n = length(y)
    length(μ) == n || throw(ArgumentError(
        "quantile residuals: $(length(μ)) fitted means for $n observations"))
    all(x -> x isa Real, y) || throw(ArgumentError(
        "quantile residuals: observations must be real values or NaN"))
    for key in keys
        haskey(scales, key) || throw(ArgumentError("quantile residuals: missing scale `$key`"))
        v = scales[key]
        (v isa AbstractVector || v isa Tuple) && length(v) == n || throw(ArgumentError(
            "quantile residuals: `$key` must have one value per observation (expected $n)"))
        v isa AbstractVector && Base.require_one_based_indexing(v)
    end
    return n
end

function _quantile_residuals(fit::DrmFit, rng; reference::Symbol = :marginal)
    _qr_reference_rng(reference, rng)
    plugin = reference === :plugin
    _refuse_multi_re_laplace(fit, "residuals(type = :quantile)")
    haskey(fit.means, :mu) ||
        throw(ArgumentError("residuals(type=:quantile) is univariate-only"))
    fam = fit.family
    (fam isa Gaussian && haskey(fit.scales, :sigma1)) &&
        throw(ArgumentError("residuals(type=:quantile) is univariate-only"))
    haskey(fit.obs, :mu) || throw(ArgumentError("quantile residuals: missing observed `mu`"))
    y = fit.obs[:mu]
    μ = fit.means[:mu]
    n = _qr_row_lengths(y, μ, fit.scales, ())
    lo = eps(); hi = 1 - eps()
    std_normal = Distributions.Normal()

    if plugin && (fam isa ZeroOneBeta || fam isa CumulativeLogit) && _fit_mean_has_random_term(fit)
        throw(ArgumentError("residuals(type=:quantile, quantile_reference=:plugin): not available " *
            "for $(nameof(typeof(fam))) fits with a random effect; use the default :marginal."))
    end
    if fam isa ZeroOneBeta
        return _quantile_residuals_zeroonebeta(fit, rng, lo, hi)
    elseif fam isa CumulativeLogit
        return _quantile_residuals_cumulative(fit, rng, lo, hi)
    elseif fam isa Tweedie
        throw(ArgumentError("residuals(type=:quantile): Tweedie has no closed-form CDF " *
            "in Distributions.jl; a Tweedie compound Poisson–Gamma CDF is tracked as a " *
            "follow-up. All other DRModels.jl families are supported."))
    end

    # Single-distribution families via `_conditional_dist`.
    applicable(_is_continuous_family, fam) ||
        throw(ArgumentError("residuals(type=:quantile): $(nameof(typeof(fam))) has no " *
            "verified per-family CDF mapping yet"))
    # The Gamma sigma slot is σ (plain/ranef) or the shape α (location–scale); the
    # flag routes `_conditional_dist(::Gamma)` accordingly (non-Gamma ignores it).
    gsis = _gamma_sigma_is_shape(fit)
    required = fam isa Student ? (:sigma, :nu) :
        fam isa BetaBinomial ? (:sigma, :trials) :
        fam isa Binomial ? (:trials,) :
        fam isa Union{Poisson,TruncatedPoisson} ? () : (:sigma,)
    _qr_row_lengths(y, μ, fit.scales, required)
    for key in (:zi, :hu)
        haskey(fit.scales, key) || continue
        _qr_row_lengths(y, μ, fit.scales, (key,))
        for i in eachindex(y)
            isnan(y[i]) || _qr_probability(fit.scales[key][i], key)
        end
    end
    if fam isa Union{Gaussian,LogNormal,TruncatedNegBinomial2}
        for i in eachindex(y)
            isnan(y[i]) || _qr_positive(fit.scales[:sigma][i], :sigma)
        end
    end
    # `mix` marginalises a single ordinary random intercept on the mean (#760)
    # or, Gaussian only, on log σ (#923) over its fitted SD; `nothing` for a
    # fixed-effects-only fit (unchanged behaviour) or a random-effect
    # shape/family this does not cover.
    mix = plugin ? nothing : _ranef_marginal_mix(fit, fam, μ)
    if plugin
        # drmTMB-style plug-in: F at the fitted-row parameters with the modes included
        # (`fitted(fit)`'s component mean); no averaging over the random effect.
        _fit_sigma_has_random_term(fit) && throw(ArgumentError(
            "residuals(type=:quantile, quantile_reference=:plugin): a random effect on `sigma` " *
            "is not supported; use the default :marginal."))
        μ = _fitted_component_mu(fit, :conditional, :residuals)
    end
    # Fits that recorded their conditional random-effect contribution at θ̂
    # (`scales[:cond_eta_re]`, the Laplace modes: the SD-regression q2 / two-field
    # / structured routes) are judged against the distribution CONDITIONAL on
    # those modes, as drmTMB's `drm_quantile_residuals()` is (it evaluates F at
    # `predict()`'s fitted-row parameters, which include the modes). The σ_b-marginal
    # `mix` above has priority and is unchanged for fits that have one.
    plugin || (μ = _conditional_mean_at_modes(fit, fam, μ, mix))
    _qr_row_lengths(y, μ, fit.scales, ())
    for i in eachindex(y)
        isnan(y[i]) && continue
        _qr_finite(y[i], :response)
        _qr_finite(μ[i], :mu)
        if fam isa Union{TruncatedPoisson,TruncatedNegBinomial2}
            _qr_count_mean(μ[i])
            _qr_positive_count(y[i])
        end
    end
    u = Vector{Float64}(undef, n)
    # #1103: N(η, σ² + v_b) is closed form. Returning z = (y − η) / √(σ² + v_b)
    # (or the log-y form for LogNormal) avoids Φ⁻¹(clamp(Φ(z), eps, 1−eps)).
    if mix !== nothing && mix.axis === :mu_gaussian
        @inbounds for i in 1:n
            u[i] = (y[i] - mix.eta0[i]) / sqrt(fit.scales[:sigma][i]^2 + mix.vb[i])
        end
        return u
    elseif mix !== nothing && mix.axis === :mu_lognormal
        @inbounds for i in 1:n
            yi = y[i]
            u[i] = yi > 0 ?
                (log(yi) - mix.eta0[i]) / sqrt(fit.scales[:sigma][i]^2 + mix.vb[i]) :
                Distributions.quantile(std_normal, lo)
        end
        return u
    end
    if _is_continuous_family(fam)
        # W16D-02-F4: no (eps, 1 - eps) clip. A Gaussian row without a mixture
        # reference has the closed-form standardised residual; other continuous
        # families (and the Gaussian log-sigma mixture) invert the smaller tail.
        r = Vector{Float64}(undef, n)
        exact_gaussian = fam isa Gaussian && mix === nothing
        @inbounds for i in 1:n
            if isnan(y[i])
                r[i] = NaN
                continue
            end
            if exact_gaussian
                r[i] = (y[i] - μ[i]) / fit.scales[:sigma][i]
            else
                F = _cdf_value(fam, i, y[i]; μ = μ, scales = fit.scales, obs = fit.obs,
                               gsis = gsis, mix = mix)
                S = _cdf_value(fam, i, y[i]; μ = μ, scales = fit.scales, obs = fit.obs,
                               gsis = gsis, mix = mix, upper = true)
                r[i] = _pit_normal_quantile(F, S)
            end
        end
        return r
    elseif fam isa TruncatedPoisson
        @inbounds for i in 1:n
            if isnan(y[i])
                rand(rng); u[i] = NaN
                continue
            end
            a, b = _ztpois_pit_interval(max(μ[i], eps()), round(Int, y[i]))
            u[i] = clamp(a + (b - a) * rand(rng), lo, hi)
        end
    elseif fam isa TruncatedNegBinomial2
        @inbounds for i in 1:n
            if isnan(y[i])
                rand(rng); u[i] = NaN
                continue
            end
            if mix === nothing
                # Fixed-effect reference: the log-space zero-truncated NB2
                # CDF (#876), finite at extreme dispersion.
                r = 1 / (fit.scales[:sigma][i]^2)       # NB2 size; scales[:sigma] = σ
                a, b = _ztnb2_pit_interval(r, μ[i], round(Int, y[i]))
            else
                # σ_b-marginal reference (#760).
                yi = round(Int, y[i])
                # Average the zero-truncated NB2 PIT interval over the
                # random-intercept nodes (mix the truncated distributions),
                # rather than truncate the averaged untruncated CDFs.
                a, b = _ztnb2_marginal_pit_interval(fit, i, yi; mix = mix)
            end
            u[i] = clamp(a + (b - a) * rand(rng), lo, hi)
        end
    elseif haskey(fit.scales, :zi) || haskey(fit.scales, :hu)
        # Zero-inflated Poisson / NB2 or hurdle NB2: the full mixture CDF (#922).
        @inbounds for i in 1:n
            if isnan(y[i])
                rand(rng); u[i] = NaN
                continue
            end
            a, b = _zi_hurdle_pit_interval(fit, fam, i, round(Int, y[i]); μ = μ, gsis = gsis, mix = mix)
            u[i] = clamp(a + (b - a) * rand(rng), lo, hi)
        end
    else
        @inbounds for i in 1:n
            if isnan(y[i])
                # A row dropped for a missing response: NaN, as the other
                # discrete families give. The draw is still taken so the
                # stream matches the Poisson and NegBinomial2 routes.
                rand(rng)
                u[i] = NaN
                continue
            end
            yi = _pit_obs(fam, i; obs = fit.obs, scales = fit.scales)
            a = _cdf_value(fam, i, yi - 1; μ = μ, scales = fit.scales, obs = fit.obs, gsis = gsis, mix = mix)
            b = _cdf_value(fam, i, yi; μ = μ, scales = fit.scales, obs = fit.obs, gsis = gsis, mix = mix)
            u[i] = clamp(a + (b - a) * rand(rng), lo, hi)
        end
    end
    return Distributions.quantile.(std_normal, u)
end

# Pearson residuals `(y - E[Y]) / sqrt(Var[Y])` from the fitted per-observation distribution
# (`_conditional_dist`), for fixed-effect fits of the families whose drmTMB Pearson residual
# is the same quantity. Everything else is refused by name.
const _PEARSON_FAMILIES = (Gaussian, Poisson, NegBinomial2, Gamma, Beta, LogNormal)

function _pearson_residuals(fit::DrmFit)
    fam = fit.family
    fname = string(nameof(typeof(fam)), "()")
    haskey(fit.means, :mu) && !haskey(fit.scales, :sigma1) ||
        throw(ArgumentError("residuals(type = :pearson) is univariate only; $fname with a " *
            "bivariate response is not supported"))
    (any(fam isa F for F in _PEARSON_FAMILIES) || fam isa Binomial) ||
        throw(ArgumentError("residuals(type = :pearson) is not implemented for $fname " *
            "(supported: Gaussian, Poisson, NegBinomial2, Gamma, Beta, LogNormal, Binomial, fixed-effect fits). " *
            "drmTMB defines its Pearson residual differently for some other families, " *
            "so no number is returned. Use type = :quantile or type = :response."))
    (any(cn -> first(cn) === :resd, fit.coefnames) || any(p -> first(p) in
        (:range, :temporal_phi, :temporal_decay, :temporal_pac), fit.blocks) ||
        haskey(fit.scales, :zi) || haskey(fit.scales, :hu) || haskey(fit.scales, :nu) ||
        fit.ranef !== nothing || _wald_withheld(fit) || _is_temporal_fit(fit) ||
        _fit_mean_has_random_term(fit)) &&
        throw(ArgumentError("residuals(type = :pearson) is implemented for fixed-effect fits " *
            "only; this $fname fit has a random effect, a structured or temporal term, a " *
            "zero-inflation or hurdle part, or a dense known sampling covariance or `meta_V` with a " *
            "random effect. " *
            "Use type = :quantile or type = :response."))
    y = fit.obs[:mu]
    μ = fit.means[:mu]
    gsis = _gamma_sigma_is_shape(fit)
    return map(eachindex(y)) do i
        if fam isa LogNormal
            # drmTMB standardises on the log scale: (log y − μ̂) / σ̂ with μ̂ the fitted
            # log-median (η_μ); not (y − E[Y]) / √Var[Y]) on the response scale.
            return (log(y[i]) - _lognormal_meanlog(μ[i])) / fit.scales[:sigma][i]
        elseif fam isa Binomial
            # drmTMB standardises on the proportion scale (successes / trials), not counts.
            ntri = fit.scales[:trials][i]
            p = clamp(μ[i], eps(), 1 - eps())
            yprop = y[i]
            return (yprop - p) / sqrt(p * (1 - p) / ntri)
        end
        d = _conditional_dist(fam, i; μ = μ, scales = fit.scales, obs = fit.obs,
                              gamma_sigma_is_shape = gsis)
        (y[i] - Distributions.mean(d)) / sqrt(Distributions.var(d))
    end
end

# ZeroOneBeta atomic driver. Mixture: P(0) = zoi(1−coi) at the atom 0, P(1) = zoi·coi
# at the atom 1, and the interior is (1−zoi)·Beta(μβφ,(1−μβ)φ) on (0,1). The CDF is
#   F(0⁻)=0, F(0)=zoi(1−coi);
#   F(y∈(0,1)) = zoi(1−coi) + (1−zoi)·Beta.cdf(y);   (continuous interior)
#   F(1⁻)=zoi(1−coi)+(1−zoi), F(1)=1.
# A value AT an atom gets u ~ Uniform[F(atom⁻), F(atom)] (randomized across the mass);
# interior values get the plain PIT. Generalizes the discrete driver.
#
# The zoi/coi atom masses never depend on the mean's random effect, so their
# contribution is exactly the marginal one already; only the interior Beta
# term needs σ_b-marginalising (#760, extended to `ZeroOneBeta()`'s own `(1|g)`
# route added by #723) — same 32-node Gauss–Hermite mixture, logit link on
# `beta_mu`, via `_ranef_marginal_mix`/`_cdf_value`.
function _quantile_residuals_zeroonebeta(fit::DrmFit, rng, lo, hi)
    y = fit.obs[:mu]
    n = _qr_row_lengths(y, fit.means[:mu], fit.scales, (:beta_mu, :sigma, :zoi, :coi))
    μb = fit.scales[:beta_mu]; σ = fit.scales[:sigma]
    zoi = fit.scales[:zoi]; coi = fit.scales[:coi]
    for i in eachindex(y)
        isnan(y[i]) && continue
        _qr_probability(y[i], :response)
        _qr_probability(μb[i], :beta_mu)
        _qr_probability(zoi[i], :zoi)
        _qr_probability(coi[i], :coi)
        _qr_positive(σ[i], :sigma)
    end
    mix = _ranef_marginal_mix(fit, fit.family, μb)
    std_normal = Distributions.Normal()
    u = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        if isnan(y[i])
            u[i] = NaN
            continue
        end
        p0 = zoi[i] * (1 - coi[i])              # mass at 0
        if y[i] == 0
            u[i] = clamp((0.0) + (p0 - 0.0) * rand(rng), lo, hi)
        elseif y[i] == 1
            a = p0 + (1 - zoi[i])               # F(1⁻)
            u[i] = clamp(a + (1.0 - a) * rand(rng), lo, hi)
        else
            φ = _qr_precision(fit.scales, i, n)
            if mix === nothing
                m = clamp(μb[i], eps(), 1 - eps())
                Fc = Distributions.cdf(Distributions.Beta(m * φ, (1 - m) * φ), y[i])
            else
                Fc = 0.0
                @inbounds for k in eachindex(mix.z)
                    m = clamp(mix.invlink(mix.eta0[i] + _mix_rt2σb(mix, i) * mix.z[k]), eps(), 1 - eps())
                    Fc += mix.wk[k] * Distributions.cdf(Distributions.Beta(m * φ, (1 - m) * φ), y[i])
                end
            end
            u[i] = clamp(p0 + (1 - zoi[i]) * Fc, lo, hi)
        end
    end
    return Distributions.quantile.(std_normal, u)
end

# CumulativeLogit ordinal driver. For category k ∈ {1,…,K}, F(k) = logistic(cuts[k] − η)
# (F(K)=1, F(0)=0); the observed category gets a randomized PIT within its probability
# interval [F(k−1), F(k)] — the discrete driver applied to the cumulative cutpoints.
function _qr_cumulative_inputs(y, η, cuts)
    y isa AbstractVector && η isa AbstractVector && cuts isa AbstractVector ||
        throw(ArgumentError("cumulative PIT: response, ordinal_eta and ordinal_cuts must be vectors"))
    Base.require_one_based_indexing(y, η, cuts)
    length(y) == length(η) || throw(ArgumentError(
        "cumulative PIT: $(length(η)) predictors for $(length(y)) observations"))
    isempty(cuts) && throw(ArgumentError("cumulative PIT: at least one cutpoint is required"))
    for j in eachindex(cuts)
        _qr_finite(cuts[j], :ordinal_cuts)
        j == firstindex(cuts) || cuts[j - 1] < cuts[j] ||
            throw(ArgumentError("cumulative PIT: cutpoints must be strictly increasing"))
    end
    K = length(cuts) + 1
    for i in eachindex(y)
        yi = y[i]
        yi isa Real && isnan(yi) && continue
        _qr_finite(yi, :category)
        isinteger(yi) && 1 <= yi <= K || throw(DomainError(yi,
            "cumulative PIT: category must be an integer in 1:$K"))
        _qr_finite(η[i], :ordinal_eta)
    end
    return K
end

function _qr_cumulative_draws(y, η, cuts, rng, lo, hi)
    _qr_reference_rng(:marginal, rng)
    _qr_probability(lo, :lo); _qr_probability(hi, :hi)
    0 < lo < hi < 1 || throw(ArgumentError("cumulative PIT: require 0 < lo < hi < 1"))
    K = _qr_cumulative_inputs(y, η, cuts)
    n = length(y)
    std_normal = Distributions.Normal()
    Fcum(k, i) = k <= 0 ? 0.0 : k >= K ? 1.0 : _logistic(cuts[k] - η[i])
    u = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        draw = rand(rng)
        if isnan(y[i])
            u[i] = NaN
            continue
        end
        k = Int(y[i])
        a = Fcum(k - 1, i); b = Fcum(k, i)
        u[i] = clamp(a + (b - a) * draw, lo, hi)
    end
    return Distributions.quantile.(std_normal, u)
end

function _quantile_residuals_cumulative(fit::DrmFit, rng, lo, hi)
    for key in (:ordinal_eta, :ordinal_cuts)
        haskey(fit.scales, key) || throw(ArgumentError("cumulative PIT: missing `$key`"))
    end
    return _qr_cumulative_draws(fit.obs[:mu], fit.scales[:ordinal_eta],
        fit.scales[:ordinal_cuts], rng, lo, hi)
end
