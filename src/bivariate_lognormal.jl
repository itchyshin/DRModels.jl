# The R bridge checks this before forwarding an incomplete Lognormal pair.
const _BRIDGE_BIVARIATE_LOGNORMAL_PARTIAL_PAIRS_V1 = true

# bivariate_lognormal.jl — bivariate lognormal model, the Julia twin of
# drmTMB's `biv_lognormal()`.
#
# Two positive responses that are jointly lognormal: log(Y) is bivariate normal.
# The likelihood is therefore CLOSED FORM — no integration, no rectangle
# probabilities, no quadrature — which makes this the easy member of the
# bivariate non-Gaussian family (Gustavsson's MLLN; see
# `docs/dev-log/design/2026-08-14-a3-rescope-bivariate-nongaussian.md`).
#
#     f_Y(y) = phi_2(log y; mu, Sigma) * prod(1 / y_k)
#     log f_Y(y) = log phi_2(log y; mu, Sigma) - sum(log y_k)
#
# The Jacobian `- sum(log y_k)` does **not** depend on any parameter, so the MLE
# and its covariance are *identical* to fitting the bivariate Gaussian model to
# `log y` — for EVERY route the Gaussian dispatcher can select, not only the
# residual one: the q=2 exact-Gaussian and q=4 sparse-Laplace PLSM routes carry
# the identity too (issue #471). Only the likelihood value shifts. That is why
# this family delegates the WHOLE fit to `drm(f, Gaussian(); data = log.(data))`
# rather than duplicating any of it: one kernel, one set of guards (`RHO_GUARD`,
# per-cell missingness, finite seeding, the phylo tree-height scale), no second
# copy to drift out of parity with the verified engine.
#
# Scale contract (drmTMB parity): `biv_lognormal()`'s dpars are
# `mu1, mu2, sigma1, sigma2, rho12` with links
# `identity, identity, log, log, atanh_guarded` — the SAME structure as
# `biv_gaussian()`. The identity links on `mu1`/`mu2` mean the location
# parameters live on the **log-response** scale, and `rho12` is the
# **log-residual** correlation, *not* the raw-scale Pearson correlation of the
# two response columns. drmTMB's vignette makes that scale part of the
# scientific interpretation; so does this docstring.

# A weighted lognormal fit uses the residual Gaussian route on logged data.
_ctl_weights_latent_ok(f::BivariateDrmFormula, ::LogNormal) = _ctl_weights_latent_ok(f, Gaussian())

# The Gaussian dispatcher this family delegates to fits an ordinary `(1 | p | g)` pair, but the
# lognormal post-fit code (simulate, bootstrap, fitted, median) does not know that fit: it would
# leave out the group effects or read log-scale values as response-scale ones. Refuse it by name
# (`drm` below, and `drm_bridge_inference` before its own target check).
_refuse_biv_lognormal_ordinary_re(f::BivariateDrmFormula) =
    _extract_ordinary_biv_re(Dict(f.forms))[2] === nothing || throw(ArgumentError(
        "drm: an ordinary `(1 | p | g)` random effect in `mu1` and `mu2` is not supported for the " *
        "bivariate LogNormal family; it is fitted for the bivariate Gaussian family only. " *
        "Log-transform both responses and fit `Gaussian()` to get the same model on the log scale, " *
        "or remove the random effect."))

"""
    drm(f::BivariateDrmFormula, ::LogNormal; data, tree = nothing, K = nothing,
        A = nothing, coords = nothing, spatial_range = nothing, g_tol = 1e-8,
        q4_g_tol = nothing, q4_f_reltol = 1e-12, q4_iterations = 300, q4_n_newton = 40,
        q4_vcov = true, method = :ML, weights = nothing)

Fit a bivariate **lognormal** residual-correlation model — drmTMB's
`biv_lognormal()`.

Both responses must be strictly positive. `log(y1), log(y2)` are modelled as
bivariate normal, so `mu1`/`mu2` are means **on the log scale** (identity link)
and `rho12` is the **log-residual** correlation — not the Pearson correlation of
the raw responses. `sigma1`/`sigma2` are log-scale SDs (log link).

For a fixed-effect fit, `weights` supplies one prior weight per input row. Each
weight multiplies the full log-density on the original response scale. Weighted
fits require complete response pairs after row filtering.

## Structured markers (`phylo`/`relmat`/`animal`/`spatial`)

`phylo(1 | group)`, `relmat(1 | group)`, `animal(1 | group)`, and
`spatial(1 | group)` markers are supported through the **same delegation**
that already gives this family its residual fit: `log(Y)` is exactly bivariate
Gaussian, so a structured call here literally runs
`drm(f, Gaussian(); data = log.(data), …)` and shifts the reported
log-likelihood by the (parameter-free) Jacobian. There is no separate
lognormal structured engine to build or verify — the q=2 exact-Gaussian route
(matching markers on `mu1`/`mu2` only) and the q=4 sparse-Laplace PLSM route
(matching markers on `mu1`, `mu2`, `sigma1`, and `sigma2`) are exactly the ones
documented under `drm(::BivariateDrmFormula, ::Gaussian)`, run on logged data.
Because the Jacobian does not depend on any parameter, `theta`/`vcov`/`ranef`
and the fitted objective's *gradient* carry over untouched; only the
log-likelihood value (and everything derived from it: aic/bic/deviance) shifts.

**Scale of a structured SD.** The group-level covariance (`fit.ranef.Sigma_a`
for q=4, the random-intercept variance for q=2) is on the **log-response
scale** for the `mu1`/`mu2` axes, and on the **log(SD of log-response) scale**
for the `sigma1`/`sigma2` axes — two log transforms deep for the scale axes,
mirroring the fixed-effect `sigma1`/`sigma2` convention above. `ranef(fit)` and
`vc(fit)` inherit this without change because they are the untouched Gaussian
output on `log(y)`.

An ordinary `(1 | p | g)` random effect in `mu1` and `mu2` is refused for this
family (it is fitted for `Gaussian()` only): log-transform both responses and
fit the Gaussian model to get it on the log scale.

Matching drmTMB, `method = :REML` is not implemented for this
family: the residual-only cell has no random effects to integrate out, and
REML is also unavailable for the structured models; use `method = :ML`
(the default).

```julia
d = (; y1 = exp.(0.4 .+ randn(200)), y2 = exp.(0.1 .+ randn(200)), x = randn(200))
fit = drm(bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
             sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
             rho12 = @formula(rho12 ~ 1)),
          LogNormal(); data = d, weights = repeat([0.5, 1.5], 100))
coef(fit)      # mu1/mu2 on the log scale
corpairs(fit)  # log-residual rho12
```
"""
@drm_entry function drm(f::BivariateDrmFormula, fam::LogNormal; data, tree = nothing,
             K = nothing, A = nothing, coords = nothing, spatial_range = nothing,
             g_tol::Real = 1e-8, q4_g_tol::Union{Nothing,Real} = nothing,
             q4_f_reltol::Real = _Q4_F_RELTOL,
             q4_iterations::Int = 300,
             q4_n_newton::Int = 40, q4_vcov::Bool = true, method::Symbol = :ML,
             missing = nothing)
    _require_no_r_minus_one(f)   # #1349: R's `x - 1` is not 'no intercept' here
    _require_simple_bar_groups(f)   # nested `g / h` and other compound groupings: a named refusal
    _require_formula_column_lengths(f, data)   # #1022: no ragged columns under @inbounds
    _refuse_biv_lognormal_ordinary_re(f)
    method === :ML ||
        throw(ArgumentError("drm: the bivariate lognormal route implements ML only " *
            "(got method = :$method). drmTMB's `biv_lognormal()` first slice has no " *
            "random effects to integrate out, and REML for the structured (phylo/" *
            "relmat/animal/spatial) cells is a later slice."))
    data = _drop_missing_predictor_rows(f, data)   # #1089: R's na.omit, with a count
    data = _apply_bivariate_response_policy(f, data, missing)   # drmTMB's miss_control(response =): default "drop"
    cols = NamedTuple(pairs(data))
    # `missing` and `NaN` both mark an unobserved cell (a `Union{Missing,Float64}` column
    # used to fail the `Vector{Float64}` conversion when `missing = miss_control(response = "include")`).
    y1, _ = _coerce_response_column(getproperty(cols, f.response1); name = String(f.response1))
    y2, _ = _coerce_response_column(getproperty(cols, f.response2); name = String(f.response2))
    obs1 = _observed_response_mask(y1)
    obs2 = _observed_response_mask(y2)
    # rho12 is estimated from rows that observe both responses; name the family here
    # rather than let the Gaussian route refuse in its own words.
    count(obs1 .& obs2) > 0 ||
        throw(ArgumentError("drm: at least one row must observe both bivariate lognormal " *
            "responses to estimate rho12"))
    prior_weights = _ctl_weights_or_nothing(length(y1))
    if prior_weights !== nothing && !(all(obs1) && all(obs2))
        throw(ArgumentError("drm: weighted bivariate lognormal fits require complete response pairs. " *
            "Use the default missing-response policy to drop incomplete pairs."))
    end

    # Positivity is a modelling precondition, not a numerical accident: log(y)
    # of a non-positive observation is not a smaller likelihood, it is undefined.
    # Check only the OBSERVED cells — a missing cell in one response is legal
    # here exactly as in the Gaussian route.
    _check_positive_response(y1, obs1, f.response1)
    _check_positive_response(y2, obs2, f.response2)

    logdata = _with_logged_responses(data, f.response1, f.response2, y1, y2, obs1, obs2)
    # Delegate the WHOLE fit — residual, q=2 exact-Gaussian, or q=4 sparse-Laplace
    # PLSM — to the public Gaussian dispatcher on logged data. It alone decides
    # which of those three routes a formula's markers select
    # (`_bivariate_q4_marker`); re-parsing the marker grammar here would be
    # exactly the parallel design this family's delegation was built to avoid.
    gfit = drm(f, Gaussian(); data = logdata, tree = tree, K = K, A = A,
               coords = coords, spatial_range = spatial_range, g_tol = g_tol,
               q4_g_tol = q4_g_tol, q4_f_reltol = q4_f_reltol, q4_iterations = q4_iterations,
               q4_n_newton = q4_n_newton, q4_vcov = q4_vcov, method = method,
               missing = missing)
    return _lognormal_jacobian_shift(fam, gfit, y1, y2, obs1, obs2, prior_weights)
end

# The same prior row weights apply to the Jacobian and Gaussian log density.
# Each observed cell contributes its row weight times log y. Parameter-free,
# so theta-hat, vcov, and ranef carry over untouched from the Gaussian fit on
# log(y); only the likelihood VALUE (and everything derived from it: aic/bic/
# deviance) shifts by the Jacobian. This holds for every route the Gaussian
# dispatcher can return (residual, q=2, q=4 phylo/structured) because none of
# them make the Jacobian depend on theta — so the gradient callback (`nllgrad`)
# also carries over unchanged.
function _lognormal_jacobian_shift(fam::LogNormal, gfit::DrmFit, y1, y2, obs1, obs2, prior_weights)
    _check_lognormal_pair(y1, y2, obs1, obs2, :mu1, :mu2)
    if prior_weights !== nothing
        prior_weights isa AbstractVector && axes(prior_weights) == axes(y1) ||
            throw(ArgumentError("drm: lognormal Jacobian requires one prior weight per response row."))
        all(w -> w isa Real && isfinite(w) && w >= 0, prior_weights) ||
            throw(ArgumentError("drm: lognormal prior weights must be finite and non-negative."))
    end
    jac = zero(Float64)
    @inbounds for i in eachindex(y1)
        w = prior_weights === nothing ? 1.0 : prior_weights[i]
        iszero(w) && continue
        obs1[i] && (jac += w * log(y1[i]))
        obs2[i] && (jac += w * log(y2[i]))
    end
    gnll = gfit.nll
    # Preserve the optimizer objective and score for convergence diagnostics;
    # only the callable/profile likelihood receives the parameter-free Jacobian.
    lnll = if gnll === nothing
        nothing
    elseif gnll isa _FitObjectiveGradient
        _FitObjectiveGradient(gnll.objective, gnll.gradient!, θ -> gnll(θ) + jac)
    elseif gfit.nllgrad !== nothing
        _FitObjectiveGradient(gnll, gfit.nllgrad, θ -> gnll(θ) + jac)
    else
        θ -> gnll(θ) + jac
    end
    reml_ll = isnan(gfit.reml_loglik) ? gfit.reml_loglik : gfit.reml_loglik - jac
    # `iterations` is passed through directly (rather than defaulted to -1 and
    # re-attached): this route borrows the Gaussian bivariate fit's optimiser run
    # wholesale — only the reported likelihood is Jacobian-shifted — so that run's
    # count is the honest count for THIS fit too.
    # `reml_ll` is Jacobian-shifted like loglik/ml_loglik. That matters now that
    # #470 makes REML reachable on the q=2 structured route this delegates to:
    # passing gfit.reml_loglik unshifted would report a REML value on the wrong
    # scale. NaN-safe, since reml_loglik is NaN on ML fits.
    return DrmFit(fam, gfit.blocks, gfit.coefnames, gfit.theta, gfit.vcov,
                 gfit.loglik - jac, gfit.nobs, gfit.converged, gfit.means,
                 Dict(:mu1 => Vector{Float64}(y1), :mu2 => Vector{Float64}(y2)),
                 gfit.scales, gfit.formula, lnll, gfit.nllgrad, gfit.ranef,
                 gfit.estim_method, reml_ll, gfit.ml_loglik - jac, gfit.marginal,
                 gfit.phylo_penalty, gfit.penalty, gfit.iterations, gfit.phylo_scale,
                 gfit.uncertainty, gfit.geometry)
end

# Bivariate lognormal: the stored `means` are the log-scale locations (the fit is the
# bivariate Gaussian on `log y`), but drmTMB's `fitted()` is `E[Y_k] = exp(mu_k + sigma_k^2 / 2)`
# per response, the same rule as the univariate `LogNormal` row above.
function fitted(fit::DrmFit{F}; re::Symbol = :conditional) where {F <: LogNormal}
    haskey(fit.means, :mu1) && haskey(fit.scales, :sigma1) || return invoke(fitted, Tuple{DrmFit}, fit; re)
    _check_fitted_re(re, :fitted)
    re === :conditional && _fit_mean_has_random_term(fit) &&
        throw(ArgumentError(_fitted_no_modes_message(fit, :fitted)))
    return Dict(k => exp.(fit.means[k] .+ fit.scales[s] .^ 2 ./ 2)
                for (k, s) in ((:mu1, :sigma1), (:mu2, :sigma2)))
end

# Strictly-positive check on the observed cells of a bivariate lognormal response.
function _check_positive_response(y, obs, name::Symbol)
    y isa AbstractVector && obs isa AbstractVector{Bool} && axes(y) == axes(obs) ||
        throw(ArgumentError("drm: `$name` requires a response vector and an aligned Boolean observation mask."))
    @inbounds for i in eachindex(y)
        if !obs[i]
            (ismissing(y[i]) || (y[i] isa Real && !isinf(y[i]))) ||
                throw(ArgumentError("drm: `$name` has an invalid unobserved value at row $i."))
            continue
        end
        y[i] isa Real && isfinite(y[i]) ||
            throw(ArgumentError("drm: `$name` must have finite observed responses at row $i."))
        y[i] > 0 ||
            throw(ArgumentError("drm: the bivariate lognormal route requires strictly " *
                "positive responses; `$name` has a non-positive observed value at row $i " *
                "(got $(y[i])). Use `Gaussian()` on pre-logged data if a zero is a " *
                "genuine measurement rather than a lognormal draw."))
    end
    return nothing
end

function _check_lognormal_pair(y1, y2, obs1, obs2, r1::Symbol, r2::Symbol)
    _check_positive_response(y1, obs1, r1)
    _check_positive_response(y2, obs2, r2)
    axes(y1) == axes(y2) ||
        throw(ArgumentError("drm: bivariate lognormal responses must have matching rows."))
    any(obs1 .& obs2) ||
        throw(ArgumentError("drm: at least one row must observe both bivariate lognormal responses to estimate rho12."))
    return nothing
end

# Shared by both bivariate simulation routes. Validate before consuming RNG state.
function _check_bivariate_draw_inputs(mu1, mu2, sigma1, sigma2, rho; nu = nothing)
    xs = (mu1, mu2, sigma1, sigma2, rho)
    all(x -> x isa AbstractVector, xs) ||
        throw(ArgumentError("simulate: bivariate means, scales and correlations must be vectors."))
    n = length(mu1)
    n > 0 && all(x -> axes(x, 1) == Base.OneTo(n), xs) ||
        throw(ArgumentError("simulate: bivariate parameter vectors must have matching nonempty rows."))
    for (name, x) in ((:mu1, mu1), (:mu2, mu2))
        all(v -> v isa Real && isfinite(v), x) ||
            throw(ArgumentError("simulate: `$name` must be finite."))
    end
    for (name, x) in ((:sigma1, sigma1), (:sigma2, sigma2))
        all(v -> v isa Real && isfinite(v) && v > 0, x) ||
            throw(ArgumentError("simulate: `$name` must be finite and strictly positive."))
    end
    all(v -> v isa Real && isfinite(v) && -1 < v < 1, rho) ||
        throw(ArgumentError("simulate: rho12 must be finite and strictly between -1 and 1."))
    if nu !== nothing
        nu isa AbstractVector && axes(nu, 1) == Base.OneTo(n) ||
            throw(ArgumentError("simulate: shared Student-t nu requires one value per row."))
        all(v -> v isa Real && isfinite(v) && v > 2, nu) ||
            throw(ArgumentError("simulate: shared Student-t nu must be finite and greater than 2."))
    end
    return nothing
end

# A copy of `data` with the two response columns replaced by their logs.
# Unobserved cells are carried through untouched so the Gaussian kernel's
# per-cell missingness mask still sees them as missing.
function _with_logged_responses(data, r1::Symbol, r2::Symbol, y1, y2, obs1, obs2)
    r1 != r2 || throw(ArgumentError("drm: bivariate lognormal response names must be distinct."))
    _check_lognormal_pair(y1, y2, obs1, obs2, r1, r2)
    nt = NamedTuple(pairs(data))
    for r in (r1, r2)
        hasproperty(nt, r) && getproperty(nt, r) isa AbstractVector &&
            axes(getproperty(nt, r)) == axes(y1) ||
            throw(ArgumentError("drm: logged response `$r` must match the input data rows."))
    end
    l1 = [obs1[i] ? log(y1[i]) : y1[i] for i in eachindex(y1)]
    l2 = [obs2[i] ? log(y2[i]) : y2[i] for i in eachindex(y2)]
    return merge(nt, NamedTuple{(r1, r2)}((l1, l2)))
end

# --- Parametric-bootstrap replicate draw (same class as #766/#840) ----------
#
# `gaussian_core.jl`'s generic `_simulate_once` special-cases bivariate
# GAUSSIAN fits (`fam isa Gaussian && haskey(fit.scales, :sigma1)`) before
# falling through to `μ = fit.means[:mu]` for every other family. A bivariate
# lognormal fit (`biv_lognormal()`, this file) has `fit.family isa LogNormal`
# — never `Gaussian` — even though it is built entirely by delegating to the
# bivariate Gaussian route on `log(y)` (`_lognormal_jacobian_shift` above), so
# its `fit.means`/`fit.scales` carry the SAME `:mu1`/`:mu2`/`:sigma1`/`:sigma2`/
# `:rho12` keys as bivariate Gaussian, never `:mu`/`:sigma`. That falls through
# to `μ = fit.means[:mu]`, which throws `KeyError: key :mu not found` on the
# very first `simulate(fit)` call, and therefore on every parametric-bootstrap
# replicate too (`bootstrap_result`/`bootstrap_ci` draw via `simulate(fit0;
# rng)` before any refit).
#
# This method is dispatched by `fit::DrmFit{LogNormal}`, more specific than the
# generic `fit::DrmFit` method in gaussian_core.jl, so it does not disturb any
# other family; it reimplements the univariate case identically alongside the
# new bivariate one, mirroring how gaussian_core.jl itself distinguishes
# bivariate vs. univariate Gaussian by the presence of `:sigma1`.
#
# Bivariate draw: draw log(Y) exactly as bivariate Gaussian does (`Y = mu +
# diag(sigma) * Z`, `Z ~ N(0, R)`, using the SAME log-scale `mu1`/`mu2` this
# family's docstring documents), then exponentiate — the inverse of
# `_with_logged_responses`.
function _simulate_once(fit::DrmFit{F}, rng; mu = nothing, sigma = nothing) where {F <: LogNormal}
    if haskey(fit.scales, :sigma1)   # bivariate biv_lognormal() fit
        μ1, μ2 = fit.means[:mu1], fit.means[:mu2]   # log-scale means
        σ1, σ2, ρ = fit.scales[:sigma1], fit.scales[:sigma2], fit.scales[:rho12]
        _check_bivariate_draw_inputs(μ1, μ2, σ1, σ2, ρ)
        n = length(μ1)
        z1 = randn(rng, n)
        z2 = randn(rng, n)
        l1 = μ1 .+ σ1 .* z1
        l2 = μ2 .+ σ2 .* (ρ .* z1 .+ sqrt.(1 .- ρ .^ 2) .* z2)
        return Dict(:mu1 => exp.(l1), :mu2 => exp.(l2))
    end
    # Univariate lognormal: identical to gaussian_core.jl's generic branch.
    μ = mu === nothing ? fit.means[:mu] : mu
    σ = sigma === nothing ? _scale_vector(fit, :sigma) : sigma
    n = length(μ)
    return Float64[exp(log(max(μ[i], eps())) + σ[i] * randn(rng)) for i in 1:n]
end
