# associate_pairs.jl: staged (frozen-margin) association, the Julia twin of
# drmTMB's `associate_pairs()` / `latent_normal()` / `association()`.
#
# THIS IS A TWO-STAGE ESTIMATOR, NOT A JOINT MODEL. Two univariate models are
# fitted independently, then FROZEN, and a single latent-normal copula
# association is estimated conditional on them. The margins are never refitted.
#
# Reported association standard errors here are conditional on the fitted
# margins; they do not propagate margin-estimation uncertainty. R's drmTMB
# separately provides a two-stage Godambe covariance on admitted pairs; that
# does not supply such a covariance for this Julia estimator. Keep the Julia
# qualification explicit and consult the capability guide for route-specific
# interval evidence. The likelihood alone does not establish calibration.
#
# Gaussian × Bernoulli and Gaussian × NB2 use closed-form conditional-normal
# probabilities: the Gaussian margin's latent value is observed. Bernoulli ×
# Bernoulli, Bernoulli × NB2, and NB2 × NB2 censor both latent values
# and use one-dimensional adaptive rectangle integration. All five classes
# retain frozen fitted margins; these implementation routes do not establish
# general interval calibration. The initial staged design is recorded in
# `docs/dev-log/design/2026-08-15-a3c-design-staged-association.md`.

using Distributions: Normal, cdf, logcdf, logccdf, logpdf, pdf, quantile, cquantile
import Distributions
import QuadGK

"""
    LatentNormal

Association kernel for [`associate_pairs`](@ref) — drmTMB's `latent_normal()`.
The two margins are coupled through a bivariate standard normal latent with
correlation `eta`.
"""
struct LatentNormal end

"""
    latent_normal()

The latent-normal association kernel. Must be passed explicitly: like drmTMB,
there is no implicit association model.
"""
latent_normal() = LatentNormal()

"""
    PairAssociation

Result of [`associate_pairs`](@ref): a staged, frozen-margin association fit.

Fields: `pair_class`, `coefficients` (association scale, `alpha`), `eta`
(`0.999999·tanh(alpha)`), `loglik`, `score` and `curvature` (finite-difference
diagnostics at the optimum), `near_boundary`, `multistart_disagreement`, and
`nobs`.

**The uncertainty is conditional on the frozen margins.** See
[`association`](@ref).
"""
struct PairAssociation
    pair_class::Symbol
    coefficients::Vector{Float64}
    coefnames::Vector{String}
    eta::Float64
    loglik::Float64
    score::Vector{Float64}
    curvature::Vector{Float64}
    near_boundary::Bool
    multistart_disagreement::Bool
    nobs::Int
    components::Any          # frozen margins, kept for integration diagnostics
end

const _ASSOC_ETA_GUARD = 0.999999
const _ASSOC_BOUND = 8.0

function _assoc_eta(alpha)
    alpha isa Real && isfinite(alpha) ||
        throw(ArgumentError("associate_pairs: alpha must be a finite real number."))
    return _ASSOC_ETA_GUARD * tanh(alpha)
end

# Check the complete row contract before entering any @inbounds pair loop.
function _assoc_check_rows(context, xs...)
    all(x -> x isa AbstractVector, xs) ||
        throw(ArgumentError("associate_pairs: $context requires vectors."))
    n = length(first(xs))
    n > 0 || throw(ArgumentError("associate_pairs: $context requires at least one row."))
    all(x -> axes(x, 1) == Base.OneTo(n), xs) ||
        throw(ArgumentError("associate_pairs: $context requires equal-length, one-based vectors."))
    return n
end

function _assoc_check_gaussian(y, mu, sigma)
    _assoc_check_rows("Gaussian margin", y, mu, sigma)
    all(v -> v isa Real && isfinite(v), y) &&
        all(v -> v isa Real && isfinite(v), mu) ||
        throw(ArgumentError("associate_pairs: Gaussian responses and means must be finite."))
    all(v -> v isa Real && isfinite(v) && v > 0, sigma) ||
        throw(ArgumentError("associate_pairs: Gaussian sigma must be finite and strictly positive."))
    return nothing
end

function _assoc_check_bernoulli(y, p)
    _assoc_check_rows("Bernoulli margin", y, p)
    all(v -> v isa Real && (v == 0 || v == 1), y) ||
        throw(ArgumentError("associate_pairs: Bernoulli responses must be literal 0/1 values."))
    all(v -> v isa Real && isfinite(v) && 0 <= v <= 1, p) ||
        throw(ArgumentError("associate_pairs: Bernoulli probabilities must be finite and in [0, 1]."))
    return nothing
end

function _assoc_check_nb2(y, mu, sigma)
    _assoc_check_rows("NB2 margin", y, mu, sigma)
    all(v -> v isa Real && isfinite(v) && v >= 0 && isinteger(v), y) ||
        throw(ArgumentError("associate_pairs: NB2 responses must be finite non-negative integer counts."))
    all(v -> v isa Real && isfinite(v) && v > 0, mu) ||
        throw(ArgumentError("associate_pairs: NB2 means must be finite and strictly positive."))
    all(v -> v isa Real && isfinite(v) && v > 0, sigma) ||
        throw(ArgumentError("associate_pairs: NB2 sigma must be finite and strictly positive."))
    return nothing
end

function _assoc_check_interval(lo, hi)
    lo isa Real && hi isa Real && lo <= hi ||
        throw(ArgumentError("associate_pairs: latent interval endpoints must be ordered and not NaN."))
    return nothing
end

"""
    associate_pairs(fit_1, fit_2; kernel, association = nothing, marginal = :LA)

Estimate a staged latent-normal association between two **already-fitted**
univariate models — drmTMB's `associate_pairs()`.

`kernel` must be given explicitly as [`latent_normal()`](@ref). `association`
defaults to an intercept (`~ 1`); only the intercept-only form is implemented in
this slice, matching drmTMB's boundary for every pair class except its one
Bernoulli × NB2 exception. A formula that removes the intercept (`~ 0`,
`~ 0 + x`) is refused: the association model must include an intercept.

The margins are **frozen**: `fit_1` and `fit_2` are used as fitted and are never
re-estimated. Reported uncertainty is therefore conditional on them.

Fit both margins on the same complete rows in the same order. Pairing is
positional. A fit with `control=DRMControl()` that drops no rows records
column digests for the complete input table, including for intercept-only
fits. Other fits record fitted predictors. Shared columns are checked in row
order. For legacy fits or margins with no shared evidence, you must verify
alignment yourself. The same applies when a fit dropped rows, for example for
a missing predictor: two margins that dropped different rows but kept the same
number can be accepted although they pair different observations.
An equal row count alone cannot establish that the observations match.

Implemented pair classes are Gaussian × Bernoulli, Gaussian × NB2,
Bernoulli × Bernoulli, Bernoulli × NB2, and NB2 × NB2. A Binomial margin must
represent Bernoulli observations on these routes. The accepted classes have
class-specific continuous/discrete likelihood calculations; other family
pairs are refused. These implementation routes do not imply general interval
calibration, and the margins remain frozen as described above.

```julia
fg = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = d)
fb = drm(bf(@formula(z ~ x)), Binomial(); data = d)
a  = associate_pairs(fg, fb; kernel = latent_normal())
a.eta
```
"""
function associate_pairs(fit_1::DrmFit, fit_2::DrmFit; kernel = nothing,
                         association = nothing, marginal::Symbol = :LA)
    # QuadGK rectangle integration (when used) is not Liu–Pierce AGHQ. Reject
    # the keyword rather than silently relabelling (#448).
    if Symbol(uppercase(String(marginal))) === :AGHQ
        throw(ArgumentError(
            "associate_pairs: `marginal = :AGHQ` is not available (#448). " *
            "Staged association uses a closed form or QuadGK rectangle integration — " *
            "neither is 1-D Liu–Pierce AGHQ. Omit `marginal` or pass `:LA`."))
    end
    uppercase(String(marginal)) in ("LA", "LAPLACE") ||
        throw(ArgumentError("associate_pairs: unsupported marginal method `$marginal`; use :LA."))
    kernel isa LatentNormal ||
        throw(ArgumentError("associate_pairs: supply an explicit " *
            "`kernel = latent_normal()` declaration — there is no implicit " *
            "association kernel."))
    association === nothing || _assoc_intercept_only(association)
    _assoc_guard_margin(fit_1, "fit_1")
    _assoc_guard_margin(fit_2, "fit_2")

    pc, comps = _assoc_components(fit_1, fit_2)
    _check_pair_alignment(fit_1, fit_2)
    loglik, n = _assoc_loglik_for(pc, comps)

    # Multistart on a bounded scalar: the profile is not assumed unimodal, and
    # drmTMB starts from -1, 0, 1 for the intercept-only case.
    starts = (-1.0, 0.0, 1.0)
    objective(a) = (v = loglik(a); isfinite(v) ? -v : prevfloat(Inf))
    best_a, best_o = 0.0, Inf
    objectives = Float64[]
    for s in starts
        a = _assoc_optimise_scalar(objective, s)
        o = objective(a)
        push!(objectives, o)
        if o < best_o
            best_o, best_a = o, a
        end
    end

    # Finite-difference score + curvature, exactly as drmTMB: no Hessian, and no
    # report at all when the optimum sits on the box boundary.
    h = 1e-4
    if best_a - h <= -_ASSOC_BOUND || best_a + h >= _ASSOC_BOUND
        score, curv = NaN, NaN
    else
        lo, hi = objective(best_a - h), objective(best_a + h)
        score = (lo - hi) / (2h)
        curv = -(hi - 2 * objective(best_a) + lo) / h^2
    end

    η = _assoc_eta(best_a)
    tol = 1e-7 * (1 + abs(best_o))
    finite = filter(isfinite, objectives)
    # Every start hit the non-finite sentinel (`prevfloat(Inf)`), so the
    # profile never saw a real likelihood. That is a disagreement with itself,
    # and it is not a fit to return.
    all_sentinel = isempty(finite)
    disagree = all_sentinel || length(finite) < 2 || (maximum(finite) - minimum(finite)) > tol
    ll = -best_o
    if all_sentinel || _loglik_is_sentinel(ll) || !isfinite(best_a)
        throw(ArgumentError("associate_pairs: the pair log-likelihood is non-finite " *
            "at the optimum (loglik = $ll). The association was not estimated."))
    end

    return PairAssociation(pc, [best_a], ["(Intercept)"], η, ll,
                           [score], [curv], abs(η) >= 0.995, disagree, n, comps)
end

# One dispatch point: two closed-form classes, three rectangle classes.
function _assoc_loglik_for(pc::Symbol, c)
    pc === :gaussian_bernoulli &&
        return (alpha -> _assoc_loglik_gaussian_bernoulli(alpha, c)), length(c.gaussian_y)
    pc === :gaussian_nbinom2 &&
        return (alpha -> _assoc_loglik_gaussian_nbinom2(alpha, c)), length(c.gaussian_y)
    pc in (:bernoulli_bernoulli, :bernoulli_nbinom2, :nbinom2_nbinom2) &&
        return (alpha -> _assoc_loglik_rectangle(alpha, c)), length(c.e1.lower)
    throw(ArgumentError("associate_pairs: no likelihood for pair class `$pc`."))
end

# Bounded scalar optimisation by golden-section on [-8, 8]: the association scale
# is one bounded coordinate, so this needs no gradient and cannot leave the box
# (mirroring drmTMB's `nlminb` bounds).
function _assoc_optimise_scalar(objective, start::Float64)
    isfinite(start) && abs(start) <= _ASSOC_BOUND ||
        throw(ArgumentError("associate_pairs: scalar start must be finite and inside the association bounds."))
    # Bracket around the start so a multistart actually explores different basins.
    width = 4.0
    lo = max(-_ASSOC_BOUND, start - width)
    hi = min(_ASSOC_BOUND, start + width)
    a = _assoc_golden(objective, lo, hi)
    # W7D-W01-F2: an optimum on an INTERIOR bracket edge is not a maximum of the
    # [-8, 8] problem (drmTMB's nlminb box): the objective is still falling there,
    # so continue the search from that edge out to the box edge on that side.
    if hi < _ASSOC_BOUND && hi - a < 1e-8
        b = _assoc_golden(objective, a, _ASSOC_BOUND)
        objective(b) < objective(a) && (a = b)
    elseif lo > -_ASSOC_BOUND && a - lo < 1e-8
        b = _assoc_golden(objective, -_ASSOC_BOUND, a)
        objective(b) < objective(a) && (a = b)
    end
    return a
end

# Golden-section minimisation of `objective` on [lo, hi].
function _assoc_golden(objective, lo::Float64, hi::Float64)
    isfinite(lo) && isfinite(hi) && lo <= hi ||
        throw(ArgumentError("associate_pairs: golden-section bounds must be finite and ordered."))
    invphi = (sqrt(5.0) - 1) / 2
    c = hi - invphi * (hi - lo)
    d = lo + invphi * (hi - lo)
    fc, fd = objective(c), objective(d)
    for _ in 1:200
        if fc < fd
            hi, d, fd = d, c, fc
            c = hi - invphi * (hi - lo)
            fc = objective(c)
        else
            lo, c, fc = c, d, fd
            d = lo + invphi * (hi - lo)
            fd = objective(d)
        end
        (hi - lo) < 1e-10 && break
    end
    return (lo + hi) / 2
end

# Only `~ 1` in this slice. drmTMB allows a varying association formula for one
# pair class only (literal-Bernoulli × ordinary-NB2), which is not implemented
# here — so reject rather than silently fit an intercept.
#
# `@formula(alpha ~ 0)` is a `ConstantTerm`, so a bare `isa ConstantTerm` check
# treated it as intercept-only and the scalar fit still estimated an intercept
# (refs #1971). drmTMB refuses the same constant-zero formula. Detect a dropped
# intercept (`~ 0`, `~ 0 + x`) before the intercept-only gate.
function _assoc_omits_intercept(rhs)
    terms = rhs isa Tuple ? rhs : (rhs,)
    dropped = false
    kept = false
    for t in terms
        t isa ConstantTerm || continue
        if t.n <= 0
            dropped = true
        else
            kept = true
        end
    end
    return dropped && !kept
end

function _assoc_intercept_only(association)
    if association isa FormulaTerm && _assoc_omits_intercept(association.rhs)
        throw(ArgumentError("associate_pairs: association must include an intercept."))
    end
    ok = association isa FormulaTerm && association.rhs isa ConstantTerm
    ok || throw(ArgumentError("associate_pairs: only an intercept-only " *
        "`association = @formula(association ~ 1)` is implemented. drmTMB admits a " *
        "varying association formula for literal-Bernoulli × ordinary-NB2 only; " *
        "that cell is not ported yet."))
    return association
end

# ── Latent-interval machinery for DISCRETE margins ───────────────────────────
#
# A discrete margin does not pin its latent to a point; it censors it to an
# interval. For a count `y` with CDF F, the latent normal lies in
# `[Φ⁻¹(F(y−1)), Φ⁻¹(F(y))]` — the standard PIT representation. Everything is
# carried in LOG space, and the tail is chosen per row, because
# `log(exp(a) − exp(b))` loses all its digits when the two are close.

"""
    _assoc_logdiffexp(a, b)

`log(exp(a) − exp(b))` for `a ≥ b`, computed without forming either exponential.
Returns `-Inf` when the two are indistinguishable rather than a negative
argument to `log`.
"""
function _assoc_logdiffexp(a::Real, b::Real)
    (isfinite(a) && a > b) || return -Inf
    d = b - a
    d < -700 && return a                    # exp(d) underflows; the difference is a
    e = -expm1(d)                           # 1 − exp(b−a), accurate as d → 0⁻
    e > 0 || return -Inf
    return a + log(e)
end

# Latent interval endpoints (z scale) for an NB2 count margin.
# drmTMB's convention, shared with DRModels.jl: size = 1/sigma^2.
function _assoc_nb2_endpoints(y::AbstractVector, mu::AbstractVector,
                              sigma::AbstractVector)
    _assoc_check_nb2(y, mu, sigma)
    n = length(y)
    lower = Vector{Float64}(undef, n)
    upper = Vector{Float64}(undef, n)
    Z = Normal()
    @inbounds for i in 1:n
        r = 1 / (float(sigma[i])^2)                # NB2 size = 1/sigma^2
        isfinite(r) && r > 0 ||
            throw(ArgumentError("associate_pairs: NB2 sigma gives an invalid size at row $i."))
        p = r / (r + mu[i])                        # Distributions' success prob
        isfinite(p) && 0 < p <= 1 ||
            throw(ArgumentError("associate_pairs: invalid NB2 success probability at row $i."))
        d = Distributions.NegativeBinomial(r, p)
        yi = y[i]
        upper[i] = quantile(Z, clamp(cdf(d, yi), 0.0, 1.0))
        lower[i] = yi > 0 ? quantile(Z, clamp(cdf(d, yi - 1), 0.0, 1.0)) : -Inf
    end
    return (lower = lower, upper = upper)
end

# Latent interval endpoints for a literal Bernoulli margin: y = 1 ⇒ z above the
# threshold, y = 0 ⇒ below it.
function _assoc_bernoulli_endpoints(y::AbstractVector, p::AbstractVector)
    _assoc_check_bernoulli(y, p)
    n = length(y)
    lower = Vector{Float64}(undef, n)
    upper = Vector{Float64}(undef, n)
    Z = Normal()
    @inbounds for i in 1:n
        thr = cquantile(Z, p[i])                   # qnorm(p, lower = FALSE), no 1 - p rounding
        if y[i] == 1
            lower[i], upper[i] = thr, Inf
        else
            lower[i], upper[i] = -Inf, thr
        end
    end
    return (lower = lower, upper = upper)
end

# log P(z2 ∈ [lo, hi] | z1) for a bivariate standard normal with correlation eta,
# where z1 is OBSERVED. Closed form — a difference of conditional normal CDFs,
# with the tail chosen to avoid catastrophic cancellation (drmTMB's branch rule).
function _assoc_cond_interval_logprob(lo::Float64, hi::Float64, z1::Float64,
                                      η::Float64, s::Float64)
    _assoc_check_interval(lo, hi)
    isfinite(z1) && isfinite(η) && abs(η) < 1 && isfinite(s) && s > 0 ||
        throw(ArgumentError("associate_pairs: conditional probability requires finite z1, |eta| < 1 and finite positive scale."))
    a = (lo - η * z1) / s
    b = (hi - η * z1) / s
    Z = Normal()
    if b <= 0                       # both in the left tail
        return _assoc_logdiffexp(logcdf(Z, b), logcdf(Z, a))
    elseif a >= 0                   # both in the right tail — use survival
        return _assoc_logdiffexp(logccdf(Z, a), logccdf(Z, b))
    else                            # straddles 0; plain lower tail is accurate
        return _assoc_logdiffexp(logcdf(Z, b), logcdf(Z, a))
    end
end

# Rectangle probability for the BOTH-CENSORED classes, reduced from a 2-D
# integral to a 1-D adaptive one exactly as drmTMB does:
#
#     P = ∫ φ(z₁) · P(z₂ ∈ [lo₂, hi₂] | z₁) dz₁   over z₁ ∈ [lo₁, hi₁]
#
# QuadGK returns (value, abs_error); the error is KEPT so per-row integration
# quality is reportable rather than assumed.
function _assoc_rectangle_prob(lo1::Float64, hi1::Float64, lo2::Float64,
                               hi2::Float64, η::Float64)
    _assoc_check_interval(lo1, hi1)
    _assoc_check_interval(lo2, hi2)
    isfinite(η) && abs(η) <= 1 ||
        throw(ArgumentError("associate_pairs: rectangle correlation must be finite and in [-1, 1]."))
    s = sqrt(1 - η * η)
    s > 0 || return (value = 0.0, abs_error = Inf)
    (lo1 == hi1 || lo2 == hi2) && return (value = 0.0, abs_error = 0.0)
    Z = Normal()
    f = z1 -> pdf(Z, z1) * exp(_assoc_cond_interval_logprob(lo2, hi2, z1, η, s))
    val, err = QuadGK.quadgk(f, lo1, hi1; rtol = 1e-10, maxevals = 10^5)
    return (value = val, abs_error = err)
end

# Freeze the margins and pull out exactly what the pair likelihood consumes.
function _assoc_components(fit_1::DrmFit, fit_2::DrmFit)
    g_idx = fit_1.family isa Gaussian ? 1 : (fit_2.family isa Gaussian ? 2 : 0)
    b_idx = fit_1.family isa Binomial ? 1 : (fit_2.family isa Binomial ? 2 : 0)
    n_idx = fit_1.family isa NegBinomial2 ? 1 : (fit_2.family isa NegBinomial2 ? 2 : 0)

    # gaussian × nbinom2 — closed form, like gaussian_bernoulli: the Gaussian
    # latent is observed, so the count's contribution is a conditional interval
    # probability, NOT a rectangle.
    if g_idx != 0 && n_idx != 0 && g_idx != n_idx
        gfit = g_idx == 1 ? fit_1 : fit_2
        nfit = n_idx == 1 ? fit_1 : fit_2
        gy, gmu, gsd = _assoc_gaussian_parts(gfit)
        ny, nmu, nsig = _assoc_nb2_parts(nfit)
        _assoc_same_rows(length(gy), length(ny))
        return :gaussian_nbinom2,
               (gaussian_y = gy, gaussian_mu = gmu, gaussian_sigma = gsd,
                nb_endpoints = _assoc_nb2_endpoints(ny, nmu, nsig))
    end

    # bernoulli × nbinom2 — BOTH censored ⇒ rectangle.
    if b_idx != 0 && n_idx != 0 && b_idx != n_idx
        bfit = b_idx == 1 ? fit_1 : fit_2
        nfit = n_idx == 1 ? fit_1 : fit_2
        by, bp = _assoc_bernoulli_parts(bfit)
        ny, nmu, nsig = _assoc_nb2_parts(nfit)
        _assoc_same_rows(length(by), length(ny))
        return :bernoulli_nbinom2,
               (e1 = _assoc_bernoulli_endpoints(by, bp),
                e2 = _assoc_nb2_endpoints(ny, nmu, nsig))
    end

    # nbinom2 × nbinom2 — BOTH censored ⇒ rectangle.
    if fit_1.family isa NegBinomial2 && fit_2.family isa NegBinomial2
        y1, mu1, s1 = _assoc_nb2_parts(fit_1)
        y2, mu2, s2 = _assoc_nb2_parts(fit_2)
        _assoc_same_rows(length(y1), length(y2))
        return :nbinom2_nbinom2,
               (e1 = _assoc_nb2_endpoints(y1, mu1, s1),
                e2 = _assoc_nb2_endpoints(y2, mu2, s2))
    end

    # bernoulli × bernoulli — BOTH censored ⇒ rectangle.
    if fit_1.family isa Binomial && fit_2.family isa Binomial
        by1, bp1 = _assoc_bernoulli_parts(fit_1)
        by2, bp2 = _assoc_bernoulli_parts(fit_2)
        _assoc_same_rows(length(by1), length(by2))
        return :bernoulli_bernoulli,
               (e1 = _assoc_bernoulli_endpoints(by1, bp1),
                e2 = _assoc_bernoulli_endpoints(by2, bp2))
    end

    (g_idx != 0 && b_idx != 0 && g_idx != b_idx) ||
        throw(ArgumentError("associate_pairs: unreviewed pair class. drmTMB admits " *
            "exactly five: gaussian×binomial, gaussian×nbinom2, binomial×nbinom2, " *
            "binomial×binomial and nbinom2×nbinom2. Anything else needs its own " *
            "Arc 6 review upstream before it can be ported."))

    gfit = g_idx == 1 ? fit_1 : fit_2
    bfit = b_idx == 1 ? fit_1 : fit_2

    gy, gmu, gsd = _assoc_gaussian_parts(gfit)
    bp = bfit.means[:mu]                    # fitted success probability
    by = bfit.obs[:mu]                      # observed proportion; Bernoulli ⇒ 0/1
    _assoc_check_rows("Bernoulli margin", by, bp)

    length(gy) == length(bp) ||
        throw(ArgumentError("associate_pairs: the two fits must share the same rows " *
            "(got $(length(gy)) and $(length(bp)))."))
    all(v -> v == 0 || v == 1, by) ||
        throw(ArgumentError("associate_pairs: the binomial margin must be literal " *
            "Bernoulli (0/1 responses, one trial per row) for the " *
            "`gaussian_bernoulli` class."))

    _assoc_check_bernoulli(by, bp)
    return :gaussian_bernoulli,
           (gaussian_y = Vector{Float64}(gy), gaussian_mu = Vector{Float64}(gmu),
            gaussian_sigma = Vector{Float64}(gsd), binary_y = Vector{Float64}(by),
            binary_p = Vector{Float64}(bp))
end

# A staged estimator FREEZES its margins, so a margin that did not converge is
# not a smaller problem than usual — it is silently load-bearing. Its fitted
# values define the latent intervals, and a collapsed dispersion (say sigma driven
# to the boundary) narrows those intervals and biases the association with no
# visible failure anywhere downstream. Refuse rather than freeze it.
#
# Found by the A3c-3 parity harness: DRModels.jl's NB2 fitter failed to converge on a
# legitimately overdispersed sample (sigma-hat 5.6e-7, logLik -3200.8 vs drmTMB's
# -2909.5), and the association came back attenuated -- 0.42 against drmTMB's
# 0.58 -- with nothing in the result to indicate why.
function _assoc_require_converged(f::DrmFit, name::AbstractString)
    _converged_nondegenerate(f) && return nothing
    throw(ArgumentError("associate_pairs: `$name` did not converge, so it cannot be " *
        "frozen as a margin. A staged association conditions on the margin as if it " *
        "were exact: a non-converged fit (e.g. a dispersion collapsed to its " *
        "boundary) would bias the association with no visible failure. Refit the " *
        "margin first, or use `engine = \"tmb\"` for that margin."))
end

# A margin fitted after dropping missing responses still stores the full
# `obs`/`means` vectors, NaN in the dropped rows, with `nobs` equal to the
# kept rows (#1021). Pairing that vector with the other margin evaluates a
# non-finite likelihood at every trial and used to return `eta ≈ 0.995` with
# loglik `-floatmax`. Refuse the margin instead.
function _assoc_guard_margin(f::DrmFit, name::AbstractString)
    _assoc_require_converged(f, name)
    haskey(f.obs, :mu) && haskey(f.means, :mu) ||
        throw(ArgumentError("associate_pairs: `$name` must be a univariate fit with stored response and mean vectors."))
    if f.family isa Gaussian || f.family isa NegBinomial2
        haskey(f.scales, :sigma) ||
            throw(ArgumentError("associate_pairs: `$name` requires a stored sigma vector."))
    end
    y = f.obs[:mu]
    nobs(f) == length(y) || throw(ArgumentError(
        "associate_pairs: `$name` dropped rows (nobs = $(nobs(f)), stored response " *
        "length = $(length(y))). A staged association pairs on the stored rows, so a " *
        "margin fitted after dropping missing responses cannot be frozen. Drop the " *
        "incomplete rows from every margin before fitting (`drm_listwise`)."))
    _require_finite_inputs(; response=(y, "$name response"),
                           response_allow_missing=false, context="associate_pairs")
    _assoc_check_rows("$name response and mean", y, f.means[:mu])
    if haskey(f.means, :mu)
        _require_finite_inputs(; predictors=(f.means[:mu], "$name mu"),
                               context="associate_pairs")
    end
    if haskey(f.scales, :sigma)
        length(f.scales[:sigma]) in (1, length(y)) ||
            throw(ArgumentError("associate_pairs: `$name` sigma must have length one or one value per row."))
        _require_finite_inputs(; predictors=(f.scales[:sigma], "$name sigma"),
                               context="associate_pairs")
    end
    return nothing
end

# ── shared margin extractors ─────────────────────────────────────────────────

const _PAIR_SOURCE_KEY = :__pair_source_digest__

# Store order-sensitive column digests, not a reference to mutable input data.
function _record_pair_source!(fit, data)
    fit isa DrmFit && fit.formula isa DrmFormula &&
        fit.family isa Union{Gaussian,Binomial,NegBinomial2} || return
    data === nothing && return
    try
        cols = Tables.columntable(data)
        n = nobs(fit)
        all(col -> length(col) == n, values(cols)) || return
        fit.formula.schema_cache[][_PAIR_SOURCE_KEY] =
            Dict(k => _column_digest(col, 1:n) for (k, col) in pairs(cols))
    catch err
        # As with _record_predictor_digest!, an unreadable auxiliary column
        # must not invalidate an otherwise successful fit.
        err isa InterruptException && rethrow()
    end
    return
end

function _pair_row_digest(fit)
    fit.formula isa DrmFormula || return nothing
    source = get(fit.formula.schema_cache[], _PAIR_SOURCE_KEY, nothing)
    return source === nothing ? _predictor_digest(fit) : source
end

function _check_pair_alignment(a, b)
    left, right = _pair_row_digest(a), _pair_row_digest(b)
    (left === nothing || right === nothing) && return
    for k in keys(left)
        haskey(right, k) && left[k] != right[k] || continue
        throw(ArgumentError("associate_pairs: the two margins must be fitted on identical " *
            "complete analysis data in identical row order. Recorded values differ for `$k`."))
    end
end

function _assoc_same_rows(n1::Int, n2::Int)
    n1 > 0 && n2 > 0 || throw(ArgumentError("associate_pairs: both margins must contain observations."))
    n1 == n2 || throw(ArgumentError("associate_pairs: the two fits must share the " *
        "same rows (got $n1 and $n2)."))
    return nothing
end

function _assoc_gaussian_parts(f::DrmFit)
    y = Vector{Float64}(f.obs[:mu])
    mu = Vector{Float64}(f.means[:mu])
    sd = f.scales[:sigma]
    sd = length(sd) == 1 ? fill(Float64(sd[1]), length(y)) : Vector{Float64}(sd)
    _assoc_check_gaussian(y, mu, sd)
    return y, mu, sd
end

function _assoc_bernoulli_parts(f::DrmFit)
    p = Vector{Float64}(f.means[:mu])
    y = Vector{Float64}(f.obs[:mu])
    all(v -> v == 0 || v == 1, y) ||
        throw(ArgumentError("associate_pairs: a binomial margin must be literal " *
            "Bernoulli (0/1 responses, one trial per row) for the staged classes."))
    _assoc_check_bernoulli(y, p)
    return y, p
end

function _assoc_nb2_parts(f::DrmFit)
    y = Vector{Float64}(f.obs[:mu])
    mu = Vector{Float64}(f.means[:mu])
    sg = f.scales[:sigma]
    sg = length(sg) == 1 ? fill(Float64(sg[1]), length(y)) : Vector{Float64}(sg)
    all(v -> v >= 0 && v == floor(v), y) ||
        throw(ArgumentError("associate_pairs: an nbinom2 margin must be ordinary " *
            "non-negative integer counts."))
    _assoc_check_nb2(y, mu, sg)
    return y, mu, sg
end

# ── pair likelihoods ─────────────────────────────────────────────────────────

# Closed form. The Gaussian latent is OBSERVED (z), so the Bernoulli's
# contribution is the conditional normal CDF at the shifted threshold — no
# bivariate CDF and no quadrature is required for this pair class.
function _assoc_loglik_gaussian_bernoulli(alpha, c)
    _assoc_check_gaussian(c.gaussian_y, c.gaussian_mu, c.gaussian_sigma)
    _assoc_check_bernoulli(c.binary_y, c.binary_p)
    _assoc_same_rows(length(c.gaussian_y), length(c.binary_y))
    η = _assoc_eta(alpha)
    s = sqrt(1 - η * η)
    s > 0 || return -Inf
    Z = Normal()
    total = 0.0
    @inbounds for i in eachindex(c.gaussian_y)
        z = (c.gaussian_y[i] - c.gaussian_mu[i]) / c.gaussian_sigma[i]
        thr = cquantile(Z, c.binary_p[i])             # qnorm(p, lower = FALSE), no 1 - p rounding
        cz = (thr - η * z) / s
        lb = c.binary_y[i] == 1 ? logcdf(Z, -cz) : logcdf(Z, cz)
        total += logpdf(Normal(c.gaussian_mu[i], c.gaussian_sigma[i]), c.gaussian_y[i]) + lb
    end
    return total
end

# Closed form too — and this one corrects the A3c design note, which assumed all
# four remaining classes needed quadrature. The Gaussian latent is observed, so
# the count's censored latent contributes a conditional INTERVAL probability: a
# difference of conditional normal CDFs, tail chosen per row.
function _assoc_loglik_gaussian_nbinom2(alpha, c)
    _assoc_check_gaussian(c.gaussian_y, c.gaussian_mu, c.gaussian_sigma)
    _assoc_check_rows("Gaussian and NB2 endpoints", c.gaussian_y,
                      c.nb_endpoints.lower, c.nb_endpoints.upper)
    η = _assoc_eta(alpha)
    s = sqrt(1 - η * η)
    s > 0 || return -Inf
    total = 0.0
    lo, hi = c.nb_endpoints.lower, c.nb_endpoints.upper
    @inbounds for i in eachindex(c.gaussian_y)
        z = (c.gaussian_y[i] - c.gaussian_mu[i]) / c.gaussian_sigma[i]
        lp = _assoc_cond_interval_logprob(lo[i], hi[i], z, η, s)
        isfinite(lp) || return -Inf
        total += logpdf(Normal(c.gaussian_mu[i], c.gaussian_sigma[i]), c.gaussian_y[i]) + lp
    end
    return total
end

# The three BOTH-CENSORED classes share one likelihood: a rectangle probability
# per row, via the 1-D adaptive integral. Identical code for
# bernoulli×bernoulli, bernoulli×nbinom2 and nbinom2×nbinom2 — only the endpoint
# construction differs, and that already happened in `_assoc_components`.
function _assoc_loglik_rectangle(alpha, c)
    η = _assoc_eta(alpha)
    abs(η) < 1 || return -Inf
    total = 0.0
    l1, u1 = c.e1.lower, c.e1.upper
    l2, u2 = c.e2.lower, c.e2.upper
    _assoc_check_rows("rectangle endpoints", l1, u1, l2, u2)
    @inbounds for i in eachindex(l1)
        r = _assoc_rectangle_prob(l1[i], u1[i], l2[i], u2[i], η)
        (isfinite(r.value) && r.value > 0) || return -Inf
        total += log(r.value)
    end
    return total
end

"""
    integration_diagnostics(a::PairAssociation)

Per-row quadrature quality for a both-censored staged fit, or `nothing` for the
closed-form classes.

Returns the rectangle probability and QuadGK's absolute error estimate per row,
plus the worst relative error. drmTMB retains `abs.error` from its own adaptive
integration for exactly this reason: a rectangle probability that silently lost
precision would corrupt the association without any visible failure.
"""
function integration_diagnostics(a::PairAssociation)
    a.components === nothing && return nothing
    c = a.components
    (haskey(c, :e1) && haskey(c, :e2)) || return nothing
    η = a.eta
    n = _assoc_check_rows("diagnostic endpoints", c.e1.lower, c.e1.upper,
                          c.e2.lower, c.e2.upper)
    _assoc_same_rows(n, a.nobs)
    val = Vector{Float64}(undef, n)
    err = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        r = _assoc_rectangle_prob(c.e1.lower[i], c.e1.upper[i],
                                  c.e2.lower[i], c.e2.upper[i], η)
        val[i], err[i] = r.value, r.abs_error
    end
    rel = [v > 0 ? e / v : Inf for (v, e) in zip(val, err)]
    return (probability = val, abs_error = err, relative_error = rel,
            worst_relative_error = maximum(rel))
end

"""
    association(a::PairAssociation)

Association summary for a staged fit — drmTMB's `association()`.

Returns a `NamedTuple` with `eta` (the latent correlation), `alpha` (the
association-scale coefficient), `score`/`curvature` diagnostics,
`near_boundary`, and `multistart_disagreement`.

**The uncertainty is conditional on the frozen margins** — it ignores margin
estimation error, so it is not a joint standard error. Matching drmTMB, no
simultaneous `eta` bands or profile intervals are offered.
"""
function association(a::PairAssociation)
    length(a.coefficients) == length(a.score) == length(a.curvature) == 1 ||
        throw(ArgumentError("association: expected one coefficient, score and curvature for an intercept-only fit."))
    return (pair_class = a.pair_class, eta = a.eta, alpha = a.coefficients[1],
            score = a.score[1], curvature = a.curvature[1],
            near_boundary = a.near_boundary,
            multistart_disagreement = a.multistart_disagreement,
            nobs = a.nobs, loglik = a.loglik,
            uncertainty = "conditional on frozen margins; experimental")
end


"""
    biv_associate(formula_1, formula_2, family, data;
                  kernel = latent_normal(), association = nothing,
                  control_1 = nothing, control_2 = nothing,
                  marginal::Symbol = :LA) -> PairAssociation
    biv_associate(formula_1, formula_2, family; data,
                  kernel = latent_normal(), association = nothing,
                  control_1 = nothing, control_2 = nothing,
                  marginal::Symbol = :LA) -> PairAssociation

Convenience wrapper mirroring drmTMB's `biv_associate()`: fits the two margins
separately via [`drm`](@ref) (`formula_1` with `family[1]`, `formula_2` with
`family[2]`) and passes them to [`associate_pairs`](@ref). Both `formula_1` and
`formula_2` must be univariate [`bf`](@ref) or [`drm_formula`](@ref) objects,
`family` must be a two-element tuple or vector of families such as
`(Gaussian(), Binomial())`, and `data` must already be the complete paired
analysis table for both margins (neither margin may drop rows).

# Arguments & Keywords

- `data`: the complete paired table both margins are fitted to (positional or keyword).
- `kernel`: the association kernel, [`latent_normal()`](@ref) (default).
- `association`: the association formula passed to [`associate_pairs`](@ref).
- `control_1`, `control_2`: an optional [`DRMControl`](@ref) (or `nothing`) for the first and second margin fit.
- `marginal`: passed to [`associate_pairs`](@ref); `:AGHQ` is refused.
"""
function biv_associate(formula_1, formula_2, family, data;
                       kernel = latent_normal(),
                       association = nothing,
                       control_1 = nothing,
                       control_2 = nothing,
                       marginal::Symbol = :LA)
    return biv_associate(formula_1, formula_2, family;
                         data = data, kernel = kernel,
                         association = association,
                         control_1 = control_1, control_2 = control_2,
                         marginal = marginal)
end

function biv_associate(formula_1, formula_2, family;
                       data,
                       kernel = latent_normal(),
                       association = nothing,
                       control_1 = nothing,
                       control_2 = nothing,
                       marginal::Symbol = :LA)
    for (nm, fml) in (("formula_1", formula_1), ("formula_2", formula_2))
        if fml isa BivariateDrmFormula
            throw(ArgumentError(
                "biv_associate: `$nm` must be a univariate formula created with `bf()` or " *
                "`drm_formula()`, not a bivariate formula."))
        end
        fml isa DrmFormula || throw(ArgumentError(
            "biv_associate: `$nm` must be a univariate formula created with `bf()` or `drm_formula()` " *
            "(got $(typeof(fml))). Wrap it, e.g. `bf(@formula(y ~ x))`; a bare `@formula(...)` " *
            "is not a formula bundle."))
    end
    (family isa Tuple || family isa AbstractVector) && length(family) == 2 ||
        throw(ArgumentError(
            "biv_associate: `family` must be a two-element tuple or vector, e.g. `(Gaussian(), Binomial())`."))
    for (idx, fam) in ((1, family[1]), (2, family[2]))
        (fam isa Union{Gaussian,Binomial,NegBinomial2,Poisson,Gamma,Beta,LogNormal,Student,
                       BetaBinomial,ZeroOneBeta,Tweedie,CumulativeLogit,SkewNormal,
                       TruncatedPoisson,TruncatedNegBinomial2}) ||
            throw(ArgumentError(
                "biv_associate: `family[$idx]` must be a DRModels family object (got $(typeof(fam)))."))
    end
    for (nm, ctl) in (("control_1", control_1), ("control_2", control_2))
        (ctl === nothing || ctl isa DRMControl) || throw(ArgumentError(
            "biv_associate: `$nm` must be `nothing` or a `DRMControl` (got $(typeof(ctl)))."))
    end
    Tables.istable(data) || throw(ArgumentError(
        "biv_associate: `data` must be a Tables.jl-compatible table (got $(typeof(data)))."))
    cols = Tables.columntable(data)
    isempty(cols) && throw(ArgumentError("biv_associate: `data` must contain at least one column."))
    n_raw = length(first(cols))
    n_raw > 0 || throw(ArgumentError("biv_associate: `data` must contain at least one row."))
    all(c -> length(c) == n_raw, values(cols)) || throw(ArgumentError(
        "biv_associate: all columns in `data` must have equal length."))

    fit_1 = control_1 === nothing ?
        drm(formula_1, family[1]; data = cols) :
        drm(formula_1, family[1]; data = cols, control = control_1)
    fit_2 = control_2 === nothing ?
        drm(formula_2, family[2]; data = cols) :
        drm(formula_2, family[2]; data = cols, control = control_2)
    if nobs(fit_1) != n_raw
        throw(ArgumentError(
            "biv_associate: margin 1 dropped rows (nobs = $(nobs(fit_1)), data has $n_raw rows). " *
            "Construct the complete-pair analysis data before calling `biv_associate` (e.g. via `drm_listwise`)."))
    end
    if nobs(fit_2) != n_raw
        throw(ArgumentError(
            "biv_associate: margin 2 dropped rows (nobs = $(nobs(fit_2)), data has $n_raw rows). " *
            "Construct the complete-pair analysis data before calling `biv_associate` (e.g. via `drm_listwise`)."))
    end
    return associate_pairs(fit_1, fit_2; kernel = kernel,
                           association = association, marginal = marginal)
end
