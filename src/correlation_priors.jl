using SpecialFunctions: beta_inc, logbeta, erf

# Correlation support is route-specific: residual rho12 and ordinary q=2
# random effects follow the guards used by drmTMB's corresponding links.
const DRM_RHO12_PRIOR_GUARD = 0.999999
const DRM_Q2_CORRELATION_PRIOR_GUARD = 0.99999999

"""A normalized LKJ density on one named natural-correlation target."""
struct CorrelationLKJPrior <: AbstractDrmPrior
    dpar::Symbol
    group::String
    coef::String
    from_coef::String
    to_coef::String
    eta::Float64
    scale::Symbol
end

function _lkj_selector(value, name)
    value isa Union{AbstractString,Symbol} ||
        throw(ArgumentError("LKJ $name must be a string or symbol"))
    text = String(value)
    isvalid(text) && !occursin('\0', text) && strip(text) == text ||
        throw(ArgumentError("invalid LKJ $name selector"))
    return text
end

function _lkj_eta(eta)
    eta isa Real && !(eta isa Bool) && isfinite(eta) && eta > 1 ||
        throw(ArgumentError("LKJ eta must be finite and greater than 1"))
    e = Float64(eta)
    isfinite(e) && e > 1 ||
        throw(ArgumentError("LKJ eta is outside the representable range"))
    return e
end

function _lkj_guard(guard)
    guard isa Real && !(guard isa Bool) && isfinite(guard) && 0 < guard <= 1 ||
        throw(ArgumentError("correlation support bound must be finite and in (0, 1]"))
    g = Float64(guard)
    isfinite(g) && 0 < g <= 1 ||
        throw(ArgumentError("correlation support bound is outside the representable range"))
    return g
end

"""`drm_prior_lkj(; dpar, eta, ...)` specifies a normalized LKJ prior on natural correlation.

Use `dpar=:rho12` for a constant bivariate residual correlation, or
`dpar=:mu, group, from_coef, to_coef` for an ordinary Gaussian q=2
random-intercept/slope block. At fit time, the density is normalized over the
resolved correlation guard. The model resolver must verify the selected route
and support before applying it.
"""
function drm_prior_lkj(; dpar, eta, group="", coef=nothing,
                       from_coef="", to_coef="", scale=:natural_correlation)
    d = Symbol(_lkj_selector(dpar, :dpar))
    e = _lkj_eta(eta)
    g = _lkj_selector(group, :group)
    c = coef === nothing ? (d === :rho12 ? "(Intercept)" : "") : _lkj_selector(coef, :coef)
    from = _lkj_selector(from_coef, :from_coef)
    to = _lkj_selector(to_coef, :to_coef)
    sc = Symbol(_lkj_selector(scale, :scale))
    sc === :natural_correlation ||
        throw(ArgumentError("LKJ prior scale must be natural_correlation"))
    if d === :rho12
        c == "(Intercept)" && isempty(g) && isempty(from) && isempty(to) ||
            throw(ArgumentError("rho12 LKJ prior requires coef=(Intercept) and no group or pair selectors"))
    elseif d === :mu
        isempty(g) && throw(ArgumentError("random-slope LKJ prior requires an exact group name"))
        isempty(c) || throw(ArgumentError("random-slope LKJ prior uses from_coef/to_coef, not coef"))
        !isempty(from) && !isempty(to) && from != to &&
            (from == "(Intercept)" || to == "(Intercept)") ||
            throw(ArgumentError("random-slope LKJ prior requires a distinct (Intercept)/slope coefficient pair"))
        if from != "(Intercept)"
            from, to = to, from
        end
    else
        throw(ArgumentError("LKJ prior dpar must be rho12 or mu"))
    end
    CorrelationLKJPrior(d, g, c, from, to, e, sc)
end

function _lkj_log_normalizer(eta, guard)
    e = _lkj_eta(eta)
    g = _lkj_guard(guard)
    # Avoid subtracting two nearly equal (or infinite) log-gamma values.
    # For very large e the omitted log-gamma-ratio term is O(e^-3).
    full = e >= 1e8 ? (log(pi) - log(e)) / 2 + 0.125 / e : logbeta(0.5, e)
    isfinite(full) || throw(ArgumentError("LKJ normalizer is not representable"))
    g == 1.0 && return full
    e == 2.0 && return log(2 * g) + log1p(-g * g / 3)

    # Scale before squaring: g^2 can underflow even when e*g^2 matters.
    z = sqrt(e) * g
    z >= 7 && return full  # omitted two-sided mass is below Float64 precision
    if z <= 0.25
        # Integrate the binomial series after rho = g*t. The recurrence
        # keeps its terms bounded even for subnormal g or enormous e.
        term = 1.0
        correction = 0.0
        for k in 1:32
            term *= ((k - e) * g) * g / k
            delta = term / (2k + 1)
            correction += delta
            abs(delta) <= eps(Float64) / 4 && break
        end
        return log(2 * g) + log1p(correction)
    end
    if e >= 1e8
        # Uniform first-order expansion of the regularized beta integral
        # in t = sqrt(e)*rho. Avoid beta_inc losing 1-g^2 to rounding.
        p = erf(z) + exp(-z * z) * z * (z * z / 2 - 0.25) / (sqrt(pi) * e)
        isfinite(p) && 0 < p <= 1 ||
            throw(ArgumentError("LKJ normalizer is not representable"))
        return full + log(p)
    end
    # ∫_{-g}^{g} (1 - ρ²)^(e-1) dρ = B(1/2, e) · P(Beta(1/2, e) ≤ g²)  (u = ρ²).
    # Evaluated in log space through the regularised incomplete beta function.
    # The previous adaptive quadrature (atol = 1e-14) missed the peak of this
    # spike of width ~ 1/√e once e is large, and returned a value below its own
    # atol (about 27 nat of constant error at e ≈ 1.65e6, g = 0.9999; D22-F1).
    p, q = beta_inc(0.5, e, g^2)
    isfinite(p) && isfinite(q) && 0 < p <= 1 && 0 <= q < 1 ||
        throw(ArgumentError("invalid regularized beta probability for LKJ normalizer"))
    logP = p > 0.5 ? log1p(-q) : log(p)
    value = full + logP
    isfinite(value) ||
        throw(ArgumentError("LKJ normalizer is not representable"))
    value
end

# Support is a property of the primal value, not the derivative seed.
# Unwrap nested duals as well, so Hessian evaluations use the same boundary.
_lkj_primal(x) = x
_lkj_primal(x::ForwardDiff.Dual) = _lkj_primal(ForwardDiff.value(x))

function _lkj_log_prior(eta, rho, guard)
    e = _lkj_eta(eta)
    g = _lkj_guard(guard)
    rho isa Real && !(rho isa Bool) ||
        throw(ArgumentError("correlation must be a real number, not Bool"))
    r = _lkj_primal(rho)
    isfinite(r) && -g < r < g ||
        throw(ArgumentError("correlation lies outside the resolved LKJ support"))
    # Promote before arithmetic: narrow floats can underflow on squaring,
    # and even an interior rational can overflow its integer denominator.
    # Promotion preserves BigFloat precision and ForwardDiff partials.
    rho = first(promote(rho, 1.0))
    # Separate the factors near the endpoints, but avoid cancellation near
    # zero.
    kernel = if abs(rho) > 0.5
        (e - 1) * (log1p(-rho) + log1p(rho))
    elseif abs(rho) < sqrt(floatmin(Float64))
        # Squaring first can erase a representable contribution for large e.
        -((e - 1) * rho) * rho
    else
        (e - 1) * log1p(-rho^2)
    end
    return kernel - _lkj_log_normalizer(e, g)
end

function _lkj_negative_log_prior(eta, rho, guard)
    e = _lkj_eta(eta)
    g = _lkj_guard(guard)
    rho isa Real && !(rho isa Bool) ||
        throw(ArgumentError("correlation must be a real number, not Bool"))
    # Preserve the finite optimizer barrier, including for non-finite trial
    # points. Promote narrow integers/floats if they cannot hold the barrier.
    r = _lkj_primal(rho)
    if !isfinite(r) || !(-g < r < g)
        return last(promote(rho, 1e18))
    end
    return -_lkj_log_prior(e, rho, g)
end

function _random_effect_correlation_prior_value(row, theta)
    hasproperty(row, :index) || throw(ArgumentError("correlation prior row requires an index"))
    i = row.index
    i isa Integer && !(i isa Bool) && i >= 1 ||
        throw(ArgumentError("correlation prior index must be a positive integer"))
    theta isa Union{AbstractVector,Tuple} ||
        throw(ArgumentError("correlation parameters must be a vector or tuple"))
    firstindex(theta) == 1 && i <= length(theta) - 2 ||
        throw(ArgumentError("correlation prior index is outside theta"))
    # Check before adding offsets, including for narrow or unsigned indices.
    j = Int(i)
    logsd = theta[j + 1]
    cc = theta[j + 2]
    logsd isa Real && !(logsd isa Bool) && cc isa Real && !(cc isa Bool) ||
        throw(ArgumentError("correlation parameters must be real numbers, not Bool"))
    logsd, cc, _ = promote(logsd, cc, 1.0)
    rho = if logsd > 0
        # Splitting the exponential keeps a large loading from being
        # multiplied by a prematurely underflowed reciprocal SD.
        halfscale = exp(-logsd / 2)
        scaled = (cc * halfscale) * halfscale
        scaled / hypot(scaled, one(scaled))
    else
        sd = exp(logsd)
        if iszero(_lkj_primal(sd)) && iszero(_lkj_primal(cc))
            # The zero loading has correlation zero for every positive SD.
            zero(cc + sd)
        elseif logsd < -500 && abs(cc) <= 1
            # Lift both components out of the subnormal range before
            # forming their norm. Compute the lifted SD directly, since
            # exp(logsd) may already have rounded to zero.
            lifted_cc = cc * 0x1p512
            lifted_sd = exp(logsd + 512 * log(2.0))
            lifted_cc / hypot(lifted_cc, lifted_sd)
        else
            cc / hypot(cc, sd)
        end
    end
    return _lkj_negative_log_prior(row.eta, rho, row.guard)
end
