# aghq_1d.jl — DRModels-native 1-D Liu–Pierce adaptive Gauss–Hermite quadrature
# around existing `_gauss_hermite` (#448, lever 2).
#
# This is plumbing, not a recovery headline. k=1 recovers the 1-point Laplace
# approximation of ∫ exp(logf) — that identity proves the change of variables,
# not that quadrature is accurate. Tensor / multi-d AGHQ is intentionally
# absent: on tree-sized phylo Laplace it is a category error (k^{tree}).
#
# Do not vendor GLLVM `aghq_grid.jl` or drmTMB `R/aghq-coxreid.R` (GPL).
# Do not relabel the production `(1|g)` GHQ-32 `:LA` path as AGHQ.

"""
    _aghq_require_1d(dim)

Throw `ArgumentError` unless `dim` is the integer 1 (not a Boolean).
1-D Liu–Pierce AGHQ only (#448).
"""
function _aghq_require_1d(dim)
    dim isa Integer && !(dim isa Bool) && dim == 1 || throw(ArgumentError(
        "1-D Liu–Pierce AGHQ requires a scalar (dimension 1) integral; got dimension $dim. " *
        "Tensor / multi-d AGHQ is not implemented (#448)."))
    return nothing
end

function _aghq_order(k)
    k isa Integer && !(k isa Bool) && 1 <= k <= typemax(Int) ||
        throw(ArgumentError("AGHQ node count k must be a positive integer representable as Int; got $k (#448)"))
    n = Int(k)
    # The rule generator needs a dense matrix of eigenvectors. Reject orders
    # whose storage size cannot even be represented before allocating anything.
    n <= isqrt(typemax(Int) ÷ sizeof(Float64)) ||
        throw(ArgumentError("AGHQ node count k is too large for the quadrature rule: $k (#448)"))
    return n
end

# Strip only for branch decisions, never for quadrature arithmetic. In
# particular, a Dual with primal zero and a negative tangent is not curvature.
_aghq_value(x::Real) = x
_aghq_value(x::ForwardDiff.Dual) = _aghq_value(ForwardDiff.value(x))

function _aghq_check_location(mode, hess)
    mode isa Real && !(mode isa Bool) && isfinite(_aghq_value(mode)) ||
        throw(ArgumentError("AGHQ mode must be a finite real scalar; got $mode (#448)"))
    hess isa Real && !(hess isa Bool) && isfinite(_aghq_value(hess)) &&
        _aghq_value(hess) < 0 || throw(ArgumentError(
        "AGHQ Hessian at the mode must be finite and negative (log-concave); got $hess (#448)"))
    return nothing
end

"""
    _aghq_1d_logint(logf, mode, hess; k=5)
    _aghq_1d_logint(logf, mode, hess, z, w)

Log of `∫ exp(logf(x)) dx` by Liu–Pierce (1994) adaptive Gauss–Hermite
quadrature, wrapping `_gauss_hermite`.

`mode` maximises `logf`; `hess = logf''(mode)` must be finite and negative.
Nodes and positive weights `(z, w)` are the physicists' rule
`∫ h(x) e^{-x²} dx ≈ Σ wₖ h(zₖ)`. The adaptive map is
`x = mode + √2 σ z` with `σ = 1/√(−hess)`, so

    ∫ exp(logf) ≈ √2 σ Σₖ wₖ exp(logf(xₖ) + zₖ²).

`k=1` (node 0, weight `√π`) is exactly the 1-point Laplace approximation
`logf(mode) + ½ log(2π) − ½ log(−hess)`. That is a plumbing identity, not a
quadrature or recovery claim.

A non-scalar `mode` fails loud (`dim ≠ 1`). Multi-d / tensor AGHQ is out of
scope for #448. A log density of `-Inf` contributes zero mass; an entirely
zero integral returns `-Inf`. Invalid numerical evaluations propagate as
non-finite results so the Poisson line-search guard can reject the probe.
"""
function _aghq_1d_logint(logf, mode::Real, hess::Real; k = 5)
    n = _aghq_order(k)
    _aghq_check_location(mode, hess)
    z, w = _gauss_hermite(n)
    # At sufficiently high orders the eigensolver can round tiny tail
    # weights to zero. They have no representable mass, and taking their
    # logarithm is unnecessary. Do not relax validation of explicit rules.
    if any(iszero, w)
        keep = .!iszero.(w)
        return _aghq_1d_logint(logf, mode, hess, z[keep], w[keep])
    end
    return _aghq_1d_logint(logf, mode, hess, z, w)
end

# Keep a Float64 floor for ordinary rules, but do not narrow BigFloat, Dual,
# or a wider type returned by a closure over differentiated parameters.
# Abstractly typed vectors need promotion from their actual elements.
function _aghq_rule_type(mode, hess, z, w)
    T = promote_type(typeof(mode), typeof(hess), Float64)
    for (v, weights) in ((z, false), (w, true))
        for a in v
            a isa Real && !(a isa Bool) && isfinite(_aghq_value(a)) ||
                throw(ArgumentError("AGHQ nodes and weights must be finite real numbers (#448)"))
            weights && !(_aghq_value(a) > 0) &&
                throw(ArgumentError("AGHQ weights must be strictly positive (#448)"))
        end
        if isconcretetype(eltype(v))
            T = promote_type(T, eltype(v))
        else
            for a in v
                T = promote_type(T, typeof(a))
            end
        end
    end
    return T
end

function _aghq_1d_logint(logf, mode::Real, hess::Real,
                        z::AbstractVector, w::AbstractVector)
    _aghq_check_location(mode, hess)
    length(z) == length(w) || throw(ArgumentError("AGHQ nodes and weights must match in length (#448)"))
    isempty(z) && throw(ArgumentError("AGHQ requires at least one node and weight (#448)"))
    T = _aghq_rule_type(mode, hess, z, w)
    return _aghq_integrate(logf, mode, hess, z, w, T)
end

function _aghq_integrate(logf, mode, hess, z, w, ::Type{T}) where {T}
    μ = convert(T, mode)
    curvature = -convert(T, hess)
    isfinite(_aghq_value(μ)) && isfinite(_aghq_value(curvature)) &&
        _aghq_value(curvature) > 0 || throw(ArgumentError(
        "AGHQ mode or curvature is outside the working type's finite range (#448)"))
    # Do not form 2/curvature or 1/curvature: both can overflow even
    # though the adaptive standard deviation is representable.
    scale = sqrt(convert(T, 2)) / sqrt(curvature)
    logscale = log(scale)
    # Online shifted sum. Unlike Vector{T} storage this also accepts Dual
    # values introduced solely by logf. Keep the shift primal: differentiating
    # the shifted terms then gives the correct derivatives even at tied maxima.
    mx = _aghq_value(convert(T, -Inf))
    total = zero(T)
    exceptional = nothing
    for (node, weight) in zip(z, w)
        zi = convert(T, node)
        wi = convert(T, weight)
        isfinite(_aghq_value(wi)) && _aghq_value(wi) > 0 ||
            throw(ArgumentError("AGHQ weight is outside the working type's positive finite range (#448)"))
        xi = μ + scale * zi
        zz = zi * zi
        if !(isfinite(_aghq_value(xi)) && isfinite(_aghq_value(zz)))
            return convert(T, NaN) + zero(total)
        end
        fx = logf(xi)
        fx isa Real && !(fx isa Bool) ||
            throw(ArgumentError("AGHQ logf must return a real log density (#448)"))
        term = fx + zz + log(wi)
        p = _aghq_value(term)
        if isnan(p)
            return term + zero(total)
        elseif isinf(p)
            # Never evaluate exp(±Inf - ±Inf). Continue after +Inf so a
            # later NaN is not hidden, regardless of node order.
            if p > 0
                exceptional = term
            end
            total += zero(term)
        elseif p > mx
            total = total * exp(mx - p) + exp(term - p)
            mx = p
        else
            total += exp(term - mx)
        end
    end
    exceptional === nothing || return exceptional + zero(total)
    isfinite(mx) || return convert(T, -Inf) + zero(total)
    return logscale + mx + log(total)
end

function _aghq_1d_logint(logf, mode::AbstractVector, hess; k = 5)
    _aghq_require_1d(length(mode))
    if hess isa AbstractMatrix
        size(hess) == (1, 1) || throw(ArgumentError("AGHQ requires a 1×1 Hessian (#448)"))
        hess = only(hess)
    end
    μ = only(mode)
    _aghq_check_location(μ, hess)
    return _aghq_1d_logint(logf, μ, hess; k = k)
end

# Per-group log-integral returned when a Poisson group's posterior cannot be
# evaluated (overflowing η0, non-finite or non-negative curvature, non-finite
# quadrature). It is a large *finite* constant, so the outer optimiser's line
# search sees a very bad objective and backs off instead of `drm` aborting
# (#1063). `_fit_poisson_ranef_aghq` throws a clear error if the optimum itself
# is penalised.
const _AGHQ_PENALTY_LOGINT = -1e8

"""
    _poisson_group_mode(y, η0, idx, invσ2) -> Float64

Mode `b̂` of the strictly concave Poisson `(1 | g)` group posterior
`b ↦ Σᵢ yᵢ(η0ᵢ + b) − exp(η0ᵢ + b) − ½ b² invσ2`, computed on primal values.

The score `s(b) = Σy − b·invσ2 − Σᵢ exp(η0ᵢ + b)` is strictly decreasing, and
for positive total counts the root lies between `0` and the likelihood-only
solution `b_lik = log Σy − logsumexp(η0)`. Newton's method is *safeguarded*
inside that bracket (bisection whenever a step leaves it or is non-finite),
so a wild `η0` — an outer line-search probe with a huge β — cannot overshoot,
which the old fixed 12-step Newton unroll from `b = 0` did (#1063). Returns
`NaN` if no finite bracket or converged solution exists.
"""
function _poisson_group_mode(y, η0, idx, invσ2::Float64)
    isfinite(invσ2) && invσ2 > 0 || return NaN
    sy = 0.0
    m = -Inf
    # Invalid indices are programming errors, not recoverable line-search
    # failures. Only inspect observations in this group.
    for i in idx
        yi = Float64(_aghq_value(y[i]))
        e = Float64(_aghq_value(η0[i]))
        isfinite(yi) && yi >= 0 && isfinite(e) || return NaN
        sy += yi
        m = max(m, e)
    end
    isfinite(m) && isfinite(sy) || return NaN
    function score(b)
        s = sy - b * invσ2
        for i in idx
            s -= exp(Float64(_aghq_value(η0[i])) + b)
        end
        return s
    end
    lse = 0.0
    for i in idx
        lse += exp(Float64(_aghq_value(η0[i])) - m)
    end
    lse = m + log(lse)
    isfinite(lse) || return NaN
    lo, hi, b = 0.0, 0.0, 0.0
    if sy > 0
        blik = log(sy) - lse
        s0 = score(0.0)
        isnan(s0) && return NaN
        if s0 == 0
            return 0.0
        elseif s0 > 0
            # At the root, b * invσ2 ≤ sy. This bound avoids starting
            # hundreds of orders of magnitude away when η0 is very negative.
            hi = min(max(blik, 0.0), sy / invσ2)
            b = hi
        else
            lo = min(blik, 0.0)
            b = lo
        end
    else
        # Start near the likelihood scale even for overflowing predictors.
        # Starting at a remote power of two can waste hundreds of Newton
        # iterations taking unit steps on the exponential side of the root.
        hi = 0.0
        lo = min(-1.0, -lse)
        for _ in 1:80
            score(lo) > 0 && break
            lo *= 2
            isfinite(lo) || return NaN
        end
        score(lo) > 0 || return NaN
        b = lo
    end
    isfinite(b) || return NaN
    for _ in 1:200
        s = score(b)
        isnan(s) && return NaN
        if s > 0
            lo = b
        elseif s < 0
            hi = b
        else
            return b
        end
        h = -invσ2
        for i in idx
            h -= exp(Float64(_aghq_value(η0[i])) + b)
        end
        bn = b - s / h
        if isfinite(s) && isfinite(h) && bn == b
            return b
        end
        if !(isfinite(bn) && lo < bn < hi) ||
           (s < 0 && hi - lo > 32 && b - bn < (hi - lo) / 16)
            bn = lo + (hi - lo) / 2
        end
        abs(bn - b) <= 1e-14 * (1 + abs(bn)) && return bn
        b = bn
        hi - lo <= 1e-15 * (1 + abs(b)) && return b
    end
    return NaN
end

"""
    _poisson_group_aghq_logint(y, η0, lf, idx, σb, k)

Log `∫ L(y_g | b) φ(b; 0, σb²) db` for one Poisson `(1 | g)` group via 1-D
Liu–Pierce AGHQ.

The group posterior is strictly concave. Its mode is found on primal values
by a bracketed, safeguarded Newton solve (`_poisson_group_mode`), then three
Newton steps in the working type `T` attach exact first and second
`ForwardDiff` derivatives (implicit-function theorem), so the outer nll stays
smooth for the gradient and for the `ForwardDiff.hessian` used for the vcov.
If the posterior cannot be evaluated (non-finite curvature or result) the
group returns the large finite `_AGHQ_PENALTY_LOGINT` instead of throwing, so
the outer optimiser rejects the step (#1063). `k=1` recovers 1-point Laplace
of this integrand — plumbing, not a recovery claim.
"""
function _poisson_group_aghq_logint(y, η0, lf, idx, σb, k::Integer)
    n = _aghq_order(k)
    T = promote_type(eltype(η0), typeof(σb), Float64)
    # An abstract element type (e.g. Real or Any) is not a usable arithmetic
    # type. Promote only the selected predictors, not unrelated groups.
    if !isconcretetype(T)
        T = promote_type(typeof(σb), Float64)
        for i in idx
            T = promote_type(T, typeof(η0[i]))
        end
    end
    penalty = convert(T, _AGHQ_PENALTY_LOGINT)
    σb isa Bool && return penalty
    σ = convert(T, σb)
    isfinite(_aghq_value(σ)) && _aghq_value(σ) > 0 || return penalty
    invσ = inv(σ)
    invσ2 = invσ * invσ
    b0 = _poisson_group_mode(y, η0, idx, Float64(_aghq_value(invσ2)))
    isfinite(b0) || return penalty
    b = convert(T, b0)
    for _ in 1:3
        g = -b * invσ2
        h = -invσ2
        for i in idx
            e = exp(η0[i] + b)
            g += y[i] - e
            h -= e
        end
        isfinite(_aghq_value(g)) && isfinite(_aghq_value(h)) &&
            _aghq_value(h) < 0 || return penalty
        b -= g / h
    end
    hess = -invσ2
    for i in idx
        hess -= exp(η0[i] + b)
    end
    (isfinite(_aghq_value(hess)) && _aghq_value(hess) < 0 &&
     isfinite(_aghq_value(b))) || return penalty
    function logf(x)
        ll = -convert(T, 0.5) * log(convert(T, 2π)) - log(σ) -
             convert(T, 0.5) * (x * invσ)^2
        for i in idx
            η = η0[i] + x
            ll += y[i] * η - exp(η) - lf[i]
        end
        return ll
    end
    r = _aghq_1d_logint(logf, b, hess; k = n)
    return isfinite(_aghq_value(r)) ? r : penalty
end
