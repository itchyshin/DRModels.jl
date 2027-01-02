# locscale_marginal.jl — Laplace marginal for the non-Gaussian location–scale
# model (#202). Groundwork only: not wired into `drm()`.
#
# Given fixed-effect parts η0 = Xβ and ψ0 = Zγ, a grouping, and the prior
# precision P = kron(Q, Λ⁻¹), the marginal integrates out the q=2 latent a:
#
#   p(y) = ∫ [∏ᵢ p(yᵢ | a)] N(a; 0, P⁻¹) da.
#
# The Laplace approximation expands the joint jn(a) = −Σ log p(yᵢ|a) + ½ aᵀPa at
# its mode â (the inner solve). With H = ∇²jn(â) the marginal NLL is
#
#   −log p(y) ≈ jn(â) + ½ logdet H − ½ logdet P,
#
# (the 2π factors of the prior and the Laplace integral cancel). This mirrors the
# verified q=4 PLSM marginal, reduced to q=2 with a non-Gaussian data term.
# `test/test_locscale_marginal.jl` checks it against a 2-D Gauss–Hermite integral
# (Laplace → exact as obs-per-group grows).

using LinearAlgebra: logdet, cholesky, Symmetric, issuccess, issymmetric
using SparseArrays: SparseMatrixCSC, nonzeros, sparse

_ls_finite_real(x) = x isa Real && isfinite(x)
_ls_finite_matrix(A) = all(_ls_finite_real, A)
_ls_finite_matrix(A::SparseMatrixCSC) = all(_ls_finite_real, nonzeros(A))

# Both the objective and its gradient require a valid Gaussian prior.
function _ls_prior_logdet(P)
    _ls_finite_matrix(P) || return nothing
    if !issymmetric(P) && !isapprox(P, transpose(P); rtol = 32eps(Float64), atol = 0)
        return nothing
    end
    chP = cholesky(Symmetric(P); check = false)
    issuccess(chP) || return nothing
    value = logdet(chP)
    return isfinite(value) ? value : nothing
end

# The scalar kernel and both Laplace entry points share the same response
# convention. In particular BetaBinomial uses (successes, trials), not failures.
function _ls_check_response(kind, y)
    if (kind isa Val{:gaussian_mean} || kind isa Val{:gaussian} ||
        kind isa Val{:normal} || kind isa Val{:gauss}) &&
       applicable(_ls_hess, kind, 0.0, 0.0, 0.0)
        _ls_finite_real(y) ||
            throw(DomainError(y, "Gaussian responses must be finite real numbers"))
    # The public frontends require integer counts. The kernels also evaluate a
    # non-integer value (through `loggamma`), and internal callers use that.
    elseif kind isa Val{:nb2}
        _ls_finite_real(y) && y >= 0 ||
            throw(DomainError(y, "NB2 responses must be finite and non-negative"))
    elseif kind isa Val{:poisson}
        _ls_finite_real(y) && y >= 0 ||
            throw(DomainError(y, "Poisson responses must be finite and non-negative"))
    elseif kind isa Val{:gamma}
        _ls_finite_real(y) && y > 0 ||
            throw(DomainError(y, "Gamma responses must be finite and strictly positive"))
    elseif kind isa Val{:lognormal}
        _ls_finite_real(y) && y > 0 ||
            throw(DomainError(y, "LogNormal responses must be finite and strictly positive"))
    elseif kind isa Val{:beta}
        _ls_finite_real(y) && 0 < y < 1 ||
            throw(DomainError(y, "Beta responses must be strictly between zero and one"))
    elseif kind isa Val{:betabinomial}
        y isa Tuple && length(y) == 2 ||
            throw(ArgumentError("BetaBinomial responses must be (successes, trials) tuples"))
        s, n = y
        _ls_finite_real(s) && _ls_finite_real(n) && isinteger(s) && isinteger(n) &&
            0 <= s <= n ||
            throw(DomainError(y, "BetaBinomial requires integer 0 ≤ successes ≤ trials"))
    else
        throw(ArgumentError("unsupported location–scale family kind: $kind"))
    end
    return nothing
end

# Check all dimensions and indices used by the inner solver and the gradient's
# @inbounds loops. Unobserved groups are allowed: structured precisions can
# contain additional latent nodes.
function _ls_check_layout(kind, y, gidx, G, Zη, Zψ, a0, tol)
    G isa Integer && !(G isa Bool) && 0 < G <= typemax(Int) ÷ 2 ||
        throw(ArgumentError("location–scale G must be a positive representable group count"))
    isfinite(tol) && tol > 0 ||
        throw(ArgumentError("location–scale tolerance must be finite and positive"))
    y isa AbstractVector && !isempty(y) ||
        throw(ArgumentError("location–scale responses must be a non-empty vector"))
    n = length(y)
    gidx isa AbstractVector && length(gidx) == n ||
        throw(DimensionMismatch("location–scale group indices must have one entry per response"))
    Zη isa AbstractMatrix && Zψ isa AbstractMatrix &&
        size(Zη) == (n, 2) && size(Zψ) == (n, 2) ||
        throw(DimensionMismatch("location–scale loading matrices must both be n × 2"))
    Base.require_one_based_indexing(y, gidx, Zη, Zψ)
    if a0 !== nothing
        a0 isa AbstractVector && length(a0) == 2G ||
            throw(DimensionMismatch("location–scale initial mode must have length 2G"))
        Base.require_one_based_indexing(a0)
    end
    all(g -> g isa Integer && !(g isa Bool) && 1 <= g <= G, gidx) ||
        throw(ArgumentError("location–scale group indices must be integers in 1:G"))
    for yi in y
        _ls_check_response(kind, yi)
    end
    return nothing
end

"""
    _ls_marginal_nll(kind, y, η0, ψ0, gidx, G, P; a0=nothing, tol=1e-9)

Laplace-approximate marginal negative log-likelihood for the q=2 location–scale
model. Returns `(nll, â, ok)`: the marginal NLL, the inner mode, and a success
flag (the inner Newton solve can fail at extreme parameters). `tol` is the inner
mode's stationarity bound (`_ls_inner_mode`); `relaxed` opts in to its
representability-floor certificate (stiff-prior profile solves).
"""
function _ls_marginal_nll(kind, y, η0, ψ0, gidx, G, P,
                          Zη = _ls_canonical_Zeta(length(y)),
                          Zψ = _ls_canonical_Zpsi(length(y)); a0 = nothing,
                          tol::Real = 1e-9, relaxed::Bool = false)
    _ls_check_layout(kind, y, gidx, G, Zη, Zψ, a0, tol)
    # `X * β` with a one-column design and a scalar β is an n × 1 matrix.
    all(v -> v isa AbstractVecOrMat && size(v, 1) == length(y) && size(v, 2) == 1, (η0, ψ0)) ||
        throw(DimensionMismatch("location–scale predictors must have one entry per response"))
    P isa AbstractMatrix && size(P) == (2G, 2G) ||
        throw(DimensionMismatch("location–scale prior precision must be 2G × 2G"))
    Base.require_one_based_indexing(η0, ψ0, P)
    # Invalid numerical trial points are infeasible, not input-shape errors.
    # Check the prior before the inner solve: the likelihood can otherwise mask
    # an indefinite prior, and Symmetric(P) alone silently discards one triangle.
    if !(all(_ls_finite_real, η0) && all(_ls_finite_real, ψ0) &&
         _ls_finite_matrix(Zη) && _ls_finite_matrix(Zψ) &&
         (a0 === nothing || all(_ls_finite_real, a0)))
        return Inf, zeros(2G), false
    end
    # Profiling toward a covariance boundary can make the prior numerically
    # singular. Keep the established infeasibility sentinel in that case.
    logdetP = _ls_prior_logdet(P)
    logdetP === nothing && return Inf, zeros(2G), false
    a, ch, ok = _ls_inner_mode(kind, y, η0, ψ0, gidx, G, P, Zη, Zψ; a0 = a0, tol = tol,
                               relaxed = relaxed)
    ok && all(isfinite, a) || return Inf, a, false
    jn = _ls_joint(kind, y, η0, ψ0, gidx, a, P, Zη, Zψ)
    logdetH = logdet(ch)
    nll = jn + 0.5 * logdetH - 0.5 * logdetP
    isfinite(nll) || return Inf, a, false
    return nll, a, true
end
