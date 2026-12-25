# sparse_aug_plsm.jl — SPARSE AUGMENTED-STATE Laplace-EM for the q=4 PLSM.
#
# Why: the dense routes failed on BOTH speed (400-dim ForwardDiff Hessian /
# repeated dense E-steps) and stability (dense inv(Σ_phy) of an ultrametric
# tree covariance is ill-conditioned → NaN). The augmented-state sparse
# precision Q_topology (Hadfield–Nakagawa, O(p) nnz, well-conditioned) fixes
# both: never forms dense Σ_phy⁻¹, and sparse Cholesky is O(p).
#
# Latent: node-major over the 2p-1 augmented nodes × 4 axes (mu1,mu2,
# log σ1, log σ2). u[(t-1)*4 + a] = axis a at augmented node t.
# Prior precision: P = kron(Q_topology, Λ_phy⁻¹)  [node outer, axis inner],
#   sparse, O(p) nnz. Data (bivariate, nonlinear scale) attaches only at the
#   p LEAF nodes. H_uu = P + blockdiag(4×4 data Hessian at each leaf node).
#
# Run the p=8 checkpoint:
#   cd /Users/z3437171/Dropbox/Github Local/drm-julia-poc/julia/drm_q4
#   /Users/z3437171/.juliaup/bin/julia --project=.. sparse_aug_plsm.jl

using LinearAlgebra, SparseArrays, ForwardDiff, Statistics, Printf
include(joinpath(@__DIR__, "sparse_phy.jl"))
include(joinpath(@__DIR__, "takahashi_selinv.jl"))

const RHO_GUARD = 0.99999999

# --- per-leaf bivariate-Gaussian data NLL as a function of the 4-vector u ----
# η_* carry the fixed-effect part (Xβ); u shifts mean (axes 1,2) and log-σ
# (axes 3,4). ρ has no random effect (rho12 ~ 1).
# Per-cell observed flags o1, o2 (Bool) support missing responses (issue #19): both
# observed ⇒ the bivariate term; exactly one observed ⇒ that response's univariate
# Gaussian marginal (the correct observed-data likelihood — drop the missing dim, ρ
# and the other σ leave the term); neither ⇒ 0 (the tip still couples through the
# tree prior, which is y-independent). The flags are CONSTANTS w.r.t. u, so leaf_grad
# / leaf_hess (and the exact gradient's ForwardDiff of leaf_hess) auto-propagate the
# mask. Defaulting o1=o2=true reproduces the original term BIT-FOR-BIT (all-observed
# reduction). The missing response value is NEVER touched in its dropped branch, so a
# NaN placeholder there is safe.
function leaf_nll(u, y1, y2, η1, η2, ηs1, ηs2, ηr, o1::Bool = true, o2::Bool = true)
    if o1 & o2
        mu1 = η1 + u[1]; mu2 = η2 + u[2]
        s1 = exp(ηs1 + u[3]); s2 = exp(ηs2 + u[4])
        ρ = RHO_GUARD * tanh(ηr)
        e1 = y1 - mu1; e2 = y2 - mu2
        omr2 = 1 - ρ^2
        quad = (e1^2 / s1^2 - 2ρ * e1 * e2 / (s1 * s2) + e2^2 / s2^2) / omr2
        return 0.5 * (log(s1^2 * s2^2 * omr2) + quad) + log(2π)
    elseif o1
        ls1 = ηs1 + u[3]; e1 = y1 - (η1 + u[1])      # univariate N(mu1, σ1²) marginal
        return 0.5 * (2 * ls1 + e1^2 / exp(2 * ls1)) + 0.5 * log(2π)
    elseif o2
        ls2 = ηs2 + u[4]; e2 = y2 - (η2 + u[2])      # univariate N(mu2, σ2²) marginal
        return 0.5 * (2 * ls2 + e2^2 / exp(2 * ls2)) + 0.5 * log(2π)
    else
        return zero(eltype(u))                        # neither observed
    end
end
leaf_grad(u, a...) = ForwardDiff.gradient(z -> leaf_nll(z, a...), u)
leaf_hess(u, a...) = ForwardDiff.hessian(z -> leaf_nll(z, a...), u)

# --- shared trust-radius cap for the conditional beta Newton steps ----------
# `cond_newton_beta` (reml_q4.jl) and `mstep_beta` (sparse_em_fit.jl) both take
# a Newton step on the profiled fixed effects from an exact ForwardDiff
# Hessian, with a ridge ladder for indefiniteness and backtracking for
# descent — but neither capped the RAW step's size, so on a near-collinear
# design (e.g. x2 = x1 + 1e-8·noise, cond(H) up to 5.6e16) the first trial
# point could land at ‖step‖∞ ~ 1e5, evaluating the objective somewhere wild
# before backtracking ever ran. `_estep_robust` (this file) already guards
# its own Newton step this way with `trust = 5.0`; reuse that value here so
# all three Newton loops share one evidenced radius.
const BETA_NEWTON_TRUST = 5.0

# Shared argument checks. Inspect stored sparse values only: implicit zeros are finite.
_q4_values(A::SparseMatrixCSC) = nonzeros(A)
_q4_values(A) = A

function _q4_square(A, name)
    A isa AbstractMatrix && size(A, 1) > 0 && size(A, 1) == size(A, 2) ||
        throw(ArgumentError("$name must be a nonempty square matrix"))
    return size(A, 1)
end

function _q4_finite(A, name)
    all(x -> x isa Real && isfinite(x), _q4_values(A)) ||
        throw(ArgumentError("$name must contain only finite real values"))
    return nothing
end

function _q4_positive(x, name)
    x isa Real && isfinite(x) && x > 0 ||
        throw(ArgumentError("$name must be finite and strictly positive"))
    return nothing
end

function _q4_iterations(x, name)
    x isa Integer && !(x isa Bool) && x >= 1 ||
        throw(ArgumentError("$name must be an integer >= 1"))
    return nothing
end

function _q4_vector(x, n, name)
    x isa AbstractVector && length(x) == n ||
        throw(ArgumentError("$name must be a vector of length $n"))
    Base.require_one_based_indexing(x)
    _q4_finite(x, name)
    return nothing
end

function _q4_designs(n, X1, X2, Xs1, Xs2, Xr)
    for (name, X) in ((:X1, X1), (:X2, X2), (:Xs1, Xs1), (:Xs2, Xs2), (:Xr, Xr))
        X isa AbstractMatrix && size(X, 1) == n ||
            throw(ArgumentError("$name must be a design matrix with $n rows"))
        _q4_finite(X, name)
    end
    return nothing
end

"""
    cap_newton_step(step, trust = BETA_NEWTON_TRUST) -> scaled_step

Scale the whole `step` vector so `‖step‖∞ ≤ trust`, preserving its direction.
Applied BEFORE backtracking so the very first trial point is never wild,
regardless of how ill-conditioned the Hessian is. A well-conditioned step
that is already inside the trust radius is returned unchanged (bit-for-bit).
"""
function cap_newton_step(step::AbstractVector, trust::Real = BETA_NEWTON_TRUST)
    _q4_positive(trust, :trust)
    isempty(step) && throw(ArgumentError("step must be nonempty"))
    _q4_finite(step, :step)
    m = maximum(abs, step)
    return (m > trust) ? step .* (trust / m) : step
end

# --- problem container -------------------------------------------------------
"""
    AugProblem

Data container for the bivariate q=4 phylogenetic location-scale engine on an
augmented tree (leaves plus internal nodes, root conditioned out). Fields:
`phy` (the [`AugmentedPhy`](@ref)), `n_total` (augmented nodes), `p` (leaves),
`leaf_node` (data row → node index; more than one row per leaf is allowed),
responses `y1`, `y2`, designs `X1`, `X2` (means), `Xs1`, `Xs2` (log scales),
`Xr` (correlation), and the per-row observed-response masks `obs1`, `obs2`.
The 11-argument constructor without masks treats every response as observed.
Usually built by [`make_problem`](@ref) or `make_problem_from_Q`, not by hand.
"""
struct AugProblem
    phy::AugmentedPhy{Float64}
    n_total::Int                 # 2p-1
    p::Int                       # leaves
    leaf_node::Vector{Int}       # data row i -> augmented node index
    y1::Vector{Float64}; y2::Vector{Float64}
    X1::Matrix{Float64}; X2::Matrix{Float64}     # mu1, mu2 design (n×k)
    Xs1::Matrix{Float64}; Xs2::Matrix{Float64}; Xr::Matrix{Float64}
    obs1::Vector{Bool}; obs2::Vector{Bool}       # #19: per-row observed-response masks
end

# Backward-compatible constructor: no masks ⇒ all responses observed (the original
# all-leaf bivariate behaviour, bit-for-bit). Keeps every existing make_problem /
# AugProblem(...) caller working unchanged.
AugProblem(phy, n_total, p, leaf_node, y1, y2, X1, X2, Xs1, Xs2, Xr) =
    AugProblem(phy, n_total, p, leaf_node, y1, y2, X1, X2, Xs1, Xs2, Xr,
               trues(length(y1)), trues(length(y2)))

# Build the sparse prior precision P = kron(Q_topology, Λ⁻¹) (node-major), with a
# STRUCTURALLY FULL axis block.
#
# #577, and the REML half of it, #575. The obvious spelling,
# `kron(Q, sparse(Λinv))`, routes through `sparse`, which DROPS EXACT ZEROS. At an
# exactly diagonal Λ — including the engines' own default warm start `Λ0 = 0.3I` —
# that leaves the cross-axis entries of `H_uu` structurally ABSENT at non-leaf
# nodes, which carry no data block to supply them. The CHOLMOD pattern, and with
# it the Takahashi selected inverse, is then missing entries the logdet-H traces
# genuinely need: structurally absent, not zero in H⁻¹. Every exact-gradient path
# that feeds P into `takahashi_selinv` is silently wrong in those components.
#
# Measured on biv-q4-phylo-reml at Λ = 0.3I: two lc gradient components off by
# 0.751 and 12.1 on the ML path (`marginal_and_exact_grad`), and by 0.037 and
# 13.70 on the REML path; both collapse to the central-difference reference's own
# ~3e-5 noise floor the moment the block is stored in full.
#
# Storing every entry is numerically free — the matrix is identical, only its
# stored pattern changes — and it closes the whole class at the root instead of
# one call site at a time.
#
# #579 had applied the same fix locally on the REML path (`_reml_prior_precision`
# in reml_q4.jl). Once this root fix landed the helper was proven redundant —
# bit-identical pattern and values from both builders on the q4 fixture, nnz
# 1376 at a diagonal and at a fitted Λ — and collapsed (#563 follow-up); the
# REML path now calls this function directly.
"""
    prior_precision(Q, Λinv) -> SparseMatrixCSC

Sparse prior precision `kron(Q, Λinv)` of the stacked latent effects, with the
`q × q` axis block stored in full so that exact zeros (for example a diagonal
`Λinv`) do not drop entries that the selected-inverse traces need. `Q` is the
conditioned tree-topology precision and `Λinv` the inverse among-axis covariance.
"""
function prior_precision(Q::SparseMatrixCSC, Λinv::AbstractMatrix)
    _q4_square(Q, :Q)
    q = _q4_square(Λinv, :Λinv)
    _q4_finite(Q, :Q)
    _q4_finite(Λinv, :Λinv)
    rows = [a for _ in 1:q for a in 1:q]
    cols = [b for b in 1:q for _ in 1:q]
    vals = [Λinv[a, b] for b in 1:q for a in 1:q]
    return kron(Q, sparse(rows, cols, vals, q, q))
end

# AugProblem contains mutable arrays and can also be constructed directly. Check
# row and node invariants before any of the @inbounds leaf loops.
function _q4_problem(prob::AugProblem)
    N = prob.n_total
    N > 0 || throw(ArgumentError("prob.n_total must be positive"))
    1 <= prob.p <= N || throw(ArgumentError("prob.p must be in 1:prob.n_total"))
    n = length(prob.y1)
    n > 0 || throw(ArgumentError("y1 must be nonempty"))
    length(prob.y2) == n || throw(ArgumentError("y2 must have the same length as y1"))
    length(prob.obs1) == n && length(prob.obs2) == n ||
        throw(ArgumentError("obs1 and obs2 must have the same length as y1"))
    length(prob.leaf_node) == n || throw(ArgumentError("leaf_node must have one entry per response row"))
    for i in 1:n
        1 <= prob.leaf_node[i] <= N || throw(ArgumentError("leaf_node[$i] must be in 1:$N"))
        (!prob.obs1[i] || isfinite(prob.y1[i])) || throw(ArgumentError("observed y1[$i] must be finite"))
        (!prob.obs2[i] || isfinite(prob.y2[i])) || throw(ArgumentError("observed y2[$i] must be finite"))
    end
    _q4_designs(n, prob.X1, prob.X2, prob.Xs1, prob.Xs2, prob.Xr)
    return nothing
end

function _q4_beta(prob::AugProblem, β)
    for (key, X) in ((:mu1, prob.X1), (:mu2, prob.X2), (:s1, prob.Xs1),
                     (:s2, prob.Xs2), (:rho, prob.Xr))
        hasproperty(β, key) || throw(ArgumentError("β must provide a $key coefficient vector"))
        b = getproperty(β, key)
        b isa AbstractVector && length(b) == size(X, 2) ||
            throw(ArgumentError("β.$key must be a vector of length $(size(X, 2))"))
        _q4_finite(b, "β.$key")
    end
    return nothing
end

function _q4_precision(P::SparseMatrixCSC, n, name)
    n > 0 && size(P) == (n, n) || throw(ArgumentError("$name must be a nonempty $n × $n matrix"))
    _q4_finite(P, name)
    return nothing
end

function _q4_joint_inputs(prob::AugProblem, P::SparseMatrixCSC, u)
    nu = 4 * prob.n_total
    _q4_precision(P, nu, :P)
    _q4_vector(u, nu, :u)
    return nothing
end

# η's from β (Float64) for the p leaves.
function leaf_etas(prob::AugProblem, β)
    _q4_problem(prob)
    _q4_beta(prob, β)
    (prob.X1 * β.mu1, prob.X2 * β.mu2, prob.Xs1 * β.s1, prob.Xs2 * β.s2, prob.Xr * β.rho)
end

# Assemble H_uu = P + blockdiag(leaf 4×4 data Hessians) at a given u (sparse).
"""
    build_Huu(prob, P, u, β) -> SparseMatrixCSC

Joint Hessian of the negative log-density in the latent effects `u`: the prior
precision `P` plus the 4×4 leaf data Hessian added at each data row's node.
`β` is the named coefficient tuple (`mu1`, `mu2`, `s1`, `s2`, `rho`).
"""
function build_Huu(prob::AugProblem, P::SparseMatrixCSC, u::Vector{Float64}, β)
    _q4_joint_inputs(prob, P, u)
    η1, η2, ηs1, ηs2, ηr = leaf_etas(prob, β)
    H = copy(P)
    @inbounds for i in eachindex(prob.leaf_node)   # over DATA ROWS (≥1 per leaf)
        t = prob.leaf_node[i]; base = 4(t - 1)
        ublk = (u[base+1], u[base+2], u[base+3], u[base+4])
        Hb = leaf_hess([ublk...], prob.y1[i], prob.y2[i], η1[i], η2[i], ηs1[i], ηs2[i], ηr[i],
                       prob.obs1[i], prob.obs2[i])
        for a in 1:4, b in 1:4
            H[base+a, base+b] += Hb[a, b]
        end
    end
    return H
end

# Zero-allocation prior-coupling gradient term: g .= P*u via an in-place sparse
# matvec (no temporary). This is the pure-Julia arithmetic the inner Newton loop
# repeats every iteration; the engine-quality gate (#15) asserts it allocates
# nothing and stays flat across p (the CHOLMOD factor/solve is excluded from that
# gate as out-of-Julia-control). `g` must be a length-4·n_total preallocated buffer.
"""
    aug_prior_grad!(g, P, u) -> g

Overwrite the preallocated buffer `g` (length `4 * n_total`) with the prior part
of the joint gradient, `P * u`, using an in-place sparse matrix-vector product
that allocates nothing. [`joint_grad`](@ref) adds the leaf data gradients to it.
"""
@inline function aug_prior_grad!(g::Vector{Float64}, P::SparseMatrixCSC, u::Vector{Float64})
    mul!(g, P, u)
    return g
end

# Gradient of the joint nll wrt u at u: P*u + leaf data gradients (at leaves).
"""
    joint_grad(prob, P, u, β) -> Vector{Float64}

Gradient of the joint negative log-density with respect to the latent effects
`u`: `P * u` plus the leaf data gradients, matching [`joint_nll`](@ref).
"""
function joint_grad(prob::AugProblem, P::SparseMatrixCSC, u::Vector{Float64}, β)
    _q4_joint_inputs(prob, P, u)
    η1, η2, ηs1, ηs2, ηr = leaf_etas(prob, β)
    g = similar(u)
    aug_prior_grad!(g, P, u)                        # g .= P*u (zero-alloc matvec)
    @inbounds for i in eachindex(prob.leaf_node)   # over DATA ROWS (≥1 per leaf)
        t = prob.leaf_node[i]; base = 4(t - 1)
        ublk = [u[base+1], u[base+2], u[base+3], u[base+4]]
        gb = leaf_grad(ublk, prob.y1[i], prob.y2[i], η1[i], η2[i], ηs1[i], ηs2[i], ηr[i],
                       prob.obs1[i], prob.obs2[i])
        for a in 1:4
            g[base+a] += gb[a]
        end
    end
    return g
end

# joint nll value at u (data at leaves + 0.5 u'Pu).
"""
    joint_nll(prob, P, u, β) -> Float64

Joint negative log-density at latent effects `u`: `0.5 * u' * P * u` plus the
leaf data negative log-likelihood. This is the objective the inner mode-finder
minimises over `u`.
"""
function joint_nll(prob::AugProblem, P::SparseMatrixCSC, u::Vector{Float64}, β)
    _q4_joint_inputs(prob, P, u)
    η1, η2, ηs1, ηs2, ηr = leaf_etas(prob, β)
    val = 0.5 * dot(u, P * u)
    @inbounds for i in eachindex(prob.leaf_node)   # over DATA ROWS (≥1 per leaf)
        t = prob.leaf_node[i]; base = 4(t - 1)
        val += leaf_nll((u[base+1], u[base+2], u[base+3], u[base+4]),
                        prob.y1[i], prob.y2[i], η1[i], η2[i], ηs1[i], ηs2[i], ηr[i],
                        prob.obs1[i], prob.obs2[i])
    end
    return val
end

# --- WHITENED prior (#857 site q4; the q=4 half of #862) ----------------------
# Near-singular Λ (latent-axis correlation → ±1) makes P = kron(Q, Λ⁻¹) huge in
# one direction, and every quantity built from it (H_uu, logdet H − logdet P)
# loses its digits to cancellation: MEASURED on the test_q4_objective_diagnostic
# fixture, the marginal is 1.2e-6 relatively wrong at l22 = −12 and returns
# +4194 for a true −31.8 at l22 = −20. The whitened coordinates v = (I ⊗ L⁻¹)u,
# Λ = LLᵀ, remove Λ⁻¹ entirely:
#   ½ uᵀPu      = ½ vᵀ(Q ⊗ I)v                    (θ-free prior quadratic)
#   H̃           = (I ⊗ Lᵀ) H_uu (I ⊗ L) = Q ⊗ I + blockdiag(Lᵀ D_t L)
#   logdet H_uu = logdet H̃ − 2N Σ log Lᵢᵢ,   logdet P = 4 logdet Q − 2N Σ log Lᵢᵢ
# so the Σ log Lᵢᵢ terms cancel in the Laplace marginal. Newton is affine
# invariant, so the mode (û = (I ⊗ L)v̂) is the same point; only rounding moves.
# `Pw = prior_precision(Q, I)` keeps the structurally full axis block (#577), so
# H̃ has EXACTLY H_uu's sparsity pattern (the CholPatternCache reuse holds).
function _q4_lower_factor(L)
    L isa AbstractMatrix && size(L) == (4, 4) || throw(ArgumentError("L must be a 4 × 4 matrix"))
    _q4_finite(L, :L)
    istril(L) || throw(ArgumentError("L must be lower triangular"))
    all(i -> L[i, i] > 0, 1:4) || throw(ArgumentError("L must have a strictly positive diagonal"))
    return nothing
end

struct WhitenedPrior
    Pw::SparseMatrixCSC{Float64,Int}   # Q ⊗ I, full axis blocks (θ-free)
    L::Matrix{Float64}                 # lower Cholesky factor of Λ (4×4)
    Q::SparseMatrixCSC{Float64,Int}    # Q_cond (for the retained logdet-P ridge)

    function WhitenedPrior(Pw::SparseMatrixCSC{Float64,Int}, L::Matrix{Float64},
                           Q::SparseMatrixCSC{Float64,Int})
        N = _q4_square(Q, :Q)
        _q4_finite(Q, :Q)
        _q4_precision(Pw, 4 * N, :Pw)
        _q4_lower_factor(L)
        return new(Pw, L, Q)
    end
end

# Retain the converting constructor supplied by Julia for the original struct.
WhitenedPrior(Pw, L, Q) = WhitenedPrior(convert(SparseMatrixCSC{Float64,Int}, Pw),
                                         convert(Matrix{Float64}, L),
                                         convert(SparseMatrixCSC{Float64,Int}, Q))

function _q4_joint_inputs(prob::AugProblem, W::WhitenedPrior, v)
    N = prob.n_total
    _q4_precision(W.Q, N, :Q)
    _q4_precision(W.Pw, 4 * N, :Pw)
    _q4_lower_factor(W.L)
    _q4_vector(v, 4 * N, :v)
    return nothing
end

"""
    whitened_prior(Q_cond, L) -> WhitenedPrior

The q=4 prior in whitened coordinates, from `Q_cond` and the lower Cholesky
factor `L` of Λ (e.g. `lc_to_chol(lc, 4).L`). Λ⁻¹ is never formed.
"""
whitened_prior(Q::SparseMatrixCSC, L::AbstractMatrix) =
    WhitenedPrior(prior_precision(Q, Matrix{Float64}(I, 4, 4)), Matrix{Float64}(L),
                  SparseMatrixCSC{Float64,Int}(Q))

# u-block of node `base` from the whitened v: u_t = L v_t (L lower triangular).
@inline function _wu(L::AbstractMatrix, v::AbstractVector, base::Int)
    v1 = v[base+1]; v2 = v[base+2]; v3 = v[base+3]; v4 = v[base+4]
    return (L[1,1]*v1,
            L[2,1]*v1 + L[2,2]*v2,
            L[3,1]*v1 + L[3,2]*v2 + L[3,3]*v3,
            L[4,1]*v1 + L[4,2]*v2 + L[4,3]*v3 + L[4,4]*v4)
end

"Map whitened `v` to `u = (I ⊗ L) v` (node-major, 4 axes)."
function whitened_to_u(W::WhitenedPrior, v::AbstractVector)
    _q4_lower_factor(W.L)
    _q4_vector(v, 4 * size(W.Q, 1), :v)
    u = similar(v, Float64)
    @inbounds for base in 0:4:(length(v) - 4)
        ub = _wu(W.L, v, base)
        u[base+1] = ub[1]; u[base+2] = ub[2]; u[base+3] = ub[3]; u[base+4] = ub[4]
    end
    return u
end

"Map `u` to whitened `v = (I ⊗ L⁻¹) u` by 4×4 forward substitution per node."
function u_to_whitened(W::WhitenedPrior, u::AbstractVector)
    _q4_lower_factor(W.L)
    _q4_vector(u, 4 * size(W.Q, 1), :u)
    L = W.L; v = similar(u, Float64)
    @inbounds for base in 0:4:(length(u) - 4)
        v1 = u[base+1] / L[1,1]
        v2 = (u[base+2] - L[2,1]*v1) / L[2,2]
        v3 = (u[base+3] - L[3,1]*v1 - L[3,2]*v2) / L[3,3]
        v4 = (u[base+4] - L[4,1]*v1 - L[4,2]*v2 - L[4,3]*v3) / L[4,4]
        v[base+1] = v1; v[base+2] = v2; v[base+3] = v3; v[base+4] = v4
    end
    return v
end

# H̃ = Pw + blockdiag(Lᵀ Hb L) at a given v.
function build_Huu(prob::AugProblem, W::WhitenedPrior, v::Vector{Float64}, β)
    _q4_joint_inputs(prob, W, v)
    η1, η2, ηs1, ηs2, ηr = leaf_etas(prob, β)
    H = copy(W.Pw); L = W.L
    @inbounds for i in eachindex(prob.leaf_node)
        t = prob.leaf_node[i]; base = 4(t - 1)
        Hb = leaf_hess(collect(_wu(L, v, base)), prob.y1[i], prob.y2[i],
                       η1[i], η2[i], ηs1[i], ηs2[i], ηr[i], prob.obs1[i], prob.obs2[i])
        Bb = L' * Hb * L
        for a in 1:4, b in 1:4
            H[base+a, base+b] += Bb[a, b]
        end
    end
    return H
end

# ∇_v J̃ = Pw v + Σ Lᵀ leaf_grad(L v_t).
function joint_grad(prob::AugProblem, W::WhitenedPrior, v::Vector{Float64}, β)
    _q4_joint_inputs(prob, W, v)
    η1, η2, ηs1, ηs2, ηr = leaf_etas(prob, β)
    g = similar(v); L = W.L
    aug_prior_grad!(g, W.Pw, v)
    @inbounds for i in eachindex(prob.leaf_node)
        t = prob.leaf_node[i]; base = 4(t - 1)
        gb = leaf_grad(collect(_wu(L, v, base)), prob.y1[i], prob.y2[i],
                       η1[i], η2[i], ηs1[i], ηs2[i], ηr[i], prob.obs1[i], prob.obs2[i])
        for a in 1:4
            acc = 0.0
            for c in a:4; acc += L[c, a] * gb[c]; end
            g[base+a] += acc
        end
    end
    return g
end

# J̃(v) = ½ vᵀ(Q ⊗ I)v + Σ leaf_nll(L v_t).
function joint_nll(prob::AugProblem, W::WhitenedPrior, v::Vector{Float64}, β)
    _q4_joint_inputs(prob, W, v)
    η1, η2, ηs1, ηs2, ηr = leaf_etas(prob, β)
    val = 0.5 * dot(v, W.Pw * v)
    @inbounds for i in eachindex(prob.leaf_node)
        t = prob.leaf_node[i]; base = 4(t - 1)
        val += leaf_nll(_wu(W.L, v, base), prob.y1[i], prob.y2[i],
                        η1[i], η2[i], ηs1[i], ηs2[i], ηr[i], prob.obs1[i], prob.obs2[i])
    end
    return val
end

# --- S5 change (b): opt-in cholesky! symbolic reuse ---------------------------
# Observational-only counters (never affect a result) read by the leaf-S5 G5.4
# gate (bench/profile_q4_sections.jl --gate fallback) and by
# test/test_q4_perf_identities.jl. `CHOL_FACTORIZATIONS` counts every
# factorisation sparse_pd_chol performs (reuse or fresh); `CHOL_REUSE_FALLBACKS`
# counts times the cholesky!-reuse path threw and a fresh cholesky was taken
# instead (a dropped structural zero would show up here as a nonzero count).
const CHOL_FACTORIZATIONS = Ref(0)
const CHOL_REUSE_FALLBACKS = Ref(0)
reset_chol_diagnostics!() = (CHOL_FACTORIZATIONS[] = 0; CHOL_REUSE_FALLBACKS[] = 0; nothing)

"""
    CholPatternCache()

Pattern carrier + factor cache for `sparse_pd_chol`'s opt-in cholesky!-reuse
path (S5 change (b)). One instance per FIT (created once by `fit_q4_sparse_tmb`
and threaded through every `marginal_and_exact_grad`/`estep_mode` call of that
fit): the sparsity pattern of `H_uu` is fixed for a given `(prob, Q_cond)` (see
`prior_precision`'s "structurally full axis block" — the pattern never depends
on Λ's or u's actual VALUES), so the CHOLMOD symbolic analysis is done ONCE on
first use and every later call is a numeric-only `cholesky!` refactorisation,
PROVIDED every ridge addition into the cached pattern is pattern-preserving
(via [`_add_diag`](@ref), never a generic sparse `+` — see
[`_assert_chol_pattern_matches`](@ref)'s note on the S5e fix). Mirrors the
repo's own `chol_ref` idiom (gaussian_structured.jl's `eval_all`,
gaussian_sparse_lss.jl's `eval_core`): if the in-place update ever rejects the
pattern, `sparse_pd_chol` falls back to a fresh `cholesky` (still tree-sparse
O(p)) — correctness never depends on the reuse succeeding, only speed does.

`pattern_colptr`/`pattern_rowval` (S5d item 2) record the FIRST `Hr`'s
pattern and back [`_assert_chol_pattern_matches`](@ref)'s reuse-time check.
(S5b's original design also carried an `hzero = 0.0 .* Hr` field meant as a
belt-and-suspenders pattern reference; removed in S5e — see
`_assert_chol_pattern_matches`'s docstring for why it was actively harmful,
not just redundant.)
"""
mutable struct CholPatternCache
    factor::Any   # ::SparseArrays.CHOLMOD.Factor{Float64} once initialised
    pattern_colptr::Any   # ::Vector{Int} the FIRST Hr's colptr, recorded at cache creation
    pattern_rowval::Any   # ::Vector{Int} the FIRST Hr's rowval, recorded at cache creation
end
CholPatternCache() = CholPatternCache(nothing, nothing, nothing)

"""
    CholPatternMismatch(msg)

Thrown by [`_assert_chol_pattern_matches`](@ref) when a candidate matrix's
sparsity pattern no longer matches the pattern a `CholPatternCache`'s factor
was built for (S9 audit, Q2: `cholesky!` does NOT throw on a pattern change —
it silently reuses the stale symbolic factorisation — so this assertion is
the only thing standing between a pattern change and a silently wrong
answer). `_chol_factorize`'s existing `catch` converts this into a fresh
`cholesky(Symmetric(...))` and counts it in `CHOL_REUSE_FALLBACKS`; the type
exists so that fallback is a PROVABLE consequence of a caught, named
condition (see `test/test_q4_perf_identities.jl`'s G5d.4), not an
unconditional catch-all guess.
"""
struct CholPatternMismatch <: Exception
    msg::String
end
Base.showerror(io::IO, e::CholPatternMismatch) = print(io, "CholPatternMismatch: ", e.msg)

"""
Assert `Hf`'s sparsity pattern (colptr, rowval -- nnz follows from `colptr`)
is IDENTICAL to the pattern recorded in `chol_ref` at first use
(`pattern_colptr`/`pattern_rowval`, set once in `_chol_factorize`'s
cache-creation branch). Throws `CholPatternMismatch` on any mismatch; called
on every `cholesky!`-reuse attempt in `_chol_factorize`, BEFORE `cholesky!`
itself, because `cholesky!` does not throw on a pattern change (S9 audit,
Q2).

S5e fix (Noether audit, 2026-09-20): `Hf` used to be built as `Hr +
chol_ref.hzero` (`hzero = 0.0 .* Hr`, a "pattern carrier" S5b intended as a
belt-and-suspenders reference). That is NOT a no-op in general: generic
sparse `+` goes through a zero-preserving `map` that drops an addend's
explicitly stored zero whenever the elementwise sum is exactly zero. On the
q=4 route's real `H_uu`, `prior_precision` stores Λ⁻¹'s off-diagonal ZEROS
structurally (a "fully-dense diagonal block" by construction, values and
all), so at the default `Λ0 = 0.3I` and on every block-diagonal `lc_zero`
spec, `Hr + hzero` silently shrank `Hf`'s nnz below the pattern recorded at
first use — MEASURED: `nnz(H + λI) = 2760` vs `nnz(H) = 9440` on the p=1000
default-Λ0 fixture — so this assertion fired on EVERY reuse attempt on those
two routes (255/256 and 112/113 fallbacks measured), not just on a genuine
pattern change. Fix: `Hf` is now `Hr` itself (no `hzero` term), and every
ridge addition that can reach a cached `Hr` goes through
[`_add_diag`](@ref), which mutates `nzval` in place at the SAME stored
positions rather than reassembling via `+` — so no addition into the cache
can ever drop a stored zero. `Hr`'s own pattern was already independently
stable by construction (`build_Huu`/`build_Huu_expected`/`_add_diag(H, λ)`
all reproduce the SAME pattern as `P` regardless of `u` or the ridge
value), so removing `hzero` loses nothing: it was never load-bearing for
correctness, only for (accidentally breaking) speed.
"""
function _assert_chol_pattern_matches(Hf::SparseMatrixCSC, chol_ref::CholPatternCache)
    if Hf.colptr != chol_ref.pattern_colptr || Hf.rowval != chol_ref.pattern_rowval
        throw(CholPatternMismatch(
            "sparse_pd_chol: cached sparsity pattern changed on reuse " *
            "(nnz $(length(chol_ref.pattern_rowval)) -> $(nnz(Hf))) -- falling back to a fresh cholesky"))
    end
    return nothing
end

"Add `ridge` to every diagonal entry of a COPY of `H`, via direct `nzval`
mutation at a freshly-scanned diagonal index map rather than the generic
sparse `H + ridge*I` (which would allocate a fresh union-of-patterns result).
`H`'s diagonal is always structurally present (see `prior_precision`'s
full-axis-block comment), so this never changes `H`'s sparsity pattern; `H`
itself is never mutated."
function _add_diag(H::SparseMatrixCSC, ridge::Real)
    _q4_square(H, :H)
    _q4_finite(H, :H)
    isfinite(ridge) && ridge >= 0 || throw(ArgumentError("ridge must be finite and nonnegative"))
    Hr = SparseMatrixCSC(H.m, H.n, copy(H.colptr), copy(H.rowval), copy(H.nzval))
    @inbounds for j in 1:Hr.n
        found = false
        for k in nzrange(Hr, j)
            if Hr.rowval[k] == j
                Hr.nzval[k] += ridge
                found = true
                break
            end
        end
        found || throw(ArgumentError("H must contain a structurally stored diagonal entry at ($j,$j) for pattern-preserving ridge addition"))
    end
    return Hr
end

# One factorisation attempt at a given ridge, either fresh (chol_ref===nothing,
# byte-identical to the pre-S5 code) or via the pattern cache.
function _chol_factorize(H::SparseMatrixCSC, ridge::Real, chol_ref::Nothing)
    # S5e fix (Noether audit, 2026-09-20): restored the literal pre-S5
    # expression `Symmetric(H) + ridge * I` (was `Symmetric(H + ridge * I)`).
    # These are NOT bitwise identical when H stores exact zeros (the default
    # `Λ0 = 0.3I` and every block-diagonal `lc_zero` spec): `Symmetric(H) +
    # ridge*I` adds only to the diagonal in place on `H`'s OWN pattern, while
    # `H + ridge*I` reassembles via generic sparse `+` onto the union pattern
    # of `H` and `ridge*I`, which drops `H`'s stored zeros first -- CHOLMOD
    # then analyses a different pattern and the two differ at the ulp level
    # (MEASURED: logdet 16415.083270830539 vs 16415.08327083055 at λ=1e9,
    # diag Λ). This branch is only ever reached with `chol_ref === nothing`,
    # i.e. every caller that does not opt into the reuse cache, so this is
    # the one change needed to make "default reproduces the original
    # fresh-cholesky behaviour byte for byte" true again.
    Hs = ridge == 0.0 ? Symmetric(H) : Symmetric(H) + ridge * I
    return cholesky(Hs; check = false)
end
function _chol_factorize(H::SparseMatrixCSC, ridge::Real, chol_ref::CholPatternCache)
    Hr = ridge == 0.0 ? H : _add_diag(H, ridge)
    if chol_ref.factor === nothing
        chol_ref.pattern_colptr = copy(Hr.colptr)
        chol_ref.pattern_rowval = copy(Hr.rowval)
        ch = cholesky(Symmetric(Hr); check = false)
        chol_ref.factor = ch
        CHOL_FACTORIZATIONS[] += 1
        return ch
    end
    # S5e fix: `Hf` used to be `Hr + chol_ref.hzero` (removed -- see
    # `_assert_chol_pattern_matches`'s docstring for why that silently
    # dropped `Hr`'s stored zeros and defeated the reuse on every call at the
    # default Λ0 and on every block-diagonal spec). `Hr` already carries
    # `ridge` pattern-preservingly via `_add_diag` above, so it is used
    # directly.
    Hf = Hr
    try
        # S9 audit (Q2): a sparsity-pattern GROWTH into `cholesky!` does not
        # throw and returns a wrong-but-"successful" factorisation -- G5.4's
        # "0 fallbacks" alone cannot prove the pattern held. Assert it
        # explicitly, on every reuse attempt, before `cholesky!` ever runs.
        _assert_chol_pattern_matches(Hf, chol_ref)
        # `Hf` stores BOTH triangles explicitly (kron/leaf-block accumulation
        # never produces a one-triangle-only sparse matrix here, unlike the
        # ZtWZ-built templates in gaussian_structured.jl/gaussian_sparse_lss.jl,
        # whose bare-H `cholesky!` call this idiom otherwise mirrors). Passing
        # the bare two-triangle `Hf` to `cholesky!` does NOT throw but silently
        # double-counts off-diagonal contributions (measured: logdet inflated
        # ~2x, a real fit-corrupting bug caught only by G5.1/G5.5's numeric
        # identity checks, not by `issuccess`/G5.4's fallback counter -- CHOLMOD
        # reports success on the wrong answer). `Symmetric(Hf)` (upper triangle,
        # matching the ORIGINAL `cholesky(Symmetric(...))` analysis call) fixes
        # it exactly (verified to rtol 1e-10 against a fresh factorisation).
        cholesky!(chol_ref.factor, Symmetric(Hf); check = false)
        CHOL_FACTORIZATIONS[] += 1
        return chol_ref.factor
    catch _e
        _e isa InterruptException && rethrow()
        CHOL_REUSE_FALLBACKS[] += 1
        ch = cholesky(Symmetric(Hf); check = false)
        CHOL_FACTORIZATIONS[] += 1
        return ch
    end
end

# Sparse PD-safe Cholesky: escalate a ridge until CHOLMOD succeeds. (H_uu is
# PD at the mode, but indefinite far from it — the log-σ axes have negative
# curvature when residuals are small, and Q_topology is rank-deficient.)
#
# `chol_ref`: nothing (default) reproduces the ORIGINAL fresh-cholesky-every-
# call behaviour byte-for-byte -- every caller that does not pass `chol_ref`
# (reml_q4.jl, src/experimental/*, and every route other than the q=4 ML
# phylo fit) is completely unaffected by S5 change (b). Passing a
# `CholPatternCache` opts a caller into the reuse path.
function sparse_pd_chol(H::SparseMatrixCSC; chol_ref::Union{Nothing,CholPatternCache} = nothing)
    _q4_square(H, :H)
    # Non-finite guard. `cholesky(...; check=false)` suppresses the *not-PD*
    # exception but STILL throws `ArgumentError("matrix contains Infs or NaNs")`
    # on non-finite input. During optimisation a trial θ (e.g. the line search
    # probing the σ→0 collapse region) can hand `estep_mode` a Hessian with
    # Inf/NaN entries; without this guard that ArgumentError escapes `estep_mode`
    # BEFORE the caller's `any(!isfinite, g)` objective guard runs, crashing the
    # fit instead of the step being rejected. Substitute a finite PD surrogate so
    # the downstream marginal/gradient goes non-finite and the objective rejects
    # the step cleanly. (Tightening the fast-path acceptance gate in #317 routes
    # more warm E-steps through here, so this path must not throw.)
    if !all(isfinite, nonzeros(H))
        nu = size(H, 1)
        return cholesky(sparse(1.0I, nu, nu)), Inf   # finite surrogate; Inf flags failure
    end
    ch = _chol_factorize(H, 0.0, chol_ref)
    issuccess(ch) && return ch, 0.0
    λ = 1e-10
    for _ in 1:40                      # escalate up to ~1e30 — always succeeds
        ch = _chol_factorize(H, λ, chol_ref)
        issuccess(ch) && return ch, λ
        λ *= 10
    end
    # guaranteed-PD last resort: diagonally dominant ridge
    d = maximum(abs, diag(H)) + 1.0
    return _chol_factorize(H, d, chol_ref), d
end

# --- EXPECTED-information (Fisher) leaf 4×4 block (merged from the workflow's
# estep_lm). E[leaf_hess] over e ~ N(0,Σ(u)); leaf_hess is degree-≤2 in e so the
# 4-point symmetric sigma rule is EXACT. PD always (unlike the OBSERVED Hessian,
# whose log-σ curvature collapses at small residual → indefinite far from mode).
@inline function leaf_fisher(ublk, η1, η2, ηs1, ηs2, ηr)
    s1 = exp(ηs1 + ublk[3]); s2 = exp(ηs2 + ublk[4]); ρ = RHO_GUARD * tanh(ηr)
    L11 = s1; L21 = ρ * s2; L22 = s2 * sqrt(max(1 - ρ^2, 0.0)); c = sqrt(2.0)
    mu1 = η1 + ublk[1]; mu2 = η2 + ublk[2]
    HF = zeros(4, 4)
    for (a1, a2) in ((c*L11, c*L21), (-c*L11, -c*L21), (0.0, c*L22), (0.0, -c*L22))
        Hb = leaf_hess([ublk...], mu1 + a1, mu2 + a2, η1, η2, ηs1, ηs2, ηr)
        @inbounds for j in 1:4, i in 1:4; HF[i, j] += Hb[i, j]; end
    end
    HF ./= 4; return HF
end

# Expected-information joint Hessian H_E = P + blockdiag(Fisher leaf blocks); PD
# everywhere, used to STEER far from the mode. Fixed point unchanged (the step
# uses the TRUE gradient ∇J, so ∇J=0 at any solution — the same mode).
function build_Huu_expected(prob::AugProblem, P::SparseMatrixCSC, u::Vector{Float64}, β)
    _q4_joint_inputs(prob, P, u)
    η1, η2, ηs1, ηs2, ηr = leaf_etas(prob, β)
    H = copy(P)
    @inbounds for i in eachindex(prob.leaf_node)   # over DATA ROWS (≥1 per leaf)
        t = prob.leaf_node[i]; base = 4(t - 1)
        ublk = (u[base+1], u[base+2], u[base+3], u[base+4])
        Hb = leaf_fisher(ublk, η1[i], η2[i], ηs1[i], ηs2[i], ηr[i])
        for a in 1:4, b in 1:4; H[base+a, base+b] += Hb[a, b]; end
    end
    return H
end

# Whitened expected-information Hessian: Pw + blockdiag(Lᵀ F_t L).
function build_Huu_expected(prob::AugProblem, W::WhitenedPrior, v::Vector{Float64}, β)
    _q4_joint_inputs(prob, W, v)
    η1, η2, ηs1, ηs2, ηr = leaf_etas(prob, β)
    H = copy(W.Pw); L = W.L
    @inbounds for i in eachindex(prob.leaf_node)
        t = prob.leaf_node[i]; base = 4(t - 1)
        Hb = leaf_fisher(_wu(L, v, base), η1[i], η2[i], ηs1[i], ηs2[i], ηr[i])
        Bb = L' * Hb * L
        for a in 1:4, b in 1:4; H[base+a, base+b] += Bb[a, b]; end
    end
    return H
end

# --- FAST PATH: cheap damped OBSERVED-Newton from a WARM start ----------------
# The old (pre-robust) mode-finder. For a warm u0 already near the mode this
# converges in 1–2 steps with NO Fisher overhead (observed build_Huu only) —
# the bulk of a fit's E-steps. Step = sparse_pd_chol(H)\g (the PD ridge guards
# the occasional indefinite observed H); backtracking line search on joint_nll.
#
# Acceptance (ok=true): the observed-Newton step direction hits a curvature floor
# near the mode and the line search can no longer strictly decrease joint_nll
# while ‖∇J‖ is at the mode. The FROZEN-mode Laplace marginal assumes ∇_u J = 0
# EXACTLY: a residual gradient ~ε leaves an O(ε) error in the mode that biases
# ½ logdet H and the joint term (H is evaluated off the mode). The phylo/crossed
# FG paths drive the inner mode to ~1e-8 for exactly this reason, so accepting a
# loose 1e-3 stall here would feed an off-mode b̂ into the marginal (#317).
# We therefore ACCEPT only a genuinely converged step: a clean convergence
# (‖∇J‖<ftol) OR a line-search stall once ‖∇J‖<stall_tol with stall_tol=1e-6.
# We FALL BACK (to the robust LM, which handles the indefinite log-σ curvature)
# on any of: non-finite f, a non-finite step, a |u| blow-up, or a stall while
# ‖∇J‖≥stall_tol — the hard surface the robust LM exists for.
function _estep_fast(prob::AugProblem, P::Union{SparseMatrixCSC,WhitenedPrior}, β, u0::Vector{Float64};
                     n_newton=40, ftol=1e-6, stall_tol=1e-6, ucap=1e3,
                     chol_ref::Union{Nothing,CholPatternCache} = nothing)
    u = copy(u0)
    f = joint_nll(prob, P, u, β)
    isfinite(f) || return u, false
    g = joint_grad(prob, P, u, β); ng = norm(g)
    for _ in 1:n_newton
        ng < ftol && return u, true
        H = build_Huu(prob, P, u, β)
        ch, _ = sparse_pd_chol(H; chol_ref = chol_ref)
        step = ch \ g
        all(isfinite, step) || return u, false       # bad step → fall back
        α = 1.0
        unew = u .- α .* step; fnew = joint_nll(prob, P, unew, β); nbt = 0
        while !(isfinite(fnew) && fnew < f) && nbt < 30
            α *= 0.5; unew = u .- α .* step; fnew = joint_nll(prob, P, unew, β); nbt += 1
        end
        if !(isfinite(fnew) && fnew < f)             # line search stalled
            return u, ng < stall_tol                 # accept if at the curvature floor
        end
        u = unew; f = fnew
        maximum(abs, u) > ucap && return u, false          # |u| blew up
        g = joint_grad(prob, P, u, β); ng = norm(g)
    end
    return u, ng < stall_tol       # ran out of iters: accept only if near the mode
end

# --- ROBUST PATH: trust-region Levenberg–Marquardt on a HYBRID Hessian (merged
# from the workflow winner estep_lm — strictly dominates the old damped Newton:
# no NaN, no false convergence, robust to the indefinite observed Hessian far
# from the mode). EXPECTED-info Hessian steers while far (‖∇J‖≥gswitch, PD-
# everywhere, anti-runaway); OBSERVED build_Huu once close (<gswitch) for
# quadratic convergence. Trust region caps step ‖·‖∞ (anti σ→0 cascade);
# convergence on ‖∇J‖ ONLY (the old norm(α·step)<tol test masked the drift).
# `u0` warm-starts (converges in 1-2 steps); cold starts get ≥200 iters.
function _estep_robust(prob::AugProblem, P::Union{SparseMatrixCSC,WhitenedPrior}, β;
                       u0=nothing, n_newton=40, tol=1e-8, trust=5.0, gswitch=1.0,
                       chol_ref::Union{Nothing,CholPatternCache} = nothing)
    nu = 4 * prob.n_total
    u = u0 === nothing ? zeros(nu) : copy(u0)
    nit = u0 === nothing ? max(n_newton, 200) : n_newton    # cold needs more iters
    f = joint_nll(prob, P, u, β)
    g = joint_grad(prob, P, u, β); ng = norm(g)
    H = ng < gswitch ? build_Huu(prob, P, u, β) : build_Huu_expected(prob, P, u, β)
    λ = 1e-2 * mean(abs.(diag(H))); λ = (isfinite(λ) && λ > 0) ? λ : 1.0
    λmax = 1e14
    # S5e fix (Noether audit, 2026-09-20): when a `chol_ref` cache is in play,
    # add this LM ridge via `_add_diag` (pattern-preserving in place on `H`'s
    # OWN stored positions) rather than the generic sparse `H + λ * I`, which
    # drops `H`'s stored zeros. This call is the FIRST factorisation of every
    # fit (the cold `_estep_robust` call that seeds the cache), so a
    # zero-dropped `H + λ*I` here poisoned the cache's recorded pattern for
    # every later reuse attempt of the whole fit -- measured as 100% fallback
    # on the default `Λ0 = 0.3I` and every block-diagonal `lc_zero` spec.
    # `chol_ref === nothing` (every caller other than fit_q4_sparse_tmb's ML
    # loop) is untouched -- `H + λ * I` there is pre-existing S5 behaviour,
    # unaffected by this fix.
    # Preserve sparse_pd_chol's non-finite trial sentinel even on the cached path.
    _ridged(Hm) = chol_ref === nothing ? Hm + λ * I :
                  (all(isfinite, nonzeros(Hm)) ? _add_diag(Hm, λ) : Hm)
    for _ in 1:nit
        ng < tol && break
        ch_try, extra = sparse_pd_chol(_ridged(H); chol_ref = chol_ref)
        if extra > 0; λ = min(λmax, max(λ, λ + extra)); ch_try, _ = sparse_pd_chol(_ridged(H); chol_ref = chol_ref); end
        step = ch_try \ g
        # A non-finite trial derivative cannot produce a usable LM step. Keep
        # the last finite iterate for the caller's marginal rejection guard.
        all(isfinite, step) || break
        sc = min(1.0, trust / max(maximum(abs, step), eps())); α = sc
        unew = u .- α .* step; fnew = joint_nll(prob, P, unew, β); nbt = 0
        while !(isfinite(fnew) && fnew < f) && nbt < 60
            α *= 0.5; unew = u .- α .* step; fnew = joint_nll(prob, P, unew, β); nbt += 1
        end
        if isfinite(fnew) && fnew < f
            u = unew; f = fnew
            g = joint_grad(prob, P, u, β); ng = norm(g)
            H = ng < gswitch ? build_Huu(prob, P, u, β) : build_Huu_expected(prob, P, u, β)
            λ = max(1e-12, λ * 0.5)
        else
            λ *= 4.0; λ > λmax && break
        end
    end
    # Float-floor polish. Near the mode a J decrease smaller than ~eps·|J| cannot
    # pass the monotone test `fnew < f`, so the LM loop can exit through the λ
    # break with ‖∇J‖ well above `tol` (measured up to 3e-7 on the whitened q4
    # prior, #857). The Laplace NLL is first-order in that residual, which a
    # value-based FD Hessian divides by h². Finish with plain Newton steps on the
    # observed Hessian, accepted only while ‖∇J‖ strictly decreases.
    for _ in 1:5
        (ng < tol || ng >= gswitch) && break
        ch_n, extra = sparse_pd_chol(build_Huu(prob, P, u, β); chol_ref = chol_ref)
        extra == 0 || break
        unew = u .- (ch_n \ g)
        all(isfinite, unew) || break
        gnew = joint_grad(prob, P, unew, β); ngnew = norm(gnew)
        (isfinite(ngnew) && ngnew < ng) || break
        u, g, ng = unew, gnew, ngnew
    end
    Hobs = build_Huu(prob, P, u, β)
    ch, _ = sparse_pd_chol(Hobs; chol_ref = chol_ref)
    return u, ch, Hobs
end

# E-step dispatcher. WARM start (u0 given): try the cheap fast path first; only
# if it stalls/diverges fall back to the robust LM (warm-started from u0). COLD
# start (u0 === nothing): straight to the robust LM. SAME return contract
# (û, factor, H) with factor/H = OBSERVED Hessian at û (Laplace needs it).
#
# `chol_ref`: nothing (default) is IDENTICAL to pre-S5 behaviour for every
# existing caller (fit_ml_q4.jl, reml_q4.jl, sparse_em_fit.jl, src/experimental/*
# all call estep_mode without it). Only fit_q4_sparse_tmb's ML fg! loop passes a
# CholPatternCache, created once per fit (S5 change (b)).
"""
    estep_mode(prob, P, β; u0 = nothing, n_newton = 40, tol = 1e-8, trust = 5.0,
               gswitch = 1.0, chol_ref = nothing) -> (û, factor, H)

Inner (E-step) mode of the latent effects `u` given `β` and a prior `P` (sparse
precision or whitened prior). With a warm start `u0` it tries a cheap Newton
path first and falls back to the robust Levenberg-Marquardt mode-finder; with
`u0 = nothing` it uses the robust path directly. Returns the mode `û`, the
CHOLMOD factor of the observed Hessian at `û`, and that Hessian `H`.
"""
function estep_mode(prob::AugProblem, P::Union{SparseMatrixCSC,WhitenedPrior}, β;
                    u0=nothing, n_newton=40, tol=1e-8, trust=5.0, gswitch=1.0,
                    chol_ref::Union{Nothing,CholPatternCache} = nothing)
    _q4_iterations(n_newton, :n_newton)
    _q4_positive(tol, :tol)
    _q4_positive(trust, :trust)
    _q4_positive(gswitch, :gswitch)
    _q4_problem(prob)
    _q4_beta(prob, β)
    if u0 !== nothing
        _q4_vector(u0, 4 * prob.n_total, :u0)
        u, ok = _estep_fast(prob, P, β, Vector{Float64}(u0); n_newton=n_newton, chol_ref = chol_ref)
        if ok
            Hobs = build_Huu(prob, P, u, β)
            ch, _ = sparse_pd_chol(Hobs; chol_ref = chol_ref)
            return u, ch, Hobs
        end
    end
    return _estep_robust(prob, P, β; u0=u0, n_newton=n_newton, tol=tol,
                         trust=trust, gswitch=gswitch, chol_ref = chol_ref)
end

# Laplace marginal log-likelihood. Prior precision P = kron(Q_cond, Λ⁻¹) is
# positive DEFINITE by construction (make_problem drops the root row/col so Q_cond
# is PD and Λ⁻¹ is PD). The normaliser uses logdet(P) of the same P as the quadratic
# part, as drmTMB does; it used to be logdet(P + 1e-10I), which made the value too
# high when Λ was very large (#1790). laplace_ll is also evaluated at TRIAL Λ during
# a fit, so a trial whose P is not finite or not positive definite is rejected with
# -Inf instead of being repaired by a ridge.
function laplace_ll(prob::AugProblem, P::SparseMatrixCSC, β, u, ch_H)
    # Reject overflowing optimiser trials before the checked joint kernels.
    (all(isfinite, nonzeros(P)) && all(isfinite, u)) || return -Inf
    jn = joint_nll(prob, P, u, β)
    # Non-finite guard: at an extreme trial θ (huge/near-singular Λ ⇒ non-finite
    # prior precision, or an overflowing mode) `jn` is non-finite and the
    # `cholesky(Symmetric(P); check=false)` below would THROW
    # `ArgumentError("matrix contains Infs or NaNs")` (check=false suppresses only
    # the not-PD path). Return -Inf so the caller's `nll = -laplace_ll` is +Inf and
    # the optimiser rejects the step, instead of crashing the fit.
    (isfinite(jn) && all(isfinite, nonzeros(P))) || return -Inf
    logdetH = logdet(ch_H)
    chP = cholesky(Symmetric(P); check=false)
    issuccess(chP) || return -Inf
    logdetP = logdet(chP)
    # Laplace: ll = -jn - 0.5 logdetH + 0.5 logdetP + 0.5*nu*log(2π) - 0.5*nu*log(2π)
    #            = -jn - 0.5 logdetH + 0.5 logdetP
    return -jn - 0.5 * logdetH + 0.5 * logdetP
end

# Whitened Laplace marginal at the whitened mode v̂ with ch_H = factor of H̃:
#   ll = −J̃(v̂) − ½ logdet H̃ + ½ logdet(Q ⊗ I)
# which equals the unwhitened −jn − ½ logdet H_uu + ½ logdet P exactly
# (P = (I⊗L⁻ᵀ)(Q⊗I)(I⊗L⁻¹)): the Σ log Lᵢᵢ terms cancel. An invalid trial
# step is rejected with -Inf: L must have a positive diagonal, and Λ = LLᵀ must be
# finite with room to spare. At an overflowing Λ, H̃ is not finite and
# `sparse_pd_chol` returns the factor of the identity, so logdet H̃ would read as 0,
# a false gain (the NaN of the former ridge used to hide this case).
function laplace_ll(prob::AugProblem, W::WhitenedPrior, β, v, ch_H)
    (all(isfinite, v) && all(isfinite, W.L) && all(>(0), diag(W.L))) || return -Inf
    jn = joint_nll(prob, W, v, β)
    (isfinite(jn) && all(>(0), diag(W.L)) &&
     all(x -> abs(x) < sqrt(floatmax(Float64)), W.L * W.L')) || return -Inf
    logdetH = logdet(ch_H)
    return -jn - 0.5 * logdetH + 0.5 * _whitened_logdet_P(W)
end

# logdet(Q ⊗ I₄) = 4 logdet Q; -Inf (a rejected evaluation) when Q is not PD.
function _whitened_logdet_P(W::WhitenedPrior)
    ch = cholesky(Symmetric(W.Q); check = false)
    return issuccess(ch) ? 4 * logdet(ch) : -Inf
end
