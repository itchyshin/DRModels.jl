# coevolution_q.jl — GENERAL-q multivariate-Brownian coevolution on a tree (#188).
#
# WHAT THIS IS (and how it relates to the verified q=4 PLSM)
# ----------------------------------------------------------
# The verified `sparse_aug_plsm.jl` / `fit_q4_sparse_tmb.jl` engine fits the q=4
# bivariate location–scale PLSM: four axes (μ1, μ2, log σ1, log σ2) that share a
# 4×4 among-axis covariance Λ (= Σ_a). Two of its axes are *log-σ* axes and it
# carries a *residual correlation* ρ12 — so its per-leaf likelihood is
# intrinsically BIVARIATE (a 2×2 Gaussian with one ρ). That leaf model does not
# parameterise to "q traits"; see the report / HANDOVER for the q=4 baking.
#
# This file implements the *canonical general-q coevolution block*: the part of
# the model that DOES generalise to arbitrary q — the among-trait evolutionary
# covariance Λ (q×q) carried on the tree by the SAME sparse augmented-state
# precision P = kron(Q_topology, Λ⁻¹). The model here is multivariate Brownian
# motion of q traits with a diagonal residual (the among-trait dependence lives
# entirely in Λ, the standard coevolution identification, Hadfield–Nakagawa):
#
#   per node t:   b_t ∈ ℝ^q,   vec(B) ~ N(0, Q_topology⁻¹ ⊗ Λ)   (precision kron)
#   per data row i at tip s(i):  y_i = X_i β + b_{s(i)} + ε_i,  ε_i ~ N(0, D),
#                                D = diag(σ²_res,1 … σ²_res,q).
#
# Because the leaf likelihood is GAUSSIAN in u, this is a *conjugate* Laplace
# problem: H_uu = P + blockdiag(per-leaf D⁻¹) is CONSTANT in u, the inner mode is
# a single sparse solve (no Newton iteration), and the Laplace marginal is EXACT.
# That is the clean, well-posed object on which "recover the among-trait
# correlation + variances at q=6/q=8" is a meaningful test.
#
# It reuses the genuinely q-agnostic primitives from the verified engine —
# `augmented_tree_precision`, `prior_precision = kron(Q, Λ⁻¹)`, `random_*_tree`
# — and TOUCHES NONE of the q=4 leaf code, so the q=4 path is unaffected.
#
# θ layout: [β (k·q, trait-major); lc (q(q+1)/2, log-Cholesky of Λ);
#            log σ_res (q)].

using LinearAlgebra, SparseArrays, Statistics

# ---------------------------------------------------------------------------
# General q×q log-Cholesky  ⇆  covariance.  (q=4 ⇒ the 10-vector of fit_ml_q4.)
# Lower-triangular Cholesky L with exp() on the diagonal (so Λ = L L' is PD for
# any real vector). Column-major over the lower triangle: (i≥j), matching
# `lc_to_Λ`/`Λ_to_lc`'s q=4 convention exactly.
# ---------------------------------------------------------------------------

"Number of free log-Cholesky parameters for a q×q covariance: q(q+1)/2."
lc_len(q::Integer) = (q * (q + 1)) ÷ 2

"""
    lc_to_cov(v, q) -> Matrix

Map a length-`q(q+1)/2` log-Cholesky vector to a q×q SPD covariance `Λ = L L'`,
diagonal of `L` exponentiated. Column-major lower-triangle order (j outer, i≥j
inner) — identical to `lc_to_Λ` at q=4. Eltype follows `v` (AD-friendly).
"""
function lc_to_cov(v::AbstractVector{T}, q::Integer) where {T}
    length(v) == lc_len(q) || error("lc length $(length(v)) ≠ q(q+1)/2 = $(lc_len(q)) for q=$q")
    L = zeros(T, q, q)
    k = 0
    @inbounds for j in 1:q, i in j:q
        k += 1
        L[i, j] = i == j ? exp(v[k]) : v[k]
    end
    return L * L'
end

"""
    cov_to_lc(Λ) -> Vector{Float64}

Inverse of [`lc_to_cov`](@ref): log-Cholesky vector of a SPD `Λ` (q inferred
from `size`). Column-major lower-triangle order.
"""
function cov_to_lc(Λ::AbstractMatrix)
    q = LinearAlgebra.checksquare(Λ)
    Λs = Symmetric(Λ)
    ch = cholesky(Λs; check = false)
    if !issuccess(ch)
        # #787: `Λ` reaching here is a FITTED variance-component covariance, not
        # arbitrary input. At the definiteness boundary an optimizer-accepted Λ
        # can land marginally non-PD in floating point, and LAPACK detects that
        # indefiniteness on some builds/architectures and not others -- the same
        # boundary-dependent factorisation failure already guarded (differently)
        # in `coevo_marginal_cov` above (see its #503 comment). There the caller
        # can fall back to -Inf inside an objective; here Λ is the FINAL reported
        # fit, so instead nudge it back onto the PD cone -- but ONLY for a
        # floating-point-scale boundary miss. A substantively indefinite Λ (a
        # real defect, not a boundary artefact) must still fail loudly rather
        # than being silently floored into something admissible.
        λmin = minimum(eigvals(Λs))
        scale = max(maximum(abs, Λ), 1.0)
        boundary_tol = 1e-6 * scale
        if -λmin > boundary_tol
            throw(ArgumentError(
                "cov_to_lc: Λ is not positive definite (min eigenvalue $(λmin), " *
                "boundary tolerance $(boundary_tol)); this is not a floating-point " *
                "boundary artefact and will not be regularised",
            ))
        end
        floor_eps = -λmin + 8 * eps(scale)
        Λs = Symmetric(Matrix(Λ) + floor_eps * I)
        ch = cholesky(Λs; check = false)
        issuccess(ch) || throw(ArgumentError(
            "cov_to_lc: Λ is not positive definite (min eigenvalue $(λmin)) " *
            "even after boundary regularisation",
        ))
    end
    L = ch.L
    v = Float64[]
    @inbounds for j in 1:q, i in j:q
        push!(v, i == j ? log(L[i, j]) : L[i, j])
    end
    return v
end

# ---------------------------------------------------------------------------
# Problem container.
# ---------------------------------------------------------------------------

# logdet(Q_cond), cached per problem. An immutable record holding COPIES of Q_cond's
# arrays: the cache is valid only if the passed Q_cond is element-for-element equal
# (an O(nnz) comparison, far below one factorisation). A hash is not enough: Julia's
# `hash` of an array longer than 8192 samples a few elements, so an edited Q_cond could
# return a stale logdet. The record is replaced as one object, so concurrent readers
# see either the old or the new record, never a mixture.
struct _CoevoQLogdet
    m::Int
    n::Int
    colptr::Vector{Int}
    rowval::Vector{Int}
    nzval::Vector{Float64}
    ld::Float64              # Inf = Q_cond is not positive definite
end

"""
    CoevoProblem

A general-q coevolution dataset bound to a tree. `Y[i, :]` is the q-trait vector
for data row `i`; `X` is the shared `n × k` fixed-effect design (same β columns
per trait — the common comparative-biology setup); `leaf_node[i]` maps row `i`
to its column in the root-conditioned augmented node set.
"""
struct CoevoProblem
    q::Int                       # number of traits / axes
    N::Int                       # n_keep = 2p - 2 augmented (non-root) nodes
    p::Int                       # number of tips
    k::Int                       # fixed-effect design width (per trait)
    leaf_node::Vector{Int}       # data row i -> node column in 1:N
    Y::Matrix{Float64}           # n × q observations
    X::Matrix{Float64}           # n × k fixed-effect design
    # logdet Q_cond, filled on first use by `_coevo_logdet_Q`. Q_cond is fixed by the
    # tree, so it is factored once per problem rather than once per objective call.
    ldQ_cache::Base.RefValue{Union{Nothing,_CoevoQLogdet}}
end

CoevoProblem(q, N, p, k, leaf_node, Y, X) =
    CoevoProblem(q, N, p, k, leaf_node, Y, X, Ref{Union{Nothing,_CoevoQLogdet}}(nothing))

"""
    make_coevo_problem(phy, Y, X; species) -> (prob::CoevoProblem, Q_cond)

Build a [`CoevoProblem`](@ref) and the root-conditioned sparse tree precision
`Q_cond` (q-agnostic; the SAME object the q=4 engine consumes). `species[i]`
maps data row `i` to a tip `1:phy.n_leaves`; default one row per tip.
"""
function make_coevo_problem(phy, Y::AbstractMatrix, X::AbstractMatrix;
                            species = 1:phy.n_leaves)
    Q_cond, leaf_pos, N = augmented_tree_precision(phy)
    n, q = size(Y)
    size(X, 1) == n || error("X has $(size(X,1)) rows but Y has $n")
    length(species) == n || error("species has $(length(species)) entries but Y has $n rows")
    leaf_node = [leaf_pos[species[i]] for i in 1:n]
    prob = CoevoProblem(q, N, phy.n_leaves, size(X, 2), leaf_node,
                        Matrix{Float64}(Y), Matrix{Float64}(X))
    return prob, Q_cond
end

"""
    make_coevo_problem_from_precision(Q, Y, X; group) -> (prob, Q)

Build a [`CoevoProblem`](@ref) from a known structured precision matrix over
observed levels rather than from an augmented phylogeny. `group[i]` maps row `i`
to a 1-based level in `Q`. This is the direct exact-Gaussian q2/q route for
known relatedness/covariance fixtures such as relmat and animal matrices.
"""
function make_coevo_problem_from_precision(Q_cond::AbstractMatrix,
                                           Y::AbstractMatrix,
                                           X::AbstractMatrix;
                                           group = 1:size(Q_cond, 1))
    G = LinearAlgebra.checksquare(Q_cond)
    n, q = size(Y)
    size(X, 1) == n || error("X has $(size(X,1)) rows but Y has $n")
    length(group) == n || error("group has $(length(group)) entries but Y has $n rows")
    leaf_node = Int.(collect(group))
    all(1 .<= leaf_node .<= G) ||
        error("group indices must be 1-based integers in 1:$G")
    Q = Matrix{Float64}(Q_cond)
    isposdef(Symmetric(Q)) || error("known structured precision must be positive definite")
    prob = CoevoProblem(q, G, G, size(X, 2), leaf_node,
                        Matrix{Float64}(Y), Matrix{Float64}(X))
    return prob, sparse(Q)
end

"""
    make_coevo_problem_from_covariance(K, Y, X; group) -> (prob, Q)

Build a [`CoevoProblem`](@ref) from a known structured covariance/relatedness
matrix over observed levels. The returned precision is `K^-1`, kept sparse for
the shared exact-Gaussian coevolution fitter.
"""
function make_coevo_problem_from_covariance(K::AbstractMatrix,
                                            Y::AbstractMatrix,
                                            X::AbstractMatrix;
                                            group = 1:size(K, 1))
    _require_finite_array(K, "K")
    G = LinearAlgebra.checksquare(K)
    # #1020: `Symmetric(C)` reads one triangle, so check symmetry and finiteness first.
    C = _require_symmetric_finite_covariance(K, "the known structured covariance (`K` / `A`)")
    isposdef(Symmetric(C)) || error("known structured covariance must be positive definite")
    Q = Matrix(inv(cholesky(Symmetric(C))))
    size(Q) == (G, G) || error("internal covariance inversion returned the wrong size")
    return make_coevo_problem_from_precision(Q, Y, X; group = group)
end

# ---------------------------------------------------------------------------
# Conjugate Gaussian Laplace marginal (EXACT — the leaf model is Gaussian).
#
#   joint nll(u) = 0.5 u' P u + 0.5 Σ_i (r_i' D⁻¹ r_i) + 0.5 n logdet(2π D),
#     r_i = y_i − X_i β − u_block(s(i)).
# H_uu = P + Σ_i e_{s(i)} e_{s(i)}' ⊗ D⁻¹  (constant in u). The mode solves
# H_uu û = rhs, rhs_block(t) = Σ_{i: s(i)=t} D⁻¹ (y_i − X_i β).
# Marginal:  ℓ(θ) = −min_u joint nll − 0.5 logdet H_uu + 0.5 logdet P.
# ---------------------------------------------------------------------------

# Assemble H_uu = P + blockdiag over leaf nodes of (#rows at node)·D⁻¹.
function coevo_Huu(prob::CoevoProblem, P::SparseMatrixCSC, Dinv::AbstractMatrix)
    q = prob.q
    H = copy(P)
    counts = zeros(Int, prob.N)
    @inbounds for i in eachindex(prob.leaf_node)
        counts[prob.leaf_node[i]] += 1
    end
    @inbounds for t in 1:prob.N
        c = counts[t]
        c == 0 && continue
        base = q * (t - 1)
        for a in 1:q, b in 1:q
            H[base + a, base + b] += c * Dinv[a, b]
        end
    end
    return H
end

# RHS for the mode: rhs_block(t) = Σ_{i at t} D⁻¹ (y_i − X_i β).
function coevo_rhs(prob::CoevoProblem, β::AbstractMatrix, Dinv::AbstractMatrix)
    q = prob.q
    rhs = zeros(q * prob.N)
    resid = prob.Y .- prob.X * β              # n × q
    @inbounds for i in eachindex(prob.leaf_node)
        base = q * (prob.leaf_node[i] - 1)
        ri = @view resid[i, :]
        for a in 1:q
            s = 0.0
            for b in 1:q
                s += Dinv[a, b] * ri[b]
            end
            rhs[base + a] += s
        end
    end
    return rhs
end

"""
    lc_to_chol(v, q) -> Cholesky

The log-Cholesky vector `v` as the FACTORED covariance `Cholesky(L)`, `Λ = L L'`,
without ever forming `Λ` (same ordering as [`lc_to_cov`](@ref)). Pass it to
[`coevo_marginal_cov`](@ref) in place of `Λ` to keep the precision that forming
`L L'` in Float64 throws away when `Λ` is near singular (#857 site K).
"""
function lc_to_chol(v::AbstractVector{T}, q::Integer) where {T}
    length(v) == lc_len(q) || error("lc length $(length(v)) ≠ q(q+1)/2 = $(lc_len(q)) for q=$q")
    L = zeros(T, q, q)
    k = 0
    @inbounds for j in 1:q, i in j:q
        k += 1
        L[i, j] = i == j ? exp(v[k]) : v[k]
    end
    return Cholesky(LowerTriangular(L))
end

"""
    coevo_marginal(prob, Q_cond, β, Λ, σ_res) -> (ℓ, û, ch_H, P)

EXACT Laplace (= Gaussian) marginal log-likelihood at the given parameters,
plus the inner mode `û`, the CHOLMOD factor of the WHITENED `H̃ = (I⊗L') H_uu (I⊗L)`
(`logdet H_uu = logdet H̃ − 2N Σ log Lᵢᵢ`), and the sparse prior `P`.
`β` is `k × q` (trait-major columns), `Λ` is q×q SPD — either as a matrix or,
preferably, factored as a `Cholesky` (see [`lc_to_chol`](@ref)) — and `σ_res` a
length-q vector of residual SDs. Rejected q2 covariance states return `-Inf` and
`nothing` for the factor and prior, which have not been constructed.

Numerics (#857 site K). `Λ⁻¹` is never formed. With `L L' = Λ` and whitened
effects `v = (I ⊗ L⁻¹) u`, the prior is `v'(Q ⊗ I)v`, the Hessian is
`H̃ = Q ⊗ I + Σₜ cₜ eₜeₜ' ⊗ L'D⁻¹L`, and the `Σ log Lᵢᵢ` terms of `logdet H_uu`
and `logdet P` cancel analytically, so
`ℓ = −jn − ½ logdet H̃ + ½ q logdet(Q_cond)`. The last term is exact and fixed by
the tree, so it is factored once per problem (cached on `prob`, checked against
`Q_cond` element by element). It replaced `½ logdet(Q ⊗ I + ε I ⊗ L'L)`, the
historical `½ logdet(P + εI)` with a 1e-10 ridge, which biased `ℓ` upward by about
`½ ε tr(Q⁻¹) tr(Λ)`: around 1e-9 on unit-scale data, but growing with the scale of
`Λ` and the size and depth of the tree (measured 0.5 nats for data scaled by 1e3 on
512 tips with branch length 3). If `Q_cond`
is not positive definite the ridged per-call factorisation is still used. The q = 4
engine (`fit_q4_sparse_tmb`) uses the exact `logdet P` too. Identical in exact arithmetic to the former
`P = Q ⊗ Λ⁻¹` form; it stays accurate as `Λ` approaches singularity, where the
former form lost every digit (l22 = −17: +0.03 nats; ≤ −18: `-Inf`).
"""
function coevo_marginal_cov(prob::CoevoProblem, Q_cond::SparseMatrixCSC,
                            β::AbstractMatrix, Λ::AbstractMatrix, D::AbstractMatrix)
    q = prob.q
    # q2: the matrix form has already formed Λ = L L' in Float64, which is lossy
    # near singularity (see above). Reject numerically inadmissible q2 states
    # here, with the same boundary as q2 REML, instead of factorising a Λ that
    # rounding may have made non-PD. Final ML evaluations and the packed-Λ paths
    # use this method. The Cholesky method below stays accurate on purpose.
    if q == 2 && !(_q2_lambda_admissible(Λ) && isposdef(Symmetric(Matrix{Float64}(Λ))))
        return (-Inf, zeros(q * prob.N), nothing, nothing)
    end
    chΛ = cholesky(Symmetric(Matrix{Float64}(Λ)); check = false)
    issuccess(chΛ) || return (-Inf, zeros(q * prob.N), nothing, nothing)
    return coevo_marginal_cov(prob, Q_cond, β, chΛ, D)
end

# logdet(Q_cond) through the per-problem cache (see `_CoevoQLogdet`): a hit needs the
# same size and element-for-element equal sparse structure and values.
function _coevo_logdet_Q(prob::CoevoProblem, Q_cond::SparseMatrixCSC)
    c = prob.ldQ_cache[]
    if c !== nothing && c.m == size(Q_cond, 1) && c.n == size(Q_cond, 2) &&
       c.nzval == Q_cond.nzval && c.rowval == Q_cond.rowval && c.colptr == Q_cond.colptr
        return c.ld
    end
    ch = cholesky(Symmetric(Q_cond); check = false)
    ld = issuccess(ch) ? logdet(ch) : Inf
    prob.ldQ_cache[] = _CoevoQLogdet(size(Q_cond, 1), size(Q_cond, 2),
                                     Vector{Int}(Q_cond.colptr), Vector{Int}(Q_cond.rowval),
                                     Vector{Float64}(Q_cond.nzval), ld)
    return ld
end

function coevo_marginal_cov(prob::CoevoProblem, Q_cond::SparseMatrixCSC,
                            β::AbstractMatrix, chΛ::Cholesky, D::AbstractMatrix)
    q = prob.q
    n = length(prob.leaf_node)
    size(D) == (q, q) || error("residual covariance has size $(size(D)); expected ($q, $q)")
    # A non-finite or non-PD q2 residual covariance is a rejected state, not an
    # error. Λ is deliberately NOT bounded here: the whitened form is accurate
    # for near-singular Λ (tests in test_q4_prior_whitening.jl).
    if q == 2 && !(all(isfinite, D) && isposdef(Symmetric(D)))
        return (-Inf, zeros(prob.q * prob.N), nothing, nothing)
    end
    isposdef(Symmetric(D)) || error("residual covariance must be positive definite")
    Dinv = inv(Symmetric(D))
    L = Matrix{Float64}(chΛ.L)
    size(L) == (q, q) || error("Λ factor has size $(size(L)); expected ($q, $q)")
    all(isfinite, L) || return (-Inf, zeros(q * prob.N), nothing, nothing)
    Iq = Matrix{Float64}(I, q, q)
    Pw = prior_precision(Q_cond, Iq)              # Q ⊗ I (full axis blocks)
    Li = inv(LowerTriangular(L))
    P = prior_precision(Q_cond, Matrix(Li' * Li)) # Q ⊗ Λ⁻¹, returned only (API)
    H = coevo_Huu(prob, Pw, L' * Dinv * L)        # whitened H̃
    # #503 (follow-up): this was `cholesky(Symmetric(H))`, unguarded, behind the
    # comment "PD: P + PSD data term, root-conditioned". PD by construction in
    # exact arithmetic -- but H inherits inv(Λ), and at extreme Λ it lands on the
    # definiteness boundary, where LAPACK detects the indefiniteness on some
    # builds and not others. Observed throwing PosDefException on CI's Julia
    # 1.12.7 while passing on 1.12.6 and on macOS 1.10.
    #
    # Guarded HERE, at the source, rather than at each caller: three separate
    # call sites reached this one factorisation, and guarding them one at a time
    # took two CI rounds to find the third. Note the SAME pattern is already
    # applied to `chP` twelve lines below, with its own explanation -- that guard
    # was written and this one was missed, which is exactly the shape of #503.
    chH = cholesky(Symmetric(H); check = false)
    issuccess(chH) || return (-Inf, zeros(size(H, 1)), chH, P)
    rhs = coevo_rhs(prob, β, Dinv)
    Lt = L'
    rhsw = similar(rhs)
    @inbounds for t in 1:prob.N, a in 1:q         # rhs̃ = (I ⊗ L') rhs  (L' upper)
        base = q * (t - 1)
        s = 0.0
        for b in a:q
            s += L[b, a] * rhs[base + b]
        end
        rhsw[base + a] = s
    end
    v̂ = chH \ rhsw                                # whitened conjugate mode
    û = similar(v̂)
    @inbounds for t in 1:prob.N, a in 1:q         # û = (I ⊗ L) v̂  (L lower)
        base = q * (t - 1)
        s = 0.0
        for b in 1:a
            s += L[a, b] * v̂[base + b]
        end
        û[base + a] = s
    end

    # joint nll at û
    resid = prob.Y .- prob.X * β
    quad_data = 0.0
    @inbounds for i in 1:n
        base = q * (prob.leaf_node[i] - 1)
        for a in 1:q
            ra = resid[i, a] - û[base + a]
            for b in 1:q
                rb = resid[i, b] - û[base + b]
                quad_data += 0.5 * ra * Dinv[a, b] * rb
            end
        end
    end
    quad_prior = 0.5 * dot(v̂, Pw * v̂)            # = ½ û'(Q ⊗ Λ⁻¹)û, no Λ⁻¹
    logdetD = logdet(Symmetric(D))
    jn = quad_prior + quad_data + 0.5 * n * (q * log(2π) + logdetD)

    logdetH = logdet(chH)                         # logdet H̃ (Σ log Lᵢᵢ cancels)
    # logdet P = logdet(Q ⊗ Λ⁻¹) = q logdet Q + N logdet Λ⁻¹, and the whitened form
    # drops the Λ part (it cancels against logdet H_uu's), leaving q logdet(Q_cond):
    # exact, and fixed by the tree, so it is factored once per problem. This replaces a
    # per-call factorisation of Q ⊗ I + 1e-10 I ⊗ L'L, which carried the ridge's bias
    # (about 1e-10 relative in ℓ) and rounding noise into the finite-difference gradient.
    ldQ = _coevo_logdet_Q(prob, Q_cond)
    local logdetP
    if isfinite(ldQ)
        logdetP = q * ldQ
    else
        # Q_cond is not positive definite: keep the historical ridged per-call
        # factorisation, and the explicit -Inf barrier when it fails.
        # (I⊗L')(P + εI)(I⊗L) = Q ⊗ I + ε I ⊗ L'L: the historical ridge, whitened.
        # Pw stores every q×q diagonal block in full (prior_precision), so add the
        # ridge straight into its nonzeros: the block's q rows are contiguous.
        Pr = copy(Pw)
        ridge = 1e-10 * (Lt * L)
        rv = rowvals(Pr); nz = nonzeros(Pr)
        @inbounds for t in 1:prob.N, b in 1:q
            r = nzrange(Pr, q * (t - 1) + b)
            k = first(r) - 1 + searchsortedfirst(view(rv, r), q * (t - 1) + 1)
            for a in 1:q
                nz[k + a - 1] += ridge[a, b]
            end
        end
        chP = cholesky(Symmetric(Pr); check = false)
        # A failed factorisation leaves an incomplete factor whose `logdet` returns a
        # finite-but-wrong value; that poisons ℓ and `fit_coevolution`'s isfinite
        # guard lets it through. Treat non-PD as an explicit barrier instead.
        issuccess(chP) || return (-Inf, û, chH, P)
        logdetP = logdet(chP)
    end
    ℓ = -jn - 0.5 * logdetH + 0.5 * logdetP
    return ℓ, û, chH, P
end

"""
    coevo_marginal(prob::CoevoProblem, Q_cond, β, Λ, σ_res)

Method of `coevo_marginal` for independent residual SDs `σ_res`; it forwards to
`coevo_marginal_cov` with the diagonal residual covariance `Diagonal(σ_res.^2)`
and returns the same `(ℓ, û, ch_H, P)`.
"""
function coevo_marginal(prob::CoevoProblem, Q_cond::SparseMatrixCSC,
                        β::AbstractMatrix, Λ::Union{AbstractMatrix,Cholesky},
                        σ_res::AbstractVector)
    D = Diagonal(σ_res .^ 2)
    return coevo_marginal_cov(prob, Q_cond, β, Λ, D)
end

# ---------------------------------------------------------------------------
# θ pack / unpack and the fit driver.
# ---------------------------------------------------------------------------

"""
    coevo_theta_len(prob::CoevoProblem) -> Int

Length of the packed coevolution parameter vector: `k*q` coefficients, the
`q`-dimensional log-Cholesky block, and `q` residual log-SDs.
"""
coevo_theta_len(prob::CoevoProblem) = prob.k * prob.q + lc_len(prob.q) + prob.q

"Unpack θ → (β::k×q, Λ::q×q, σ_res::q). Eltype follows θ."
function coevo_unpack(prob::CoevoProblem, θ::AbstractVector{T}) where {T}
    q = prob.q; k = prob.k
    nβ = k * q
    β = reshape(θ[1:nβ], k, q)
    lc = θ[(nβ + 1):(nβ + lc_len(q))]
    logσ = θ[(nβ + lc_len(q) + 1):end]
    return β, lc_to_cov(lc, q), exp.(logσ)
end

"Pack (β::k×q, Λ::q×q, σ_res::q) → θ (Float64)."
coevo_pack(β::AbstractMatrix, Λ::AbstractMatrix, σ_res::AbstractVector) =
    vcat(vec(Float64.(β)), cov_to_lc(Λ), log.(Float64.(σ_res)))

# The optimiser minimises a mean NLL, but the shared relative-gradient rule
# uses the summed NLL and its gradient. A zero substituted for a failed probe
# is useful to the line search, never evidence of stationarity (#946, #1430).
function _coevo_fd_step_valid(θ, h)
    isfinite(h) && h > 0 && isfinite(2h) || return false
    return all(t -> isfinite(t) && isfinite(t + h) && isfinite(t - h) &&
                    t + h != t && t - h != t, θ)
end

function _coevo_fd_stationary(mean_nll, θ, fd_h, n, nll)
    isfinite(nll) && _coevo_fd_step_valid(θ, fd_h) || return false
    g = similar(θ, Float64)
    zero_filled = _fd_central_zero_filled!(g, mean_nll, θ, fd_h)
    zero_filled && return false
    g .*= n
    return all(isfinite, g) && _scale_relative_stationary(g, θ, nll)
end

"""
    fit_coevolution(prob, Q_cond; β0, Λ0, σ0, g_tol, iterations, check_status = true) -> NamedTuple

Fit the general-q coevolution model by maximising the EXACT (conjugate-Gaussian)
Laplace marginal over (β, log-Cholesky Λ, log σ_res). Uses `LBFGS` with a
central finite-difference gradient: the marginal is a single sparse solve, so FD
is cheap, and a quasi-Newton method converges far faster than a simplex on the
`k·q + q(q+1)/2 + q`-dimensional θ. ForwardDiff cannot flow through the CHOLMOD
factor (the same constraint the q=4 engine hits), hence FD rather than AD here.
Returns `(; β, Λ, σ_res, loglik, converged, status, iterations, θ)`.

The field `status` applies the rules of `convergence_status(fit)` for a
[`drm`](@ref) fit: `:converged`, `:not_converged`, `:boundary` or `:degenerate`. The field
`converged` requires an uncapped fit with a finite likelihood and a stationary
finite-difference score with no failed probes. For the additional geometry checks, use
`fit.status === :converged` where you would use [`is_converged`](@ref) on a
`drm` fit. The check needs a finite-difference Hessian; `check_status = false` skips it and
returns `:not_assessed`.
`status === :converged` goes with `is_converged(fit)` of the `drm` fit of the same model
at the same tolerances. A fit that is not converged can be named differently by the two,
`:boundary` by one and `:degenerate` by the other, for example when a random-effect SD is
near zero.
"""
function fit_coevolution(prob::CoevoProblem, Q_cond::SparseMatrixCSC;
                         β0 = nothing, Λ0 = nothing, σ0 = nothing,
                         g_tol::Float64 = 1e-6, iterations::Int = 1000,
                         fd_h::Float64 = 1e-6, check_status::Bool = true)
    q = prob.q
    if β0 === nothing
        β0 = prob.X \ prob.Y                      # k × q OLS
    end
    if Λ0 === nothing
        Λ0 = Matrix(0.2 * I(q))
    end
    if σ0 === nothing
        σ0 = fill(0.5, q)
    end
    θ0 = coevo_pack(β0, Matrix(Λ0), σ0)
    n = length(prob.leaf_node)

    function negℓ(θ)
        local β, Λ, σ, ℓ
        try
            β, Λ, σ = coevo_unpack(prob, Vector{Float64}(θ))
            # Reject overflow and underflow before constructing the residual precision.
            all(s -> isfinite(s^2) && s^2 > 0, σ) || return Inf
            # Factored Λ straight from θ (never `L L'`): #857 site K.
            chΛ = lc_to_chol(θ[(prob.k * q + 1):(prob.k * q + lc_len(q))], q)
            all(d -> isfinite(d) && d > 0, diag(chΛ.L)) || return Inf
            ℓ, = coevo_marginal(prob, Q_cond, β, chΛ, σ)
        catch err
            err isa InterruptException && rethrow()
            (err isa DomainError || err isa OverflowError ||
             err isa LinearAlgebra.PosDefException ||
             err isa LinearAlgebra.SingularException ||
             err isa LinearAlgebra.LAPACKException) || rethrow()
            return Inf
        end
        return isfinite(ℓ) ? -ℓ / n : Inf         # mean objective (scale-invariant in p)
    end

    # Central FD gradient of the cheap conjugate marginal (no CHOLMOD-through-AD).
    function g!(G, θ)
        _fd_central_zero_filled!(G, negℓ, θ, fd_h)
        return G
    end

    res = Optim.optimize(negℓ, g!, θ0,
                         Optim.LBFGS(linesearch = Optim.LineSearches.MoreThuente()),
                         Optim.Options(g_tol = g_tol, iterations = iterations,
                                       f_reltol = 1e-10, successive_f_tol = 2))
    θ̂ = Optim.minimizer(res)
    β̂, Λ̂, σ̂ = coevo_unpack(prob, θ̂)
    loglik = -_objective_at_minimizer(negℓ, res) * n
    converged = !_optim_capped(res) && isfinite(loglik) &&
                _coevo_fd_stationary(negℓ, θ̂, fd_h, n, -loglik)
    return (; β = β̂, Λ = Λ̂, σ_res = σ̂,
            loglik = loglik,
            converged = converged,
            status = check_status ?
                _coevo_fit_status(prob, θ -> negℓ(θ) * n, θ̂, Λ̂, loglik, converged) :
                :not_assessed,
            iterations = Optim.iterations(res),
            θ = θ̂)
end

# `_engine_fit_status` for the two fitters of this file. `nll` is the summed negative
# log-likelihood. Its derivatives are finite differences, with the steps the `drm` q=2
# route uses, because ForwardDiff cannot pass the CHOLMOD factor.
function _coevo_fit_status(prob::CoevoProblem, nll, θ, Λ, loglik, optimizer_ok; rho12 = Float64[])
    h = _fd_hessian_step(length(prob.Y))
    hessian(t) = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        _finite_hessian(nll, t; h = h)
    end
    return _engine_fit_status(t -> _central_difference_gradient(nll, t), hessian,
                              Vector{Float64}(θ); optimizer_ok, loglik, Λ, rho12)
end

coevo_q2_residual_theta_len(prob::CoevoProblem) =
    prob.k * 2 + lc_len(2) + 3

function coevo_q2_residual_unpack(prob::CoevoProblem, θ::AbstractVector{T}) where {T}
    prob.q == 2 || error("q2 residual-correlation route requires q = 2")
    k = prob.k
    nβ = 2k
    β = reshape(θ[1:nβ], k, 2)
    lc = θ[(nβ + 1):(nβ + lc_len(2))]
    logσ1 = θ[nβ + lc_len(2) + 1]
    logσ2 = θ[nβ + lc_len(2) + 2]
    ηρ = θ[nβ + lc_len(2) + 3]
    σ1 = exp(logσ1)
    σ2 = exp(logσ2)
    ρ = RHO_GUARD * tanh(ηρ)
    D = Matrix(Symmetric([
        σ1^2      ρ * σ1 * σ2
        ρ * σ1 * σ2  σ2^2
    ]))
    return β, lc_to_cov(lc, 2), D, [σ1, σ2], ρ
end

function coevo_q2_residual_pack(β::AbstractMatrix, Λ::AbstractMatrix,
                                σ_res::AbstractVector, rho12::Real)
    length(σ_res) == 2 || error("q2 residual pack requires two residual SDs")
    ρ = clamp(Float64(rho12), -0.95, 0.95)
    ηρ = atanh(ρ / RHO_GUARD)
    return vcat(vec(Float64.(β)), cov_to_lc(Λ), log.(Float64.(σ_res)), ηρ)
end

"""
    fit_coevolution_q2_residual(prob, Q_cond; ...) -> NamedTuple

Fit the q=2 phylogenetic coevolution model with a bivariate residual covariance.
This is the same target as drmTMB's bivariate Gaussian q2 location route:
two phylogenetic random-effect axes (`mu1`, `mu2`) plus residual `rho12`.
It is ML-only and complete-response only at the caller level.

The field `status` applies the rules of `convergence_status(fit)` for a
[`drm`](@ref) fit: `:converged`, `:not_converged`, `:boundary` or `:degenerate`. The field
`converged` requires an uncapped fit, an admissible covariance, a finite likelihood
and a stationary finite-difference score with no failed probes. For the additional geometry checks, use
`fit.status === :converged` where you would use [`is_converged`](@ref) on a
`drm` fit. The check needs a finite-difference Hessian; `check_status = false` skips it and
returns `:not_assessed`.
`status === :converged` goes with `is_converged(fit)` of the `drm` fit of the same model
at the same tolerances. A fit that is not converged can be named differently by the two,
`:boundary` by one and `:degenerate` by the other, for example when a random-effect SD is
near zero.
"""
function fit_coevolution_q2_residual(prob::CoevoProblem, Q_cond::SparseMatrixCSC;
                                     β0 = nothing, Λ0 = nothing,
                                     σ0 = nothing, rho0 = 0.0,
                                     g_tol::Float64 = 1e-6,
                                     iterations::Int = 1000,
                                     fd_h::Float64 = 1e-6, check_status::Bool = true)
    prob.q == 2 || throw(ArgumentError("fit_coevolution_q2_residual requires q = 2"))
    if β0 === nothing
        β0 = prob.X \ prob.Y
    end
    if Λ0 === nothing
        Λ0 = Matrix(0.2 * I(2))
    end
    if σ0 === nothing
        resid = prob.Y .- prob.X * β0
        σ0 = [std(resid[:, 1]) + eps(), std(resid[:, 2]) + eps()]
    end
    θ0 = coevo_q2_residual_pack(β0, Matrix(Λ0), σ0, rho0)
    n = length(prob.leaf_node)

    function negℓ(θ)
        local β, Λ, D, ℓ
        try
            β, Λ, D, _, _ = coevo_q2_residual_unpack(prob, Vector{Float64}(θ))
            # Factored Λ straight from θ (never `L L'`): #857 site K.
            ℓ, = coevo_marginal_cov(prob, Q_cond, β,
                                    lc_to_chol(θ[(2prob.k + 1):(2prob.k + lc_len(2))], 2), D)
        catch e
            e isa InterruptException && rethrow()
            return Inf
        end
        return isfinite(ℓ) ? -ℓ / n : Inf
    end

    function g!(G, θ)
        _fd_central_zero_filled!(G, negℓ, θ, fd_h)
        return G
    end

    # Remember the last ACCEPTED iterate. A line-search trial can land far out (huge
    # Λ) where `negℓ` is first spuriously finite and then Inf; `g!` then returns 0,
    # which Optim reads as stationary and stops there. The trial points the line
    # search merely evaluated are not safe restart points, the accepted iterates are.
    last_iterate = Ref(copy(θ0))
    track(st) = (isfinite(st.value) && (last_iterate[] = copy(st.metadata["x"])); false)
    opts = Optim.Options(g_tol = g_tol, iterations = iterations,
                         f_reltol = 1e-10, successive_f_tol = 2,
                         extended_trace = true, callback = track)
    res = Optim.optimize(negℓ, g!, θ0,
                         Optim.LBFGS(linesearch = Optim.LineSearches.MoreThuente()), opts)
    restarted = !isfinite(Optim.minimum(res))
    first_pass_iterations = restarted ? Optim.iterations(res) : 0
    if restarted
        # Restart from the last accepted iterate with a short first step, mapping the
        # infinite region to a large finite value so the line search can back off.
        # Fits that ended finite never reach this branch.
        safe(θ) = (v = negℓ(θ); isfinite(v) ? v : 1e18)
        res = Optim.optimize(safe, g!, copy(last_iterate[]),
                             Optim.LBFGS(alphaguess = Optim.LineSearches.InitialStatic(alpha = 0.1),
                                         linesearch = Optim.LineSearches.MoreThuente()), opts)
    end
    # Near a rank-1 boundary (structured correlation approaching +-1), L-BFGS can
    # trigger `f_reltol = 1e-10` along a shallow curved valley while the gradient
    # is still above `g_tol`. Polish with BFGS (`f_reltol = 0.0`) within the
    # remaining iteration budget so fixed effects reach the true MLE instead of
    # stopping early.
    total_iters = first_pass_iterations + Optim.iterations(res)
    rem_iters = iterations - total_iters
    g1 = Optim.g_residual(res)
    if !restarted && !_optim_capped(res) && Optim.iterations(res) > 0 &&
       isfinite(Optim.minimum(res)) && isfinite(g1) && rem_iters > 0
        θ_pol = copy(Optim.minimizer(res))
        f1 = negℓ(θ_pol)
        stationary1 = _coevo_fd_stationary(negℓ, θ_pol, fd_h, n, n * f1)
        # An absolute mean-gradient stop can also miss the relative score
        # requirement. Do not override an intentional stop at the initial point.
        if !stationary1 || (Optim.f_converged(res) && g1 > g_tol)
            res2 = Optim.optimize(negℓ, g!, θ_pol,
                                  Optim.BFGS(linesearch = Optim.LineSearches.BackTracking()),
                                  Optim.Options(g_tol = min(g_tol, 1e-8),
                                                iterations = rem_iters,
                                                f_reltol = 0.0))
            total_iters += Optim.iterations(res2)
            g2 = Optim.g_residual(res2)
            θ2 = Optim.minimizer(res2)
            f2 = negℓ(θ2)
            if isfinite(f2) && isfinite(g2)
                stationary2 = !_optim_capped(res2) &&
                    _coevo_fd_stationary(negℓ, θ2, fd_h, n, n * f2)
                better = !isfinite(f1) || f2 < f1 || (f2 == f1 && g2 < g1)
                tied = isfinite(f1) && abs(f2 - f1) <= 16eps(Float64) * max(1.0, abs(f1))
                if (stationary2 && !stationary1 && (better || tied)) ||
                   (stationary2 == stationary1 && better)
                    res = res2
                end
            end
        end
    end
    θ̂ = Optim.minimizer(res)
    β̂, Λ̂, D̂, σ̂, ρ̂ = coevo_q2_residual_unpack(prob, θ̂)
    # The optimiser maximised the factored (`lc_to_chol`) form of the marginal, which stays
    # finite as Λ approaches singularity; evaluate the reported point with that same form.
    # The matrix form below rejects cond(Λ̂) > 1e12 and returned -Inf at a boundary optimum
    # where the objective itself was finite.
    chΛ̂ = lc_to_chol(θ̂[(2prob.k + 1):(2prob.k + lc_len(2))], 2)
    # #503 (follow-up): `negℓ` above already catches a throw from
    # `coevo_marginal_cov` and returns Inf, but this FINAL evaluation at θ̂ was
    # unprotected -- and it does throw on CI's Julia 1.12.7, where LAPACK
    # detects an indefiniteness other builds miss. A fit that cannot evaluate
    # its own objective at the point it reports is not converged in any useful
    # sense, so say so rather than returning a NaN likelihood beside
    # `converged = true`.
    local ℓ, û, cholesky_ok
    try
        ℓ, û, _, _ = coevo_marginal_cov(prob, Q_cond, β̂, chΛ̂, D̂)
        cholesky_ok = isfinite(ℓ)
    catch e
        (e isa DomainError || e isa LinearAlgebra.PosDefException ||
         e isa LinearAlgebra.SingularException) || rethrow(e)
        ℓ = NaN; û = zeros(prob.q * prob.N); cholesky_ok = false
    end
    # A boundary optimum can leave Λ̂ outside `_q2_lambda_admissible` (cond > 1e12)
    # with a finite factored loglik; report the loglik but not convergence there,
    # as the q4 route does (#509). Probe the original objective, not the finite
    # penalty used by the restart line search.
    converged = cholesky_ok && !_optim_capped(res) &&
                _q2_lambda_admissible(Matrix{Float64}(Λ̂)) &&
                _coevo_fd_stationary(negℓ, θ̂, fd_h, n, -ℓ)
    return (; β = β̂, Λ = Λ̂, residual_cov = D̂, σ_res = σ̂, rho12 = ρ̂,
            loglik = ℓ,
            converged = converged,
            status = check_status ?
                _coevo_fit_status(prob, θ -> negℓ(θ) * n, θ̂, Λ̂, ℓ, converged; rho12 = ρ̂) :
                :not_assessed,
            restarted = restarted,
            iterations = total_iters,
            θ = θ̂,
            u_hat = û)
end

# ---------------------------------------------------------------------------
# Simulator (used by tests and examples): draw q-trait Brownian tip values from
# the SAME sparse precision the sampler in bench/run_scaling.jl uses, add Xβ and
# diagonal residual noise.
# ---------------------------------------------------------------------------

"""
    simulate_coevolution(phy, β, Λ, σ_res; nrep, rng) -> (; Y, X, species)

Simulate `nrep` observations per tip from the general-q coevolution model on
`phy`: tip random effects `vec(B) ~ N(0, Q_cond⁻¹ ⊗ Λ)` drawn via the sparse
Cholesky, plus `Xβ` and `N(0, diag(σ_res²))` residuals. `β` is `k × q`.
`X = [1  x]` with a single standard-normal covariate (k = 2).
"""
function simulate_coevolution(phy, β::AbstractMatrix, Λ::AbstractMatrix,
                              σ_res::AbstractVector; nrep::Integer = 5,
                              rng = Random.default_rng())
    q = size(Λ, 1)
    Q_cond, leaf_pos, N = augmented_tree_precision(phy)
    isposdef(Symmetric(Matrix{Float64}(Λ))) ||
        throw(ArgumentError("simulate_coevolution: Λ must be positive definite"))
    P = prior_precision(Q_cond, inv(Λ))
    F = _pd_chol_or_throw(P, "the tip-RE prior precision kron(Q_cond, Λ⁻¹)")
    u_aug = F.UP \ randn(rng, size(P, 1))         # vec(B) ~ N(0, P⁻¹), axis-inner
    p = phy.n_leaves
    species = repeat(1:p, inner = nrep)
    n = length(species)
    x = randn(rng, n)
    X = hcat(ones(n), x)
    Y = Matrix{Float64}(undef, n, q)
    @inbounds for i in 1:n
        base = q * (leaf_pos[species[i]] - 1)
        for a in 1:q
            Y[i, a] = X[i, :]' * β[:, a] + u_aug[base + a] + σ_res[a] * randn(rng)
        end
    end
    return (; Y, X, species)
end
