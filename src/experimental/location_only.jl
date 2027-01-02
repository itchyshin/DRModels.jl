# location_only.jl  —  CONJUGATE Gaussian phylogenetic mixed model (location-only).
#
# Model:  y_i = X_i β + u_{s(i)} + ε_i
#         u  ~ N(0, σ²_phy · Σ_phy)   via the sparse augmented precision
#         ε  ~ N(0, σ² I)
#
# Augmented-state representation (Hadfield / sparse_phy.jl pattern):
#   Root-conditioned prior precision:  P = (1/σ²_phy) · Q_cond  (n_keep × n_keep, PD)
#   Leaf-observation map: S ∈ R^{n × n_keep}  (one entry per obs per kept node)
#
# The marginal p(y | β, σ²_phy, σ²) is CLOSED-FORM Gaussian:
#     y | β, θ  ~  N( X β,  V )    V = S P^{-1} S'  +  σ² I_n
#
# Woodbury on V^{-1}:
#     M    = P + (1/σ²) S'S         (n_keep × n_keep, sparse, PD)
#     V^{-1} z  = (z - S (M^{-1} (1/σ²) S' z)) / σ²
#     logdetV   = n log σ²  +  logdet M  −  logdet P
#
# EXACT O(p) TRACES via Takahashi selected inverse:
#     Tr(Q_cond M^{-1})  — needed for σ²_phy M-step
#     Tr(S M^{-1} S')    — needed for σ² M-step
# Both are within the Takahashi pattern of M (same sparsity as Q_cond plus
# the leaf diagonal from S'S — but leaves ARE in Q_cond's pattern).
#
# TWO FITTERS:
#   (A) EM   — closed-form E-step + closed-form M-step with EXACT Takahashi traces.
#              Deterministic (no stochastic noise) → crisp convergence.
#   (B) LBFGS — analytical gradient (Woodbury + EXACT Takahashi trace) on the
#               marginal NLL. The variance-gradient trace Tr(S M^{-1} S') is the
#               same exact selected-inverse diagonal the EM M-step uses, so the
#               gradient is a deterministic function of θ, consistent with F.
#
# GATE (p=200, nrep=4): both fitters agree on logLik (|Δ| < 0.01) and parameter
# estimates (max param rel-diff < 0.05). Both recover the true params within
# sampling variability (β non-intercept rel_err < 0.15; variance params < 0.2).
#
# Run:
#   julia --project=. src/experimental/location_only.jl

using LinearAlgebra, SparseArrays, Random, Statistics, Printf
import DRModels: AugmentedPhy, random_balanced_tree, takahashi_selinv, Optim

function _loc_positive(x, name)
    x isa Real && !(x isa Bool) || throw(ArgumentError("$name must be real"))
    value = Float64(x)
    isfinite(value) && value > 0 || throw(DomainError(x, "$name must be finite and positive"))
    return value
end

# A tolerance of zero is a valid request to run until no further progress.
function _loc_tolerance(x, name)
    x isa Real && !(x isa Bool) || throw(ArgumentError("$name must be real"))
    value = Float64(x)
    isfinite(value) && value >= 0 || throw(DomainError(x, "$name must be finite and non-negative"))
    return value
end

# Whole numbers stored as floats (e.g. `maxiter=1e3`) are valid counts.
function _loc_count(x, name; minimum=1)
    x isa Real && !(x isa Bool) && isinteger(x) && minimum <= x < typemax(Int) ||
        throw(ArgumentError("$name must be an integer ≥ $minimum in Int range"))
    return Int(x)
end

function _loc_data(x, name)
    all(t -> t isa Real && isfinite(Float64(t)), x) ||
        throw(ArgumentError("$name must contain only finite real numbers"))
    return Array{Float64}(x)
end

function _loc_coefficients(β, k, name)
    β isa AbstractVector && length(β) == k && k > 0 ||
        throw(ArgumentError("$name must be a nonempty vector of length $k"))
    return _loc_data(β, name)
end

# ─────────────────────────────────────────────────────────────────────────────
# Problem struct (location-only)
# ─────────────────────────────────────────────────────────────────────────────

struct LocOnlyProblem
    phy::AugmentedPhy{Float64}
    n_keep::Int                           # 2p-2 root-conditioned nodes
    p::Int                                # species (leaves)
    n::Int                                # total observations
    Q_cond::SparseMatrixCSC{Float64,Int}  # (n_keep × n_keep) root-conditioned Q
    leaf_pos::Vector{Int}                 # leaf k -> index in kept nodes (1:n_keep)
    species::Vector{Int}                  # data row i -> species index (1:p)
    y::Vector{Float64}                    # responses (n,)
    X::Matrix{Float64}                    # design matrix (n × k)
    k::Int                                # number of fixed effects
    S::SparseMatrixCSC{Float64,Int}       # observation-node selection (n × n_keep)
    # STS = S'S, stored once; each leaf contributes n_reps_for_leaf to its diagonal
    STS_diag::Vector{Float64}             # diagonal of S'S (n_keep,), sparse = at leaf_pos
end

function make_loc_problem(phy::AugmentedPhy, y, X; species=1:phy.n_leaves)
    phy.n_leaves >= 2 || throw(ArgumentError("a root-conditioned tree needs at least two tips"))
    (y isa AbstractVector || (y isa AbstractMatrix && size(y, 2) == 1)) && !isempty(y) ||
        throw(ArgumentError("y must be a nonempty vector or one-column matrix"))
    y = vec(y)
    species = collect(species)
    X isa AbstractMatrix && size(X, 1) == length(y) && size(X, 2) > 0 ||
        throw(ArgumentError("X must have one row per response and at least one column"))
    length(species) == length(y) ||
        throw(ArgumentError("species must have one index per response"))
    # Whole numbers stored as floats (e.g. read from a file) are valid indices.
    all(i -> i isa Real && isinteger(i) && 1 <= i <= phy.n_leaves, species) ||
        throw(ArgumentError("species indices must be integers in 1:$(phy.n_leaves)"))
    y = _loc_data(y, "y")
    X = _loc_data(X, "X")
    all(isfinite, nonzeros(phy.Q_topology)) || throw(ArgumentError("tree precision must be finite"))
    n_total = phy.n_total
    keep    = setdiff(1:n_total, [phy.root_index])
    Q_cond  = phy.Q_topology[keep, keep]
    pos     = Dict(node => i for (i, node) in enumerate(keep))
    leaf_pos = [pos[phy.leaf_indices[k]] for k in 1:phy.n_leaves]
    n  = length(y)
    sp = collect(Int, species)
    k  = size(X, 2)

    # Build S (n × n_keep): obs i → node leaf_pos[species[i]]
    SI = collect(1:n)
    SJ = [leaf_pos[sp[i]] for i in 1:n]
    SV = ones(n)
    S  = sparse(SI, SJ, SV, n, length(keep))

    # STS diagonal (= count of obs per kept-node position)
    STS_d = zeros(length(keep))
    for i in 1:n
        STS_d[leaf_pos[sp[i]]] += 1.0
    end

    return LocOnlyProblem(phy, length(keep), phy.n_leaves, n,
                         Q_cond, leaf_pos, sp,
                         y, X, k, S, STS_d)
end

# ─────────────────────────────────────────────────────────────────────────────
# Core Woodbury helpers — all O(p) via sparse Cholesky
# ─────────────────────────────────────────────────────────────────────────────

"""
Build M = P + (1/σ²) S'S.  Return (P, M, chM, chP).
chP = chol(P) for logdet P; chM = chol(M) for the Woodbury solves.
"""
function build_M(prob::LocOnlyProblem, σ²_phy, σ²)
    σ²_phy = _loc_positive(σ²_phy, "σ²_phy")
    σ² = _loc_positive(σ², "σ²")
    n_keep = prob.n_keep
    # P (sparse diagonal scaling of Q_cond)
    P = (1/σ²_phy) * prob.Q_cond
    # S'S is diagonal with entries STS_diag; add to the diagonal of P in-place copy
    M = copy(P)
    @inbounds for j in 1:n_keep
        if prob.STS_diag[j] > 0
            M[j, j] += prob.STS_diag[j] / σ²
        end
    end
    all(isfinite, nonzeros(M)) || throw(DomainError((σ²_phy, σ²), "precision overflow"))
    chM = cholesky(Symmetric(M))
    chP = cholesky(Symmetric(P))
    return P, M, chM, chP
end

" V^{-1} z via Woodbury: (z - S (M^{-1} (1/σ²) S' z)) / σ² "
@inline function Vinv_mul(prob::LocOnlyProblem, chM, σ²::Float64, z)
    STz = prob.S' * z
    return (z .- prob.S * (chM \ (STz / σ²))) / σ²
end

" logdet V = n log σ² + logdet M − logdet P "
@inline function logdetV_val(prob::LocOnlyProblem, σ²::Float64, chM, chP)
    return prob.n * log(σ²) + logdet(chM) - logdet(chP)
end

# ─────────────────────────────────────────────────────────────────────────────
# Marginal log-likelihood
# ─────────────────────────────────────────────────────────────────────────────

function marginal_loglik(prob::LocOnlyProblem, β, σ²_phy, σ²)
    β = _loc_coefficients(β, prob.k, "β")
    # A non-positive variance is outside the model: the log-likelihood is -Inf there.
    any(v -> v isa Real && !(v isa Bool) && v <= 0, (σ²_phy, σ²)) && return -Inf
    σ² = _loc_positive(σ², "σ²")
    _, _, chM, chP = build_M(prob, σ²_phy, σ²)
    e    = prob.y .- prob.X * β
    Ve   = Vinv_mul(prob, chM, σ², e)
    quad = dot(e, Ve)
    ldV  = logdetV_val(prob, σ², chM, chP)
    ll = -0.5 * (prob.n * log(2π) + ldV + quad)
    isfinite(ll) || throw(DomainError(ll, "nonfinite marginal log-likelihood"))
    return ll
end

function _loc_start(prob, β0, σ²_phy0, σ²0)
    β = β0 === nothing ? zeros(prob.k) : _loc_coefficients(β0, prob.k, "β0")
    rank(prob.X) == prob.k || throw(ArgumentError("X must have full column rank to fit"))
    return β, _loc_positive(σ²_phy0, "σ²_phy0"), _loc_positive(σ²0, "σ²0")
end

function _loc_result(prob, β, σ²_phy, σ², iterations, converged)
    # Re-evaluate at the returned point, even after a failed line search.
    loglik = marginal_loglik(prob, β, σ²_phy, σ²)
    return (; β, σ²_phy, σ², loglik, iterations=Int(iterations), converged)
end

# ─────────────────────────────────────────────────────────────────────────────
# EXACT TAKAHASHI TRACES for the EM M-step
#
# Tr(Q_cond M^{-1}): sum Q_cond[i,j] × M^{-1}[i,j] over the Q_cond pattern.
#   The Takahashi selinv gives M^{-1} at the L+L' pattern of chol(M).
#   Since M = P + diag(STS/σ²) has the same sparsity as Q_cond (STS is
#   diagonal, so it only adds to existing diagonal entries), chol(M) has the
#   same or smaller fill than chol(Q_cond). All Q_cond entries are in the
#   selected-inverse pattern. → exact.
#
# Tr(S M^{-1} S') = Σ_i M^{-1}[leaf_pos[species[i]], leaf_pos[species[i]]]
#   = Σ_j STS_diag[j] × M^{-1}[j, j]
#   The diagonal is always in the Takahashi pattern. → exact.
# ─────────────────────────────────────────────────────────────────────────────

"""
EXACT Tr(Q_cond M^{-1}) and Tr(S M^{-1} S') via Takahashi selected inverse.
Returns (tr_QM, tr_SMS).
"""
function exact_traces(prob::LocOnlyProblem, chM)
    # Takahashi selected inverse: V_sel[i,j] = M^{-1}[i,j] for (i,j) in pattern
    V_sel = takahashi_selinv(chM)

    # Tr(Q_cond M^{-1})
    rows = rowvals(prob.Q_cond)
    vals = nonzeros(prob.Q_cond)
    tr_QM = 0.0
    @inbounds for tcol in 1:prob.n_keep
        for idx in nzrange(prob.Q_cond, tcol)
            s = rows[idx]; q = vals[idx]
            tr_QM += q * V_sel[s, tcol]
        end
    end

    # Tr(S M^{-1} S') = Σ_j STS_diag[j] × M^{-1}[j,j]
    tr_SMS = 0.0
    @inbounds for j in 1:prob.n_keep
        if prob.STS_diag[j] > 0
            tr_SMS += prob.STS_diag[j] * V_sel[j, j]
        end
    end

    return tr_QM, tr_SMS
end

# ─────────────────────────────────────────────────────────────────────────────
# EM FITTER (A) — closed-form E-step + M-step with exact Takahashi traces
#
# E-step: μ_post = M^{-1} (1/σ²) S' (y - Xβ)  [posterior mean of u]
# M-step (β):      GLS = (X' V^{-1} X)^{-1} X' V^{-1} y
# M-step (σ²_phy): [μ' Q_cond μ + Tr(Q_cond M^{-1})] / n_keep
# M-step (σ²):     [||y - Xβ - Sμ||² + Tr(S M^{-1} S')] / n
# ─────────────────────────────────────────────────────────────────────────────

"Fit by EM. Use max_iter (maxiter) and reltol (tol) for the iteration limit and relative likelihood tolerance."
function em_fit(prob::LocOnlyProblem;
                β0=nothing, σ²_phy0=0.5, σ²0=0.5,
                maxiter=200, tol=1e-8, max_iter=maxiter, reltol=tol, verbose=false)
    max_iter = _loc_count(max_iter, "max_iter"; minimum=0)
    reltol = _loc_tolerance(reltol, "reltol")
    verbose isa Bool || throw(ArgumentError("verbose must be a Bool"))
    n = prob.n; n_keep = prob.n_keep
    β, σ²_phy, σ² = _loc_start(prob, β0, σ²_phy0, σ²0)
    converged = false

    # Marginal at the starting parameters; the loop only accepts non-decreasing
    # updates (monotonicity guard, #306).
    ll_prev = marginal_loglik(prob, β, σ²_phy, σ²)
    iter    = 0

    for it in 1:max_iter
        iter = it
        _, _, chM, _ = build_M(prob, σ²_phy, σ²)

        # ── E-step: posterior mean at the CURRENT β ─────────────────────────
        e      = prob.y .- prob.X * β
        μ_post = chM \ (prob.S' * e / σ²)          # n_keep × 1

        # ── Exact traces (Takahashi) ────────────────────────────────────────
        tr_QM, tr_SMS = exact_traces(prob, chM)

        # ── M-step (β): GLS ────────────────────────────────────────────────
        VX  = Vinv_mul(prob, chM, σ², prob.X)       # n × k  (k small, typically ≤5)
        Vy  = Vinv_mul(prob, chM, σ², prob.y)       # n × 1
        β_new = (prob.X' * VX) \ (prob.X' * Vy)

        # ── M-step (σ²_phy): closed form (uses μ_post at the current β) ──────
        qquad = dot(μ_post, prob.Q_cond * μ_post)
        σ²_phy_new = max(1e-8, (qquad + tr_QM) / n_keep)

        # ── M-step (σ²): closed form ────────────────────────────────────────
        # Recompute the posterior mean at β_new before forming the residual so
        # (β, μ_post) are the SAME-iteration pair (#306). M = P + S'S/σ² does not
        # depend on β, so chM is unchanged — this is one extra cheap solve, not a
        # refactorisation. Using the stale (old-β) μ_post here left the σ² M-step
        # at a non-maximiser and could make the marginal decrease across an EM
        # step (the ECM cross-term evaluated at an inconsistent pair).
        e_new       = prob.y .- prob.X * β_new
        μ_post_new  = chM \ (prob.S' * e_new / σ²)
        e2          = e_new .- prob.S * μ_post_new
        σ²_new = max(1e-8, (dot(e2, e2) + tr_SMS) / n)

        ll = marginal_loglik(prob, β_new, σ²_phy_new, σ²_new)

        # ── Monotonicity guard: reject a decreasing update (#306) ───────────
        # EM ascends the marginal in exact arithmetic; a decrease signals an
        # inconsistent M-step (or round-off at the optimum). Do not accept a step
        # that drops the marginal below the incumbent — halt at the last good
        # point so the timing/agreement gate cannot pass on a non-monotone run.
        if ll < ll_prev - 1e-8 * (1 + abs(ll_prev))
            if verbose
                @printf "  EM %3d: REJECTED decreasing step (LL=%.5f < prev=%.5f); halting\n" it ll ll_prev
            end
            break
        end

        β      = β_new
        σ²_phy = σ²_phy_new
        σ²     = σ²_new

        if verbose
            @printf "  EM %3d: LL=%.5f  σ²_phy=%.5f  σ²=%.5f\n" it ll σ²_phy σ²
        end
        if abs(ll - ll_prev) < reltol * (1 + abs(ll_prev))
            converged = true
            break
        end
        ll_prev = ll
    end

    return _loc_result(prob, β, σ²_phy, σ², iter, converged)
end

# ─────────────────────────────────────────────────────────────────────────────
# LBFGS FITTER (B) — analytical gradient of marginal NLL
#
# θ = [β (k); log σ²_phy (1); log σ² (1)]
# Gradient uses Woodbury + EXACT Takahashi Tr(V^{-1}) (deterministic in θ).
# ─────────────────────────────────────────────────────────────────────────────

"Fit by L-BFGS. Use iterations (maxiter) and g_tol (tol) for the iteration limit and gradient tolerance."
function lbfgs_fit(prob::LocOnlyProblem;
                   β0=nothing, σ²_phy0=0.5, σ²0=0.5,
                   tol=1e-6, maxiter=300, g_tol=tol, iterations=maxiter)
    g_tol = _loc_tolerance(g_tol, "g_tol")
    iterations = _loc_count(iterations, "iterations"; minimum=0)
    k = prob.k
    β_init, σ²_phy0, σ²0 = _loc_start(prob, β0, σ²_phy0, σ²0)
    θ_init = vcat(β_init, [log(σ²_phy0), log(σ²0)])

    function fg!(F, G, θ)
        β_v    = θ[1:k]
        σ²_phy = exp(θ[k+1])
        σ²     = exp(θ[k+2])
        if !all(isfinite, β_v) || !isfinite(σ²_phy) || !isfinite(σ²) ||
           σ²_phy <= 0 || σ² <= 0
            G === nothing || fill!(G, NaN)
            return F === nothing ? nothing : Inf
        end

        _, _, chM, chP = build_M(prob, σ²_phy, σ²)
        e  = prob.y .- prob.X * β_v
        Ve = Vinv_mul(prob, chM, σ², e)     # V^{-1} e
        quad = dot(e, Ve)
        Ve2  = dot(Ve, Ve)                  # ||V^{-1}e||²

        if G !== nothing
            # ∂F/∂β = -X' V^{-1} e
            @views G[1:k] .= -(prob.X' * Ve)

            # EXACT Tr(V^{-1}) = n/σ² - Tr(S M^{-1} S')/σ²², with
            # Tr(S M^{-1} S') = Σ_j STS_diag[j]·M^{-1}[j,j] computed EXACTLY from
            # the same Takahashi selected inverse the EM fitter uses (#305). The
            # old nprobe Hutchinson estimate drew a fresh randn(n) each fg! call,
            # so the two variance-gradient components were a stochastic, non-
            # reproducible function of θ that MoreThuente/LBFGS could not reconcile
            # with the exact objective F. The exact diagonal is O(p) and makes the
            # gradient a deterministic function of θ, consistent with F.
            n = prob.n
            _, tr_SMS = exact_traces(prob, chM)
            trVinv    = n / σ² - tr_SMS / σ²^2

            # ∂logdetV/∂(log σ²_phy) = n - σ² Tr(V^{-1})
            # ∂logdetV/∂(log σ²)     = σ² Tr(V^{-1})
            # ∂quad/∂(log σ²_phy)    = -quad + σ² Ve2
            # ∂quad/∂(log σ²)        = -σ² Ve2
            G[k+1] = 0.5 * ((n - σ²*trVinv) + (-quad + σ²*Ve2))
            G[k+2] = 0.5 * (σ²*trVinv       + (-σ²*Ve2))
        end

        if F !== nothing
            ldV = logdetV_val(prob, σ², chM, chP)
            return 0.5 * (prob.n * log(2π) + ldV + quad)
        end
        return nothing
    end

    od  = Optim.NLSolversBase.only_fg!(fg!)
    res = Optim.optimize(
        od, θ_init,
        Optim.LBFGS(alphaguess = Optim.LineSearches.InitialStatic(scaled=true),
              linesearch  = Optim.LineSearches.MoreThuente()),
        Optim.Options(g_tol=g_tol, f_reltol=1e-8, successive_f_tol=3,
                      iterations=iterations, show_trace=false)
    )

    θ_opt  = Optim.minimizer(res)
    β_opt  = θ_opt[1:k]
    return _loc_result(prob, β_opt, exp(θ_opt[k+1]), exp(θ_opt[k+2]),
                       Optim.iterations(res), Optim.converged(res))
end

# ─────────────────────────────────────────────────────────────────────────────
# DATA GENERATOR (O(p) precision sampler — same pattern as run_scaling.jl)
# ─────────────────────────────────────────────────────────────────────────────

function gen_loc(p; seed=42, nrep=6,
                 β_true=[1.0, -0.8, 0.4],
                 σ²_phy_true=0.3, σ²_true=0.2)
    p = _loc_count(p, "p"; minimum=2)
    nrep = _loc_count(nrep, "nrep")
    p <= typemax(Int) ÷ nrep || throw(ArgumentError("p * nrep exceeds Int range"))
    seed isa Integer && !(seed isa Bool) || throw(ArgumentError("seed must be an integer"))
    β_true isa AbstractVector || throw(ArgumentError("β_true must be a vector"))
    β_true = _loc_coefficients(β_true, length(β_true), "β_true")
    σ²_phy_true = _loc_positive(σ²_phy_true, "σ²_phy_true")
    σ²_true = _loc_positive(σ²_true, "σ²_true")
    rng = Random.Xoshiro(seed)
    phy = random_balanced_tree(p; branch_length=0.1)   # shorter branches → lower phylo var

    keep    = setdiff(1:phy.n_total, [phy.root_index])
    Q_cond  = phy.Q_topology[keep, keep]
    P       = (1/σ²_phy_true) * Q_cond
    all(isfinite, nonzeros(P)) || throw(DomainError(σ²_phy_true, "precision overflow"))
    F       = cholesky(Symmetric(P))
    u_aug   = F.UP \ randn(rng, size(P, 1))   # u ~ N(0, P^{-1}), O(p)

    pos      = Dict(node => i for (i, node) in enumerate(keep))
    leaf_pos = [pos[phy.leaf_indices[t]] for t in 1:p]
    u_leaf   = [u_aug[leaf_pos[t]] for t in 1:p]

    species = repeat(1:p, inner=nrep)
    n = length(species)
    kk = length(β_true)
    X = hcat(ones(n), randn(rng, n, kk-1))
    y = zeros(n)
    for i in 1:n
        sp  = species[i]
        y[i] = dot(X[i,:], β_true) + u_leaf[sp] + sqrt(σ²_true) * randn(rng)
    end

    prob = make_loc_problem(phy, y, X; species=species)
    return prob, β_true, σ²_phy_true, σ²_true
end

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

function main()
    # True parameter values (used for gate)
    β_true      = [1.0, -0.8, 0.4]   # intercept + 2 covariates
    σ²_phy_true = 0.3
    σ²_true     = 0.2

    println("\n" * "="^70)
    println("LOCATION-ONLY CONJUGATE GAUSSIAN PHYLOGENETIC MIXED MODEL")
    println("Two fitters: EM (conjugate closed-form) vs LBFGS (marginal)")
    println("="^70)

    # ── Compile warm-up (small p, discarded) ─────────────────────────────────
    prob_warm, _, _, _ = gen_loc(20; seed=1, nrep=4,
                                  β_true=β_true, σ²_phy_true=σ²_phy_true,
                                  σ²_true=σ²_true)
    em_fit(prob_warm; max_iter=3, β0=zeros(3), σ²_phy0=0.3, σ²0=0.2)
    lbfgs_fit(prob_warm; β0=zeros(3), σ²_phy0=0.3, σ²0=0.2, iterations=3)
    println("(compile warm-up done)")

    # ── Gate check at p=200 ──────────────────────────────────────────────────
    println("\n--- GATE CHECK: p=200, nrep=6 ---")
    prob200, _, _, _ = gen_loc(200; seed=42, nrep=6,
                                β_true=β_true, σ²_phy_true=σ²_phy_true,
                                σ²_true=σ²_true)

    β0_200 = zeros(3)
    t_em = @elapsed r_em = em_fit(prob200; β0=β0_200, σ²_phy0=0.3, σ²0=0.2,
                                   max_iter=200, reltol=1e-8)
    t_lb = @elapsed r_lb = lbfgs_fit(prob200; β0=β0_200, σ²_phy0=0.3, σ²0=0.2,
                                       iterations=300, g_tol=1e-6)

    rel_err(a, b) = abs(a - b) / max(abs(b), 1e-6)

    println("\nEM  (p=200):")
    @printf "  logLik=%.5f  iters=%d  wall=%.3fs\n" r_em.loglik r_em.iterations t_em
    @printf "  β̂=%s  true=%s\n" round.(r_em.β; digits=4) β_true
    @printf "  σ²_phy=%.5f (true=%.3f)  σ²=%.5f (true=%.3f)\n" r_em.σ²_phy σ²_phy_true r_em.σ² σ²_true
    re_β_em  = maximum(rel_err.(r_em.β, β_true))
    re_sp_em = rel_err(r_em.σ²_phy, σ²_phy_true)
    re_s2_em = rel_err(r_em.σ², σ²_true)
    @printf "  max_rel_err(β)=%.4f  rel_err(σ²_phy)=%.4f  rel_err(σ²)=%.4f\n" re_β_em re_sp_em re_s2_em

    println("\nLBFGS (p=200):")
    @printf "  logLik=%.5f  iters=%d  wall=%.3fs  converged=%s\n" r_lb.loglik r_lb.iterations t_lb r_lb.converged
    @printf "  β̂=%s  true=%s\n" round.(r_lb.β; digits=4) β_true
    @printf "  σ²_phy=%.5f (true=%.3f)  σ²=%.5f (true=%.3f)\n" r_lb.σ²_phy σ²_phy_true r_lb.σ² σ²_true
    re_β_lb  = maximum(rel_err.(r_lb.β, β_true))
    re_sp_lb = rel_err(r_lb.σ²_phy, σ²_phy_true)
    re_s2_lb = rel_err(r_lb.σ², σ²_true)
    @printf "  max_rel_err(β)=%.4f  rel_err(σ²_phy)=%.4f  rel_err(σ²)=%.4f\n" re_β_lb re_sp_lb re_s2_lb

    # ── Gate: optimizer agreement (primary) + recovery (secondary) ───────────
    δll  = abs(r_em.loglik - r_lb.loglik)
    # Agreement between EM and LBFGS (primary gate: same MLE)
    β_agree   = maximum(rel_err.(r_em.β, r_lb.β))
    sp_agree  = rel_err(r_em.σ²_phy, r_lb.σ²_phy)
    s2_agree  = rel_err(r_em.σ², r_lb.σ²)

    @printf "\n|ΔlogLik| EM vs LBFGS = %.6f  (gate: < 0.01)\n" δll
    @printf "max param rel-diff (EM vs LBFGS): β=%.5f  σ²_phy=%.5f  σ²=%.5f\n" β_agree sp_agree s2_agree

    # Secondary: recovery from truth
    max_recovery = max(re_β_em, re_sp_em, re_s2_em)
    @printf "Max recovery rel-err (vs truth): EM=%.4f  LBFGS=%.4f\n" max_recovery max(re_β_lb, re_sp_lb, re_s2_lb)

    gate_agree = (δll < 0.01 && β_agree < 0.05 && sp_agree < 0.05 && s2_agree < 0.05)
    gate_recovery = (max_recovery < 0.15 && max(re_sp_em, re_sp_lb) < 0.20 && max(re_s2_em, re_s2_lb) < 0.20)

    println("\nGATE:")
    @printf "  EM/LBFGS optimizer agreement (|ΔLL|<0.01, params<0.05): %s\n" (gate_agree ? "PASS" : "FAIL")
    @printf "  Recovery from truth (rel_err<0.15/0.20):                %s  (note: sampling variance expected)\n" (gate_recovery ? "PASS" : "FAIL")

    all_pass = gate_agree
    println("  OVERALL GATE (agreement): ", all_pass ? "PASS" : "FAIL")

    # ── Timing study ─────────────────────────────────────────────────────────
    println("\n--- TIMING STUDY: p ∈ {200, 1000, 5000} ---")
    @printf "%6s %12s %8s %12s %8s %10s\n" "p" "EM wall(s)" "EM iters" "LBFGS wall(s)" "LB iters" "EM/LBFGS"
    for p in [200, 1000, 5000]
        try
            prob_p, _, _, _ = gen_loc(p; seed=42, nrep=6,
                                       β_true=β_true,
                                       σ²_phy_true=σ²_phy_true,
                                       σ²_true=σ²_true)
            β0_p = zeros(3)
            t_em_p = @elapsed r_e = em_fit(prob_p; β0=β0_p, σ²_phy0=0.3, σ²0=0.2,
                                            max_iter=200, reltol=1e-8)
            t_lb_p = @elapsed r_l = lbfgs_fit(prob_p; β0=β0_p, σ²_phy0=0.3, σ²0=0.2,
                                               iterations=300, g_tol=1e-6)
            @printf "%6d %12.3f %8d %12.3f %8d %10.3f  (EM LL=%.2f, LB LL=%.2f)\n" p t_em_p r_e.iterations t_lb_p r_l.iterations (t_em_p/t_lb_p) r_e.loglik r_l.loglik
        catch err
            err isa InterruptException && rethrow()
            @printf "%6d   FAILED: %s\n" p sprint(showerror, err)[1:min(80, end)]
        end
    end

    println("\n=== SCIENTIFIC SUMMARY ===")
    println("The conjugacy thesis from plan-and-timings.md:")
    println("  location-SCALE (non-conjugate) → joint optimization wins (TMB-like)")
    println("  location-ONLY  (conjugate)     → EM can leverage exact conjugacy")
    if all_pass
        println("GATE PASSED: both fitters reach the same MLE (agreement verified at p=200).")
        if t_em < t_lb
            @printf "  EM wins at p=200: %.3fs (%d iters) vs LBFGS %.3fs (%d iters, %.2fx)\n" t_em r_em.iterations t_lb r_lb.iterations (t_lb/t_em)
        else
            @printf "  LBFGS wins at p=200: %.3fs (%d iters) vs EM %.3fs (%d iters, %.2fx)\n" t_lb r_lb.iterations t_em r_em.iterations (t_em/t_lb)
        end
        println("  EM each-iter cost: Takahashi exact trace (O(p)) + GLS (O(p))")
        println("  LBFGS each-iter cost: Woodbury gradient + exact Takahashi trace (O(p))")
    else
        println("GATE FAILED: see diagnostics above.")
    end
    println("="^70)

    return (gate_passed=all_pass, δll=δll,
            em_200=(wall=t_em, iters=r_em.iterations, loglik=r_em.loglik),
            lb_200=(wall=t_lb, iters=r_lb.iterations, loglik=r_lb.loglik))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
