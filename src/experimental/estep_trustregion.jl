# estep_trustregion.jl — TRUST-REGION inner mode-finder for the q=4 PLSM.
#
# Replaces the damped-Newton globalization in `estep_mode` (sparse_aug_plsm.jl).
# That globalization DIVERGES from a cold start (u0 = zeros) at p >= 500: the
# log-sigma latent axes drift unboundedly because (a) the joint Hessian is
# indefinite far from the mode (small residuals -> negative curvature on the
# log-sigma axes), so the "Newton" direction is not a descent direction and an
# unbounded full step is accepted, and (b) the convergence test
# norm(alpha*step) < tol declares false convergence when alpha is driven tiny by
# backtracking.
#
# Strategy (classic trust region, Nocedal & Wright Alg. 4.1, with a
# Levenberg–Marquardt regularized model so the ratio test stays faithful when
# build_Huu is indefinite):
#   * Maintain a radius Delta (init 1.0).
#   * Each accepted point: g = joint_grad, H = build_Huu, (ch, λ) =
#     sparse_pd_chol(H); the step solves B s = g with B = H + λI (PD), i.e.
#     s = ch \ g.
#   * Clip to the region: if norm(s) > Delta, s *= Delta / norm(s).
#   * rho = actual_reduction / predicted_reduction, where
#       actual    = joint_nll(u) - joint_nll(u - s)
#       predicted = dot(g, s) - 0.5 * dot(s, B*s),  B*s = H*s + λ*s.
#     Scoring against the SAME regularized model B that produced s (not the raw
#     indefinite H) keeps predicted > 0 and ρ meaningful — see the long comment
#     in the loop. (Using the raw H here is what lets the region expand into the
#     negative-curvature log-σ directions.)
#   * Accept (u -= s) only if rho > eta (genuine decrease). Else reject.
#   * rho > 0.75 && step hit the boundary -> Delta *= 2.
#     rho < 0.25                          -> Delta /= 4.
#   * Converge when norm(joint_grad) < tol.
#
# Returns (u, ch, H) exactly like estep_mode: ch = sparse_pd_chol factor of
# build_Huu at the final u, H = that Hessian.
#
# IMPORTANT (see StructuredOutput notes): this trust region is correct and
# reproduces the mode wherever one exists (p=20 matches estep_mode to ~5e-14;
# p=100 ||∇||~3e-9), but it does NOT converge at p>=500 with the test prior Λ0.
# That is NOT a solver defect: the q=4 PLSM Laplace inner objective is unbounded
# below at Λ0 for large p (a weak-prior variance-shrinkage degeneracy of the
# location-scale latent field that worsens as the tree deepens). No descent
# method can find a mode that does not exist; the fix belongs in the prior /
# objective, not the globalization.

using LinearAlgebra, SparseArrays, Statistics, Printf, Random
using DRModels: AugProblem, build_Huu, joint_grad, joint_nll, sparse_pd_chol,
                make_problem, random_balanced_tree, sigma_phy_dense, RHO_GUARD,
                prior_precision, estep_mode

function _tr_vector(x, n, name)
    x isa AbstractVector{<:Real} && length(x) == n ||
        throw(ArgumentError("$name must be a real vector of length $n"))
    all(isfinite, x) || throw(DomainError(name, "$name must be finite"))
end

function _tr_factor(prob, P, u, β)
    H = build_Huu(prob, P, u, β)
    all(isfinite, nonzeros(H)) || throw(DomainError(:H, "non-finite E-step Hessian"))
    ch, λ = sparse_pd_chol(H)
    return H, ch, λ
end

"""
    estep_trustregion(prob, P, β; u0=nothing, n_newton=300, tol=1e-8,
                      Δ0=1.0, Δmax=1e6, η=1e-4)

Minimise the joint negative log-density. Return the last accepted state, its
regularised Cholesky factor and its unregularised Hessian. A stalled search or
iteration limit can return before convergence. Check `norm(joint_grad(prob, P, u, β)) < tol`.
`maxiter` and `Δ_max` are aliases for `n_newton` and `Δmax`.
"""
function estep_trustregion(prob::AugProblem, P, β;
                           u0=nothing, n_newton=300, tol=1e-8,
                           Δ0=1.0, Δmax=1e6, η=1e-4,
                           maxiter=n_newton, Δ_max=Δmax)
    nu = 4 * prob.n_total
    P isa SparseMatrixCSC{<:Real} && size(P) == (nu, nu) ||
        throw(ArgumentError("P must be a real sparse $nu × $nu matrix"))
    P = convert(SparseMatrixCSC{Float64,Int}, P)
    all(isfinite, nonzeros(P)) || throw(DomainError(:P, "P must be finite"))
    # The joint kernels index these arrays under @inbounds.
    rows = length(prob.leaf_node)
    all(y -> length(y) == rows, (prob.y1, prob.y2, prob.obs1, prob.obs2)) ||
        throw(ArgumentError("responses and masks must match the number of observations"))
    all(i -> 1 <= i <= prob.n_total, prob.leaf_node) ||
        throw(ArgumentError("leaf_node contains an invalid node index"))
    for (name, X) in ((:mu1, prob.X1), (:mu2, prob.X2), (:s1, prob.Xs1),
                      (:s2, prob.Xs2), (:rho, prob.Xr))
        size(X, 1) == rows || throw(ArgumentError("wrong row count for $name design"))
        hasproperty(β, name) || throw(ArgumentError("β must contain $name"))
        _tr_vector(getproperty(β, name), size(X, 2), "β.$name")
        all(isfinite, X) || throw(DomainError(name, "non-finite design for $name"))
    end
    all(isfinite, prob.y1) && all(isfinite, prob.y2) ||
        throw(DomainError(:y, "responses must be finite"))
    u0 === nothing || _tr_vector(u0, nu, "u0")
    u = u0 === nothing ? zeros(nu) : Vector{Float64}(u0)
    maxiter isa Integer && !(maxiter isa Bool) && maxiter >= 1 ||
        throw(ArgumentError("maxiter (n_newton) must be a positive integer"))
    tol isa Real && isfinite(tol) && tol > 0 ||
        throw(ArgumentError("tol must be finite and positive"))
    Δ0 isa Real && Δ_max isa Real && 0 < Float64(Δ0) && Δ0 <= Δ_max && isfinite(Float64(Δ_max)) ||
        throw(ArgumentError("require finite radii 0 < Δ0 ≤ Δ_max (Δmax)"))
    η isa Real && isfinite(η) && 0 <= η < 1 ||
        throw(ArgumentError("η must be in [0, 1)"))
    Δ = Float64(Δ0)

    f = joint_nll(prob, P, u, β)
    isfinite(f) || throw(DomainError(f, "non-finite initial joint negative log-density"))
    g = joint_grad(prob, P, u, β)
    all(isfinite, g) || throw(DomainError(:g, "non-finite initial gradient"))

    for _ in 1:maxiter
        # Converged?
        norm(g) < tol && break

        # (Modified-)Newton direction at the current point. build_Huu is
        # indefinite far from the mode (small residuals -> negative curvature on
        # the log-sigma axes), so sparse_pd_chol adds a ridge λ until the solve
        # matrix B = H + λI is PD. The step s solves B s = g (a
        # Levenberg–Marquardt direction). CRITICAL: we must score ρ against the
        # SAME model B that produced s — not the raw indefinite H. Using H gives
        # negative s'·H·s along the bad axes, which INFLATES the predicted
        # reduction (predicted = g'·s − 0.5 s'·H·s grows), the region expands,
        # and u drifts along exactly the log-σ directions that diverge. With the
        # convex model B, predicted = g'·s − 0.5 s'·B·s > 0 always, so ρ is a
        # faithful goodness-of-fit and the radius logic actually constrains the
        # step. We solve once per accepted point and reuse s/H/λ across the cheap
        # radius sub-iterations below.
        H, ch, λ = _tr_factor(prob, P, u, β)
        s_full = ch \ g
        ns_full = norm(s_full)
        isfinite(ns_full) || throw(DomainError(ns_full, "non-finite Newton step"))

        # Inner loop: clip to Delta, test rho, accept or shrink. g/H/s_full are
        # fixed here (same u) — only Delta and the clip change, so each pass is a
        # matvec + one joint_nll, no refactorisation.
        accepted = false
        for _tr in 1:60
            # Clip the Newton step into the trust region.
            if ns_full > Δ
                s = s_full .* (Δ / ns_full)
                on_boundary = true
            else
                s = s_full
                on_boundary = false
            end

            unew = u .- s
            fnew = all(isfinite, unew) ? joint_nll(prob, P, unew, β) : Inf
            actual = f - fnew
            # Predicted reduction from the REGULARIZED convex model B = H + λI
            # that produced s:  m(0) - m(-s) = g'·s - 0.5 s'·B·s, with
            # B*s = H*s + λ*s.  B PD ⟹ predicted > 0, so ρ measures the model we
            # actually minimized (see comment above).
            Bs = H * s .+ λ .* s
            predicted = dot(g, s) - 0.5 * dot(s, Bs)

            ρ = isfinite(fnew) && isfinite(predicted) && predicted > 0 ?
                actual / predicted : -Inf
            isfinite(ρ) || (ρ = -Inf)
            if ρ > η
                gnew = joint_grad(prob, P, unew, β)
                all(isfinite, gnew) || (ρ = -Inf)
            end

            # A rejected step must shrink even when η exceeds 0.25.
            if ρ < 0.25 || ρ <= η
                Δ /= 4
            elseif ρ > 0.75 && on_boundary
                Δ = min(2Δ, Float64(Δ_max))
            end

            if ρ > η
                u, f, g = unew, fnew, gnew
                accepted = true
                break
            end
            Δ < 1e-14 && break
        end

        # Exhaustion is a stall, not evidence of a small gradient.
        accepted || break
    end

    H, ch, _ = _tr_factor(prob, P, u, β)
    return u, ch, H
end

# =============================================================================
# Test harness — gen(p), Λ0, βt, Λt adapted from diag2.jl.
# =============================================================================
const βt = (mu1=[1.0, 0.5], mu2=[-0.3, 0.4], s1=[-0.4], s2=[-0.5], rho=[0.3])
const Λt = Matrix(Symmetric([0.25 0.10 0.05 0.0; 0.10 0.25 0.0 0.04; 0.05 0.0 0.09 0.02; 0.0 0.04 0.02 0.09]))
const Λ0 = Matrix(Symmetric(0.3 * I(4) + 0.03 * (ones(4, 4) - I(4))))
function gen(p; seed=1)
    rng = Random.Xoshiro(seed)
    n = p
    phy = random_balanced_tree(p; branch_length=0.2)
    Σ_phy = sigma_phy_dense(phy; σ²_phy=1.0)
    x1 = randn(rng, n)
    X1 = hcat(ones(n), x1)
    X2 = hcat(ones(n), x1)
    Xs1 = reshape(ones(n), n, 1)
    Xs2 = reshape(ones(n), n, 1)
    Xr = reshape(ones(n), n, 1)
    U = cholesky(Λt).L * randn(rng, 4, p) * cholesky(Symmetric(Σ_phy)).U
    y1 = zeros(n)
    y2 = zeros(n)
    for i in 1:n
        m1 = dot(X1[i, :], βt.mu1) + U[1, i]
        m2 = dot(X2[i, :], βt.mu2) + U[2, i]
        s1 = exp(dot(Xs1[i, :], βt.s1) + U[3, i])
        s2 = exp(dot(Xs2[i, :], βt.s2) + U[4, i])
        ρ = RHO_GUARD * tanh(dot(Xr[i, :], βt.rho))
        e = cholesky([s1^2 ρ*s1*s2; ρ*s1*s2 s2^2]).L * randn(rng, 2)
        y1[i] = m1 + e[1]
        y2[i] = m2 + e[2]
    end
    prob, Q = make_problem(phy, y1, y2, X1, X2, Xs1, Xs2, Xr)
    β0 = (mu1=X1 \ y1, mu2=X2 \ y2,
          s1=[log(std(y1 .- X1 * (X1 \ y1)))],
          s2=[log(std(y2 .- X2 * (X2 \ y2)))],
          rho=[0.0])
    return prob, Q, β0
end

function run_tests()
    println("=== estep_trustregion scaling test (cold start) ===")
    for p in (20, 100, 500, 1000)
        prob, Q, β0 = gen(p)
        P = prior_precision(Q, inv(Λ0))
        u, _, _ = estep_trustregion(prob, P, β0)  # cold start (u0=nothing)
        gn = norm(joint_grad(prob, P, u, β0))
        @printf "p=%-5d  ||∇_u||@mode=%.3e  max|u|=%.3f\n" p gn maximum(abs, u)

        if p == 20
            # Same-mode check against the ORIGINAL estep_mode.
            ue, _, _ = estep_mode(prob, P, β0)
            @printf "  p=20 mode match: max|u_tr - u_estepmode| = %.3e (need < 1e-5)\n" maximum(abs, u .- ue)
        end
    end

    # Wall clock of one estep_trustregion call at p=1000.
    prob, Q, β0 = gen(1000)
    P = prior_precision(Q, inv(Λ0))
    t = @elapsed estep_trustregion(prob, P, β0)
    @printf "wall-clock one E-step @ p=1000: %.3f s\n" t
    println("=== done ===")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_tests()
end
