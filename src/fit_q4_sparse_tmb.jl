# fit_q4_sparse_tmb.jl — SPARSE "TMB-like" exact-gradient fit of the q=4 PLSM.
#
# Combines two ALREADY-VALIDATED ingredients (do not modify either):
#   (A) the DENSE exact implicit-function-theorem gradient of the Laplace
#       marginal (fit_q4_tmbgrad.jl `marginal_and_exact_grad`, Check C = 6.5e-9);
#   (B) the SPARSE augmented-state Laplace foundation (sparse_aug_plsm.jl /
#       sparse_em_fit.jl, Checkpoint 3 == dense oracle to 1e-10).
#
# The marginal NLL we minimise (drmTMB's ML objective; see laplace_ll):
#     L(θ) = jn(û,θ) + 0.5·logdet H_uu(û,θ) − 0.5·logdet P(θ)
# with logLik = −L. û = inner Newton mode (frozen). The gradient is
#     dL/dθ = ∇_θ[ jn + 0.5 logdetH − 0.5 logdetP ]|_{û frozen}   (cheap)
#           − ∇_θ[ (∇_u jn)' · w ]|_{û, w frozen}                  (implicit)
# where v = 0.5·∇_u logdet H, w = H⁻¹ v (implicit term = (dû/dθ)'·v with
# dû/dθ = −H⁻¹ ∂²jn/∂u∂θ). This mirrors fit_q4_tmbgrad.jl exactly.
#
# Sparse subtleties (H_uu is CHOLMOD — ForwardDiff.Dual does NOT flow through it):
#   • the cheap logdet-H θ-derivative is computed ANALYTICALLY via
#     ∂logdetH/∂θ_k = tr(H⁻¹ ∂H/∂θ_k), using Takahashi selected-inverse entries
#     of H⁻¹ (O(p)); NOT dense ForwardDiff over a dense H (the 229 s mistake).
#   • the cheap logdet-P θ-derivative is analytic: logdetP = const − N·logdet Λ,
#     so −0.5 logdetP contributes via a dense 4×4 logdet (AD-friendly).
#   • everything else (∇_θ jn, the step-5 correction, ∇_u logdetH via Takahashi)
#     is single-level AD or a Takahashi trace — no CHOLMOD in any AD path.
#
# θ layout = [β(7); lc(10)] = 17, lc = log-Cholesky of the 4×4 Λ (lc_to_Λ /
# Λ_to_lc from fit_ml_q4.jl). β = (mu1[k1], mu2[k2], s1[ks1], s2[ks2], rho[kr]).
#
# Run the verification + fit drivers from check_sparse_tmb.jl / run_*.jl.

using LinearAlgebra, SparseArrays, ForwardDiff, Statistics, Printf, Optim
include(joinpath(@__DIR__, "fit_ml_q4.jl"))   # pulls sparse_em_fit -> sparse_aug_plsm; lc_to_Λ, Λ_to_lc, make_problem

# -----------------------------------------------------------------------------
# θ pack / unpack against an AugProblem's design widths.
# -----------------------------------------------------------------------------

"Column widths (k1,k2,ks1,ks2,kr) of the five design matrices."
beta_widths(prob::AugProblem) =
    (size(prob.X1, 2), size(prob.X2, 2), size(prob.Xs1, 2), size(prob.Xs2, 2), size(prob.Xr, 2))

"Total θ length = sum(beta widths) + 10 (log-Cholesky Λ)."
function theta_len(prob::AugProblem)
    k1, k2, ks1, ks2, kr = beta_widths(prob)
    return k1 + k2 + ks1 + ks2 + kr + 10
end

"Slice θ into a β NamedTuple and the 10-vector lc (eltype follows θ)."
function unpack_theta(prob::AugProblem, θ::AbstractVector{T}) where {T}
    k1, k2, ks1, ks2, kr = beta_widths(prob)
    o1 = 0; o2 = k1; o3 = o2 + k2; o4 = o3 + ks1; o5 = o4 + ks2; o6 = o5 + kr
    β = (mu1 = θ[o1+1:o1+k1], mu2 = θ[o2+1:o2+k2], s1 = θ[o3+1:o3+ks1],
         s2 = θ[o4+1:o4+ks2], rho = θ[o5+1:o5+kr])
    lc = θ[o6+1:o6+10]
    return β, lc
end

"Build a Float64 θ from a β NamedTuple and a Λ matrix."
pack_theta(β, Λ) = vcat(β.mu1, β.mu2, β.s1, β.s2, β.rho, Λ_to_lc(Λ))

function _first_nonfinite_index(x)
    vals = x isa SparseMatrixCSC ? nonzeros(x) : x
    for (idx, val) in pairs(vals)
        val isa Number || continue
        isfinite(val) || return idx
    end
    return nothing
end

function _diag_scalar(x)
    x isa Number || return nothing
    return isfinite(x) ? Float64(x) : x
end

function _q4_diag_record!(rows, first_bad::Base.RefValue, stage::Symbol;
                          value = nothing, finite = nothing, index = nothing,
                          message::AbstractString = "")
    idx = index
    ok = if finite === nothing
        if value === nothing
            true
        elseif value isa Number
            isfinite(value)
        else
            idx = _first_nonfinite_index(value)
            idx === nothing
        end
    else
        Bool(finite)
    end
    !ok && idx === nothing && value !== nothing && (idx = _first_nonfinite_index(value))
    row = (stage = stage, ok = ok, finite = ok, value = _diag_scalar(value),
           index = idx, message = String(message))
    push!(rows, row)
    !ok && first_bad[] === nothing && (first_bad[] = row)
    return ok
end

function _q4_diag_exception!(rows, first_bad::Base.RefValue, stage::Symbol, err)
    row = (stage = stage, ok = false, finite = false, value = nothing,
           index = nothing, message = sprint(showerror, err))
    push!(rows, row)
    first_bad[] === nothing && (first_bad[] = row)
    return false
end

"""
    q4_marginal_diagnostic(prob, Q_cond, theta; u0=nothing, n_newton=40,
                           gradient=false)

Developer diagnostic for the q=4 ML Laplace objective. It evaluates the same
pieces used by [`marginal_nll`](@ref) in order and returns a NamedTuple with
`ok`, `first_nonfinite`, `stages`, and (when finite) `nll`.

This is intentionally diagnostic-only: the optimizer keeps its usual `Inf`
barrier, while hard large-data failures can call this helper to see whether the
first non-finite component is the parameter vector, among-axis covariance, sparse
prior precision, inner mode, Laplace components, or exact-gradient assembly.
"""
function q4_marginal_diagnostic(prob::AugProblem, Q_cond::SparseMatrixCSC,
                                theta::AbstractVector{<:Real};
                                u0 = nothing, n_newton::Int = 40,
                                gradient::Bool = false)
    rows = []
    first_bad = Ref{Any}(nothing)
    theta_vec = Vector{Float64}(theta)

    _q4_diag_record!(rows, first_bad, :theta; value = theta_vec)
    if first_bad[] !== nothing
        return (ok = false, first_nonfinite = first_bad[], stages = Tuple(rows),
                nll = Inf, loglik = -Inf)
    end

    local beta, lc, Lambda, W, u_hat, v_hat, chH
    try
        beta, lc = unpack_theta(prob, theta_vec)
    catch err
        _q4_diag_exception!(rows, first_bad, :unpack_theta, err)
        return (ok = false, first_nonfinite = first_bad[], stages = Tuple(rows),
                nll = Inf, loglik = -Inf)
    end

    try
        Lambda = lc_to_Λ(lc)
        _q4_diag_record!(rows, first_bad, :among_axis_covariance; value = Lambda)
        if first_bad[] !== nothing
            return (ok = false, first_nonfinite = first_bad[], stages = Tuple(rows),
                    nll = Inf, loglik = -Inf)
        end
        # PD by construction when the log-Cholesky factor is finite with a
        # positive diagonal; checked on L itself (a Float64 cholesky of the
        # rounded Λ = LLᵀ fails spuriously as |cor| → 1, #857).
        Lc = lc_to_chol(lc, 4).L
        pd = all(isfinite, Lc) && all(>(0), diag(Lc))
        _q4_diag_record!(rows, first_bad, :among_axis_cholesky;
                         finite = pd,
                         message = pd ? "" : "among-axis covariance is not positive definite")
        if first_bad[] !== nothing
            return (ok = false, first_nonfinite = first_bad[], stages = Tuple(rows),
                    nll = Inf, loglik = -Inf)
        end
    catch err
        _q4_diag_exception!(rows, first_bad, :among_axis_covariance, err)
        return (ok = false, first_nonfinite = first_bad[], stages = Tuple(rows),
                nll = Inf, loglik = -Inf)
    end

    try
        # Whitened prior (Λ⁻¹ is never formed): record the factor L and Q ⊗ I.
        W = whitened_prior(Q_cond, lc_to_chol(lc, 4).L)
        _q4_diag_record!(rows, first_bad, :among_axis_factor; value = W.L)
        _q4_diag_record!(rows, first_bad, :prior_precision; value = W.Pw)
        if first_bad[] !== nothing
            return (ok = false, first_nonfinite = first_bad[], stages = Tuple(rows),
                    nll = Inf, loglik = -Inf)
        end
    catch err
        _q4_diag_exception!(rows, first_bad, :prior_precision, err)
        return (ok = false, first_nonfinite = first_bad[], stages = Tuple(rows),
                nll = Inf, loglik = -Inf)
    end

    try
        v_hat, chH, _ = estep_mode(prob, W, beta;
                                   u0 = u0 === nothing ? nothing : u_to_whitened(W, u0),
                                   n_newton = n_newton)
        v_hat = Vector{Float64}(v_hat)
        u_hat = whitened_to_u(W, v_hat)
        _q4_diag_record!(rows, first_bad, :inner_mode; value = u_hat)
        logdetH = logdet(chH)
        _q4_diag_record!(rows, first_bad, :logdet_H; value = logdetH)
        if first_bad[] !== nothing
            return (ok = false, first_nonfinite = first_bad[], stages = Tuple(rows),
                    nll = Inf, loglik = -Inf)
        end
    catch err
        _q4_diag_exception!(rows, first_bad, :inner_mode, err)
        return (ok = false, first_nonfinite = first_bad[], stages = Tuple(rows),
                nll = Inf, loglik = -Inf)
    end

    local jn, logdetP, ll, nll
    try
        jn = joint_nll(prob, W, v_hat, beta)
        _q4_diag_record!(rows, first_bad, :joint_nll_mode; value = jn)
        # whitened: logdet(Q⊗I + εI⊗LᵀL) — the Σ log Lᵢᵢ terms of logdet P and
        # logdet H_uu cancel analytically (see `laplace_ll(::WhitenedPrior)`).
        logdetP = _whitened_ridge_logdet(W)
        _q4_diag_record!(rows, first_bad, :logdet_P; value = logdetP)
        ll = -jn - 0.5 * logdet(chH) + 0.5 * logdetP
        _q4_diag_record!(rows, first_bad, :laplace_loglik; value = ll)
        nll = -ll
        _q4_diag_record!(rows, first_bad, :marginal_nll; value = nll)
        if first_bad[] !== nothing
            return (ok = false, first_nonfinite = first_bad[], stages = Tuple(rows),
                    nll = Inf, loglik = -Inf)
        end
    catch err
        _q4_diag_exception!(rows, first_bad, :laplace_loglik, err)
        return (ok = false, first_nonfinite = first_bad[], stages = Tuple(rows),
                nll = Inf, loglik = -Inf)
    end

    if gradient
        try
            nll_g, grad, _, _ = marginal_and_exact_grad(
                prob, Q_cond, theta_vec; u0 = u0, n_newton = n_newton)
            _q4_diag_record!(rows, first_bad, :exact_gradient_nll; value = nll_g)
            _q4_diag_record!(rows, first_bad, :exact_gradient; value = grad)
            if first_bad[] !== nothing
                return (ok = false, first_nonfinite = first_bad[], stages = Tuple(rows),
                        nll = Inf, loglik = -Inf)
            end
        catch err
            _q4_diag_exception!(rows, first_bad, :exact_gradient, err)
            return (ok = false, first_nonfinite = first_bad[], stages = Tuple(rows),
                    nll = Inf, loglik = -Inf)
        end
    end

    return (ok = true, first_nonfinite = nothing, stages = Tuple(rows),
            nll = nll, loglik = ll)
end

# -----------------------------------------------------------------------------
# TRUE sparse Laplace marginal NLL at a Float64 θ (== −laplace_ll). Used by the
# finite-difference verification and as the line-search objective.
# -----------------------------------------------------------------------------

"""
    marginal_nll(prob, Q_cond, θ; u0, n_newton) -> (nll, û, ch_H, W)

Fresh inner Newton mode + the TRUE sparse Laplace NLL `L(θ)`. `u0` warm-starts
the Newton (the optimiser reuses the previous mode). Computed in whitened
coordinates `v = (I ⊗ L⁻¹)u` (Λ = LLᵀ; Λ⁻¹ is never formed), so it stays
accurate as Λ approaches singularity. `û` is returned in the ORIGINAL u
coordinates; `ch_H` is the CHOLMOD factor of the WHITENED `H̃ = (I⊗Lᵀ)H_uu(I⊗L)`
(`logdet H_uu = logdet H̃ − 2N Σ log Lᵢᵢ`) and `W` the `WhitenedPrior`.
"""
function marginal_nll(prob::AugProblem, Q_cond::SparseMatrixCSC, θ::Vector{Float64};
                      u0 = nothing, n_newton::Int = 40,
                      chol_ref::Union{Nothing,CholPatternCache} = nothing)
    β, lc = unpack_theta(prob, θ)
    W = whitened_prior(Q_cond, lc_to_chol(lc, 4).L)
    v0 = u0 === nothing ? nothing : u_to_whitened(W, u0)
    v, ch, _ = estep_mode(prob, W, β; u0 = v0, n_newton = n_newton, chol_ref = chol_ref)
    nll = -laplace_ll(prob, W, β, v, ch)
    # A non-finite Laplace value (e.g. an overflowing Λ) must never read as a gain:
    # -Inf would be "the best possible" to a value-only caller (profiler, line
    # search, AIC). +Inf is the failed-evaluation convention `fit_q4_sparse_tmb`'s
    # fg! already uses.
    isfinite(nll) || (nll = Inf)
    return nll, whitened_to_u(W, v), ch, W
end

# -----------------------------------------------------------------------------
# Per-leaf 4×4×4 third-derivative tensor  T[a,b,c] = ∂(leaf_hess[a,b])/∂u_c.
# ForwardDiff.jacobian of vec(leaf_hess) over the 4-vector u_block (cheap, 4D).
# -----------------------------------------------------------------------------

function leaf_hess_du(ublk::AbstractVector{Float64}, y1, y2, η1, η2, ηs1, ηs2, ηr,
                      o1::Bool = true, o2::Bool = true)
    J = ForwardDiff.jacobian(z -> vec(leaf_hess(z, y1, y2, η1, η2, ηs1, ηs2, ηr, o1, o2)), ublk)
    return reshape(J, 4, 4, 4)            # T[a,b,c]: column c = ∂vec(H)/∂u_c
end

# -----------------------------------------------------------------------------
# ∂(leaf 4×4 data Hessian)/∂β  — jacobian of vec(leaf_hess) wrt the β-subvector
# that enters this leaf's η's. Returns a Dict-free per-leaf closure handled in
# the trace assembly below.
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# EXACT sparse gradient of L(θ).
# -----------------------------------------------------------------------------

"""
    marginal_and_exact_grad(prob, Q_cond, θ; u0, n_newton) -> (nll, grad, û, ch_H)

TRUE sparse Laplace NLL and its EXACT 17-dim gradient (cheap + implicit), with
the inner mode `û` FROZEN. All CHOLMOD-blocked logdet θ-derivatives use the
Takahashi selected inverse of H (O(p)); all other pieces are single-level AD.
Returns `û` and the factor so the caller can warm-start the next evaluation.
"""
function marginal_and_exact_grad(prob::AugProblem, Q_cond::SparseMatrixCSC,
                                 θ::Vector{Float64}; u0 = nothing, n_newton::Int = 40,
                                 chol_ref::Union{Nothing,CholPatternCache} = nothing)
    nθ = length(θ)
    k1, k2, ks1, ks2, kr = beta_widths(prob)
    o1 = 0; o2 = k1; o3 = o2 + k2; o4 = o3 + ks1; o5 = o4 + ks2; o6 = o5 + kr

    β, lc = unpack_theta(prob, θ)
    W = whitened_prior(Q_cond, lc_to_chol(lc, 4).L)
    L = W.L

    # ---- Step 1: inner Newton mode v̂ (FROZEN), whitened coordinates -------
    # nll(θ) = J̃(v̂,θ) + ½ logdet H̃(v̂,θ) − ½ logdet(Q⊗I + εI⊗LᵀL); the ε ridge
    # is ignored in the gradient exactly as the unwhitened form ignored it.
    v0 = u0 === nothing ? nothing : u_to_whitened(W, u0)
    v_hat, chH, _ = estep_mode(prob, W, β; u0 = v0, n_newton = n_newton, chol_ref = chol_ref)
    v_hat = Vector{Float64}(v_hat)
    nll = -laplace_ll(prob, W, β, v_hat, chH)
    u_hat = whitened_to_u(W, v_hat)
    # Same rule as `marginal_nll`: non-finite means failed evaluation, +Inf, with a
    # NaN gradient (callers reject on `any(!isfinite, g)`).
    if !isfinite(nll)
        return Inf, fill(NaN, nθ), u_hat, chH
    end

    grad = zeros(nθ)

    # Selected inverse of H̃ (Takahashi, O(p)): only the diagonal 4×4 leaf-node
    # blocks Ṽ_t are needed — the prior block Q⊗I is θ-free. W_t = L Ṽ_t Lᵀ is
    # the matching block of H_uu⁻¹, so every β / u trace keeps its u-space form.
    Vsel = takahashi_selinv(chH)

    η1, η2, ηs1, ηs2, ηr = leaf_etas(prob, β)
    nrow = length(prob.leaf_node)
    Dall = Array{Float64}(undef, 4, 4, nrow)     # leaf Hessian D_i at û
    Gall = Array{Float64}(undef, 4, nrow)        # leaf gradient g_i at û
    s_v  = zeros(4 * prob.n_total)               # ½ ∇_v logdet H̃

    # lc index k ↦ (r, c) of L; ∂L[r,c]/∂lc_k = L[r,r] on the diagonal, else 1.
    lc_rc = [(i, j) for j in 1:4 for i in j:4]

    # =======================================================================
    # CHEAP ½ ∇_θ logdet H̃ (β and lc) and the u-trace s_i, one pass over rows.
    # H̃ leaf block B_t = Σ_i Lᵀ D_i L, D_i = leaf_hess(L v_t, η_i(β)).
    #   ∂B/∂η      : tr(Ṽ Lᵀ ∂D L) = tr(W_t ∂D)
    #   ∂B/∂lc_k   : 2 tr(Ṽ Lᵀ D dL_k) + Σ_c s_i[c] (dL_k v_t)[c]
    #   s_i[c]     = tr(W_t T_i[:,:,c]),  T = ∂D/∂u;  ∂B/∂v_t ⇒ Lᵀ s_i
    # (The unwhitened form's −½ N ∇logdet Λ and kron(Q, ∂Λ⁻¹) traces cancel
    # analytically: the prior block of H̃ does not depend on θ.)
    # =======================================================================
    Wt = zeros(4, 4); LV = zeros(4, 4); Vblk = zeros(4, 4)
    @inbounds for i in 1:nrow
        t = prob.leaf_node[i]; bt = 4(t - 1)
        for b in 1:4, a in 1:4; Vblk[a, b] = Vsel[bt+a, bt+b]; end
        mul!(LV, L, Vblk)                 # L Ṽ
        mul!(Wt, LV, L')                  # W_t = L Ṽ Lᵀ
        ublk = [u_hat[bt+1], u_hat[bt+2], u_hat[bt+3], u_hat[bt+4]]
        D = leaf_hess(ublk, prob.y1[i], prob.y2[i], η1[i], η2[i], ηs1[i], ηs2[i], ηr[i],
                      prob.obs1[i], prob.obs2[i])
        Dall[:, :, i] .= D
        Gall[:, i] .= leaf_grad(ublk, prob.y1[i], prob.y2[i], η1[i], η2[i], ηs1[i], ηs2[i], ηr[i],
                                prob.obs1[i], prob.obs2[i])
        # β-block trace, exactly as the u-space form with Vblk → W_t.
        Jη = ForwardDiff.jacobian(
            e -> vec(leaf_hess(ublk, prob.y1[i], prob.y2[i], e[1], e[2], e[3], e[4], e[5],
                               prob.obs1[i], prob.obs2[i])),
            [η1[i], η2[i], ηs1[i], ηs2[i], ηr[i]])
        sη = zeros(5)
        for m in 1:5
            acc = 0.0
            col = @view Jη[:, m]
            for b in 1:4, a in 1:4
                acc += Wt[a, b] * col[(b-1)*4 + a]
            end
            sη[m] = acc
        end
        for c in 1:k1;  grad[o1+c] += 0.5 * sη[1] * prob.X1[i, c];  end
        for c in 1:k2;  grad[o2+c] += 0.5 * sη[2] * prob.X2[i, c];  end
        for c in 1:ks1; grad[o3+c] += 0.5 * sη[3] * prob.Xs1[i, c]; end
        for c in 1:ks2; grad[o4+c] += 0.5 * sη[4] * prob.Xs2[i, c]; end
        for c in 1:kr;  grad[o5+c] += 0.5 * sη[5] * prob.Xr[i, c];  end

        # u-trace s_i[c] = tr(W_t T_i[:,:,c]).
        T = leaf_hess_du(ublk, prob.y1[i], prob.y2[i], η1[i], η2[i], ηs1[i], ηs2[i], ηr[i],
                         prob.obs1[i], prob.obs2[i])
        si = zeros(4)
        for c in 1:4
            acc = 0.0
            for b in 1:4, a in 1:4
                acc += Wt[a, b] * T[a, b, c]
            end
            si[c] = acc
        end
        # ½ ∇_v logdet H̃ at this node: ½ Lᵀ s_i (+= over a node's replicate rows).
        for a in 1:4
            acc = 0.0
            for c in a:4; acc += L[c, a] * si[c]; end
            s_v[bt + a] += 0.5 * acc
        end
        # lc-block trace. dL_k has one nonzero, (r, c) with value dv.
        DLV = D * LV                      # D L Ṽ
        for k in 1:10
            r, c = lc_rc[k]
            dv = r == c ? L[r, r] : 1.0
            grad[o6 + k] += 0.5 * dv * (2 * DLV[r, c] + si[r] * v_hat[bt + c])
        end
    end

    # --- w = H̃⁻¹ s_v (one sparse Cholesky solve). ---------------------------
    w = chH \ s_v

    # =======================================================================
    # ∂_θ J̃(v̂,θ) − ∂_θ[ ∇_v J̃(v̂,θ)ᵀ w ]  (v̂, w frozen). The prior Q⊗I is
    # θ-free, so only leaf rows contribute, with u_i = L v̂_t and L w_t:
    #   Σ_i leaf_nll(u_i, η_i) − (L w_t)ᵀ leaf_grad(u_i, η_i).
    # lc enters through L only (closed-form chain rule below); β through η
    # (single-level AD over the β block, û frozen Float64).
    # =======================================================================
    Lw = whitened_to_u(W, w)
    @inbounds for i in 1:nrow
        t = prob.leaf_node[i]; bt = 4(t - 1)
        # ∂/∂L[r,c] of gᵀ(L v) − (L w)ᵀ g(L v)  =  g_r v_c − w_c g_r − (D L w)_r v_c
        for k in 1:10
            r, c = lc_rc[k]
            dv = r == c ? L[r, r] : 1.0
            DLw_r = Dall[r, 1, i] * Lw[bt+1] + Dall[r, 2, i] * Lw[bt+2] +
                    Dall[r, 3, i] * Lw[bt+3] + Dall[r, 4, i] * Lw[bt+4]
            grad[o6 + k] += dv * (Gall[r, i] * v_hat[bt + c] - w[bt + c] * Gall[r, i] -
                                  DLw_r * v_hat[bt + c])
        end
    end
    nβ = nθ - 10
    beta_of = function (bθ::AbstractVector)
        βt, _ = unpack_theta(prob, vcat(bθ, lc))
        f1, f2, fs1, fs2, fr = leaf_etas(prob, βt)
        acc = zero(eltype(bθ))
        @inbounds for i in 1:nrow
            t = prob.leaf_node[i]; bt = 4(t - 1)
            ublk = [u_hat[bt+1], u_hat[bt+2], u_hat[bt+3], u_hat[bt+4]]
            acc += leaf_nll(ublk, prob.y1[i], prob.y2[i], f1[i], f2[i], fs1[i], fs2[i], fr[i],
                            prob.obs1[i], prob.obs2[i])
            gb = leaf_grad(ublk, prob.y1[i], prob.y2[i], f1[i], f2[i], fs1[i], fs2[i], fr[i],
                           prob.obs1[i], prob.obs2[i])
            acc -= Lw[bt+1] * gb[1] + Lw[bt+2] * gb[2] + Lw[bt+3] * gb[3] + Lw[bt+4] * gb[4]
        end
        return acc
    end
    grad[1:nβ] .+= ForwardDiff.gradient(beta_of, θ[1:nβ])

    return nll, grad, u_hat, chH
end

# -----------------------------------------------------------------------------
# Type-generic joint nll / joint grad (sparse P with Dual nzval; û Float64).
# Mirror joint_nll / joint_grad from sparse_aug_plsm.jl but accept a Dual θ via
# a Dual-valued P and β. û stays Float64 (frozen).
# -----------------------------------------------------------------------------

function joint_nll_T(prob::AugProblem, P::SparseMatrixCSC, u::Vector{Float64}, β)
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

function joint_grad_T(prob::AugProblem, P::SparseMatrixCSC, u::Vector{Float64}, β)
    η1, η2, ηs1, ηs2, ηr = leaf_etas(prob, β)
    g = P * u                                   # eltype follows P (Dual ok)
    @inbounds for i in eachindex(prob.leaf_node)   # over DATA ROWS (≥1 per leaf)
        t = prob.leaf_node[i]; base = 4(t - 1)
        ublk = [u[base+1], u[base+2], u[base+3], u[base+4]]
        gb = leaf_grad(ublk, prob.y1[i], prob.y2[i], η1[i], η2[i], ηs1[i], ηs2[i], ηr[i],
                       prob.obs1[i], prob.obs2[i])
        for a in 1:4
            g[base + a] += gb[a]
        end
    end
    return g
end

# -----------------------------------------------------------------------------
# Fit driver: Optim only_fg! + LBFGS(BackTracking), warm-started inner Newton.
# -----------------------------------------------------------------------------

"""
    fit_q4_sparse_tmb(prob, Q_cond; θ0, β0, Λ0, g_tol = 1e-3, iterations = 200,
                      f_reltol = 1e-7, n_newton = 40, show_trace = false, lc_zero = Int[],
                      linesearch = MoreThuente()) -> NamedTuple

Maximum-likelihood fit of the q=4 sparse Laplace engine by L-BFGS on the exact
gradient. Supply `θ0` or `(β0, Λ0)`; `lc_zero` pins log-Cholesky indices (1..10)
to zero for a constrained among-axis covariance. Returns `θ`, `β`, `Λ`, `nll`,
`loglik`, `converged`, `iterations`, `g_residual`, `f_calls` and `g_calls`.
`f_reltol` is the relative objective change that stops L-BFGS (default `1e-7`, which can stop up
to about `1e-3` in log-likelihood short of the optimum on flat ridges; `1e-12` converges tightly).
Public fitting goes through `drm`; this is the engine entry point.
"""
function fit_q4_sparse_tmb(prob::AugProblem, Q_cond::SparseMatrixCSC;
                           θ0 = nothing, β0 = nothing, Λ0 = nothing,
                           g_tol::Float64 = 1e-3, iterations::Int = 200,
                           f_reltol::Float64 = 1e-7,
                           n_newton::Int = 40, show_trace::Bool = false,
                           # `lc_zero`: log-Cholesky indices (1..10) pinned to 0 so
                           # the optimiser never moves them — an OUTER constraint on
                           # Σ_a, leaving marginal_and_exact_grad untouched. Zeroing
                           # the cross-block entries {3,4,6,7} (L31,L41,L32,L42) makes
                           # the Cholesky factor block-lower-triangular ⇒ an EXACTLY
                           # block-diagonal Σ_a (spec D: mu↔sigma cov fixed at 0).
                           lc_zero::AbstractVector{<:Integer} = Int[],
                           # MoreThuente (Wolfe) converges in ~94 iters / 1.36 s at
                           # p=100 vs BackTracking's 120 / 2.55 s — 1.82× over drmTMB.
                           # The Inf barrier in fg! keeps it robust to bad trial steps.
                           linesearch = Optim.LineSearches.MoreThuente())
    if θ0 === nothing
        β0 === nothing && error("supply θ0 or (β0, Λ0)")
        Λ0 === nothing && (Λ0 = Matrix(0.3 * I(4)))
        θ0 = pack_theta(β0, Matrix(Λ0))
    end
    # Map pinned lc indices to absolute θ positions and pin θ0 to 0 there. The
    # cross-block off-diagonals are 0 in a block-diagonal Σ_a Cholesky, so this is
    # the only point the constrained start must touch.
    k1, k2, ks1, ks2, kr = beta_widths(prob)
    o6 = k1 + k2 + ks1 + ks2 + kr
    lc_zero_idx = sort(unique(Int.(lc_zero)))
    all(1 .<= lc_zero_idx .<= 10) ||
        error("lc_zero indices must be in 1:10 (got $lc_zero_idx)")
    θ_zero = o6 .+ lc_zero_idx          # absolute θ positions pinned to 0
    θ0 = copy(Vector{Float64}(θ0)); θ0[θ_zero] .= 0.0

    # Warm-start cache: reuse the previous mode across f/g evaluations. Cleared
    # to `nothing` if an evaluation throws (defensive — estep is PD-guarded).
    u_cache = Ref{Union{Nothing, Vector{Float64}}}(nothing)
    # S5 change (b): one CHOLMOD pattern cache for the WHOLE fit. H_uu's sparsity
    # pattern depends only on (prob, Q_cond) -- never on the trial θ/Λ/u values
    # (prior_precision's structurally-full axis block) -- so every fg! evaluation
    # of this fit, accepted or rejected, safely shares one analysed pattern.
    chol_ref = CholPatternCache()

    fg! = function (F, G, θ)
        local nll, g, û
        try
            nll, g, û, _ = marginal_and_exact_grad(prob, Q_cond, Vector{Float64}(θ);
                                                   u0 = u_cache[], n_newton = n_newton,
                                                   chol_ref = chol_ref)
        catch e
            # Implicit-constraint barrier: a trial step that breaks PD-ness or the
            # ρ guard makes the marginal undefined. Return Inf (no gradient) so the
            # line search rejects it and shrinks the step. `ArgumentError` covers the
            # LAPACK "matrix contains Infs or NaNs" thrown when an extreme trial θ
            # overflows the log-Cholesky map so `Λ = lc_to_Λ(lc)` / `inv(Λ)`
            # (marginal_and_exact_grad line ~296) is non-finite — the same
            # undefined-marginal case, which must reject the step rather than crash
            # the whole fit (surfaced by the #317 fast-path retuning perturbing the
            # line-search trajectory into that region).
            (e isa DomainError || e isa LinearAlgebra.PosDefException ||
             e isa LinearAlgebra.SingularException || e isa ArgumentError) || rethrow(e)
            return Inf
        end
        any(!isfinite, g) && return Inf
        # Pin the constrained lc directions: zero their gradient so LBFGS never
        # steps along them. With θ0 already 0 there, those θ stay 0 throughout ⇒
        # the fit runs on the active (block-diagonal) subspace only.
        isempty(θ_zero) || (g[θ_zero] .= 0.0)
        u_cache[] = û
        # Optimise the MEAN (per-observation) objective, not the SUM: gradient &
        # Hessian scale ∝ p, so a sum-objective's step scale is p-dependent and
        # fits stall/blow up as p grows. The mean objective is scale-INVARIANT —
        # identical argmax (MLE), p-independent landscape → robust across p.
        G !== nothing && copyto!(G, g ./ length(prob.leaf_node))
        return nll / length(prob.leaf_node)   # mean over OBSERVATIONS (= #data rows)
    end
    od = Optim.NLSolversBase.only_fg!(fg!)

    res = Optim.optimize(
        od, θ0,
        # alphaguess scaled=true: the FIRST step is α/‖g‖ (gradient-normalised),
        # so a huge init gradient (fresh/poorly-scaled data) can't make the first
        # step overshoot → fixes the 1-iter quit AND the at-scale Λ→NaN blow-up.
        LBFGS(alphaguess = Optim.LineSearches.InitialStatic(scaled = true),
              linesearch = linesearch),
        # Singular-model stopping: near the variance boundary the Fisher info is
        # degenerate, so ‖g‖ plateaus (~0.2-0.4) and never reaches g_tol — both
        # this engine and drmTMB hit it (drmTMB: "false convergence (8)"). The
        # correct criterion is RELATIVE OBJECTIVE CHANGE (info-geometry-scout.md,
        # pain #3). Require 2 successive sub-tol steps to avoid a premature stop.
        Optim.Options(g_tol = g_tol, f_reltol = f_reltol, successive_f_tol = 3,
                      iterations = iterations,
                      show_trace = show_trace, show_every = 1),
    )

    θ_hat = Optim.minimizer(res)
    β_hat, lc_hat = unpack_theta(prob, θ_hat)
    nll_mean = _objective_at_minimizer_fg(fg!, res)   # NOT Optim.minimum(res): see optim_minimum_guard.jl
    return (
        θ = θ_hat,
        β = β_hat,
        Λ = lc_to_Λ(lc_hat),
        nll = nll_mean * length(prob.leaf_node),   # un-normalise (mean obj)
        loglik = -nll_mean * length(prob.leaf_node),
        converged = Optim.converged(res),
        iterations = Optim.iterations(res),
        g_residual = Optim.g_residual(res),
        f_calls = Optim.f_calls(res),
        g_calls = Optim.g_calls(res),
    )
end

"""
    fit_q4_sparse_tmb_restart(prob, Q_cond; β0, Λ0, g_tol, f_reltol, iterations, n_newton, lc_zero)

[`fit_q4_sparse_tmb`](@ref) plus ONE bounded warm restart.

The first stop is "not converged" when the optimiser flag is false OR the relative
gradient there exceeds `1e-4` (the same bar `convergence_status` applies, rule 2). The second
case matters: on a flat q=4 ridge the relative-objective rule (`f_reltol`) stops the optimiser
and reports `converged = true` while the gradient is still far from zero, short of the optimum.

When the first stop is not converged and `g_tol` and `f_reltol` have their default values
(`1e-3` and `1e-7`), the optimiser is run once more from
the first solution with tighter controls (`g_tol = 1e-5`, `f_reltol = 1e-12`; fresh L-BFGS
memory, same `iterations` budget, same `lc_zero`
pins). The restart is kept only if its log-likelihood is not lower than the first stop's, the
restarted optimiser converged, and its Lambda passes `_q2_lambda_admissible` (cond < 1e12);
otherwise the first stop is returned unchanged, so a restart can never worsen the fit. There is never a second restart.

The rule reads the values, not whether they were typed: any other `g_tol` or `f_reltol` is
the caller's choice and is never overridden, while the default values passed explicitly
behave as if left out (the restart can still run).

The result is the kept fit's named tuple plus `restart`, a named tuple recording what
happened: `attempted`, `trigger` (`:optimiser`, `:relative_gradient` or `:none`),
`first_converged`, `first_rel_grad`, `first_loglik`, `first_iterations`, `restart_loglik`,
`restart_iterations`, `restart_converged` (`NaN`, `-1`, `false` when no restart ran) and
`kept` (`:first` or `:restart`).
"""
function fit_q4_sparse_tmb_restart(prob::AugProblem, Q_cond::SparseMatrixCSC;
                                   β0, Λ0, g_tol::Float64 = 1e-3,
                                   f_reltol::Float64 = 1e-7, iterations::Int = 200,
                                   n_newton::Int = 40,
                                   lc_zero::AbstractVector{<:Integer} = Int[])
    r1 = fit_q4_sparse_tmb(prob, Q_cond; β0 = β0, Λ0 = Λ0, g_tol = g_tol,
                           f_reltol = f_reltol, iterations = iterations,
                           n_newton = n_newton, lc_zero = lc_zero)
    usable = isfinite(r1.loglik) && all(isfinite, r1.θ)
    relgrad = NaN
    if usable
        try
            _, g, _, _ = marginal_and_exact_grad(prob, Q_cond, Vector{Float64}(r1.θ);
                                                 n_newton = n_newton)
            k1, k2, ks1, ks2, kr = beta_widths(prob)
            o6 = k1 + k2 + ks1 + ks2 + kr
            isempty(lc_zero) || (g[o6 .+ Int.(lc_zero)] .= 0.0)   # pinned: not free coordinates
            relgrad = maximum(abs.(g) .* max.(1.0, abs.(r1.θ))) / max(1.0, abs(r1.nll))
        catch e
            (e isa DomainError || e isa LinearAlgebra.PosDefException ||
             e isa LinearAlgebra.SingularException || e isa ArgumentError) || rethrow(e)
        end
    end
    trigger = !r1.converged ? :optimiser :
              (isfinite(relgrad) && relgrad > 1e-4) ? :relative_gradient : :none
    g2 = min(g_tol, 1e-5)
    f2 = min(f_reltol, 1e-12)
    # Only when both stopping controls have their default values: any other
    # `f_reltol`/`g_tol` (e.g. a loose one to stop early) is the caller's choice and is kept.
    # Values are compared, so the defaults passed explicitly count as defaults.
    tighter = (g_tol == 1e-3 && f_reltol == 1e-7) && (g2 < g_tol || f2 < f_reltol)
    if !(usable && trigger !== :none && tighter)
        return merge(r1, (restart = (attempted = false, trigger = trigger,
                                     first_converged = r1.converged, first_rel_grad = relgrad,
                                     first_loglik = r1.loglik, first_iterations = r1.iterations,
                                     restart_loglik = NaN, restart_iterations = -1,
                                     restart_converged = false, kept = :first),))
    end
    r2 = try
        fit_q4_sparse_tmb(prob, Q_cond; θ0 = r1.θ, g_tol = g2, f_reltol = f2,
                          iterations = iterations, n_newton = n_newton, lc_zero = lc_zero)
    catch e
        (e isa DomainError || e isa LinearAlgebra.PosDefException ||
         e isa LinearAlgebra.SingularException || e isa ArgumentError) || rethrow(e)
        nothing
    end
    # Kept only when it is no worse, converged, AND its Lambda is admissible
    # (cond < 1e12): a restart that runs onto a singular ridge must not replace a first stop.
    ok = r2 !== nothing && isfinite(r2.loglik) && r2.loglik >= r1.loglik &&
         r2.converged && _q2_lambda_admissible(Matrix{Float64}(r2.Λ))
    kept = ok ? r2 : r1
    return merge(kept, (restart = (attempted = true, trigger = trigger,
                                   first_converged = r1.converged, first_rel_grad = relgrad,
                                   first_loglik = r1.loglik, first_iterations = r1.iterations,
                                   restart_loglik = r2 === nothing ? NaN : r2.loglik,
                                   restart_iterations = r2 === nothing ? -1 : r2.iterations,
                                   restart_converged = r2 === nothing ? false : r2.converged,
                                   kept = ok ? :restart : :first),))
end
