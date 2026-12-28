# REML objective, exact score and average-information (AI) matrix for Gaussian models with one
# structured effect and constant residual (co)variance, q = 1 or 2 responses (issue 2065).
# Derivation and notation: docs/src/developer-notes/aireml-gaussian.md.
# The working-variate form of the AI matrix follows HSquared.jl (MIT), src/likelihood.jl at 19ffdc37.
# Internal: no fit uses this file yet.

struct _AIREMLProblem{F}
    q::Int
    n::Int
    k::Int
    G::Int
    Q::SparseMatrixCSC{Float64,Int}
    Qfac::F                          # factor of Q, made once per fit
    logdetQ::Float64
    group::Vector{Int}
    N::Vector{Float64}               # rows per level
    XtX::Matrix{Float64}
    ZtX::Matrix{Float64}             # G x k
    Y::Matrix{Float64}
    X::Matrix{Float64}
end

function _aireml_problem(Q::AbstractMatrix, group::AbstractVector{<:Integer}, Y::AbstractVecOrMat,
                         X::AbstractMatrix)
    Ym = Matrix{Float64}(reshape(Y, size(Y, 1), :)); Xm = Matrix{Float64}(X)
    n, q = size(Ym); G = size(Q, 1); k = size(Xm, 2)
    q in (1, 2) || throw(ArgumentError("AI-REML supports one or two responses"))
    length(group) == n == size(Xm, 1) || throw(DimensionMismatch("group, Y and X need the same rows"))
    Qs = sparse(Symmetric(SparseMatrixCSC{Float64,Int}(Q)))
    fac = cholesky(Symmetric(Qs))
    N = zeros(G); ZtX = zeros(G, k)
    @inbounds for i in 1:n
        N[group[i]] += 1
        for j in 1:k; ZtX[group[i], j] += Xm[i, j]; end
    end
    return _AIREMLProblem(q, n, k, G, Qs, fac, logdet(fac), Vector{Int}(group), N, Xm' * Xm, ZtX, Ym, Xm)
end

# (L, D) and their derivatives; phi = (log-Cholesky of Lambda, log residual SDs, eta).
function _aireml_unpack(phi::AbstractVector, q::Int)
    if q == 1
        l = exp(phi[1]); s2 = exp(2phi[2])
        return fill(l, 1, 1), fill(s2, 1, 1), [fill(l, 1, 1), zeros(1, 1)], [zeros(1, 1), fill(2s2, 1, 1)]
    end
    l1, l2, l3 = exp(phi[1]), phi[2], exp(phi[3])
    s1, s2 = exp(phi[4]), exp(phi[5]); t = tanh(phi[6]); r = RHO_GUARD * t; c = r * s1 * s2
    O = zeros(2, 2)
    dL = [[l1 0.0; 0.0 0.0], [0.0 0.0; 1.0 0.0], [0.0 0.0; 0.0 l3], O, O, O]
    de = RHO_GUARD * (1 - t^2) * s1 * s2
    dD = [O, O, O, [2s1^2 c; c 0.0], [0.0 c; c 2s2^2], [0.0 de; de 0.0]]
    return [l1 0.0; l2 l3], [s1^2 c; c s2^2], dL, dD
end

# Stacking: the q entries of a level (or of a coefficient) are adjacent.
struct _AIREMLState{H}
    nll::Float64
    phi::Vector{Float64}
    L::Matrix{Float64}
    Di::Matrix{Float64}
    dL::Vector{Matrix{Float64}}
    dD::Vector{Matrix{Float64}}
    Hfac::H
    F::Matrix{Float64}               # H^-1 C_vb
    Sfac::Cholesky{Float64,Matrix{Float64}}
    v::Matrix{Float64}               # G x q
    B::Matrix{Float64}               # k x q coefficients
    a::Matrix{Float64}               # n x q, a = P y
    g::Matrix{Float64}               # G x q, g = Z'a
end

function _aireml_state(p::_AIREMLProblem, phi::AbstractVector)
    q = p.q; L, D, dL, dD = _aireml_unpack(phi, q)
    chD = cholesky(Symmetric(D)); Di = inv(chD)
    LDi = L' * Di
    H = kron(p.Q, sparse(1.0I, q, q)) + kron(spdiagm(p.N), sparse(LDi * L))
    Hfac = cholesky(Symmetric(H))
    Cvb = kron(p.ZtX, LDi); F = Hfac \ Cvb
    S = Symmetric(kron(p.XtX, Di) - Cvb' * F); Sfac = cholesky(S)
    YDi = p.Y * Di
    rv = vec(L' * permutedims(_aireml_Zt(p, YDi)))
    rb = vec(permutedims(p.X' * YDi))
    b = Sfac \ (rb - Cvb' * (Hfac \ rv))
    vv = Hfac \ (rv - Cvb * b)
    B = permutedims(reshape(b, q, p.k)); v = permutedims(reshape(vv, q, p.G))
    E = p.Y - p.X * B - (v * L')[p.group, :]
    a = E * Di
    # y'Py as a sum of squares, so no digits are lost by cancellation
    quad = dot(E, a) + dot(v, p.Q * v)
    nll = 0.5 * ((p.n * q - p.k * q) * log(2pi) + p.n * logdet(chD) - q * p.logdetQ +
                 logdet(Hfac) + logdet(Sfac) + quad)
    return _AIREMLState(nll, collect(Float64, phi), L, Matrix(Di), dL, dD, Hfac, F, Sfac, v, B, a, _aireml_Zt(p, a))
end

function _aireml_Zt(p::_AIREMLProblem, M::AbstractMatrix)
    out = zeros(p.G, size(M, 2))
    @inbounds for j in axes(M, 2), i in 1:p.n; out[p.group[i], j] += M[i, j]; end
    return out
end

function _aireml_score(p::_AIREMLProblem, st::_AIREMLState)
    q = p.q; k = p.k; L = st.L; Di = st.Di
    # diagonal blocks of C^-1 for the levels with data, and its v-b and b-b blocks
    Hinv = takahashi_selinv(st.Hfac)
    Si = inv(st.Sfac); FS = st.F * Si                      # (C^-1)_vb = -FS
    M = zeros(q, q); T = zeros(q, q)                       # T = sum_i (A_t L' + B_t X_i')
    @inbounds for t in 1:p.G
        p.N[t] == 0 && continue
        r = (q * (t - 1) + 1):(q * t)
        A = Matrix(Hinv[r, r]) + FS[r, :] * st.F[r, :]'
        # sum over the level's rows of (C^-1)_vb X_i', with X_i = x_i' (x) I
        Bx = zeros(q, q)
        for j in 1:k, c in 1:q, e in 1:q; Bx[e, c] -= FS[r[e], q * (j - 1) + c] * p.ZtX[t, j]; end
        T .+= p.N[t] .* (A * L') .+ Bx
        LB = L * Bx
        M .+= p.N[t] .* (L * A * L') .+ LB .+ LB'
    end
    for j in 1:k, l in 1:k, c in 1:q, e in 1:q
        M[e, c] += p.XtX[j, l] * Si[q * (j - 1) + e, q * (l - 1) + c]
    end
    R = p.n .* Di .- Di * M * Di; aa = st.a' * st.a; gv = st.g' * st.v
    return [0.5 * (dot(R, st.dD[j]) - dot(aa, st.dD[j])) + tr(Di * st.dL[j] * T) - dot(gv, st.dL[j])
            for j in eachindex(st.phi)]
end

function _aireml_information(p::_AIREMLProblem, st::_AIREMLState)
    q = p.q; m = length(st.phi); Di = st.Di; L = st.L
    h = map(1:m) do j
        hj = st.a * st.dD[j]
        if !iszero(st.dL[j])
            hj += (st.v * st.dL[j]' + p.Qfac \ (st.g * st.dL[j] * L'))[p.group, :]
        end
        hj
    end
    # P h = R^-1 (h - W C^-1 W'R^-1 h)
    Ph = map(h) do hj
        w = hj * Di
        rv = vec(L' * permutedims(_aireml_Zt(p, w))); rb = vec(permutedims(p.X' * w))
        b = st.Sfac \ (rb - st.F' * rv)
        v = st.Hfac \ rv - st.F * b
        fit = (permutedims(reshape(v, q, p.G)) * L')[p.group, :] + p.X * permutedims(reshape(b, q, p.k))
        (hj - fit) * Di
    end
    return Symmetric([0.5 * dot(h[i], Ph[j]) for i in 1:m, j in 1:m])
end

# ---------------------------------------------------------------------------
# Relatedness models (relmat, animal, spatial), one response, sigma ~ 1: REML with K decomposed once.
#
# V = s2 I + t2 Z K Z'. The within-level part of the data sees only s2 I. The level means, scaled by
# sqrt(N), see s2 I + t2 N^(1/2) K N^(1/2), which one eigendecomposition makes diagonal for every
# (s2, t2). A likelihood, score or Hessian then costs O(G p^2) in place of a dense factorisation.
# Only the ratio of the two SDs then needs a search, so neither L-BFGS nor AI steps are used here.
#
# Internal switch, off by default: `_with_reml_engine(f, _REMLEngine(:decomposed))` asks for it, and
# `finished` records which engine supplied the fit (`:decomposed`, `:lbfgs`, or `:none` if not used).

mutable struct _REMLEngine
    const request::Symbol            # :decomposed, or :decomposed_fail to force the fallback in tests
    finished::Symbol
end
_REMLEngine(request::Symbol) = _REMLEngine(request, :none)
const _REML_ENGINE_KEY = :drm_reml_engine
_with_reml_engine(f, e::Union{Nothing,_REMLEngine}) = task_local_storage(f, _REML_ENGINE_KEY, e)
_reml_engine_request() = get(task_local_storage(), _REML_ENGINE_KEY, nothing)

struct _DecomposedRelmat
    lam::Vector{Float64}             # eigenvalues of N^(1/2) K N^(1/2), observed levels
    U::Matrix{Float64}
    yb::Vector{Float64}              # rotated, scaled level means
    Xb::Matrix{Float64}
    Rw::Matrix{Float64}              # R factor of the within-level [X y], so its sums stay sums of squares
    dfw::Int                         # rows minus observed levels
    n::Int
    p::Int
    obs::Vector{Int}
    rootN::Vector{Float64}
end

function _decompose_relmat(y, X, gidx, K)
    n, p = size(X); G = size(K, 1)
    N = zeros(Int, G); my = zeros(G); mX = zeros(G, p)
    @inbounds for i in 1:n
        g = gidx[i]; N[g] += 1
        my[g] += (y[i] - my[g]) / N[g]
        for j in 1:p; mX[g, j] += (X[i, j] - mX[g, j]) / N[g]; end
    end
    obs = findall(>(0), N); r = sqrt.(N[obs])
    E = eigen(Symmetric(r .* K[obs, obs] .* r'))
    W = hcat(X .- mX[gidx, :], y .- my[gidx])
    return _DecomposedRelmat(max.(E.values, 0.0), E.vectors, E.vectors' * (r .* my[obs]),
                             E.vectors' * (r .* mX[obs, :]), Matrix(qr(W).R), n - length(obs), n, p, obs, r)
end

# REML objective, score and GLS coefficients at v = (log residual SD, log group SD).
function _decomposed_reml(s::_DecomposedRelmat, v::AbstractVector)
    s2, t2 = exp(2v[1]), exp(2v[2]); w = 1 ./ (s2 .+ t2 .* s.lam); p = s.p
    M = [s.Rw[:, 1:p] ./ sqrt(s2); sqrt.(w) .* s.Xb]
    z = [s.Rw[:, p+1] ./ sqrt(s2); sqrt.(w) .* s.yb]
    F = qr(M); R = UpperTriangular(F.R); b = F \ z
    e2 = abs2.(z - M * b); lev = vec(sum(abs2, M / R; dims = 2)); m = size(s.Rw, 1)
    f = 0.5 * (s.dfw * log(s2) - sum(log, w) + 2 * sum(log ∘ abs, diag(R)) + sum(e2) + (s.n - p) * log(2π))
    ew, eb, hw, hb = sum(e2[1:m]), e2[m+1:end], sum(lev[1:m]), lev[m+1:end]
    # d/d log SD of V in the rotated space is 2 s2 (all parts) and 2 t2 lam (between-level part)
    c = w .* (1 .- hb .- eb)
    g = [s.dfw - hw - ew + s2 * sum(c), t2 * dot(s.lam, c)]
    return f, g, b
end

# The same objective in (mean coefficients, log residual SD, log group SD), for standard errors and
# for the stored fit. Works with dual numbers.
function _decomposed_nll(s::_DecomposedRelmat, th::AbstractVector; reml::Bool)
    p = s.p; b = th[1:p]; s2, t2 = exp(2th[p+1]), exp(2th[p+2]); w = 1 ./ (s2 .+ t2 .* s.lam)
    ew = s.Rw[:, p+1] - s.Rw[:, 1:p] * b; eb = s.yb - s.Xb * b
    f = 0.5 * (s.dfw * log(s2) - sum(log, w) + dot(ew, ew) / s2 + dot(eb, w .* eb) + s.n * log(2π))
    reml || return f
    Xw = s.Rw[:, 1:p]
    return _reml_add_restriction(f, Symmetric(Xw' * Xw ./ s2 + s.Xb' * (w .* s.Xb)), p)
end

# For a given log SD ratio h = log(group SD / residual SD) the residual SD has a closed form, so the
# search is over h alone. Returns the objective, its slope in h, and (log residual SD, log group SD);
# the objective is Inf where it cannot be evaluated.
function _decomposed_profile(s::_DecomposedRelmat, h::Real)
    d = s.n - s.p
    ss = d - sum(_decomposed_reml(s, [0.0, h])[2])       # y'Py at residual SD 1
    ss > 0 || return Inf, 0.0, [NaN, NaN]
    l = 0.5 * log(ss / d); v = [l, l + h]
    f, g, _ = _decomposed_reml(s, v)
    return isfinite(f) && all(isfinite, g) ? (f, g[2], v) : (Inf, 0.0, v)
end

# The best peak of the restricted likelihood over h. It can have two, one of them where a variance is
# 0, and a search from one start can settle on the lower. So the slope is scanned over 21 values of h,
# each sign change is narrowed to a root, and an end where the likelihood still rises is followed
# outwards until the slope is below `tol`, as the present engine does near a zero variance.
function _decomposed_search(s::_DecomposedRelmat; tol = 1e-9)
    hs = collect((-8.0:12.0) .- 0.5 * log(mean(s.lam)))
    P = [_decomposed_profile(s, h) for h in hs]
    best = P[argmin(first.(P))]
    keep(q) = (q[1] < best[1] && (best = q); nothing)
    for i in 1:length(hs)-1
        a, b, qa, qb = hs[i], hs[i+1], P[i], P[i+1]
        isfinite(qa[1]) && isfinite(qb[1]) && qa[2] < 0 < qb[2] || continue
        sa, sb = qa[2], qb[2]                            # Illinois rule: regula falsi that cannot stall
        for _ in 1:100
            h = (a * sb - b * sa) / (sb - sa); q = _decomposed_profile(s, h)
            isfinite(q[1]) || break
            if abs(q[2]) <= tol || b - a <= 1e-12 * (1 + abs(h))
                keep(q); break
            elseif q[2] < 0
                a, sa = h, q[2]; sb /= 2
            else
                b, sb = h, q[2]; sa /= 2
            end
        end
    end
    for (h, q, dir) in ((hs[1], P[1], -1), (hs[end], P[end], 1))
        while isfinite(q[1]) && -dir * q[2] > tol && abs(h - hs[1]) < 60
            h += dir; q = _decomposed_profile(s, h)
        end
        keep(q)
    end
    return best[3]
end

function _fit_relmat_decomposed(fam::Gaussian, y, X, Xσ, gidx, K, nmμ, nmσ, grp)
    _checked_relmat_chol(K, grp)     # same refusals as the present engine
    p = size(X, 2); s = _decompose_relmat(y, X, gidx, Matrix{Float64}(K))
    v = _decomposed_search(s); th = [_decomposed_reml(s, v)[3]; v]
    nll_reml(t) = _decomposed_nll(s, t; reml = true)
    nll_ml(t) = _decomposed_nll(s, t; reml = false)
    H = ForwardDiff.hessian(nll_reml, th)
    converged = _unitfree_converged(H, ForwardDiff.gradient(nll_reml, th))
    blocks = [:mu => 1:p, :sigma => (p+1):(p+1), :resd => (p+2):(p+2)]
    names = [:mu => nmμ, :sigma => nmσ, :resd => [String(grp)]]
    s2, t2 = exp(2v[1]), exp(2v[2]); w = 1 ./ (s2 .+ t2 .* s.lam)
    modes = t2 .* (K[:, s.obs] * (s.rootN .* (s.U * (w .* (s.yb - s.Xb * th[1:p])))))
    scales = Dict(:sigma => exp.(Xσ * th[(p+1):(p+1)]))
    _record_cond_fit!(scales, modes[gidx])
    fit = _withnll(DrmFit(fam, blocks, names, th, _vcov_from_hessian(H), -nll_ml(th), length(y), converged,
                          Dict(:mu => X * th[1:p]), Dict(:mu => Vector{Float64}(y)), scales),
                   _reml_fit_nll(nll_reml, nll_ml))
    return _withreml(fit, -nll_reml(th), -nll_ml(th))
end

# The new engine, then the present one if it did not converge: from its own start and from the new
# engine's end point. The higher restricted likelihood wins, with ties going to the present engine.
function _fit_relmat_reml(e::_REMLEngine, present, args...)
    new = _fit_relmat_decomposed(args...)
    if new.converged && e.request !== :decomposed_fail
        e.finished = :decomposed
        return new
    end
    old = present(nothing)
    again = all(isfinite, new.theta) ? present(new.theta) : old
    best = again.reml_loglik > old.reml_loglik ? again : old
    keep = new.reml_loglik > best.reml_loglik + 1e-6
    e.finished = keep ? :decomposed : :lbfgs
    return keep ? new : best
end
