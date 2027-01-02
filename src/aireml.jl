# REML objective, exact score and average-information (AI) matrix for Gaussian models with one
# structured effect and constant residual (co)variance, q = 1 or 2 responses (issue 2065).
# Derivation and notation: docs/src/developer-notes/aireml-gaussian.md.
# The working-variate form of the AI matrix follows HSquared.jl (MIT), src/likelihood.jl at 19ffdc37.
# The default for the models it covers; `algorithm = :lbfgs` asks for the L-BFGS search.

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
    de = RHO_GUARD * sech(phi[6])^2 * s1 * s2
    dD = [O, O, O, [2s1^2 c; c 0.0], [0.0 c; c 2s2^2], [0.0 de; de 0.0]]
    return [l1 0.0; l2 l3], [s1^2 c; c s2^2], dL, dD
end

# Inverse and log determinant of D from phi. For a residual correlation near +-1, 1 - rho^2 is formed
# without subtracting nearly equal numbers, which would cost about eight digits.
function _aireml_Dinv(phi, D)
    size(D, 1) == 1 && return fill(1 / D[1], 1, 1), log(D[1])
    c2 = (1 - RHO_GUARD) * (1 + RHO_GUARD) + (RHO_GUARD * sech(phi[6]))^2       # 1 - rho^2
    r = RHO_GUARD * tanh(phi[6]); s1, s2 = exp(phi[4]), exp(phi[5]); o = -r / (s1 * s2 * c2)
    return [1/(s1^2*c2) o; o 1/(s2^2*c2)], 2 * (phi[4] + phi[5]) + log(c2)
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
    Di, logdetD = _aireml_Dinv(phi, D)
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
    nll = 0.5 * ((p.n * q - p.k * q) * log(2pi) + p.n * logdetD - q * p.logdetQ +
                 logdet(Hfac) + logdet(Sfac) + quad)
    return _AIREMLState(nll, collect(Float64, phi), L, Di, dL, dD, Hfac, F, Sfac, v, B, a, _aireml_Zt(p, a))
end

function _aireml_Zt(p::_AIREMLProblem, M::AbstractMatrix)
    out = zeros(p.G, size(M, 2))
    @inbounds for j in axes(M, 2), i in 1:p.n; out[p.group[i], j] += M[i, j]; end
    return out
end

# Derivatives of the objective in the entries of L and of D.
function _aireml_natural_score(p::_AIREMLProblem, st::_AIREMLState)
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
    R = p.n .* Di .- Di * M * Di
    return (T * Di)' .- st.g' * st.v, 0.5 .* (R .- st.a' * st.a)
end

_aireml_score(st::_AIREMLState, (GL, GD)) = [dot(GL, st.dL[j]) + dot(GD, st.dD[j]) for j in eachindex(st.phi)]
_aireml_score(p::_AIREMLProblem, st::_AIREMLState) = _aireml_score(st, _aireml_natural_score(p, st))

# T/2 of the note: the natural score times the second derivatives of the map from phi to (Lambda, D).
# With df/dL = 2 (df/dLambda) L, the products of first derivatives of L need no inverse of Lambda; the
# only division is by the last diagonal entry of L, to which its numerator is proportional.
function _aireml_halfT(st::_AIREMLState, (GL, GD))
    L = st.L; q = size(L, 1)
    q == 1 && return [GL[1]*L[1] 0.0; 0.0 GD[1]*st.dD[2][1]]
    l1, l2, l3 = L[1, 1], L[2, 1], L[2, 2]
    b = GL[2, 2] / (2l3); a = GL[2, 1] / 2 - b * l2       # (df/dLambda)_22 and l1 (df/dLambda)_12
    H = zeros(6, 6)
    H[1, 1] = GL[1, 1] * l1 / 2 + l1 * GL[1, 1] / 2 - l2 * a
    H[1, 2] = H[2, 1] = a
    H[2, 2] = b
    H[3, 3] = GL[2, 2] * l3
    d1, d2, c, de = st.dD[4][1, 1], st.dD[5][2, 2], st.dD[4][1, 2], st.dD[6][1, 2]
    H[4, 4] = GD[1, 1] * d1 + GD[1, 2] * c
    H[5, 5] = GD[2, 2] * d2 + GD[1, 2] * c
    H[4, 5] = H[5, 4] = GD[1, 2] * c
    H[4, 6] = H[6, 4] = H[5, 6] = H[6, 5] = GD[1, 2] * de
    H[6, 6] = -2 * tanh(st.phi[6]) * GD[1, 2] * de
    return H
end
_aireml_halfT(p::_AIREMLProblem, st::_AIREMLState) = _aireml_halfT(st, _aireml_natural_score(p, st))

# h_j = (dV/dphi_j) P y, the working variates of the AI matrix.
function _aireml_working(p::_AIREMLProblem, st::_AIREMLState)
    return map(eachindex(st.phi)) do j
        hj = st.a * st.dD[j]
        if !iszero(st.dL[j])
            hj += (st.v * st.dL[j]' + p.Qfac \ (st.g * st.dL[j] * st.L'))[p.group, :]
        end
        hj
    end
end

# GLS coefficients (q x k) of a variate, and its group modes (q x G).
function _aireml_gls(p::_AIREMLProblem, st::_AIREMLState, hj)
    w = hj * st.Di
    rv = vec(st.L' * permutedims(_aireml_Zt(p, w))); rb = vec(permutedims(p.X' * w))
    b = st.Sfac \ (rb - st.F' * rv)
    return reshape(b, p.q, p.k), reshape(st.Hfac \ rv - st.F * b, p.q, p.G)
end

function _aireml_information(p::_AIREMLProblem, st::_AIREMLState)
    m = length(st.phi); h = _aireml_working(p, st)
    # P h = R^-1 (h - W C^-1 W'R^-1 h)
    Ph = map(h) do hj
        b, v = _aireml_gls(p, st, hj)
        (hj - (permutedims(v) * st.L')[p.group, :] - p.X * permutedims(b)) * st.Di
    end
    return Symmetric([0.5 * dot(h[i], Ph[j]) for i in 1:m, j in 1:m])
end

# What the loop below needs from a model: `_aireml_try(p, phi)`, a state with fields `nll` and `phi`, or
# `nothing` where the likelihood cannot be evaluated; and `_aireml_derivatives(p, st)`, its score, AI
# matrix and T/2.
function _aireml_try(p::_AIREMLProblem, phi::AbstractVector)
    all(isfinite, phi) || return nothing
    L, D, _, _ = _aireml_unpack(phi, p.q)
    all(isfinite, L) && all(isfinite, D) && all(>(0), diag(L)) && all(>(0), diag(D)) || return nothing
    st = try
        _aireml_state(p, phi)
    catch e
        e isa Union{LinearAlgebra.PosDefException,LinearAlgebra.SingularException,LinearAlgebra.LAPACKException} || rethrow()
        return nothing
    end
    return isfinite(st.nll) ? st : nothing
end

function _aireml_derivatives(p::_AIREMLProblem, st::_AIREMLState)
    G = _aireml_natural_score(p, st)
    return _aireml_score(st, G), Matrix(_aireml_information(p, st)), _aireml_halfT(st, G)
end

# The AI-REML loop, for any model with the two functions above. The step matrix is AI + T/2, the
# average of the observed and expected Hessians. Where it is not positive definite its negative
# eigenvalues change sign, so the step still goes downhill, away from a saddle. Every accepted step
# lowers the objective by at least a tenth of its predicted gain (to rounding). `ok` means that the
# step matrix has no negative eigenvalue and that a further step would gain less than `tol`. Near a
# residual correlation of +-1 rounding in the score hides that, so it is also enough that a
# predicted gain below `loose[1]` brings no measurable fall, or one below `loose[2]` brings none at
# any of 30 step lengths. A parameter at `lo` or `hi` is held there while its score points outward,
# and released otherwise.
function _aireml_search(p, phi0::AbstractVector; lo = fill(-Inf, length(phi0)), hi = fill(Inf, length(phi0)),
                        tol = 1e-10, loose = (1e-7, 1e-4), cap = 2.0, maxsteps = 100)
    st = _aireml_try(p, clamp.(phi0, lo, hi)); g = fill(NaN, length(phi0))
    st === nothing && return (; state = st, score = g, steps = 0, ok = false)
    for steps in 0:maxsteps
        g, A, T2 = _aireml_derivatives(p, st); M = A + T2
        all(isfinite, g) && all(isfinite, M) || return (; state = st, score = g, steps, ok = false)
        free = findall(.!((st.phi .<= lo .&& g .> 0) .|| (st.phi .>= hi .&& g .< 0)))
        isempty(free) && return (; state = st, score = g, steps, ok = true)
        M = M[free, free]; gf = g[free]
        s = 1 ./ sqrt.(max.(diag(A)[free], abs.(diag(M)), 1e-300))
        E = eigen(Symmetric(s .* M .* s'))
        lam = max.(abs.(E.values), 1e-10 * maximum(abs, E.values))
        move = -s .* (E.vectors * ((E.vectors' * (s .* gf)) ./ lam)); gain = -0.5 * dot(gf, move)
        curved = E.values[1] > -1e-8 * maximum(abs, E.values)
        noise = 1e-12 * (1 + abs(st.nll))
        if gain <= max(tol, 1e-14 * abs(st.nll))
            # The gain is lost in the rounding of the objective, but the score still says where to go:
            # take this last step too. `score` stays that of the point before it.
            step = zeros(length(g)); step[free] = move; new = curved ? _aireml_try(p, clamp.(st.phi + step, lo, hi)) : nothing
            return (; state = new !== nothing && new.nll <= st.nll + noise ? new : st, score = g, steps, ok = curved)
        end
        t = min(1.0, cap / maximum(abs, move)); new = nothing
        for _ in 1:30
            step = zeros(length(g)); step[free] = t .* move
            new = _aireml_try(p, clamp.(st.phi + step, lo, hi))
            new !== nothing && new.nll <= st.nll - 0.1 * t * gain + noise && break
            new = nothing; t /= 2
        end
        done = new === nothing ? gain <= loose[2] : gain <= loose[1] && st.nll - new.nll <= noise
        (done || new === nothing || steps == maxsteps) && return (; state = st, score = g, steps, ok = done && curved)
        st = new
    end
end

# A group covariance Lambda at the edge of its range (an SD of 0, or a correlation of +-1) is a minimum of
# the objective f only if adding a little covariance in any direction does not lower f, that is, if
# df/dLambda has no negative eigenvalue. The score in phi cannot show this: it vanishes with the diagonal
# of L, and at l1 = 0 the sign of l2 no longer matters to f but decides which way raising l1 goes. This
# returns a lower starting point, or `nothing`. It tries adding covariance in the direction of the
# negative eigenvalue, and turning Lambda = w w' towards the direction e at right angles to w by the
# amount that is best to second order. df/dLambda comes from df/dL = 2 (df/dLambda) L, slightly inside
# the edge, where L can be inverted.
function _aireml_escape(p::_AIREMLProblem, st::_AIREMLState)
    Λ = st.L * st.L'; at(M) = _aireml_try(p, [cov_to_lc(Matrix(Symmetric(M))); st.phi[4:6]])
    inside = at(Λ + 1e-6I); inside === nothing && return nothing
    G = _aireml_natural_score(p, inside)[1] / inside.L ./ 2
    all(isfinite, G) || return nothing
    G = (G + G') ./ 2; E = eigen(Symmetric(G)); E.values[1] < 0 || return nothing
    v = E.vectors[:, 1]; W = eigen(Symmetric(Λ)); e = W.vectors[:, 1]; w = sqrt(max(W.values[2], 0)) .* W.vectors[:, 2]
    turn = -dot(e, G, w) / max(abs(dot(e, G, e)), 1e-12); low = st
    for h in (1.0, 1e-1, 1e-2, 1e-3, 1e-4), M in (Λ + h * v * v', (w + h * turn * e) * (w + h * turn * e)')
        q = at(M + 1e-12I); q !== nothing && q.nll < low.nll && (low = q)
    end
    return low.nll < st.nll - 1e-9 ? low.phi : nothing
end

# Two responses sharing one structured effect. The search runs on responses divided by their
# residual SD, from the present engine's two starts and two more, with a large shared effect and
# strong residual correlation of either sign. The restricted likelihood can have several peaks,
# mostly when a relatedness matrix has one row per level: in 220 such simulated data sets (24
# levels) the first two starts missed the best known peak ten times and all four starts six times,
# so no small set of starts is a guarantee. The fields returned are those of
# `fit_coevolution_q2_reml`, computed at the end point by the same functions.
function _fit_q2_aireml(prob::CoevoProblem, Q::SparseMatrixCSC, β0, σ0, rho0)
    Ys = prob.Y ./ σ0'
    # orthonormal columns span the same means; the objective changes by a constant, and a predictor with
    # a large mean costs no digits
    p = _aireml_problem(Q, prob.leaf_node, Ys, Matrix(qr(prob.X).Q))
    sprob = CoevoProblem(prob.q, prob.N, prob.p, prob.k, prob.leaf_node, Ys, prob.X)
    eta = atanh(rho0 / RHO_GUARD); best = nothing; steps = 0
    # Edges with a finite limit: a group SD of 1e-6 of the residual SD, where the likelihood no longer
    # changes, and a residual correlation of +-0.9999994. Beyond that one the likelihood can still rise,
    # by up to 3e-5 in data sets of 6 to 13 rows, but rounding hides whether the search has converged. A
    # residual SD has no such edge: if it heads to 0 the search runs out of steps and is not converged.
    lo = [-14.0, -Inf, -14.0, -Inf, -Inf, -7.5]; hi = [Inf, Inf, Inf, Inf, Inf, 7.5]
    sgn = 1.0
    for k in 1:4
        lam = k == 1 ? [0.25 0.02; 0.02 0.25] : k == 2 ? [0.25 0.25sgn; 0.25sgn 0.250025] :
              k == 3 ? [0.8 -0.64; -0.64 0.8] : [0.8 0.64; 0.64 0.8]
        r0, e0 = k <= 2 ? (0.0, eta) : (-0.7, k == 3 ? 3.0 : -3.0)
        r = _aireml_search(p, [cov_to_lc(lam); r0; r0; e0]; lo, hi); steps += r.steps
        r.state === nothing && continue
        k == 1 && (sgn = r.state.L[2, 1] < 0 ? -1.0 : 1.0)
        # The highest end point wins, finished or not: an unfinished one goes on to the present engine.
        # Between ties, one that is finished wins.
        gap = best === nothing ? -Inf : r.state.nll - best.state.nll
        (gap < -1e-6 || (gap < 1e-6 && r.ok && !best.ok) || (gap < 0 && r.ok == best.ok)) && (best = r)
    end
    best === nothing && return nothing
    for _ in 1:3
        min(best.state.phi[1], best.state.phi[3]) < -4 || break
        from = _aireml_escape(p, best.state); from === nothing && break
        r = _aireml_search(p, from; lo, hi); steps += r.steps
        (r.state !== nothing && r.state.nll < best.state.nll - 1e-9) || break
        best = r
    end
    phi = copy(best.state.phi)
    # The present engine refuses a nearly singular Lambda (condition number above 1e12). At a boundary
    # optimum the search goes past that limit, so come back to it; the likelihood changes by about 1e-10.
    # The limit is judged here on the scaled responses, so it does not depend on their units.
    for _ in 1:80
        _q2_lambda_admissible(lc_to_cov(phi[1:3], 2)) && break
        phi[phi[1] < phi[3] ? 1 : 3] += log(2)
    end
    Λs, Ds, chΛ = _q2_reml_unpack_phi(phi)
    ll, βs, us = _q2_reml_ll(sprob, Q, Λs, Ds, chΛ, β0 ./ σ0')
    ml = isfinite(ll) ? first(coevo_marginal_cov(sprob, Q, βs, chΛ, Ds)) : NaN
    # back to the units of the data
    ls = sum(log, σ0); ml -= p.n * ls
    reml = _reml_normalise(ll, length(βs)) - (p.n - p.k) * ls
    Λ = Λs .* (σ0 * σ0'); D = Ds .* (σ0 * σ0'); β = βs .* σ0'; u = us .* repeat(σ0, p.G)
    # the scale-free gradient rule of `convergence_status`, on the exact score
    converged = best.ok && isfinite(reml) && _scale_relative_stationary(best.score, best.state.phi, best.state.nll)
    σ = sqrt.(diag(D))
    return (; β, Λ, residual_cov = D, σ_res = σ, rho12 = D[1, 2] / (σ[1] * σ[2]), reml_loglik = reml,
            ml_loglik = ml, loglik = reml, converged, status = converged ? :converged : :not_converged,
            restarted = false, iterations = steps, u_hat = u)
end

# `fit.nll` of a two-response REML fit: `f(theta, false)`, the restricted objective at the means in theta.
# `f(theta, true)` puts the means at their GLS values for the variances in theta, which gives minus the REML
# log-likelihood of those variances (used by `objective_at`).
struct _Q2REMLObjective{F}
    f::F
end
(o::_Q2REMLObjective)(theta) = o.f(theta, false)

# Hessian of the REML objective (`fit.nll` of a two-response REML fit) at the estimate, for standard errors.
# With b(phi) the GLS coefficients and S = X'V^-1 X, that objective is
# R(b(phi), phi) + (beta - b(phi))' S (beta - b(phi)) / 2, so its blocks at beta = b(phi) are S, -S J and
# H + J'S J, with J = db/dphi and H the Hessian of the REML likelihood in phi. S and J are exact; H is a
# five-point difference of the exact score, with an error of order h^4. The wide step keeps rounding in the
# score small when a residual SD is far below the group SD. All are formed for responses divided by their
# residual SD and orthonormal columns of X, then moved to theta.
function _q2_reml_hessian(prob::CoevoProblem, Q::SparseMatrixCSC, theta::AbstractVector; h = 1e-2)
    k = prob.k; m = 2k; s0 = exp.(theta[m+1:m+2]); f = qr(prob.X); bad = fill(NaN, m + 6, m + 6)
    all(isfinite, theta) && all(>(0), s0) || return bad
    p = _aireml_problem(Q, prob.leaf_node, prob.Y ./ s0', Matrix(f.Q))
    phi = [theta[m+4] - log(s0[1]), theta[m+5] / s0[2], theta[m+6] - log(s0[2]), 0.0, 0.0, theta[m+3]]
    st = _aireml_try(p, phi); st === nothing && return bad
    H = zeros(6, 6)
    for j in 1:6
        for (t, w) in ((-2, 1), (-1, -8), (1, 8), (2, -1))
            x = copy(phi); x[j] += t * h; near = _aireml_try(p, x); near === nothing && return bad
            H[:, j] .+= (w / 12h) .* _aireml_score(p, near)
        end
    end
    # db/dphi_j = -(GLS coefficients of h_j), in the order response 1, then response 2
    J = reduce(hcat, [-vec(permutedims(_aireml_gls(p, st, hj)[1])) for hj in _aireml_working(p, st)])
    ord = [2 * (c - 1) + r for r in 1:2 for c in 1:k]
    U = Matrix(st.Sfac.U)[:, ord]; S = U' * U; SJ = S * J
    A = [S -SJ; -SJ' (H + H') ./ 2 + J' * SJ]
    # theta to (scaled coefficients, phi): R beta_r / s0_r; the group factor and residual parameters swap places
    T = zeros(m + 6, m + 6)
    for r in 1:2; T[(r-1)*k+1:r*k, (r-1)*k+1:r*k] = f.R ./ s0[r]; end
    for (i, j, c) in ((1, 4, 1.0), (2, 5, 1 / s0[2]), (3, 6, 1.0), (4, 1, 1.0), (5, 2, 1.0), (6, 3, 1.0))
        T[m+i, m+j] = c
    end
    out = T' * A * T
    return (out + out') ./ 2
end

# The new engine, then the present one if it did not converge: from its own starts and from the new
# engine's end point. The higher restricted likelihood wins, with ties going to the present engine.
function _fit_q2_reml(e, present, prob, Q, β0, σ0, rho0; kwargs...)
    new = _fit_q2_aireml(prob, Q, β0, σ0, rho0)
    if new !== nothing && new.converged && e.request !== :fast_fail
        e.finished = :aireml
        return new
    end
    best = present()
    if new !== nothing && isfinite(new.reml_loglik)
        again = fit_coevolution_q2_reml(prob, Q; β0 = new.β, Λ0 = new.Λ, σ0 = new.σ_res, rho0 = new.rho12, kwargs...)
        again.reml_loglik > best.reml_loglik && (again.converged || !best.converged) && (best = again)
    end
    keep = new !== nothing && new.reml_loglik > best.reml_loglik + 1e-6 && (new.converged || !best.converged)
    e.finished = keep ? :aireml : :lbfgs
    return keep ? new : best
end

# ---------------------------------------------------------------------------
# Relatedness models (relmat, animal, spatial), one response, sigma ~ 1: REML with K decomposed once.
#
# V = s2 I + t2 Z K Z'. The within-level part of the data sees only s2 I. The level means, scaled by
# sqrt(N), see s2 I + t2 N^(1/2) K N^(1/2), which one eigendecomposition makes diagonal for every
# (s2, t2). A likelihood, score or Hessian then costs O(G p^2) in place of a dense factorisation.
# Only the ratio of the two SDs then needs a search, so neither L-BFGS nor AI steps are used here.
#
# These engines are the default for the REML routes that reach them; `algorithm = :lbfgs` does not reach
# them. For tests, `_with_reml_engine(f, _REMLEngine(:fast))` records in `finished` which engine supplied
# the fit (`:decomposed`, `:aireml`, `:lbfgs`, or `:none` if no such route was reached).

mutable struct _REMLEngine
    const request::Symbol            # :fast, or :fast_fail to force the fallback in tests
    finished::Symbol
end
_REMLEngine(request::Symbol) = _REMLEngine(request, :none)
const _REML_ENGINE_KEY = :drm_reml_engine
function _with_reml_engine(f, e::_REMLEngine)
    e.finished = :none
    return task_local_storage(f, _REML_ENGINE_KEY, e)
end
_reml_engine_request() = something(get(task_local_storage(), _REML_ENGINE_KEY, nothing), _REMLEngine(:fast))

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

# Weighted GLS in the rotated coordinates. Keep the squared residuals separate
# from the leverages: the profile needs their sum even when it is tiny.
function _decomposed_gls(s::_DecomposedRelmat, s2, t2)
    w = 1 ./ (s2 .+ t2 .* s.lam); p = s.p
    M = [s.Rw[:, 1:p] ./ sqrt(s2); sqrt.(w) .* s.Xb]
    z = [s.Rw[:, p+1] ./ sqrt(s2); sqrt.(w) .* s.yb]
    F = qr(M); R = UpperTriangular(F.R); b = F \ z
    e2 = abs2.(z - M * b); lev = vec(sum(abs2, M / R; dims = 2)); m = size(s.Rw, 1)
    ld = s.dfw * log(s2) - sum(log, w) + 2 * sum(log ∘ abs, diag(R))
    ew, eb, hw, hb = sum(e2[1:m]), e2[m+1:end], sum(lev[1:m]), lev[m+1:end]
    return (; ld, w, b, ew, eb, hw, hb)
end

# REML objective, score and GLS coefficients at v = (log residual SD, log group SD).
function _decomposed_reml(s::_DecomposedRelmat, v::AbstractVector)
    s2, t2 = exp(2v[1]), exp(2v[2])
    (; ld, w, b, ew, eb, hw, hb) = _decomposed_gls(s, s2, t2)
    f = 0.5 * (ld + ew + sum(eb) + (s.n - s.p) * log(2π))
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
    d = s.n - s.p; ratio = exp(2h)
    d > 0 && isfinite(ratio) || return Inf, 0.0, [NaN, NaN]
    (; ld, w, ew, eb, hb) = _decomposed_gls(s, 1.0, ratio)
    ss = ew + sum(eb)                         # y'Py at residual SD 1
    isfinite(ss) && ss > 0 || return Inf, 0.0, [NaN, NaN]
    l = 0.5 * (log(ss) - log(d))
    # At the profiled scale the leverages are unchanged, the squared
    # residuals sum to d, and the common scale score vanishes.
    f = 0.5 * (ld + d * (1 + log(2π) + 2l))
    g = dot(ratio .* s.lam .* w, 1 .- hb .- d .* (eb ./ ss))
    return isfinite(f) && isfinite(g) ? (f, g, [l, l + h]) : (Inf, 0.0, [NaN, NaN])
end

# Same-sign slopes can hide both a maximum and a minimum. The cubic Hermite
# interpolant has derivative with quadratic Bernstein coefficients sa, c, sb.
# If c opposes the endpoints, check the *actual* slope at its predicted turn.
# Interpolation only chooses a probe. It never supplies a likelihood or a root.
function _decomposed_probe(a, b, qa, qb)
    sa, sb = qa[2], qb[2]
    c = 3 * (qb[1] - qa[1]) / (b - a) - sa - sb
    (min(sa, sb) >= 0 > c || max(sa, sb) <= 0 < c) || return nothing
    return a + (b - a) * (sa - c) / (sa + sb - 2c)
end

# Search the negative restricted log likelihood. Extend the grid before
# refining brackets so that an outward step cannot skip over the optimum.
function _decomposed_search(s::_DecomposedRelmat; tol = 1e-9)
    hs = collect((-8.0:0.5:12.0) .- 0.5 * log(mean(s.lam)))
    P = [_decomposed_profile(s, h) for h in hs]
    for dir in (-1, 1)
        i = dir < 0 ? 1 : length(hs)
        h, q = hs[i], P[i]
        for _ in 1:60
            isfinite(q[1]) && -dir * q[2] > tol || break
            h += dir; q = _decomposed_profile(s, h)
            if dir < 0
                pushfirst!(hs, h); pushfirst!(P, q)
            else
                push!(hs, h); push!(P, q)
            end
        end
    end
    best = P[argmin(first.(P))]
    # The caller falls back to L-BFGS on numerical failure. Do not pass
    # undefined log SDs to the coefficient solve or the Hessian.
    isfinite(best[1]) || error("no finite REML profile point for the structured Gaussian fit")
    keep(q) = (q[1] < best[1] && (best = q); nothing)
    for i in 1:length(hs)-1
        a, b, qa, qb = hs[i], hs[i+1], P[i], P[i+1]
        isfinite(qa[1]) && isfinite(qb[1]) || continue
        probe = _decomposed_probe(a, b, qa, qb)
        if probe !== nothing
            q = _decomposed_profile(s, probe)
            keep(q)
            if qa[2] < 0 < q[2]
                b, qb = probe, q
            elseif q[2] < 0 < qb[2]
                a, qa = probe, q
            end
        end
        qa[2] < 0 < qb[2] || continue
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
    return best[3]
end

function _fit_relmat_decomposed(fam::Gaussian, y, X, Xσ, gidx, K, nmμ, nmσ, grp)
    _checked_relmat_chol(K, grp)     # same refusals as the present engine
    p = size(X, 2); s = _decompose_relmat(y, X, gidx, Matrix{Float64}(K))
    # The search, the convergence test and the Hessian use y divided by its residual SD c, so that the
    # units of y do not matter. The stored objective and the results are in the units of y.
    c = std(y - X * (X \ y)); c > 0 || (c = 1.0)
    sc = _DecomposedRelmat(s.lam, s.U, s.yb ./ c, s.Xb, [s.Rw[:, 1:p] s.Rw[:, p+1] ./ c], s.dfw, s.n, p, s.obs, s.rootN)
    v = _decomposed_search(sc); tc = [_decomposed_reml(sc, v)[3]; v]
    v = v .+ log(c); th = [c .* tc[1:p]; v]
    nll_reml(t) = _decomposed_nll(s, t; reml = true)
    nll_ml(t) = _decomposed_nll(s, t; reml = false)
    obj(t) = _decomposed_nll(sc, t; reml = true)
    H = ForwardDiff.hessian(obj, tc); unit = [fill(c, p); 1.0; 1.0]
    converged = _unitfree_converged(H, ForwardDiff.gradient(obj, tc))
    blocks = [:mu => 1:p, :sigma => (p+1):(p+1), :resd => (p+2):(p+2)]
    names = [:mu => nmμ, :sigma => nmσ, :resd => [String(grp)]]
    s2, t2 = exp(2v[1]), exp(2v[2]); w = 1 ./ (s2 .+ t2 .* s.lam)
    modes = t2 .* (K[:, s.obs] * (s.rootN .* (s.U * (w .* (s.yb - s.Xb * th[1:p])))))
    scales = Dict(:sigma => exp.(Xσ * th[(p+1):(p+1)]))
    _record_cond_fit!(scales, modes[gidx])
    # Noted for the guard, so that a coefficient flagged only for its units is judged again once it is named.
    V = _derived_vcov(v -> v .* (unit .* unit'), _vcov_from_hessian(H), 1:length(unit))
    fit = _withnll(DrmFit(fam, blocks, names, th, V, -nll_ml(th), length(y), converged,
                          Dict(:mu => X * th[1:p]), Dict(:mu => Vector{Float64}(y)), scales),
                   _reml_fit_nll(nll_reml))
    return _withreml(fit, -nll_reml(th), -nll_ml(th))
end

# The new engine, then the present one if it did not converge: from its own start and from the new
# engine's end point. The higher restricted likelihood wins, with ties going to the present engine. A
# numerical failure of the new engine, or a refusal of K, also goes to the present engine, which then
# gives its own answer or its own error.
function _fit_relmat_reml(e::_REMLEngine, present, args...)
    new = try
        _fit_relmat_decomposed(args...)
    catch err
        err isa Union{ErrorException,ArgumentError,LinearAlgebra.SingularException,LinearAlgebra.PosDefException,
                      LinearAlgebra.LAPACKException} || rethrow()
        e.finished = :lbfgs
        return present(nothing)
    end
    if new.converged && e.request !== :fast_fail
        e.finished = :decomposed
        return new
    end
    old = present(nothing)
    again = all(isfinite, new.theta) ? present(new.theta) : old
    best = again.reml_loglik > old.reml_loglik && (again.converged || !old.converged) ? again : old
    keep = new.reml_loglik > best.reml_loglik + 1e-6 && (new.converged || !best.converged)
    e.finished = keep ? :decomposed : :lbfgs
    return keep ? new : best
end
