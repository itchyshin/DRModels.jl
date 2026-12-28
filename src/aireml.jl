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
