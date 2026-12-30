# AI-REML for Gaussian models with one response and any set of random effects on the mean (issue 2065).
#
#   y = X b + sum_k Z_k u_k + e,   u_k ~ N(0, C_k (x) Lambda_k),   e_i ~ N(0, v_i + exp(2 x_i' g)).
#
# Term k has one grouping factor, 1 to 4 coefficients per level with covariance Lambda_k = L_k L_k', and
# either independent levels (C_k = I) or a known relatedness matrix C_k. The v_i are known sampling
# variances (zero without `meta_V`) and g are the coefficients of the `sigma` formula. This file supplies
# the model type for the loop `_aireml_search` (src/aireml.jl); the derivation is section 13 of
# docs/src/developer-notes/aireml-gaussian.md.
#
# The search uses y divided by its residual SD, orthonormal columns of X and of the sigma design, and
# columns of Z_k scaled to unit root mean square, so that units do not matter.

struct _AITerm
    group::Vector{Int}
    G::Int
    W::Matrix{Float64}                        # n x q, the row weights of the q coefficients
    C::Union{Nothing,Matrix{Float64}}         # relatedness matrix, or nothing for independent levels
end
_AITerm(group, G, w::AbstractVector, C = nothing) = _AITerm(group, G, reshape(collect(Float64, w), :, 1), C)

struct _AIGeneral
    terms::Vector{_AITerm}
    rows::Vector{UnitRange{Int}}              # positions of each term's coefficients within a data row
    par::Vector{Vector{NTuple{2,Int}}}        # (row, column) of L_k for each parameter, by columns
    cols::Matrix{Int}                         # p x n, the random-effect columns that a data row loads
    offs::Vector{Int}                         # first random-effect column of each term, minus one
    r::Int                                    # number of random-effect columns
    prior::Union{Matrix{Float64},SparseMatrixCSC{Float64,Int}}   # blockdiag(C_k^-1 (x) I)
    slot::Vector{Int}                         # where each entry of a row's outer product goes in H
    perm::Vector{Int}                         # fill-reducing order of a sparse H
    logdetQ::Float64
    y::Vector{Float64}
    X::Matrix{Float64}
    Xs::Matrix{Float64}
    v::Vector{Float64}
    shift::Float64                            # log of the factor that y was divided by
end

function _aireml_general(y, X, Xs, terms::Vector{_AITerm}, v, shift)
    n = length(y); rows = UnitRange{Int}[]; offs = Int[]; p = 0; r = 0
    for t in terms
        q = size(t.W, 2)
        push!(rows, p+1:p+q); push!(offs, r); p += q; r += q * t.G
    end
    cols = Matrix{Int}(undef, p, n)
    for (k, t) in enumerate(terms), i in 1:n, c in 1:length(rows[k])
        cols[rows[k][c], i] = offs[k] + length(rows[k]) * (t.group[i] - 1) + c
    end
    logdetQ = 0.0; dense = any(t -> t.C !== nothing, terms)
    I0 = Int[]; J0 = Int[]; V0 = Float64[]
    prior = zeros(dense ? r : 0, dense ? r : 0)
    for (k, t) in enumerate(terms)
        q = length(rows[k]); at = offs[k] .+ (1:q*t.G)
        if t.C === nothing
            dense ? foreach(j -> prior[j, j] = 1.0, at) : (append!(I0, at); append!(J0, at); append!(V0, ones(length(at))))
        else
            fac = cholesky(Symmetric(t.C)); logdetQ -= q * logdet(fac)
            prior[at, at] = kron(inv(fac), Matrix(1.0I, q, q))
        end
    end
    if dense
        slot = [(cols[b, i] - 1) * r + cols[a, i] for i in 1:n for b in 1:p for a in 1:p]
        P = prior; perm = Int[]
    else
        for i in 1:n, b in 1:p, a in 1:p; push!(I0, cols[a, i]); push!(J0, cols[b, i]); push!(V0, 0.0); end
        P = sparse(I0, J0, V0, r, r)
        slot = [_nzslot(P, cols[a, i], cols[b, i]) for i in 1:n for b in 1:p for a in 1:p]
        H0 = copy(P); foreach(s -> H0.nzval[s] += 1e-3, slot); foreach(j -> H0[j, j] += p * n, 1:r)
        perm = cholesky(Symmetric(H0)).p
    end
    par = [[(a, c) for c in 1:length(q) for a in c:length(q)] for q in rows]
    return _AIGeneral(terms, rows, par, cols, offs, r, P, slot, perm, logdetQ, y, X, Xs, v, shift)
end
function _nzslot(A::SparseMatrixCSC, i, j)
    s = A.colptr[j]:A.colptr[j+1]-1
    return s[searchsortedfirst(view(A.rowval, s), i)]
end

struct _AIGeneralState{H}
    nll::Float64
    phi::Vector{Float64}
    L::Vector{Matrix{Float64}}
    d::Vector{Float64}
    e2::Vector{Float64}                       # exp(2 x_i' g), in the units of the scaled y
    Zt::Matrix{Float64}                       # p x n, the nonzero entries of Z L
    Hfac::H
    F::Matrix{Float64}                        # H^-1 (ZL)' D^-1 X
    Sfac::Cholesky{Float64,Matrix{Float64}}
    b::Vector{Float64}
    u::Vector{Float64}                        # modes on the scale where their precision is `prior`
    a::Vector{Float64}                        # P y
end

function _aig_L(p::_AIGeneral, phi)
    at = 0
    return map(p.par) do ix
        q = maximum(first, ix); L = zeros(q, q)
        for (a, c) in ix; at += 1; L[a, c] = a == c ? exp(phi[at]) : phi[at]; end
        L
    end
end
_aig_sigma(p::_AIGeneral, phi) = @view phi[end-size(p.Xs, 2)+1:end]

function _aig_Zmul(p, Zt, u::AbstractMatrix)            # (Z L) u
    out = zeros(length(p.y), size(u, 2))
    @inbounds for j in axes(u, 2), i in axes(out, 1), c in axes(Zt, 1); out[i, j] += Zt[c, i] * u[p.cols[c, i], j]; end
    return out
end
function _aig_Ztmul(p, Zt, M::AbstractMatrix)           # (Z L)' M
    out = zeros(p.r, size(M, 2))
    @inbounds for j in axes(M, 2), i in axes(M, 1), c in axes(Zt, 1); out[p.cols[c, i], j] += Zt[c, i] * M[i, j]; end
    return out
end

function _aireml_try(p::_AIGeneral, phi::AbstractVector)
    all(isfinite, phi) || return nothing
    L = _aig_L(p, phi); e2 = exp.(2 .* (p.Xs * _aig_sigma(p, phi) .- p.shift)); d = p.v .+ e2
    all(M -> all(isfinite, M) && all(>(0), diag(M)), L) && all(x -> isfinite(x) && x > 0, d) || return nothing
    n = length(p.y); np = size(p.cols, 1); Zt = zeros(np, n)
    for (k, t) in enumerate(p.terms), (a, c) in p.par[k]
        l = L[k][a, c]; cc = p.rows[k][c]
        @inbounds for i in 1:n; Zt[cc, i] += t.W[i, a] * l; end
    end
    H = copy(p.prior); nz = H isa Matrix ? H : H.nzval; s = 0
    @inbounds for i in 1:n
        w = 1 / d[i]
        for b in 1:np, a in 1:np; s += 1; nz[p.slot[s]] += w * Zt[a, i] * Zt[b, i]; end
    end
    try
        Hfac = H isa Matrix ? cholesky!(Symmetric(H)) : cholesky(Symmetric(H); perm = p.perm)
        DX = p.X ./ d; Cvb = _aig_Ztmul(p, Zt, DX); F = Matrix(Hfac \ Cvb)
        Sfac = cholesky(Symmetric(p.X' * DX - Cvb' * F))
        w = reshape(p.y ./ d, :, 1); rv = vec(_aig_Ztmul(p, Zt, w))
        b = Sfac \ (p.X' * vec(w) - F' * rv)
        u = Vector(Hfac \ rv) - F * b
        res = p.y - p.X * b - vec(_aig_Zmul(p, Zt, reshape(u, :, 1))); a = res ./ d
        # y'Py as a sum of squares, so that no digits are lost when the residual variance is small
        nll = 0.5 * ((n - length(b)) * log(2pi) + sum(log, d) - p.logdetQ + logdet(Hfac) + logdet(Sfac) +
                     dot(res, a) + dot(u, p.prior, u))
        return isfinite(nll) ? _AIGeneralState(nll, collect(Float64, phi), L, d, e2, Zt, Hfac, F, Sfac, b, u, a) : nothing
    catch err
        err isa Union{LinearAlgebra.PosDefException,LinearAlgebra.SingularException,LinearAlgebra.LAPACKException} || rethrow()
        return nothing
    end
end

# Z_k'a, one row per level.
function _aig_levels(t::_AITerm, a)
    out = zeros(t.G, size(t.W, 2))
    @inbounds for c in axes(t.W, 2), i in eachindex(a); out[t.group[i], c] += t.W[i, c] * a[i]; end
    return out
end
_aig_modes(p::_AIGeneral, u, k) = reshape(view(u, p.offs[k] .+ (1:length(p.rows[k])*p.terms[k].G)), length(p.rows[k]), :)

# Derivatives of the objective in each L_k (all entries, not only the lower triangle) and in each d_i.
function _aig_natural_score(p::_AIGeneral, st::_AIGeneralState)
    n = length(p.y); np = size(p.cols, 1); K = size(p.X, 2)
    Hinv = st.Hfac isa Cholesky ? inv(st.Hfac) : takahashi_selinv(st.Hfac)
    Si = inv(st.Sfac); FS = st.F * Si
    GL = [zeros(size(L)) for L in st.L]; GD = zeros(n)
    hz = zeros(np); xh = zeros(K); f = zeros(np)
    @inbounds for i in 1:n
        ci = view(p.cols, :, i)
        for a in 1:np
            hz[a] = 0.0
            for b in 1:np; hz[a] += Hinv[ci[a], ci[b]] * st.Zt[b, i]; end
        end
        for j in 1:K
            xh[j] = p.X[i, j]
            for a in 1:np; xh[j] -= st.F[ci[a], j] * st.Zt[a, i]; end
        end
        lev = 0.0
        for a in 1:np
            f[a] = 0.0
            for j in 1:K; f[a] += FS[ci[a], j] * xh[j]; end
            lev += st.Zt[a, i] * hz[a]
        end
        for j in 1:K, l in 1:K; lev += xh[j] * Si[j, l] * xh[l]; end
        w = 1 / st.d[i]
        GD[i] = 0.5 * (w - lev * w^2 - st.a[i]^2)
        for (k, t) in enumerate(p.terms), c in axes(t.W, 2)
            m = p.rows[k][c]; q = w * (hz[m] - f[m])
            for a in axes(t.W, 2); GL[k][a, c] += t.W[i, a] * q; end
        end
    end
    for (k, t) in enumerate(p.terms); GL[k] .-= (_aig_modes(p, st.u, k) * _aig_levels(t, st.a))'; end
    return GL, GD
end

function _aig_score(p::_AIGeneral, st::_AIGeneralState, (GL, GD))
    g = Float64[]
    for (k, ix) in enumerate(p.par), (a, c) in ix; push!(g, GL[k][a, c] * (a == c ? st.L[k][a, a] : 1.0)); end
    return append!(g, p.Xs' * (2 .* st.e2 .* GD))
end
_aireml_score(p::_AIGeneral, st::_AIGeneralState) = _aig_score(p, st, _aig_natural_score(p, st))

# T/2: half the natural score times the second derivatives of the map from phi to (Lambda_k, d).
function _aig_halfT(p::_AIGeneral, st::_AIGeneralState, (GL, GD))
    m = length(st.phi); T = zeros(m, m); at = 0
    for (k, ix) in enumerate(p.par)
        L = st.L[k]; M = GL[k] / LowerTriangular(L) ./ 2; M = (M + M') ./ 2      # df/dLambda_k
        s = [a == c ? L[a, a] : 1.0 for (a, c) in ix]
        for (i, (a, c)) in enumerate(ix), (j, (b, e)) in enumerate(ix); c == e && (T[at+i, at+j] = s[i] * s[j] * M[a, b]); end
        for (i, (a, c)) in enumerate(ix); a == c && (T[at+i, at+i] += GL[k][a, a] * L[a, a] / 2); end
        at += length(ix)
    end
    T[at+1:m, at+1:m] = p.Xs' * (2 .* st.e2 .* GD .* p.Xs)
    return T
end

# h_j = (dV/dphi_j) P y, one column per parameter.
function _aig_working(p::_AIGeneral, st::_AIGeneralState)
    n = length(p.y); M = zeros(n, length(st.phi)); at = 0
    for (k, t) in enumerate(p.terms)
        g = _aig_levels(t, st.a); g = t.C === nothing ? g : t.C * g; u = _aig_modes(p, st.u, k)
        for (a, c) in p.par[k]
            at += 1; s = a == c ? st.L[k][a, a] : 1.0; m = p.rows[k][c]
            @inbounds for i in 1:n; M[i, at] = s * (t.W[i, a] * u[c, t.group[i]] + st.Zt[m, i] * g[t.group[i], a]); end
        end
    end
    M[:, at+1:end] = 2 .* st.e2 .* st.a .* p.Xs
    return M
end

# GLS coefficients of each column of M, and P M.
function _aig_gls(p::_AIGeneral, st::_AIGeneralState, M)
    w = M ./ st.d; rv = _aig_Ztmul(p, st.Zt, w)
    b = st.Sfac \ (p.X' * w - st.F' * rv)
    return b, (M - p.X * b - _aig_Zmul(p, st.Zt, Matrix(st.Hfac \ rv) - st.F * b)) ./ st.d
end

function _aireml_derivatives(p::_AIGeneral, st::_AIGeneralState)
    G = _aig_natural_score(p, st); M = _aig_working(p, st); A = 0.5 .* (M' * _aig_gls(p, st, M)[2])
    return _aig_score(p, st, G), (A + A') ./ 2, _aig_halfT(p, st, G)
end

# A term whose Lambda has an SD near 0 or a correlation near +-1 is at a minimum only if df/dLambda has no
# negative eigenvalue there; the score in phi vanishes at such an edge either way (see `_aireml_escape`).
# Returns a lower starting point, or `nothing`.
function _aireml_escape(p::_AIGeneral, st::_AIGeneralState)
    at = 0; low = st
    for (k, ix) in enumerate(p.par)
        r = at .+ (1:length(ix)); at += length(ix)
        L = st.L[k]; minimum(diag(L)) < 1e-3 || continue
        Λ = L * L'
        put(M) = (C = cholesky(Symmetric(M)).L; x = copy(st.phi); x[r] = [a == c ? log(C[a, a]) : C[a, c] for (a, c) in ix]; x)
        inside = _aireml_try(p, put(Λ + 1e-6I)); inside === nothing && continue
        M = _aig_natural_score(p, inside)[1][k] / LowerTriangular(inside.L[k]) ./ 2
        all(isfinite, M) || continue
        E = eigen(Symmetric((M + M') ./ 2)); E.values[1] < 0 || continue
        w = E.vectors[:, 1]
        for h in (1.0, 1e-1, 1e-2, 1e-3, 1e-4)
            new = _aireml_try(p, put(Λ + h * w * w' + 1e-12I)); new !== nothing && new.nll < low.nll && (low = new)
        end
    end
    return low.nll < st.nll - 1e-9 ? low.phi : nothing
end

# The coefficients of term k in the order and units of the data, from those of the search: u = B u_search,
# so L = B L_search made lower triangular by a QR step, which does not square it.
function _aig_backL(B, L)
    R = qr(Matrix((B * L)')).R; s = sign.(diag(R)); s[s .== 0] .= 1
    return Matrix((s .* R)')
end

"""
    _fit_aireml_general(y, X, Xs, terms; v = nothing)

REML fit of the model above. `nothing` if the model cannot be set up or no start can be evaluated.
Otherwise the coefficients `beta` and `gamma`, the lower triangular `L` of each term, the REML objective
`nll`, `converged`, and `H`, the Hessian of the REML objective in
`[beta; gamma; parameters of term 1; ...]`, where the parameters of a term are the log diagonal and the
other entries of `L`, by columns.
"""
function _fit_aireml_general(y, X, Xs, terms::Vector{_AITerm}; v = nothing)
    n, K = size(X); m = size(Xs, 2)
    n > K || return nothing
    fX = qr(Matrix{Float64}(X)); fS = qr(Matrix{Float64}(Xs)); RX = Matrix(fX.R); RS = Matrix(fS.R) ./ sqrt(n)
    ok(R) = all(isfinite, R) && minimum(abs, diag(R)) > 1e-10 * maximum(abs, diag(R))
    ok(RX) && ok(RS) || return nothing
    QX = Matrix(fX.Q)[:, 1:K]; QS = Matrix(fS.Q)[:, 1:m] .* sqrt(n)
    res = y - QX * (QX' * y); c = sqrt(sum(abs2, res) / (n - K)); (isfinite(c) && c > 0) || return nothing
    v0 = v === nothing ? zeros(n) : Vector{Float64}(v)
    # With an intercept in the term, the other coefficients are centred: the search then does not depend on
    # where a covariate has its zero. B maps the search coefficients to those of the data.
    Bs = map(terms) do t
        q = size(t.W, 2); B = Matrix(1.0I, q, q)
        q > 1 && all(==(1), t.W[:, 1]) && for j in 2:q; B[1, j] = -sum(t.W[:, j]) / n; end
        w = t.W * B; s = [sqrt(sum(abs2, w[:, j]) / n) for j in 1:q]
        all(>(0), s) ? B ./ s' : nothing
    end
    any(isnothing, Bs) && return nothing
    setup(bs) = _aireml_general(y ./ c, QX, QS, [_AITerm(t.group, t.G, t.W * B, t.C) for (t, B) in zip(terms, bs)], v0 ./ c^2, log(c))
    p = try
        setup(Bs)
    catch err
        err isa Union{LinearAlgebra.PosDefException,LinearAlgebra.SingularException,LinearAlgebra.LAPACKException} || rethrow()
        return nothing                        # a relatedness matrix that is not positive definite
    end
    nt = sum(length, p.par); one_sigma = m == 1 && all(==(Xs[1]), Xs)
    isdiag = [a == b for ix in p.par for (a, b) in ix]
    lo = [[d ? log(1e-6) : -Inf for d in isdiag]; fill(-Inf, m)]; hi = fill(Inf, nt + m)
    # With known sampling variances the remaining residual SD can be zero.
    v !== nothing && one_sigma && (QS[1] > 0 ? (lo[end] = log(1e-6) + log(c)) : (hi[end] = -log(1e-6) - log(c)))
    best = nothing
    for (sg, se) in ((1 / sqrt(length(terms) + 1), 1 / sqrt(length(terms) + 1)), (0.1, 1.0), (1.0, 0.1))
        phi = [[d ? log(sg) : 0.0 for d in isdiag]; QS \ fill(log(se * c), n)]
        r = _aireml_search(p, phi; lo, hi)
        r.state === nothing && continue
        (best === nothing || r.state.nll < best.state.nll - 1e-8 || (r.ok && !best.ok && r.state.nll < best.state.nll + 1e-8)) && (best = r)
    end
    best === nothing && return nothing
    for _ in 1:5
        next = _aireml_escape(p, best.state); next === nothing && break
        r = _aireml_search(p, next; lo, hi)
        r.state !== nothing && r.state.nll < best.state.nll - 1e-9 || break
        best = r
    end
    # Back to the data's coefficients: only a rotation of Lambda for a centred term, so the objective is
    # the same, but the Hessian is needed in the parameters that are reported.
    st = best.state; Ls = [_aig_backL(B, L) .* c for (B, L) in zip(Bs, st.L)]
    Ds = [Matrix(Diagonal([1 / sqrt(sum(abs2, t.W[:, j]) / n) for j in axes(t.W, 2)])) for t in terms]
    p2 = setup(Ds); phi2 = Float64[]
    for (k, ix) in enumerate(p2.par), (a, b) in ix
        x = Ls[k][a, b] / Ds[k][a, a] / c; push!(phi2, a == b ? log(x) : x)
    end
    append!(phi2, _aig_sigma(p, st.phi))
    s2 = _aireml_try(p2, phi2)
    M = nt + m; bad = fill(NaN, K + M, K + M); gamma = RS \ _aig_sigma(p, st.phi); beta = c .* (RX \ st.b)
    out(H, conv) = (; beta, gamma, L = Ls, nll = st.nll + (n - K) * log(c) + sum(log ∘ abs, diag(RX)), H, converged = conv)
    s2 === nothing && return out(bad, false)
    H = zeros(M, M); h = 1e-2
    for j in 1:M, (t, w) in ((-2, 1), (-1, -8), (1, 8), (2, -1))
        x = copy(phi2); x[j] += t * h; near = _aireml_try(p2, x); near === nothing && return out(bad, false)
        H[:, j] .+= (w / 12h) .* _aireml_score(p2, near)
    end
    # With b(phi) the GLS coefficients and S = X'V^-1 X, the objective in (beta, phi) is
    # R(phi) + (beta - b(phi))' S (beta - b(phi)) / 2, so its blocks are S, -S J and R'' + J'S J.
    J = -_aig_gls(p2, s2, _aig_working(p2, s2))[1]; U = s2.Sfac.U; S = Matrix(U' * U); SJ = S * J
    A = [S -SJ; -SJ' (H + H') ./ 2 + J' * SJ]
    g = [zeros(K); _aireml_score(p2, s2)]
    # to [beta; gamma; terms]: R beta / c, and L entries in the units of the data
    T = zeros(K + M, K + M); T[1:K, 1:K] = RX ./ c; T[K+nt+1:K+M, K+1:K+m] = RS; at = 0
    for (k, ix) in enumerate(p2.par), (a, b) in ix
        at += 1; T[K+at, K+m+at] = a == b ? 1.0 : 1 / Ds[k][a, a] / c
    end
    A = (A + A') ./ 2
    return out(Symmetric(T' * A * T) |> Matrix, best.ok && _unitfree_converged(A, g))
end
