# AI-REML for Gaussian models with one response and any set of random effects on the mean (issue 2065).
#
#   y = X b + sum_k Z_k u_k + e,   u_k ~ N(0, C_k (x) Lambda_k),   e_i ~ N(0, v_i + exp(2 x_i' g)).
#
# Term k has one grouping factor, 1 to 4 coefficients per level with covariance Lambda_k = L_k L_k', and
# either independent levels (C_k = I) or a known relatedness matrix C_k. The v_i are known sampling
# variances (zero without `meta_V`) and g are the coefficients of the `sigma` formula. The SD of a term with
# one coefficient may differ between levels, exp(z_l' a) for level l (`sd(g) ~ z`). This file supplies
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
    Zg::Matrix{Float64}                       # G x a, the design of the log SD (q = 1 only)
    o::Float64                                # added to the log SD (q = 1 only)
end
_AITerm(group, G, W, C = nothing; Zg = ones(G, 1), o = 0.0) =
    _AITerm(group, G, Matrix{Float64}(reshape(W, length(group), :)), C, Zg, o)
_aig_scalar(t::_AITerm) = size(t.W, 2) == 1

struct _AIGeneral
    terms::Vector{_AITerm}
    rows::Vector{UnitRange{Int}}              # positions of each term's coefficients within a data row
    par::Vector{Vector{NTuple{2,Int}}}        # (row, column) of L_k for each parameter, by columns; for a
                                              # term with one coefficient, (j, 1) for column j of its Zg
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
    par = [_aig_scalar(t) ? [(j, 1) for j in axes(t.Zg, 2)] : [(a, c) for c in axes(t.W, 2) for a in c:size(t.W, 2)]
           for t in terms]
    return _AIGeneral(terms, rows, par, cols, offs, r, P, slot, perm, logdetQ, y, X, Xs, v, shift)
end
function _nzslot(A::SparseMatrixCSC, i, j)
    s = A.colptr[j]:A.colptr[j+1]-1
    return s[searchsortedfirst(view(A.rowval, s), i)]
end

struct _AIGeneralState{H}
    nll::Float64
    phi::Vector{Float64}
    L::Vector{Matrix{Float64}}                # L_k; the SD of each level (G x 1) if q = 1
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
    return map(p.terms, p.par) do t, ix
        if _aig_scalar(t)
            at += length(ix)
            return reshape(exp.(t.Zg * phi[at-length(ix)+1:at] .+ t.o), :, 1)
        end
        q = size(t.W, 2); L = zeros(q, q)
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
    all(((M, t),) -> all(isfinite, M) && all(>(0), _aig_scalar(t) ? M : diag(M)), zip(L, p.terms)) && all(x -> isfinite(x) && x > 0, d) || return nothing
    n = length(p.y); np = size(p.cols, 1); Zt = zeros(np, n)
    for (k, t) in enumerate(p.terms)
        if _aig_scalar(t)
            @inbounds for i in 1:n; Zt[p.rows[k][1], i] = t.W[i, 1] * L[k][t.group[i]]; end
            continue
        end
        for (a, c) in p.par[k]
            l = L[k][a, c]; cc = p.rows[k][c]
            @inbounds for i in 1:n; Zt[cc, i] += t.W[i, a] * l; end
        end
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

# Derivatives of the objective in each L_k (all entries, not only the lower triangle) and in each d_i. For
# a term with one coefficient, the derivative in the log SD of each level.
function _aig_natural_score(p::_AIGeneral, st::_AIGeneralState)
    n = length(p.y); np = size(p.cols, 1); K = size(p.X, 2)
    Hinv = st.Hfac isa Cholesky ? inv(st.Hfac) : takahashi_selinv(st.Hfac)
    Si = inv(st.Sfac); FS = st.F * Si
    GL = [zeros(size(L)) for L in st.L]; one = _aig_scalar.(p.terms); GD = zeros(n)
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
            if one[k]; GL[k][t.group[i]] += st.Zt[m, i] * q; continue; end
            for a in axes(t.W, 2); GL[k][a, c] += t.W[i, a] * q; end
        end
    end
    for (k, t) in enumerate(p.terms)
        u = _aig_modes(p, st.u, k); g = _aig_levels(t, st.a)
        GL[k] .-= one[k] ? st.L[k] .* g .* u' : (u * g)'
    end
    return GL, GD
end

function _aig_score(p::_AIGeneral, st::_AIGeneralState, (GL, GD))
    g = Float64[]
    for (k, ix) in enumerate(p.par)
        _aig_scalar(p.terms[k]) && (append!(g, p.terms[k].Zg' * vec(GL[k])); continue)
        for (a, c) in ix; push!(g, GL[k][a, c] * (a == c ? st.L[k][a, a] : 1.0)); end
    end
    return append!(g, p.Xs' * (2 .* st.e2 .* GD))
end
_aireml_score(p::_AIGeneral, st::_AIGeneralState) = _aig_score(p, st, _aig_natural_score(p, st))

# T/2: half the natural score times the second derivatives of the map from phi to (Lambda_k, d). For a
# term with one coefficient, a formula for its SD and related levels, the part between levels is left out;
# this changes the steps, not the solution.
function _aig_halfT(p::_AIGeneral, st::_AIGeneralState, (GL, GD))
    m = length(st.phi); T = zeros(m, m); at = 0
    for (k, ix) in enumerate(p.par)
        if _aig_scalar(p.terms[k])
            r = at .+ (1:length(ix)); at += length(ix); T[r, r] = p.terms[k].Zg' * (vec(GL[k]) .* p.terms[k].Zg)
            continue
        end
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
        g = _aig_levels(t, st.a); u = _aig_modes(p, st.u, k)
        if _aig_scalar(t)
            for j in axes(t.Zg, 2)
                at += 1; z = t.Zg[:, j]; e = z .* st.L[k] .* g; e = t.C === nothing ? e : t.C * e; m = p.rows[k][1]
                @inbounds for i in 1:n; l = t.group[i]; M[i, at] = st.Zt[m, i] * (z[l] * u[l] + e[l]); end
            end
            continue
        end
        g = t.C === nothing ? g : t.C * g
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
        if _aig_scalar(p.terms[k])
            z = p.terms[k].Zg; all(==(z[1]), z) && maximum(st.L[k]) < 1e-3 || continue
            for h in (1.0, 1e-1, 1e-2, 1e-3)
                x = copy(st.phi); x[r] .= (log(h) - p.terms[k].o) / z[1]
                new = _aireml_try(p, x); new !== nothing && new.nll < low.nll && (low = new)
            end
            continue
        end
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
Otherwise `theta = [beta; gamma; parameters of term 1; ...]`, the REML objective `nll`, its Hessian `H` in
`theta`, `converged` and the number of `steps`. The parameters of a term with one coefficient are those of
its log SD; of a longer term, the log diagonal and the other entries of `L`, by columns.
"""
function _fit_aireml_general(y, X, Xs, terms::Vector{_AITerm}; v = nothing)
    n, K = size(X); m = size(Xs, 2)
    n > K > 0 || return nothing              # no mean coefficient: REML is ML, left to the present search
    fX = qr(Matrix{Float64}(X)); fS = qr(Matrix{Float64}(Xs)); RX = Matrix(fX.R); RS = Matrix(fS.R) ./ sqrt(n)
    ok(R) = all(isfinite, R) && minimum(abs, diag(R)) > 1e-10 * maximum(abs, diag(R))
    ok(RX) && ok(RS) || return nothing
    QX = Matrix(fX.Q)[:, 1:K]; QS = Matrix(fS.Q)[:, 1:m] .* sqrt(n)
    res = y - QX * (QX' * y); c = sqrt(sum(abs2, res) / (n - K)); (isfinite(c) && c > 0) || return nothing
    v0 = v === nothing ? zeros(n) : Vector{Float64}(v)
    # With an intercept in the term, the other coefficients are centred: the search then does not depend on
    # where a covariate has its zero. B maps the search coefficients to those of the data.
    rms(W) = [sqrt(sum(abs2, W[:, j]) / n) for j in axes(W, 2)]
    Bs = map(terms) do t
        q = size(t.W, 2); B = Matrix(1.0I, q, q)
        q > 1 && all(==(1), t.W[:, 1]) && for j in 2:q; B[1, j] = -sum(t.W[:, j]) / n; end
        s = rms(t.W * B); all(>(0), s) ? B ./ s' : nothing
    end
    RZ = map(t -> Matrix(qr(t.Zg).R) ./ sqrt(t.G), terms)
    (any(isnothing, Bs) || !all(ok, RZ)) && return nothing
    setup(bs) = _aireml_general(y ./ c, QX, QS, map(terms, bs, RZ) do t, B, R
        _aig_scalar(t) ? _AITerm(t.group, t.G, t.W .* B, t.C; Zg = t.Zg / UpperTriangular(R), o = t.o - log(B[1]) - log(c)) :
                         _AITerm(t.group, t.G, t.W * B, t.C)
    end, v0 ./ c^2, log(c))
    p = try
        setup(Bs)
    catch err
        err isa Union{LinearAlgebra.PosDefException,LinearAlgebra.SingularException,LinearAlgebra.LAPACKException} || rethrow()
        return nothing                        # a relatedness matrix that is not positive definite
    end
    # An SD that is one number has an edge at 1e-6 of the residual SD, and so has the residual SD where
    # there are known sampling variances. `edge!` bounds z * phi + o from below for a constant z.
    nt = sum(length, p.par); M = nt + m; lo = fill(-Inf, M); hi = fill(Inf, M)
    edge!(j, z, o) = z > 0 ? (lo[j] = (log(1e-6) - o) / z) : (hi[j] = (log(1e-6) - o) / z)
    flat(Z) = size(Z, 2) == 1 && all(z -> isapprox(z, Z[1]; rtol = 1e-10), Z)
    at = 0
    for (t, ix) in zip(p.terms, p.par)
        _aig_scalar(t) ? flat(t.Zg) && edge!(at + 1, t.Zg[1], t.o) : foreach(j -> ix[j][1] == ix[j][2] && edge!(at + j, 1.0, 0.0), eachindex(ix))
        at += length(ix)
    end
    v !== nothing && flat(QS) && edge!(M, QS[1], -log(c))
    best = nothing; f0 = 1 / sqrt(length(terms) + 1)
    for (sg, se) in ((f0, f0), (0.1, 1.0), (1.0, 0.1))
        phi = reduce(vcat, [_aig_scalar(t) ? t.Zg \ fill(log(sg) - t.o, t.G) : [a == b ? log(sg) : 0.0 for (a, b) in ix]
                            for (t, ix) in zip(p.terms, p.par)])
        r = _aireml_search(p, [phi; QS \ fill(log(se * c), n)]; lo, hi)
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
    # Back to the data's coefficients. A centred term gets a new Lambda = B Lambda B', with the same
    # objective, but its Hessian is needed in the parameters that are reported.
    st = best.state; Ds = [Matrix(Diagonal(1 ./ rms(t.W))) for t in terms]
    p2 = setup(Ds); phi2 = Float64[]; at = 0
    T = zeros(K + M, K + M)                   # from theta to (scaled beta, phi2), up to a shift
    T[1:K, 1:K] = RX ./ c; T[K+nt+1:K+M, K+1:K+m] = RS
    for (k, ix) in enumerate(p.par)
        r = at .+ (1:length(ix)); at += length(ix)
        if _aig_scalar(terms[k])
            append!(phi2, st.phi[r]); T[K.+r, (K+m).+r] = RZ[k]
            continue
        end
        L = _aig_backL(Ds[k] \ Bs[k], st.L[k])
        for (j, (a, b)) in enumerate(ix)
            push!(phi2, a == b ? log(L[a, a]) : L[a, b]); T[K+r[j], K+m+r[j]] = a == b ? 1.0 : 1 / Ds[k][a, a] / c
        end
    end
    append!(phi2, _aig_sigma(p, st.phi))
    theta = zeros(K + M); theta[1:K] = c .* (RX \ st.b); theta[K+1:K+m] = RS \ _aig_sigma(p, st.phi); at = 0
    for (k, ix) in enumerate(p.par)
        r = at .+ (1:length(ix)); at += length(ix)
        theta[(K+m).+r] = _aig_scalar(terms[k]) ? RZ[k] \ phi2[r] :
            [a == b ? phi2[r[j]] + log(c * Ds[k][a, a]) : phi2[r[j]] * c * Ds[k][a, a] for (j, (a, b)) in enumerate(ix)]
    end
    out(H, conv) = (; theta, nll = st.nll + (n - K) * log(c) + sum(log ∘ abs, diag(RX)), H, converged = conv, steps = best.steps)
    bad = fill(NaN, K + M, K + M); s2 = _aireml_try(p2, phi2); s2 === nothing && return out(bad, false)
    # Five-point differences of the score along the columns of C, with (AI + I)^-1 = C C'. A step is then a
    # hundredth of a standard error, or 0.01 where the data say little. A step of 0.01 in each parameter is
    # far too long for a block whose covariate has its zero far from the data.
    U0 = cholesky(Symmetric(_aireml_derivatives(p2, s2)[2] + I)).U; C = inv(U0); H = zeros(M, M); h = 1e-2
    for j in 1:M, (t, w) in ((-2, 1), (-1, -8), (1, 8), (2, -1))
        near = _aireml_try(p2, phi2 .+ (t * h) .* C[:, j]); near === nothing && return out(bad, false)
        H[:, j] .+= (w / 12h) .* (C' * _aireml_score(p2, near))
    end
    flat2 = _unitfree_converged(H, C' * _aireml_score(p2, s2)); H = U0' * ((H + H') ./ 2) * U0
    # With b(phi) the GLS coefficients and S = X'V^-1 X, the objective in (beta, phi) is
    # R(phi) + (beta - b(phi))' S (beta - b(phi)) / 2, so its blocks are S, -S J and R'' + J'S J.
    J = -_aig_gls(p2, s2, _aig_working(p2, s2))[1]; U = s2.Sfac.U; S = Matrix(U' * U); SJ = S * J
    A = [S -SJ; -SJ' H + J' * SJ]; ok2 = best.ok && flat2 && all(isfinite, A)
    A = T' * A * T
    return out((A + A') ./ 2, ok2)
end

# A REML fit by `fast`, a function that returns such a result or `nothing`, with the present search as its
# fallback. `present(start)` runs that search from `start` (`nothing` for its own start) and returns `theta`,
# `H`, `converged` and `steps`; `obj` is the objective it minimises. The present search is used on request
# (`algorithm = :lbfgs`) or where the new engine did not converge; it then also runs from the new engine's
# end point, and the lower objective is kept, with ties going to the present search.
function _reml_fit(fast, present, obj)
    e = _reml_engine_request()
    e.request === :lbfgs && (e.finished = :lbfgs; return present(nothing))
    new = fast()
    new !== nothing && new.converged && e.request !== :fast_fail && (e.finished = :aireml; return new)
    old = present(nothing); e.finished = :lbfgs
    new !== nothing && all(isfinite, new.theta) && all(isfinite, get(new, :H, 0.0)) || return old
    f(x) = (z = obj(x.theta); isfinite(z) ? z : Inf)
    f(new) < f(old) - 1e-6 || return old
    again = present(new.theta)
    best = f(again) < f(old) && (again.converged || !old.converged) ? again : old
    f(new) < f(best) - 1e-6 && (new.converged || !best.converged) && (e.finished = :aireml; return new)
    return best
end

# L-BFGS from `start` with automatic derivatives, in the form that `_reml_fit` takes.
function _present_search(obj, start, g_tol)
    r = Optim.optimize(obj, start, Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
    theta = Optim.minimizer(r); H = ForwardDiff.hessian(obj, theta)
    return (; theta, H, converged = !_optim_capped(r) && _unitfree_converged(H, ForwardDiff.gradient(obj, theta)),
            steps = Optim.iterations(r))
end

# The same result in the parameters `theta` of a fitter, where `engine(theta)` gives those used above. The
# score is zero at the estimate, so the Hessian needs only first derivatives of the map.
_aireml_reparam(r, theta, engine) = (J = ForwardDiff.jacobian(engine, theta); merge(r, (; theta, H = J' * r.H * J)))
