# Takahashi selected inverse for sparse positive-definite matrices.
#
# WHY THIS FILE EXISTS
# --------------------
# `src/sparse_phy_grad.jl`'s analytic gradient and `src/em_phylo.jl`'s E-step
# both need entries of `Q⁻¹` for a SPARSE precision `Q`. The Takahashi (1973) /
# Erisman–Tinney (1975) recursion gives the entries of `Q⁻¹` at the sparsity
# pattern of `L + Lᵀ` without forming the dense inverse.
#
# PERFORMANCE KERNEL (ported from HSquared.jl, 2026-09-24 lane C pilot)
# --------------------------------------------------------------------
# The hot recursion lives in `_selinv_zvals`. Cost is `Θ(Σⱼ|L[:,j]|²)`, not
# `O(nnz(L))`. HSquared.jl #361 replaced per-pair binary searches with a
# cap-free clique scatter (bit-identical). HSquared.jl #363 added an aligned-tail
# `@simd` path gated at a stated rtol (1.3e-15 relative at fill 471). Default
# here matches H²: scatter + SIMD. Use `_selinv_zvals(ch; strict_order=true)`
# for the bit-identical merge, or `per_pair=true` for the original recursion.
# Provenance: MIT code from itchyshin/HSquared.jl `src/takahashi_selinv.jl` on
# `origin/main` after #363; itself adapted earlier from this DRM file.
#
# IMPORTANT CAVEAT
# ----------------
# Exact only at entries in the `L + Lᵀ` pattern. The diagonal is always in
# pattern. Leaf-to-leaf covariances outside the elimination tree are not.
#
# THE MATH (column-oriented recursion)
# ------------------------------------
# Let `P Q Pᵀ = L Lᵀ`. Compute `Z = (P Q Pᵀ)⁻¹` at the symmetric `L + Lᵀ`
# pattern; recover `Q⁻¹` by `Z[invperm(ch.p), invperm(ch.p)]`.

# Binary search for row i in column j. Keep offsets in native Int, including
# on the Int32 CHOLMOD path. A sought row need not fit the stored index type:
# it can simply be absent. Check the slice before the unchecked search.
@inline function _csc_rowidx(colptr::AbstractVector{<:Integer},
                             rowval::AbstractVector{<:Integer},
                             j::Integer, i::Integer)
    Base.require_one_based_indexing(colptr, rowval)
    (j isa Bool || i isa Bool) && throw(ArgumentError("CSC indices must not be Bool"))
    1 <= j < length(colptr) || throw(BoundsError(colptr, j))
    c = Int(j)
    first = colptr[c]
    stop = colptr[c + 1]
    1 <= first <= stop <= length(rowval) + 1 ||
        throw(ArgumentError("invalid CSC column pointers"))
    lo = Int(first)
    hi = Int(stop) - 1
    @inbounds while lo <= hi
        m = lo + ((hi - lo) >>> 1)
        rm = rowval[m]
        if rm == i
            return m
        elseif rm < i
            lo = m + 1
        else
            hi = m - 1
        end
    end
    return -1
end

const _SELINV_FACTOR_ERROR =
    "takahashi_selinv / takahashi_diag need a successful Cholesky factor; " *
    "the matrix is not positive definite"

# Validate the assumptions of the inbounds recursion once, not per clique.
# CHOLMOD can report success even for a NaN pivot. It can also expose an
# LDLᵀ factor through the same Julia Factor type as an LLᵀ factor.
function _selinv_check_lower(L::SparseMatrixCSC, perm)
    n = size(L, 1)
    size(L, 2) == n || throw(DimensionMismatch("Cholesky factor must be square"))
    cp, rows, vals = L.colptr, L.rowval, L.nzval
    Base.require_one_based_indexing(cp, rows, vals, perm)
    length(perm) == n && isperm(perm) ||
        throw(ArgumentError("invalid Cholesky permutation"))
    length(cp) == n + 1 && cp[1] == 1 && cp[end] == length(vals) + 1 &&
        length(rows) == length(vals) || throw(ArgumentError("invalid Cholesky CSC storage"))
    maxm = 0
    for j in 1:n
        start, stop = cp[j], cp[j + 1]
        1 <= start < stop <= length(vals) + 1 ||
            throw(ArgumentError("Cholesky factor has a missing diagonal or invalid column pointers"))
        rows[start] == j && isfinite(vals[start]) && vals[start] > 0 ||
            throw(ArgumentError("Cholesky factor must have a positive finite diagonal"))
        prev = j
        for k in (Int(start) + 1):(Int(stop) - 1)
            r = rows[k]
            prev < r <= n || throw(ArgumentError("invalid Cholesky lower-triangular row pattern"))
            isfinite(vals[k]) || throw(ArgumentError("Cholesky factor contains non-finite entries"))
            prev = r
        end
        maxm = max(maxm, Int(stop) - Int(start) - 1)
    end
    return maxm
end

# A finite positive factor can still have an inverse outside Float64 range.
# Never silently return non-finite entries or a zero/negative variance.
function _selinv_check_result(Zvals, colptr, n)
    all(isfinite, Zvals) || throw(ArgumentError("selected inverse contains non-finite entries"))
    for j in 1:n
        Zvals[colptr[j]] > 0 || throw(ArgumentError("selected inverse diagonal must be positive"))
    end
    return nothing
end

# Shared Takahashi recursion. The returned values are aligned with sparse(ch.L)
# in permuted ordering, each column starting with its diagonal.
function _selinv_zvals(ch::SparseArrays.CHOLMOD.Factor{Float64}; per_pair::Bool = false,
                       strict_order::Bool = false)
    issuccess(ch) || throw(ArgumentError(_SELINV_FACTOR_ERROR))
    L = try
        sparse(ch.L)
    catch e
        e isa InterruptException && rethrow()
        e isa OutOfMemoryError && rethrow()
        throw(ArgumentError("takahashi_selinv / takahashi_diag need a successful Cholesky factor in LLᵀ form: $(sprint(showerror, e))"))
    end
    perm = ch.p
    n = size(L, 1)
    maxm = _selinv_check_lower(L, perm)
    colptr = L.colptr
    rowval = L.rowval
    Lvals = L.nzval
    Zvals = zeros(Float64, length(Lvals))
    if per_pair
        _selinv_zvals_per_pair!(Zvals, colptr, rowval, Lvals, n)
        _selinv_check_result(Zvals, colptr, n)
        return Zvals, colptr, rowval, perm, n
    end

    # Column j needs, for each clique row i_q, the sum over all clique
    # members p of L[i_p,j] * Z[i_p,i_q], accumulated in ascending p.
    # Walk p once and merge column i_p with the clique tail. Each match
    # contributes both to s_p and to s_q. The strict merge preserves the
    # original per-pair accumulation order. Scratch has no clique-width cap.
    acc = zeros(Float64, maxm)
    @inbounds for j in n:-1:1
        cs = colptr[j]; ce = colptr[j + 1] - 1
        invLjj = 1.0 / Lvals[cs]
        m = ce - cs
        if m == 0
            Zvals[cs] = invLjj * invLjj
            continue
        end
        for q in 1:m
            acc[q] = 0.0
        end
        for p in 1:m
            ip = rowval[cs + p]
            lp = Lvals[cs + p]
            pcs = colptr[ip]; pce = colptr[ip + 1] - 1
            sp = acc[p] + lp * Zvals[pcs]
            ntail = m - p
            if ntail > 0
                # By the Cholesky fill-path property the clique tail is a
                # subset of column i_p's pattern. Matching endpoints with
                # exactly ntail entries between them implies alignment.
                # SIMD may reassociate the reduction; strict_order disables it.
                if !strict_order && (pce - pcs) >= ntail &&
                   rowval[pcs + 1] == rowval[cs + p + 1] && rowval[pcs + ntail] == rowval[cs + m]
                    @simd for t in 1:ntail
                        v = Zvals[pcs + t]
                        sp += Lvals[cs + p + t] * v
                        acc[p + t] = muladd(lp, v, acc[p + t])
                    end
                elseif (pce - pcs) <= 11 * ntail
                    a = pcs + 1
                    q = p + 1
                    while q <= m && a <= pce
                        iq = rowval[cs + q]
                        ra = rowval[a]
                        if ra == iq
                            v = Zvals[a]
                            sp += Lvals[cs + q] * v
                            acc[q] += lp * v
                            a += 1; q += 1
                        elseif ra < iq
                            a += 1
                        else
                            q += 1
                        end
                    end
                else
                    # Column i_p is long relative to the tail: search per entry.
                    for q in (p + 1):m
                        idx = _csc_rowidx(colptr, rowval, ip, rowval[cs + q])
                        if idx != -1
                            v = Zvals[idx]
                            sp += Lvals[cs + q] * v
                            acc[q] += lp * v
                        end
                    end
                end
            end
            acc[p] = sp
        end
        for q in 1:m
            Zvals[cs + q] = -acc[q] * invLjj
        end
        s = 0.0
        for off_k in (cs + 1):ce
            s += Lvals[off_k] * Zvals[off_k]
        end
        Zvals[cs] = invLjj * invLjj - s * invLjj
    end
    _selinv_check_result(Zvals, colptr, n)
    return Zvals, colptr, rowval, perm, n
end

# Original per-pair recursion, kept as a bitwise reference for strict_order.
function _selinv_zvals_per_pair!(Zvals, colptr, rowval, Lvals, n)
    @inbounds for j in n:-1:1
        cs = colptr[j]; ce = colptr[j + 1] - 1
        invLjj = 1.0 / Lvals[cs]
        for off_r in ce:-1:(cs + 1)
            r = rowval[off_r]
            s = 0.0
            for off_k in (cs + 1):ce
                k = rowval[off_k]
                Lkj = Lvals[off_k]
                if k == r
                    z_kr = Zvals[colptr[r]]
                elseif k < r
                    idx = _csc_rowidx(colptr, rowval, k, r)
                    z_kr = idx == -1 ? 0.0 : Zvals[idx]
                else
                    idx = _csc_rowidx(colptr, rowval, r, k)
                    z_kr = idx == -1 ? 0.0 : Zvals[idx]
                end
                s += Lkj * z_kr
            end
            Zvals[off_r] = -s * invLjj
        end
        s = 0.0
        for off_k in (cs + 1):ce
            s += Lvals[off_k] * Zvals[off_k]
        end
        Zvals[cs] = invLjj * invLjj - s * invLjj
    end
    return Zvals
end

"""
    takahashi_selinv(ch::SparseArrays.CHOLMOD.Factor{Float64}) -> SparseMatrixCSC
    takahashi_selinv(Q::AbstractMatrix{<:Real}) -> SparseMatrixCSC

Compute the Takahashi selected inverse of the positive-definite matrix `Q`
or its sparse LLᵀ Cholesky factor `ch` (`P · Q · Pᵀ = L · Lᵀ`). Returns a
`SparseMatrixCSC` holding `Q⁻¹` in the ORIGINAL ordering at the union sparsity
of `Pᵀ (L + Lᵀ) P`. Entries outside that pattern are NOT computed (and are
NOT zero in general). Matrix inputs are factored in Float64. Kernel ported
from HSquared.jl #361/#363 (MIT); API native to DRModels.jl.
"""
function takahashi_selinv(ch::SparseArrays.CHOLMOD.Factor{Float64})
    Zvals, colptr, rowval, perm, n = _selinv_zvals(ch)
    nnz_out = 2 * length(Zvals) - n
    I_out = Vector{Int}(undef, nnz_out)
    J_out = Vector{Int}(undef, nnz_out)
    V_out = Vector{Float64}(undef, nnz_out)
    idx = 0
    @inbounds for j in 1:n
        cs = colptr[j]; ce = colptr[j + 1] - 1
        idx += 1
        I_out[idx] = perm[j]; J_out[idx] = perm[j]; V_out[idx] = Zvals[cs]
        for off in (cs + 1):ce
            r = rowval[off]
            v = Zvals[off]
            idx += 1
            I_out[idx] = perm[r]; J_out[idx] = perm[j]; V_out[idx] = v
            idx += 1
            I_out[idx] = perm[j]; J_out[idx] = perm[r]; V_out[idx] = v
        end
    end
    return sparse(I_out, J_out, V_out, n, n)
end

"""
    takahashi_diag(ch::SparseArrays.CHOLMOD.Factor{Float64}) -> Vector{Float64}
    takahashi_diag(Q::AbstractMatrix{<:Real}) -> Vector{Float64}

Return ONLY `diag(Q⁻¹)` in the ORIGINAL ordering via the Takahashi recursion,
without materialising the full sparse output. The recursion's FLOP cost is
`Θ(Σⱼ|L[:,j]|²)`, comparable to the Cholesky factorization itself, NOT
`O(nnz(L))`. The diagonal is always in the `L + Lᵀ` pattern, so it is exact.
Matrix inputs are factored in Float64. Kernel ported from HSquared.jl #361/#363
(MIT); API native to DRModels.jl.
"""
function takahashi_diag(ch::SparseArrays.CHOLMOD.Factor{Float64})
    Zvals, colptr, _, perm, n = _selinv_zvals(ch)
    d = Vector{Float64}(undef, n)
    @inbounds for j in 1:n
        d[perm[j]] = Zvals[colptr[j]]
    end
    return d
end

# Matrix convenience methods share the same factor and recursion checks.
# Check symmetry before wrapping in Symmetric: otherwise one triangle of an
# invalid precision is silently discarded. Keep sparse inputs sparse.
function _selinv_matrix_factor(Q::AbstractMatrix{<:Real})
    Base.require_one_based_indexing(Q)
    size(Q, 1) == size(Q, 2) || throw(DimensionMismatch("precision matrix must be square"))
    eltype(Q) <: Bool && throw(ArgumentError("precision matrix must not be Boolean"))
    isempty(Q) && return nothing
    A = sparse(Q)
    all(x -> !(x isa Bool) && isfinite(x), nonzeros(A)) ||
        throw(ArgumentError("precision matrix must contain finite real numbers"))
    issymmetric(A) || throw(ArgumentError("precision matrix must be symmetric"))
    B = try
        convert(SparseMatrixCSC{Float64,Int}, A)
    catch e
        e isa InterruptException && rethrow()
        e isa OutOfMemoryError && rethrow()
        throw(ArgumentError("precision matrix must be representable in Float64"))
    end
    all(isfinite, nonzeros(B)) ||
        throw(ArgumentError("precision matrix must be finite in Float64"))
    for (x, y) in zip(nonzeros(A), nonzeros(B))
        !iszero(x) && iszero(y) && throw(ArgumentError("precision matrix entry underflows Float64"))
    end
    return cholesky(Symmetric(B); check = false)
end

function takahashi_selinv(Q::AbstractMatrix{<:Real})
    ch = _selinv_matrix_factor(Q)
    return ch === nothing ? spzeros(Float64, 0, 0) : takahashi_selinv(ch)
end

function takahashi_diag(Q::AbstractMatrix{<:Real})
    ch = _selinv_matrix_factor(Q)
    return ch === nothing ? Float64[] : takahashi_diag(ch)
end
