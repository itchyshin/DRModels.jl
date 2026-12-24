module TestPhyloTakahashiGuardsW10A

using Test
using DRModels
using ForwardDiff
using SparseArrays
using LinearAlgebra
using Random

const D = DRModels
const makepen = D.drm_phylo_penalty
const sdterm = D._phylo_pen_sd
const corterm = D._phylo_pen_cor
const single! = D._phylo_pen_apply_single!
const separate! = D._phylo_pen_apply_separate!
const coupled! = D._phylo_pen_apply_coupled!
const sel = D.takahashi_selinv
const td = D.takahashi_diag

@testset "W10A: stored prior calibration" begin
    p = makepen()
    @test p.sd_u === 1.0
    @test p.sd_alpha === 0.05
    @test p.cor_sd === nothing
    @test p.rate == -log(0.05)
    p2 = makepen(sd_u = 2, sd_alpha = 1//4, cor_sd = 0.5f0)
    @test p2.sd_u === 2.0
    @test p2.sd_alpha === 0.25
    @test p2.cor_sd === 0.5
    @test exp(-p2.rate * p2.sd_u) ≈ p2.sd_alpha
    for x in (true, false, 0, -1, NaN, Inf, -Inf, big"1e-500", big"1e500")
        @test_throws ArgumentError makepen(sd_u = x)
        @test_throws ArgumentError makepen(cor_sd = x)
        @test_throws ArgumentError makepen(sd_alpha = x)
    end
    for x in (1, 1.5, 1 - big"1e-40")
        @test_throws ArgumentError makepen(sd_alpha = x)
    end
    @test_throws ArgumentError makepen(sd_u = nextfloat(0.0))
    @test_throws ArgumentError makepen(sd_u = floatmax(Float64), sd_alpha = prevfloat(1.0))
    @test isfinite(makepen(sd_alpha = nextfloat(0.0)).rate)
    @test makepen(cor_sd = nextfloat(0.0)).cor_sd == nextfloat(0.0)
    for r in (true, 0, -1, NaN, Inf)
        @test_throws ArgumentError D.PhyloPenalty(1, 0.5, r, nothing)
    end
    @test_throws ArgumentError D.PhyloPenalty(1, 0.5, 1, true)
    @test_throws ArgumentError D.PhyloPenalty(1, 1, 1, nothing)
    @test D.PhyloPenalty(1, 0.5, 2, nothing).rate === 2.0
end

@testset "W10A: scalar terms, representable extremes and AD" begin
    for x in (true, false, 0.0, -1.0, Inf, -Inf, NaN)
        @test_throws ArgumentError sdterm(x, 0.0)
        @test_throws ArgumentError corterm(x, 0.0)
    end
    for x in (true, false, NaN, Inf, -Inf)
        @test_throws ArgumentError sdterm(1.0, x)
        @test_throws ArgumentError corterm(1.0, x)
    end
    @test sdterm(1, 0) === (1.0, 0.0)
    @test sdterm(1.0f0, 1.0f0)[1] isa Float64
    @test sdterm(1.0, big"0.25")[1] isa BigFloat
    @test corterm(1.0, big"0.25")[2] isa BigFloat
    @test sdterm(1.0, 1e-20)[2] ≈ 1e-20
    @test sdterm(1.0, -1000.0) == (1000.0, -1.0)
    @test sdterm(1.0, 1000.0) == (Inf, Inf)
    for (r, v) in ((1e-300, 720.0), (1e300, -750.0), (1e-310, 710.0))
        val, d = sdterm(r, v)
        ref = BigFloat(r) * exp(BigFloat(v))
        @test isfinite(val) && isfinite(d)
        @test val ≈ Float64(ref - v - log(BigFloat(r))) rtol = 2e-12
        @test d ≈ Float64(ref - 1) rtol = 2e-12 atol = 1e-14
    end
    @test isfinite(corterm(1.0, 1.5e154)[1])
    @test corterm(1.0, 1.5e154)[1] ≈ 1.125e308
    @test corterm(1e-165, 1e-165)[2] ≈ 1e165
    @test corterm(nextfloat(0.0), 0.0)[2] == 0.0
    for x in (-2.0, 0.0, 0.25, 1.0)
        @test ForwardDiff.derivative(y -> sdterm(1.5, y)[1], x) ≈ sdterm(1.5, x)[2] atol = 1e-14
        @test ForwardDiff.derivative(y -> corterm(0.7, y)[1], x) ≈ corterm(0.7, x)[2] atol = 1e-14
    end
    # A valid constant rate can have an unrepresentable reciprocal. Its
    # derivative with respect to the fitted log-SD is nevertheless finite.
    tiny = nextfloat(0.0)
    for v in (0.0, 744.0, 745.0)
        d = ForwardDiff.derivative(y -> sdterm(tiny, y)[1], v)
        @test isfinite(d)
        @test d ≈ sdterm(tiny, v)[2] atol = 1e-14
    end
    @test ForwardDiff.derivative(y -> sdterm(1.0, y)[2], 0.0) ≈ 1.0
    @test sdterm(1//2, 1//4) == sdterm(0.5, 0.25)
    @test corterm(1//2, 1//4) == corterm(0.5, 0.25)
end

@testset "W10A: route mutations and parameter validation" begin
    p = makepen()
    pc = makepen(cor_sd = 0.5)
    @test_throws D.PhyloCorPenaltyNeedsTwoSD single!(nothing, pc, [0.0], 1)
    @test_throws D.PhyloCorPenaltyNeedsTwoSD separate!(nothing, pc, zeros(2), 1, 2)
    @test_throws BoundsError single!(nothing, p, Float64[], 1)
    @test_throws BoundsError separate!(nothing, p, [0.0], 1, 2)
    @test_throws BoundsError coupled!(nothing, p, zeros(2), 1)
    g = ones(2)
    @test_throws BoundsError coupled!(g, p, zeros(3), 1)
    @test g == ones(2)
    @test_throws BoundsError separate!(g, p, zeros(3), 1, 3)
    @test g == ones(2)
    for x in (true, NaN, Inf, -Inf)
        @test_throws ArgumentError single!(nothing, p, Any[x], 1)
        @test_throws ArgumentError separate!(nothing, p, Any[0.0, x], 1, 2)
        for i in 1:3
            θ = Any[0.0, 0.0, 0.0]
            θ[i] = x
            grad = ones(3)
            @test_throws ArgumentError coupled!(grad, pc, θ, 1)
            @test grad == ones(3)
        end
    end
    θ = [99.0, 0.1, -0.2, 0.4, 99.0]
    grad = ones(5)
    v = @view θ[2:4]
    gv = @view grad[2:4]
    @test single!(gv, p, v, 2) == sdterm(p.rate, v[2])[1]
    @test grad[3] ≈ 1 + sdterm(p.rate, v[2])[2]
    @test separate!(nothing, p, v, 1, 3) ≈ sdterm(p.rate, v[1])[1] + sdterm(p.rate, v[3])[1]
    fill!(grad, 1)
    separate!(gv, p, v, 1, 3)
    @test grad ≈ [1.0, 1 + sdterm(p.rate, v[1])[2], 1.0, 1 + sdterm(p.rate, v[3])[2], 1.0]
    fill!(grad, 1)
    val = coupled!(gv, pc, v, 1)
    @test val == coupled!(nothing, pc, v, 1)
    @test grad[[1, 5]] == ones(2)
    @test gv .- 1 ≈ ForwardDiff.gradient(x -> coupled!(nothing, pc, x, 1), collect(v))
    @test coupled!(nothing, pc, Float32.(v), 1) ≈ val rtol = 1e-6
    @test coupled!(nothing, p, [0, 0, 0], 1) ≈ 2 * sdterm(p.rate, 0)[1]
    @test coupled!(nothing, pc, θ, 2) == val
    @test coupled!(nothing, pc, [1//10, -1//5, 2//5], 1) ≈ val
end

@testset "W10A: coupled log-radius and Fisher z" begin
    p = makepen(cor_sd = 0.5)
    for t in (-400.0, -720.0, -745.0, -1000.0, -1e8)
        g = zeros(3)
        val = coupled!(g, p, [0.0, 0.0, t], 1)
        @test isfinite(val)
        @test val ≈ sdterm(p.rate, 0.0)[1] + sdterm(p.rate, t)[1] + corterm(0.5, 0.0)[1]
        @test all(isfinite, g)
        @test g[2] == 0.0
        @test g[3] ≈ -1.0
    end
    for a in (-2.0, 2.0), t in (-1000.0, -1e8)
        g = zeros(3)
        val = coupled!(g, p, [0.0, a, t], 1)
        z = sign(a) * (log(2abs(a)) - t)
        @test isfinite(val) && all(isfinite, g)
        @test val ≈ sdterm(p.rate, 0.0)[1] + sdterm(p.rate, log(abs(a)))[1] + corterm(0.5, z)[1]
        @test g[2] ≈ (p.rate * abs(a) - 1) / a + z / (0.25 * abs(a))
        @test g[3] ≈ -abs(z) / 0.25
    end
    smallrate = makepen(sd_u = 1e300, sd_alpha = exp(-1.0))
    g = zeros(3)
    @test isfinite(coupled!(g, smallrate, [0.0, 0.0, 720.0], 1))
    @test all(isfinite, g)
    @test g[3] ≈ sdterm(smallrate.rate, 720.0)[2] rtol = 1e-12
    for t in (1000.0, 1e8)
        g .= 0
        @test isinf(coupled!(g, p, [0.0, 0.0, t], 1))
        @test g[2] == 0 && g[3] == Inf
    end
    g .= 0
    q = makepen()
    coupled!(g, q, [0.0, 1e100, log(1e-100)], 1)
    @test g[3] ≈ q.rate * 1e-300 rtol = 1e-6
    @test g[2] ≈ q.rate
    for θ in ([0.1, 0.4, -0.3], [0.0, 0.0, 0.0], [-0.2, -0.7, 0.1])
        for pen in (p, q)
            g .= 0
            coupled!(g, pen, θ, 1)
            @test g ≈ ForwardDiff.gradient(x -> coupled!(nothing, pen, x, 1), θ) atol = 1e-12
        end
    end
    # These coordinates exercise the wide path, including a seeded zero
    # off-diagonal and a ratio whose square overflows in Float64.
    for θ in ([0.0, 0.0, -1e8], [0.0, 2.0, -1000.0], [0.0, 1e100, -250.0])
        g .= 0
        coupled!(g, p, θ, 1)
        ad = ForwardDiff.gradient(x -> coupled!(nothing, p, x, 1), θ)
        @test all(isfinite, ad)
        for i in eachindex(g)
            @test ad[i] ≈ g[i] rtol = 1e-12 atol = 1e-12
        end
    end
    # A tiny correlation scale must not turn an exact zero score into NaN.
    tinycor = makepen(cor_sd = nextfloat(0.0))
    g .= 0
    @test isfinite(coupled!(g, tinycor, zeros(3), 1))
    @test all(isfinite, g) && iszero(g[2])
end

@testset "W10A: sweep rejects bad rows before probing" begin
    for cs in (nothing, 0.5, true, Float64[], [0.0], [-1.0], [Inf], [NaN],
               Any[0.5, true], Any[0.5, missing], (0.5, false), [0.5 1.0],
               Any[0.5, big"1e-500"], Any[0.5, big"1e500"])
        @test_throws ArgumentError D.drm_phylo_penalty_sweep(nothing, nothing; data = nothing, cor_sd = cs)
    end
    @test_throws ArgumentError D.drm_phylo_penalty_sweep(nothing, nothing; data = nothing, sd_u = true)
end

@testset "W10A: CSC lookup and structural checks" begin
    for T in (Int32, Int64)
        cp = T[1, 3, 3, 5]
        rv = T[1, 3, 2, 3]
        @test D._csc_rowidx(cp, rv, T(1), T(1)) == 1
        @test D._csc_rowidx(cp, rv, 1, 3) == 2
        @test D._csc_rowidx(cp, rv, 2, 2) == -1
        @test D._csc_rowidx(cp, rv, 3, 1) == -1
        @test D._csc_rowidx(cp, rv, 3, 3) == 4
        @test D._csc_rowidx(cp, rv, 1, big(2)^70) == -1
        @test D._csc_rowidx(view(cp, :), view(rv, :), 3, 2) == 3
        @test_throws BoundsError D._csc_rowidx(cp, rv, 0, 1)
        @test_throws BoundsError D._csc_rowidx(cp, rv, 4, 1)
        @test_throws ArgumentError D._csc_rowidx(cp, rv, true, 1)
        @test_throws ArgumentError D._csc_rowidx(cp, rv, 1, false)
        @test_throws ArgumentError D._csc_rowidx(T[1, 8], rv, 1, 1)
        @test_throws ArgumentError D._csc_rowidx(T[3, 2], rv, 1, 1)
    end
    @test D._csc_rowidx(Int32[1, 2], Int64[1], 1, 1) == 1
    @test D._csc_rowidx([1, 1], Int[], 1, 1) == -1
    @test_throws ArgumentError D._selinv_check_lower(spzeros(2, 2), [1, 2])
    @test_throws ArgumentError D._selinv_check_lower(sparse([1.0 0.0; Inf 2.0]), [1, 2])
    @test_throws ArgumentError D._selinv_check_lower(sparse([1.0 0.0; 0.0 NaN]), [1, 2])
    @test_throws ArgumentError D._selinv_check_lower(sparse([1.0 0.0; 0.0 -2.0]), [1, 2])
    @test_throws ArgumentError D._selinv_check_lower(sparse([1.0 0.0; 0.0 2.0]), [1, 1])
    @test_throws DimensionMismatch D._selinv_check_lower(spzeros(2, 3), [1, 2])
    badrows = sparse([1.0 0.0; 0.5 2.0])
    badrows.rowval[2] = 1
    @test_throws ArgumentError D._selinv_check_lower(badrows, [1, 2])
    @test D._selinv_check_lower(spzeros(0, 0), Int[]) == 0
    @test_throws ArgumentError D._selinv_check_result([Inf], [1, 2], 1)
    @test_throws ArgumentError D._selinv_check_result([0.0], [1, 2], 1)
    @test_throws ArgumentError D._selinv_check_result([-1.0], [1, 2], 1)
end

@testset "W10A: matrix and failed factor guards" begin
    for f in (td, sel)
        @test_throws DimensionMismatch f(zeros(2, 3))
        @test_throws DimensionMismatch f(spzeros(0, 2))
        @test_throws ArgumentError f([1.0 2.0; 0.0 1.0])
        @test_throws ArgumentError f(Bool[true false; false true])
        for x in (NaN, Inf, -Inf, 0.0, -1.0)
            @test_throws ArgumentError f(fill(x, 1, 1))
        end
        @test_throws ArgumentError f([1.0 1.0; 1.0 1.0])
        @test_throws ArgumentError f(spzeros(2, 2))
        @test_throws ArgumentError f(fill(big"1e500", 1, 1))
        @test_throws ArgumentError f(fill(big"1e-500", 1, 1))
        @test_throws ArgumentError f(fill(nextfloat(0.0), 1, 1))
    end
    for A in (spzeros(2, 2), sparse([1.0 2.0; 2.0 1.0]))
        ch = cholesky(A; check = false)
        @test !issuccess(ch)
        @test_throws ArgumentError td(ch)
        @test_throws ArgumentError sel(ch)
        @test_throws ArgumentError D._selinv_zvals(ch; per_pair = true)
    end
    emptydiag = td(spzeros(0, 0))
    @test emptydiag isa Vector{Float64} && isempty(emptydiag)
    @test td(zeros(0, 0)) isa Vector{Float64}
    @test sel(zeros(0, 0)) isa SparseMatrixCSC{Float64,Int}
    @test size(sel(spzeros(0, 0))) == (0, 0)
    @test td(fill(4, 1, 1)) == [0.25]
    @test Matrix(sel(fill(4.0f0, 1, 1))) == fill(0.25, 1, 1)
    @test td(sparse(fill(1e300, 1, 1)))[1] ≈ 1e-300
    @test td(sparse(fill(1e-300, 1, 1)))[1] ≈ 1e300
    R = [2//1 1//2; 1//2 3//1]
    @test td(R) ≈ diag(inv(Float64.(R)))
    @test Matrix(sel(sparse(R))) ≈ inv(Float64.(R))
    # The ignored triangle belongs to the wrapper's storage, not to Q.
    wrapped = Symmetric([2.0 0.5; NaN 3.0], :U)
    @test td(wrapped) ≈ diag(inv(Matrix(wrapped)))
end

@testset "W10A: selected pattern, original ordering and recursion parity" begin
    rng = Random.Xoshiro(0x10a)
    A = randn(rng, 7, 7)
    Q = Matrix(Symmetric(A' * A + 2I))
    ref = inv(Q)
    @test td(view(Q, :, :)) ≈ diag(ref)
    @test Matrix(sel(Q)) ≈ ref
    @test td(Symmetric(Q)) ≈ diag(ref)
    @test td(Float32.(Q)) ≈ diag(inv(Float64.(Float32.(Q))))
    for T in (Int32, Int64)
        B = convert(SparseMatrixCSC{Float64,T}, sparse(Q))
        ch = cholesky(Symmetric(B))
        S = sel(ch)
        d = td(ch)
        @test S isa SparseMatrixCSC{Float64,Int}
        @test d isa Vector{Float64}
        @test issymmetric(S)
        @test all(isfinite, nonzeros(S))
        @test all(>(0), d)
        @test diag(S) == d
        @test Matrix(S) ≈ ref
        @test d ≈ diag(ref)
        @test td(B) ≈ d
        strict = D._selinv_zvals(ch; strict_order = true)
        pairs = D._selinv_zvals(ch; per_pair = true)
        @test isequal(strict[1], pairs[1])
        @test strict[2:end] == pairs[2:end]
        @test D._selinv_zvals(ch)[1] ≈ pairs[1]
    end
    # Force a nonidentity permutation independently of CHOLMOD's ordering
    # heuristics; a dense pattern alone cannot detect missing unpermutation.
    perm = [4, 1, 7, 2, 6, 3, 5]
    reordered = cholesky(Symmetric(sparse(Q)); perm = perm)
    @test reordered.p != collect(1:7)
    @test td(reordered) ≈ diag(ref)
    @test Matrix(sel(reordered)) ≈ ref
    # A path graph has nonzero inverse entries outside the selected pattern.
    P = spdiagm(-1 => fill(-0.5, 8), 0 => collect(2.0:10.0), 1 => fill(-0.5, 8))
    ch = cholesky(Symmetric(P))
    S = sel(ch)
    L = sparse(ch.L)
    R = inv(Matrix(P))
    @test nnz(S) == 2nnz(L) - size(P, 1)
    @test issymmetric(S)
    @test diag(S) == td(ch)
    @test td(ch) ≈ diag(R)
    @test nnz(S) < length(S)
    rows, cols, vals = findnz(S)
    @test all(k -> isapprox(vals[k], R[rows[k], cols[k]]; rtol = 1e-12, atol = 1e-15), eachindex(vals))
    @test all(k -> S[cols[k], rows[k]] == vals[k], eachindex(vals))
end

end # module
