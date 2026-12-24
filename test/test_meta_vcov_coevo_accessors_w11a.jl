module TestMetaVcovCoevoAccessorsW11A

using Test
using Random
using LinearAlgebra
using DRModels

const AXES4 = (:mu1, :mu2, :sigma1, :sigma2)
const resolve_v = DRModels._resolve_biv_meta_v
const checked = DRModels._coevo_checked

stored(M; labels = AXES4) = (; Sigma_a = M, axes = labels)
identity4() = Matrix{Float64}(I, 4, 4)

@testset "W11A: paired sampling covariance" begin
    rng = Random.Xoshiro(0x11a2026)
    a = 0.1 .+ rand(rng, 5)
    b = 0.1 .+ rand(rng, 5)
    r = 2 .* rand(rng, 5) .- 1
    original_r = copy(r)
    V = meta_vcov_bivariate(a, b; cor12 = r)
    @test V isa MetaVcovBivariate
    @test length(V) == 5
    @test V.v1 == a && V.v2 == b
    @test V.v1 !== a && V.v2 !== b
    @test V.cov12 ≈ r .* sqrt.(a .* b)
    @test r == original_r
    @test V.cov12 !== r
    @test resolve_v(V, 5) === V
    @test resolve_v(nothing, 5) === nothing
    @test resolve_v(nothing, 0) === nothing
    @test_throws ArgumentError resolve_v(V, 4)
    @test_throws ArgumentError resolve_v(V, -1)
    @test_throws ArgumentError resolve_v(zeros(5), 5)
    @test_throws ArgumentError resolve_v(:invalid, 5)

    @testset "dense row pairing and conversion" begin
        M = Matrix(V)
        before = copy(M)
        @test M isa Matrix{Float64}
        @test size(M) == (10, 10)
        for i in 1:5
            k = 2i - 1
            @test M[k:k+1, k:k+1] == [a[i] V.cov12[i]; V.cov12[i] b[i]]
        end
        @test Matrix(MetaVcovBivariate(M)) == M
        @test Matrix(resolve_v(M, 5)) == M
        @test Matrix(resolve_v(Symmetric(M), 5)) == M
        @test M == before
        @test_throws ArgumentError resolve_v(M, 6)
        @test_throws ArgumentError MetaVcovBivariate(zeros(0, 0))
        @test_throws ArgumentError MetaVcovBivariate(zeros(2, 3))
        @test_throws ArgumentError MetaVcovBivariate(zeros(3, 3))
        @test_throws ArgumentError MetaVcovBivariate([1.0 0.2; 0.3 1.0])
        @test_throws ArgumentError MetaVcovBivariate([1.0 2.0; 2.0 1.0])
        @test_throws ArgumentError MetaVcovBivariate([0.0 0.0; 0.0 1.0])
        @test MetaVcovBivariate([1 0; 0 2]).v2 == [2.0]
        @test MetaVcovBivariate([1.0 0.5; nextfloat(0.5) 1.0]).cov12 == [0.5]
        # Source-type isapprox must not loosen the engine's symmetry guard.
        asym32 = Float32[1 0.5; 0.5001 1]
        @test_throws ArgumentError MetaVcovBivariate(asym32)
        @test_throws ArgumentError resolve_v(asym32, 1)
        @test resolve_v(Float32[1 0.5; 0.5 1], 1).cov12 == [0.5]
        for bad in (NaN, Inf, -Inf)
            @test_throws ArgumentError MetaVcovBivariate([bad 0.0; 0.0 1.0])
            @test_throws ArgumentError MetaVcovBivariate([1.0 bad; bad 1.0])
            @test_throws ArgumentError MetaVcovBivariate([1.0 0.0; bad 1.0])
            for ij in ((1, 3), (4, 1))
                badM = copy(M)
                badM[ij...] = bad
                @test_throws ArgumentError resolve_v(badM, 5)
            end
        end
        for x in (nextfloat(0.0), -1e-200, 0.1)
            badM = copy(M)
            badM[3, 1] = x
            @test_throws ArgumentError MetaVcovBivariate(badM)
        end
        tiny = BigFloat(2)^(-1200)
        wide = Matrix{BigFloat}(I, 4, 4)
        wide[1, 3] = tiny
        @test Float64(tiny) == 0.0
        @test_throws ArgumentError resolve_v(wide, 2)
    end

    @testset "scalar, positional and vector contracts" begin
        x = [1, 4]
        y = [4, 1]
        @test meta_vcov_bivariate(x, y).cov12 == zeros(2)
        @test meta_vcov_bivariate(x, y, nothing).cov12 == zeros(2)
        @test meta_vcov_bivariate(x, y, nothing; cor12 = 0.5).cov12 == ones(2)
        @test meta_vcov_bivariate(x, y, 1).cov12 == ones(2)
        @test meta_vcov_bivariate(x, y; cor12 = -0.5).cov12 == [-1.0, -1.0]
        @test meta_vcov_bivariate(x, y, [2, -2]).cov12 == [2.0, -2.0]
        @test meta_vcov_bivariate(x, y; cov12 = Any[1, -1.0]).cov12 == [1.0, -1.0]
        @test meta_vcov_bivariate(x, y; cor12 = view(r, 1:2)).cov12 ≈ 2 .* r[1:2]
        @test MetaVcovBivariate(x, y, [0, 0]).v1 isa Vector{Float64}
        @test_throws ArgumentError meta_vcov_bivariate(Float64[], Float64[])
        @test_throws ArgumentError meta_vcov_bivariate(x, Int[])
        @test_throws ArgumentError meta_vcov_bivariate(x, [1])
        @test_throws ArgumentError meta_vcov_bivariate(x, y; cor12 = 0, cov12 = 0)
        @test_throws ArgumentError meta_vcov_bivariate(x, y, 0; cor12 = 0)
        @test_throws ArgumentError meta_vcov_bivariate(x, y, 0; cov12 = 1)
        @test_throws MethodError meta_vcov_bivariate(x, y; invalid = 1)
        for bad in (Float64[], [0.0], zeros(3), zeros(2, 1), :bad, "bad", missing,
                    Any[0.0, missing], [0.0, 1.0im])
            @test_throws ArgumentError meta_vcov_bivariate(x, y; cor12 = bad)
            @test_throws ArgumentError meta_vcov_bivariate(x, y; cov12 = bad)
        end
        for bad in (NaN, Inf, -Inf)
            @test_throws ArgumentError meta_vcov_bivariate(x, y; cor12 = bad)
            @test_throws ArgumentError meta_vcov_bivariate(x, y; cov12 = bad)
            @test_throws ArgumentError meta_vcov_bivariate(x, y; cor12 = [0.0, bad])
            @test_throws ArgumentError meta_vcov_bivariate(x, y; cov12 = [bad, 0.0])
        end
        for bad in (0.0, -0.0, -1.0, NaN, Inf, -Inf)
            @test_throws ArgumentError meta_vcov_bivariate([1.0, bad], y)
            @test_throws ArgumentError meta_vcov_bivariate(x, [bad, 1.0])
        end
        for bad in (nextfloat(1.0), -nextfloat(1.0), 2.0)
            @test_throws ArgumentError meta_vcov_bivariate(x, y; cor12 = bad)
        end
        # Invalid correlations must not become valid through Float64 rounding.
        outside = (big(2)^100 + 1) // big(2)^100
        @test Float64(outside) == 1.0
        for bad in (outside, -outside)
            @test_throws ArgumentError meta_vcov_bivariate(x, y; cor12 = bad)
            @test_throws ArgumentError meta_vcov_bivariate(x, y; cor12 = [zero(bad), bad])
        end
        huge = BigFloat(2)^1200
        tiny = inv(huge)
        for bad in (huge, tiny)
            @test_throws ArgumentError meta_vcov_bivariate([bad], [1])
            @test_throws ArgumentError meta_vcov_bivariate([1], [bad])
        end
        @test_throws ArgumentError meta_vcov_bivariate([1], [1]; cov12 = huge)
        @test_throws ArgumentError meta_vcov_bivariate([1], [1]; cor12 = huge)
    end

    @testset "PSD boundary and extreme Float64 scales" begin
        for s in (1e-300, 1e-200, 1e-8, 1.0, 1e200, 1e300, floatmax(Float64))
            for rho in (-1.0, -0.5, 0.0, 0.5, 1.0)
                W = meta_vcov_bivariate([s], [s]; cor12 = rho)
                @test W.cov12 == [rho * s]
                @test all(isfinite, W.cov12)
                @test Matrix(MetaVcovBivariate(Matrix(W))) == Matrix(W)
            end
            if s < floatmax(Float64)
                @test_throws ArgumentError meta_vcov_bivariate([s], [s], 1.01 * s)
                @test_throws ArgumentError meta_vcov_bivariate([s], [s], -1.01 * s)
            end
        end
        for (x, y) in ((1e-300, 4e-300), (1e300, 4e300), (1e-300, 1e300),
                       (floatmax(Float64), nextfloat(0.0)))
            ref = Float64(sqrt(BigFloat(x) * BigFloat(y)))
            for rho in (-1.0, 0.0, 0.75, 1.0)
                W = meta_vcov_bivariate([x], [y]; cor12 = rho)
                @test isfinite(only(W.cov12))
                @test only(W.cov12) ≈ rho * ref
                @test meta_vcov_bivariate([y], [x]; cor12 = rho).cov12 == W.cov12
            end
            @test_throws ArgumentError meta_vcov_bivariate([x], [y], 1.001 * ref)
        end
        @test meta_vcov_bivariate([1.0], [1.0], nextfloat(1.0)).cov12 == [nextfloat(1.0)]
        @test_throws ArgumentError meta_vcov_bivariate([1e-8], [1e-8], 5e-7)
        t = nextfloat(0.0)
        @test meta_vcov_bivariate([t], [t]; cor12 = 1).cov12 == [t]
        @test meta_vcov_bivariate([t], [3t]; cor12 = 1).cov12 == [t]
        @test meta_vcov_bivariate([3t], [t]; cor12 = -1).cov12 == [-t]
        @test_throws ArgumentError meta_vcov_bivariate([t], [3t], 2t)
    end

    @testset "raw constructor and mutated compact objects" begin
        @test_throws ArgumentError MetaVcovBivariate(Float64[], Float64[], Float64[])
        @test_throws ArgumentError MetaVcovBivariate([1.0], Float64[], [0.0])
        @test_throws ArgumentError MetaVcovBivariate([1.0], [1.0], Float64[])
        @test_throws ArgumentError MetaVcovBivariate([1.0], [1.0], [NaN])
        @test_throws ArgumentError MetaVcovBivariate([1.0], [1.0], [1.5])
        @test_throws ArgumentError MetaVcovBivariate([0], [1], [0])
        for field in (:v1, :v2, :cov12)
            W = meta_vcov_bivariate([1.0, 2.0], [2.0, 1.0])
            pop!(getfield(W, field))
            @test_throws ArgumentError Matrix(W)
            @test_throws ArgumentError resolve_v(W, length(W))
            for bad in (NaN, Inf, -Inf)
                W = meta_vcov_bivariate([1.0], [1.0])
                getfield(W, field)[1] = bad
                @test_throws ArgumentError Matrix(W)
                @test_throws ArgumentError resolve_v(W, 1)
            end
        end
        W = meta_vcov_bivariate([1.0], [1.0])
        W.cov12[1] = -2.0
        @test_throws ArgumentError Matrix(W)
        @test_throws ArgumentError resolve_v(W, 1)
        empty!(W.v1); empty!(W.v2); empty!(W.cov12)
        @test_throws ArgumentError Matrix(W)
        @test_throws ArgumentError resolve_v(W, 0)
    end
end

@testset "W11A: coevolution stored covariance and result contracts" begin
    rng = Random.Xoshiro(0x11ac0e)
    # Exercise the shared stored-ranef path directly, without fitting a model
    # or depending on the unrelated fields of a particular DrmFit constructor.
    L = Matrix(LowerTriangular(randn(rng, 4, 4)))
    for i in 1:4
        L[i, i] = 1.0 + rand(rng)
    end
    M = L * transpose(L)
    original = copy(M)
    Σ, labels, R = checked(stored(M))
    @test Σ == M && Σ !== M
    @test labels == collect(AXES4)
    @test labels isa Vector{Symbol}
    @test R isa Matrix{Float64}
    @test issymmetric(R) && isposdef(Symmetric(R))
    @test diag(R) == ones(4)
    @test R ≈ M ./ sqrt.(diag(M) * transpose(diag(M)))
    @test checked(stored(Symmetric(M); labels = collect(AXES4)))[3] == R
    @test M == original

    vc = DRModels._coevo_vc_result(Σ, labels)
    @test keys(vc) == (:axes, :variance, :sd, :cov)
    @test vc.axes === AXES4
    @test vc.variance isa Dict{Symbol,Float64}
    @test vc.sd isa Dict{Symbol,Float64}
    @test vc.cov == original
    for (i, label) in enumerate(AXES4)
        @test vc.variance[label] == M[i, i]
        @test vc.sd[label] == sqrt(M[i, i])
    end
    summary = DRModels._coevo_summary_result(Σ, labels, R)
    @test keys(summary) == (:axes, :variance, :sd, :pair, :correlation, :covariance, :cor, :cov)
    @test summary.axes === AXES4
    @test summary.variance == diag(M)
    @test summary.sd == sqrt.(diag(M))
    @test summary.cov == M && summary.cor == R
    @test summary.pair isa Vector{Tuple{Symbol,Symbol}}
    @test summary.pair == [(:mu1, :mu2), (:mu1, :sigma1), (:mu1, :sigma2),
                           (:mu2, :sigma1), (:mu2, :sigma2), (:sigma1, :sigma2)]
    indices = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
    @test summary.correlation == [R[i, j] for (i, j) in indices]
    @test summary.covariance == [M[i, j] for (i, j) in indices]
    summary.cov[1, 1] = 0.0
    @test M == original

    @testset "missing or inconsistent stored metadata" begin
        for bad in (nothing, NamedTuple(), (; Sigma_a = M), (; axes = AXES4),
                    (M, AXES4), stored(nothing), stored(ones(4)), stored(zeros(0, 0)),
                    stored(zeros(3, 3)), stored(zeros(4, 3)), stored(zeros(4, 5)))
            @test_throws ErrorException checked(bad)
        end
        for labels in (nothing, :mu1, (), Symbol[], AXES4[1:3], (AXES4..., :extra),
                       (:mu1, :mu1, :sigma1, :sigma2), (:mu2, :mu1, :sigma1, :sigma2),
                       (:mu1, :mu2, :sigma1, :other), (:mu1, :mu2, :sigma1, missing),
                       string.(AXES4), reshape(collect(AXES4), 2, 2))
            @test_throws ErrorException checked(stored(M; labels = labels))
        end
        nonreal = Matrix{Any}(M)
        nonreal[1, 2] = missing
        @test_throws ErrorException checked(stored(nonreal))
        @test_throws ErrorException checked(stored(complex.(M)))
        wide = Matrix{BigFloat}(I, 4, 4)
        wide[1, 1] = BigFloat(2)^1200
        @test_throws ErrorException checked(stored(wide))
        wide[1, 1] = BigFloat(2)^(-1200)
        @test_throws ErrorException checked(stored(wide))
    end

    @testset "nonfinite, asymmetric and degenerate covariances" begin
        for x in (NaN, Inf, -Inf)
            for (i, j) in ((1, 1), (1, 4), (4, 1))
                A = identity4()
                A[i, j] = x
                @test_throws ErrorException checked(stored(A))
            end
        end
        for x in (-1.0, 0.0, -0.0)
            A = identity4()
            A[3, 3] = x
            @test_throws ErrorException checked(stored(A))
        end
        A = identity4()
        A[4, 1] = 0.25
        @test_throws ErrorException checked(stored(A))
        for x in (-1.1, -1.0, 1.0, 1.1, floatmax(Float64))
            A = identity4()
            A[1, 2] = A[2, 1] = x
            @test_throws ErrorException checked(stored(A))
        end
        # Normalisation can round an exactly singular block inside (-1, 1).
        for x in (-4.0, 4.0)
            A = identity4()
            A[1, 1] = 2.0
            A[2, 2] = 8.0
            A[1, 2] = A[2, 1] = x
            @test_throws ErrorException checked(stored(A))
        end
        # Every 2×2 principal block is PD, but the full matrix is indefinite.
        A = fill(-0.5, 4, 4)
        for i in 1:4
            A[i, i] = 1.0
        end
        @test_throws ErrorException checked(stored(A))
        # A singular three-axis block with strictly interior correlations.
        A = identity4()
        A[1:3, 1:3] = [1.0 0.0 1.0; 0.0 1.0 1.0; 1.0 1.0 2.0]
        @test_throws ErrorException checked(stored(A))
        @test_throws ErrorException checked(stored(ones(4, 4)))
        A = identity4()
        A[1, 1] = A[2, 2] = nextfloat(0.0)
        A[1, 2] = A[2, 1] = 1.0
        @test_throws ErrorException checked(stored(A))
    end

    @testset "valid boundary-adjacent and mixed-scale correlations" begin
        @test checked(stored(identity4()))[3] == identity4()
        A = identity4()
        A[1, 2] = A[2, 1] = prevfloat(1.0)
        @test checked(stored(A))[3] == A
        # sqrt(nextfloat(1.0)) rounds to 1.0, but the stored block is PD.
        for x in (-1.0, 1.0)
            A = identity4()
            A[2, 2] = nextfloat(1.0)
            A[1, 2] = A[2, 1] = x
            C, _, R = checked(stored(A))
            @test C == A
            @test R[1, 2] == R[2, 1] == copysign(prevfloat(1.0), x)
            @test isposdef(Symmetric(R))
        end
        for s in (1e-300, 1e300, floatmax(Float64))
            A = s .* identity4()
            A[1, 2] = A[2, 1] = -0.5 * s
            C, labels, R = checked(stored(A))
            @test all(isfinite, R)
            @test R[1, 2] == R[2, 1] == -0.5
            @test diag(R) == ones(4)
            @test C == A && labels == collect(AXES4)
        end
        A = Matrix(Diagonal([1e300, 1e-300, nextfloat(0.0), floatmax(Float64)]))
        A[1, 2] = A[2, 1] = 0.25
        A[3, 4] = A[4, 3] = -0.25 * sqrt(A[3, 3]) * sqrt(A[4, 4])
        C, labels, R = checked(stored(A))
        @test R[1, 2] ≈ 0.25
        @test R[3, 4] ≈ -0.25
        @test isposdef(Symmetric(R)) && issymmetric(R)
        @test all(isfinite, R)
        @test all(isfinite, DRModels._coevo_summary_result(C, labels, R).sd)
    end
end

end # module TestMetaVcovCoevoAccessorsW11A
