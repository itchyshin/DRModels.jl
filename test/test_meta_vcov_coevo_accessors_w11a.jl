module TestMetaVcovCoevoAccessorsW11A

using Test
using Random
using LinearAlgebra
using DRModels

const resolve_v = DRModels._resolve_biv_meta_v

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
        # The fit path narrows to Float64 first, so it keeps the Float64 tolerance;
        # the direct constructor keeps the source type's, for rounded Float32 input.
        asym32 = Float32[1 0.5; 0.5001 1]
        @test MetaVcovBivariate(asym32).cov12 == [0.5]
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
        @test_throws ArgumentError MetaVcovBivariate(wide)
        # The fit path reads the matrix on the Float64 scale, where this entry is zero.
        @test resolve_v(wide, 2) isa MetaVcovBivariate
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
        # A high-precision correlation that rounds to +/-1 is rounding noise, not an error.
        outside = (big(2)^100 + 1) // big(2)^100
        @test Float64(outside) == 1.0
        for r in (outside, -outside)
            @test meta_vcov_bivariate(x, y; cor12 = r).cov12 ==
                  meta_vcov_bivariate(x, y; cor12 = Float64(r)).cov12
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

end
