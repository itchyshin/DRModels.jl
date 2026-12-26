module FamilyStructuredEffectsParityTests

using Test
using DRModels
using LinearAlgebra: I
import Random

function check_family(fit, expected)
    @test family(fit) == fit.family
    @test family(fit) isa expected
end

@testset "ft_family and ft_structured_effects parity" begin
    rng = Random.Xoshiro(1484)
    G = 8
    n = 8 * G
    x = randn(rng, n)
    z = randn(rng, n)
    y1 = 0.4 .+ 0.5 .* x .+ 0.6 .* z
    y2 = -0.2 .+ 0.3 .* x .+ 0.2 .* z .+ 0.7 .* randn(rng, n)
    f = bf(@formula(y ~ x))
    fixed = drm(f, Gaussian(); data = (y = y1, x = x))

    @testset "ft_family" begin
        @testset "Gaussian" begin
            check_family(fixed, Gaussian)
        end

        # Keep responses inside each family's support and use overdispersed
        # counts so the negative-binomial fit is away from the Poisson limit.
        counts = repeat([0, 1, 7, 0, 3, 1, 0, 5], G)
        binary = repeat([0, 1, 1, 0, 1, 0, 0, 1], G)
        ordinal = repeat([1, 2, 3, 2, 1, 3, 1, 2], G)
        positive = exp.(0.5 .* y1)
        proportion = 1.0 ./ (1.0 .+ exp.(-y1))
        heavy = copy(y1)
        heavy[1] += 3.0
        heavy[2] -= 3.0

        @testset "$T" for (T, y) in ((Student, heavy),
                                      (Poisson, counts),
                                      (NegBinomial2, counts),
                                      (Binomial, binary),
                                      (Gamma, positive),
                                      (Beta, proportion),
                                      (LogNormal, positive),
                                      (CumulativeLogit, ordinal))
            fit = drm(f, T(); data = (y = y, x = x))
            check_family(fit, T)
        end

        @testset "bivariate Gaussian" begin
            fb = bf(mu1 = @formula(y1 ~ x),
                    mu2 = @formula(y2 ~ x),
                    sigma1 = @formula(sigma1 ~ 1),
                    sigma2 = @formula(sigma2 ~ 1),
                    rho12 = @formula(rho12 ~ 1))
            fit = drm(fb, Gaussian(); data = (y1 = y1, y2 = y2, x = x))
            check_family(fit, Gaussian)
        end
    end

    @testset "ft_structured_effects" begin
        # Repeated groups with variation in both location and residual scale.
        g = repeat(collect(1:G); inner = 8)
        y = 0.3 .+ 0.4 .* x .+ 0.9 .* sin.(0.8 .* g) .+
            0.4 .* exp.(0.6 .* cos.(1.3 .* g)) .* z
        d = (y = y, x = x, g = g, id = g, site = g, species = g)

        @testset "fixed effects only" begin
            @test isempty(structured_effects(fixed))
        end

        @testset "ordinary random intercept" begin
            fit = drm(bf(@formula(y ~ x + (1 | g))), Gaussian(); data = d)
            @test isempty(structured_effects(fit))
        end

        @testset "relationship matrix on mu" begin
            K = Matrix{Float64}(I, G, G)
            fit = drm(bf(@formula(y ~ x + relmat(1 | id))), Gaussian();
                      data = d, K = K)
            @test structured_effects(fit) == [
                (dpar = :mu, kind = :relmat, grouping = :id),
            ]
        end

        @testset "spatial effect on mu" begin
            coords = hcat(collect(1.0:G), sin.(1:G))
            fit = drm(bf(@formula(y ~ x + spatial(1 | site))), Gaussian();
                      data = d, coords = coords)
            @test structured_effects(fit) == [
                (dpar = :mu, kind = :spatial, grouping = :site),
            ]
        end

        @testset "phylogenetic effects on mu and sigma" begin
            nwk = "(((sp1:1,sp2:1):1,(sp3:1,sp4:1):1):1,((sp5:1,sp6:1):1,(sp7:1,sp8:1):1):1);"
            dphy = merge(d, (species = ["sp$i" for i in g],))
            fp = bf(@formula(y ~ x + phylo(1 | species)),
                    @formula(sigma ~ 1 + phylo(1 | species)))
            fit = drm(fp, Gaussian(); data = dphy, tree = nwk)
            @test structured_effects(fit) == [
                (dpar = :mu, kind = :phylo, grouping = :species),
                (dpar = :sigma, kind = :phylo, grouping = :species),
            ]
        end
    end
end

end # module
