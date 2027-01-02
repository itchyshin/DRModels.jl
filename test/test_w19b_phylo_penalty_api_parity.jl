module TestW19BPhyloPenaltyApiParity

using DRModels
using Random
using Test

@testset "Wave 19B phylogenetic penalty API" begin
    @testset "constructor" begin
        for (u, alpha, cor, positional) in (
            (1.0, 0.05, nothing, drm_phylo_penalty()),
            (2.0, 0.05, nothing, drm_phylo_penalty(2.0)),
            (2.0, 0.1, nothing, drm_phylo_penalty(2.0, 0.1)),
            (2.0, 0.1, nothing, drm_phylo_penalty(2.0, 0.1, nothing)),
            (2.0, 0.1, 0.5, drm_phylo_penalty(2.0, 0.1, 0.5)),
            (2.0, 0.05, 0.5, drm_phylo_penalty(2.0; cor_sd = 0.5)),
            (2.0, 0.1, 0.5, drm_phylo_penalty(2, 0.1; cor_sd = 0.5)),
        )
            named = drm_phylo_penalty(; sd_u = u, sd_alpha = alpha, cor_sd = cor)
            @test positional === named
            @test named === DRModels.PhyloPenalty(u, alpha, -log(alpha) / u, cor)
        end
        @test drm_phylo_penalty(; sd_u = 2) === drm_phylo_penalty(2)
        @test drm_phylo_penalty(; sd_alpha = 0.1) === drm_phylo_penalty(1, 0.1)
        @test drm_phylo_penalty(; cor_sd = 0.5) === drm_phylo_penalty(1, 0.05, 0.5)
        for bad in (0, -1, Inf, NaN)
            @test_throws ArgumentError drm_phylo_penalty(bad)
            @test_throws ArgumentError drm_phylo_penalty(1, bad)
            @test_throws ArgumentError drm_phylo_penalty(1, 0.05, bad)
        end
        @test_throws ArgumentError drm_phylo_penalty(1, 1)
    end

    @testset "Gaussian sweep" begin
        rng = Random.Xoshiro(19)
        tree = random_balanced_tree(8; branch_length = 0.4)
        species = repeat(1:8, inner = 6)
        mu = randn(rng, 8)
        scale = exp.(0.5 .* randn(rng, 8))
        y = mu[species] .+ scale[species] .* randn(rng, length(species))
        data = (; y, species)
        f = bf(@formula(y ~ phylo(1 | species)), @formula(sigma ~ phylo(1 | species)))
        for args in ((f,), (f, Gaussian()))
            @test_throws ArgumentError drm_phylo_penalty_sweep(args...; data, tree, sd_u = 0)
            @test_throws ArgumentError drm_phylo_penalty_sweep(args...; data, tree, sd_alpha = 1)
            @test_throws DRModels.PhyloCorPenaltyNeedsTwoSD drm_phylo_penalty_sweep(
                args...; data, tree, phylo_coupled = false)
        end
        opts = (; data, tree, cor_sd = [0.5], sd_u = 2, sd_alpha = 0.1)
        explicit = drm_phylo_penalty_sweep(f, Gaussian(); opts...)
        default = drm_phylo_penalty_sweep(f; opts...)
        named = drm_phylo_penalty_sweep(f; family = Gaussian(), opts...)
        row = only(default.summary)
        @test row.error === nothing
        @test isfinite(row.loglik) && isfinite(row.cor)
        @test default.summary == explicit.summary == named.summary
        @test keys(default.fits) == keys(explicit.fits) == keys(named.fits)
    end

    @testset "unambiguous dispatch" begin
        for fn in (drm_phylo_penalty, drm_phylo_penalty_sweep)
            ms = collect(methods(fn))
            for i in eachindex(ms), j in 1:(i - 1)
                @test !Base.isambiguous(ms[i], ms[j])
            end
        end
    end
end

end
