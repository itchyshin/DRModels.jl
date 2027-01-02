using DRModels, Test

# Totoro, drmTMB main 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b.
# pkgload::load_all("."); dput(drmTMB::drm_phylo_penalty(...), control = "digits17")
@testset "drm_phylo_penalty matches drmTMB (#2138)" begin
    @testset "R fields and rates" begin
        for (pen, u, alpha, rate, cor) in (
            (drm_phylo_penalty(), 1.0, 0.05, 2.9957322735539909, nothing),
            (drm_phylo_penalty(0.4), 0.4, 0.05, 7.4893306838849769, nothing),
            (drm_phylo_penalty(0.4, 0.025), 0.4, 0.025, 9.2221986352848404, nothing),
            (drm_phylo_penalty(0.4, 0.025, 0.75), 0.4, 0.025, 9.2221986352848404, 0.75),
            (drm_phylo_penalty(1, 0.05, nothing), 1.0, 0.05, 2.9957322735539909, nothing),
            (drm_phylo_penalty(2, 0.25, 1), 2.0, 0.25, 0.69314718055994529, 1.0),
            (drm_phylo_penalty(0.4; cor_sd = 0.75), 0.4, 0.05, 7.4893306838849769, 0.75),
            # R matches named arguments first, even when they skip a positional slot.
            (drm_phylo_penalty(0.4; sd_u = 2), 2.0, 0.4, 0.4581453659370775, nothing),
            (drm_phylo_penalty(0.4, 0.75; sd_alpha = 0.025), 0.4, 0.025, 9.2221986352848404, 0.75),
            (drm_phylo_penalty(0.3, 0.8; sd_u = 0.4), 0.4, 0.3, 3.0099320108148402, 0.8),
        )
            @test pen isa PhyloPenalty
            @test pen.sd_u === u
            @test pen.sd_alpha === alpha
            @test pen.rate ≈ rate rtol = 1e-14
            @test pen.cor_sd === cor
        end
        @test drm_phylo_penalty(; sd_u = 0.4, sd_alpha = 0.025, cor_sd = 0.75) ===
              drm_phylo_penalty(0.4, 0.025; cor_sd = 0.75)
        @test drm_phylo_penalty(1e-320).rate == Inf
    end

    @testset "numeric scalar checks" begin
        @test_throws ArgumentError drm_phylo_penalty(sd_u = true)
        @test_throws ArgumentError drm_phylo_penalty(cor_sd = true)
        for bad in (true, "1", missing, [0.1, 0.2], NaN, Inf, 0, -1)
            @test_throws ArgumentError drm_phylo_penalty(bad)
            @test_throws ArgumentError drm_phylo_penalty(1, bad)
            @test_throws ArgumentError drm_phylo_penalty(1, 0.05, bad)
        end
        @test_throws ArgumentError drm_phylo_penalty(1, 1)
        @test_throws ArgumentError drm_phylo_penalty(1, 0.05, 0.75, 2)
        @test_throws ArgumentError drm_phylo_penalty(1, 0.05, 0.75; cor_sd = 1)
    end
end
