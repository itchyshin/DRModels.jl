# Refs #1962: corpairs() reports the group intercept-slope correlation of a Gaussian
# `y ~ x + (1 + x | g)` fit. Reference values come from pinned drmTMB (99bb72f65).
using DRModels
using Test, Random

@testset "corpairs() — group intercept-slope correlation (#1962)" begin
    G, m = 16, 12
    i = repeat(collect(1:m), G)
    j = repeat(collect(1:G); inner = m)
    g = string.(j)
    x = repeat(collect(range(-1, 1; length = m)), G)
    angle = 2pi .* j ./ G
    u = 0.6 .* cos.(angle)
    v = 0.42 .* (0.55 .* cos.(angle) .+ sqrt(1 - 0.55^2) .* sin.(angle))
    y = 0.2 .+ 0.5 .* x .+ u .+ v .* x .+ 0.28 .* sin.(i .* 1.81 .+ j .* 0.93)
    fit = drm(bf(@formula(y ~ x + (1 + x | g))), Gaussian(); data = (; y, x, g))

    # drmTMB group correlation row, `cor:mu:cor((Intercept),x | g)`.
    drmtmb_cor = 0.586236277748534

    @testset "correlation matches drmTMB" begin
        c = corpairs(fit)
        @test c isa Dict{Symbol,Vector{Float64}}
        @test collect(keys(c)) == [:g]
        @test length(c[:g]) == 1
        @test isapprox(c[:g][1], drmtmb_cor; atol = 1e-8)
    end

    @testset "agrees with the fitted group covariance" begin
        C = vc(fit)[:g]
        @test isapprox(corpairs(fit)[:g][1], C[1, 2] / sqrt(C[1, 1] * C[2, 2]); atol = 1e-12)
    end

    # drmTMB's 90% profile interval for this correlation is [0.2091338164, 0.8134194883]
    # (conf.level = .90). DRModels has no qualified profile route for a correlation yet,
    # so corpairs() reports no interval; this records the target for when one exists.
    @test_skip false

    @testset "the R bridge payload does not carry it" begin
        # drmTMB reads a non-empty `corpairs` payload as residual rho12.
        b = DRModels.drm_bridge(; formula = "y ~ x + (1 + x | g)", family = "gaussian",
                                data = Dict("y" => y, "x" => x, "g" => g))
        @test isempty(b["corpairs"])
    end

    @testset "other fits are unchanged" begin
        # Random intercept only: no correlation, still the empty Dict.
        fit_int = drm(bf(@formula(y ~ x + (1 | g))), Gaussian(); data = (; y, x, g))
        @test corpairs(fit_int) isa Dict{Symbol,Vector{Float64}}
        @test isempty(corpairs(fit_int))
        # No random effect at all.
        fit_fix = drm(bf(@formula(y ~ x)), Gaussian(); data = (; y, x))
        @test isempty(corpairs(fit_fix))
    end
end
