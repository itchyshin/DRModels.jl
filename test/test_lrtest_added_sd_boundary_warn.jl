# Audit D12-F2 (12 Dec 2026): when `full` adds an SD inside a variance-component
# block that `reduced` already has, the plain lrtest/anova must give the same
# boundary warning it gives for a new block. drmTMB's anova detects the added SD
# by label. Seed 41, G = 20, m = 8 (same design as test_lrtest_mixture.jl).
using Test, Random, DRModels

@testset "lrtest/anova warn when full adds an SD inside an existing block (D12-F2)" begin
    Random.seed!(41)
    G = 20; m = 8; nn = G * m
    g = repeat(1:G, inner = m)
    h = repeat(1:G, outer = m)
    x = randn(nn)
    y = 0.2 .+ 0.4 .* x .+ randn(G)[g] .+ 0.7 .* randn(G)[h] .+ 0.5 .* randn(nn)
    d = (; y, x, g, h)

    # Both fits use the `:resd` block: (1 | g) against (1 | g) + (1 | h).
    red_re = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = d)
    full_re = drm(bf(@formula(y ~ x + (1 | g) + (1 | h)), @formula(sigma ~ 1)),
                  Gaussian(); data = d)
    @test DRModels._variance_component_blocks(red_re) == DRModels._variance_component_blocks(full_re)
    t = @test_logs (:warn, r"BOUNDARY") match_mode = :any lrtest(red_re, full_re)
    @test t.dof == 1
    @test t.statistic > 0
    @test_logs (:warn, r"adds 1 standard-deviation") match_mode = :any anova(red_re, full_re)
    # mixture = true is the boundary-correct route and stays silent.
    tm = @test_logs lrtest(red_re, full_re; mixture = true)
    @test tm.reference === :chibar_0_1

    # Both fits use the `:sd` block: sd(g) ~ 1, full adds (1 | h).
    red_sd = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ 1)),
                 Gaussian(); data = d)
    full_sd = drm(bf(@formula(y ~ x + (1 | g) + (1 | h)), @formula(sigma ~ 1),
                     @formula(sd(g) ~ 1)), Gaussian(); data = d)
    @test DRModels._variance_component_blocks(red_sd) == DRModels._variance_component_blocks(full_sd)
    @test_logs (:warn, r"BOUNDARY") match_mode = :any lrtest(red_sd, full_sd)

    # No SD added (fixed effect only): still silent.
    red_x = drm(bf(@formula(y ~ 1 + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = d)
    @test_logs lrtest(red_x, red_re)
end

# The `mixture = true` hint appears only for a pair that the option accepts.
@testset "lrtest boundary warning does not offer a refused `mixture = true`" begin
    Random.seed!(41)
    G = 20; m = 8; nn = G * m
    g = repeat(1:G, inner = m)
    x = randn(nn); z = randn(nn)
    y = 0.2 .+ 0.4 .* x .+ randn(G)[g] .+ 0.6 .* randn(G)[g] .* x .+ 0.5 .* randn(nn)
    d = (; y, x, z, g)
    red = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = d)
    full = drm(bf(@formula(y ~ x + z + (1 + x | g)), @formula(sigma ~ 1)), Gaussian(); data = d)
    logs, _ = Test.collect_test_logs() do
        lrtest(red, full)
    end
    msgs = [String(l.message) for l in logs if occursin("BOUNDARY", String(l.message))]
    @test length(msgs) == 1
    @test !occursin("mixture = true", only(msgs))
    @test occursin("lrt_boundary", only(msgs))
    @test_throws ArgumentError lrtest(red, full; mixture = true)
end
