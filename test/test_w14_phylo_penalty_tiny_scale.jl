using Test, DRModels

# W14D-02-F3 / F4: the coupled penalty squared a tiny (but representable) L22 and the
# correlation prior squared a tiny (but representable) SD, so a finite penalty came back
# as Inf / NaN.
@testset "W14D-02-F3: coupled SD penalty at a tiny sigma-axis scale" begin
    pen = DRModels.drm_phylo_penalty(sd_u = 1.0, sd_alpha = 0.05)
    g = zeros(3)
    v = DRModels._phylo_pen_apply_coupled!(g, pen, [0.0, 0.0, -400.0], 1)
    expected = DRModels._phylo_pen_sd(pen.rate, 0.0)[1] + DRModels._phylo_pen_sd(pen.rate, -400.0)[1]
    @test isfinite(v) && isapprox(v, expected; rtol = 1e-12)
    @test all(isfinite, g)
    @test isapprox(g[3], DRModels._phylo_pen_sd(pen.rate, -400.0)[2]; atol = 1e-12)   # d/dlogL22 = d/dlog r here
    @test g[2] == 0.0
    # a subnormal scale: dvr / r would overflow before it is multiplied by L21 = 0
    g3 = zeros(3)
    v3 = DRModels._phylo_pen_apply_coupled!(g3, pen, [0.0, 0.0, -720.0], 1)
    @test isfinite(v3) && all(isfinite, g3) && g3[2] == 0.0
    @test isapprox(g3[3], DRModels._phylo_pen_sd(pen.rate, -720.0)[2]; atol = 1e-12)
    # the correlation part at a subnormal scale: 1 / r overflows while dz = 0
    penc = DRModels.drm_phylo_penalty(sd_u = 1.0, sd_alpha = 0.05, cor_sd = 0.5)
    for logL22 in (-720.0, -745.0)
        gc = zeros(3)
        @test isfinite(DRModels._phylo_pen_apply_coupled!(gc, penc, [0.0, 0.0, logL22], 1))
        @test all(isfinite, gc)
    end
    # a huge L21 with a tiny L22: the small L22 gradient (about rate * 1e-300) must not underflow to zero
    g4 = zeros(3)
    DRModels._phylo_pen_apply_coupled!(g4, pen, [0.0, 1e100, log(1e-100)], 1)
    @test g4[3] > 0
    @test isapprox(g4[3], pen.rate * 1e-300; rtol = 1e-6)
    @test isapprox(g4[2], pen.rate; rtol = 1e-6)
    # ordinary scales: the analytic gradient still matches central differences
    pen2 = DRModels.drm_phylo_penalty(sd_u = 0.7, sd_alpha = 0.05, cor_sd = 0.5)
    θ = [0.1, 0.4, -0.3]; g2 = zeros(3)
    DRModels._phylo_pen_apply_coupled!(g2, pen2, θ, 1)
    for k in 1:3
        e = zeros(3); e[k] = 1e-6
        fd = (DRModels._phylo_pen_apply_coupled!(nothing, pen2, θ .+ e, 1) -
              DRModels._phylo_pen_apply_coupled!(nothing, pen2, θ .- e, 1)) / 2e-6
        @test isapprox(g2[k], fd; rtol = 1e-6, atol = 1e-8)
    end
end

@testset "W14D-02-F4: normal correlation prior with a tiny SD" begin
    val, score = DRModels._phylo_pen_cor(1e-165, 1e-165)
    @test isfinite(val)
    @test isapprox(score, 1e165; rtol = 1e-12)
    @test DRModels._phylo_pen_cor(1e-165, 0.0)[2] == 0.0
    # ordinary values
    @test DRModels._phylo_pen_cor(0.5, 0.3)[2] ≈ 0.3 / 0.25
    @test DRModels._phylo_pen_cor(0.5, 0.3)[1] ≈ 0.5 * (0.3 / 0.5)^2 + log(0.5) + 0.5 * log(2π)
end
