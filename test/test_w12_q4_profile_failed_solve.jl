using Test, DRModels

# W12D-11-F4: a non-finite deviance means the nuisance solves failed there. The
# bisection must report an unresolved limit (NaN), not converge to the edge of the
# failure region as if it were the likelihood-ratio crossing.
@testset "W12D-11-F4: _bisect_dev treats a failed deviance as unresolved" begin
    failing(s) = 0.4 < s < 0.8 ? Inf : s
    @test isnan(DRModels._bisect_dev(failing, 0.0, 0.0, 1.0, 0.6, 40))
    # a failure at an endpoint is unresolved too
    @test isnan(DRModels._bisect_dev(s -> s, 0.0, Inf, 1.0, 0.6, 40))
    @test isnan(DRModels._bisect_dev(s -> s < 1 ? s : Inf, 0.0, 0.0, 1.0, 0.6, 40))
    # an ordinary straddling bracket still finds the crossing
    @test isapprox(DRModels._bisect_dev(s -> s, 0.0, 0.0, 1.0, 0.6, 40), 0.6; atol = 1e-2)
    # and a non-straddling bracket still returns its inner end
    @test DRModels._bisect_dev(s -> s, 0.0, 0.0, 0.5, 0.6, 40) == 0.5
end
