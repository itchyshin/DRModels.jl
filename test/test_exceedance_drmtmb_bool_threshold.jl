# #2018: under rule=:drmtmb a Bool threshold is refused, as drmTMB refuses it.
# Without the guard `true` was read as 1.0 and returned probabilities.
using DRModels, Test

@testset "exceedance rule=:drmtmb refuses a Bool threshold (#2018)" begin
    i = 1:60
    x = cos.(.41 .* i)
    y = .4 .+ .27 .* x .+ .3 .* sin.(1.2 .* i)
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data=(; x, y))
    for threshold in (true, false, [true, false], Union{Bool,Float64}[1.0, true])
        @test_throws "numeric, not Bool" exceedance(fit, threshold; rule=:drmtmb)
        @test_throws "numeric, not Bool" DRModels.R.exceedance(fit, threshold)
    end
    # A numeric threshold is unchanged, and so is the native rule.
    @test exceedance(fit, 1; rule=:drmtmb) == exceedance(fit, 1.0)
    @test exceedance(fit, true) == exceedance(fit, 1.0)
end
