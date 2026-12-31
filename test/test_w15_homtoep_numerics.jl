using Test, DRModels

# W15D-03-F3 / F4: HOMTOEP whitening formed the inverse variance exp(-lv) before standardising
# (0 * Inf = NaN, then the 1e18 penalty), and subtracted lag terms one by one so exactly
# cancelling terms could erase the innovation. drmTMB also sums the lag predictor
# first; standardising before squaring is specific to this package.
@testset "W15D-03-F3: HOMTOEP series stays finite at a tiny innovation variance" begin
    Φ, logv = DRModels._homtoep_levinson([0.0, 360.0])
    v = DRModels._homtoep_series(Φ, logv, 0.0, [1.0, 0.0, 1.0])
    @test isfinite(v)
    # a zero innovation contributes zero even when exp(lv / 2) underflows
    @test DRModels._homtoep_series(zeros(0, 0), [0.0], -1500.0, [0.0]) == -1500.0
    # ordinary values: the standardised form equals the textbook quadratic
    Φ2, logv2 = DRModels._homtoep_levinson([0.3, -0.2, 0.1])
    r = [0.4, -1.1, 0.7, 0.2]
    ref = sum(1:4) do t
        e = r[t] - sum((Φ2[t-1, j] * r[t-j] for j in 1:(t-1)); init = 0.0)
        lv = 2 * 0.3 + logv2[t]
        lv + e^2 * exp(-lv)
    end
    @test isapprox(DRModels._homtoep_series(Φ2, logv2, 2 * 0.3, r), ref; rtol = 1e-12)
end

@testset "W15D-03-F4: lag predictor is summed before it is subtracted" begin
    Φ = [0.0 0.0; 0.25 0.5]
    r = [-2.0^55, 2.0^56, 1.0]
    @test DRModels._homtoep_innovation(Φ, r, 3) == 1.0
    @test DRModels._homtoep_innovation(Φ, r, 1) == r[1]
end
