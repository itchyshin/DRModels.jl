using DRModels, Test

@testset "W34 coefficient table reports the requested confidence level" begin
    x = repeat([-1.0, 1.0], 20)
    y = 1 .+ 0.5 .* x .+ repeat([-1.0, -1.0, 1.0, 1.0], 10)
    fit = drm(bf(@formula(y ~ x)), Gaussian(); data = (; y, x))

    @test summary(fit).colnms[5:6] == ["Lower 95%", "Upper 95%"]
    for (level, label) in ((0.975, "97.5"), (0.999, "99.9"), (0.004, "0.4"))
        ct = coeftable(fit; level = level)
        @test ct.colnms[5:6] == ["Lower $label%", "Upper $label%"]
    end
    near_one = coeftable(fit; level = prevfloat(1.0))
    @test near_one.colnms[6] == "Upper $(100 * prevfloat(1.0))%"

    # The central 97.5% interval uses the 0.9875 standard normal quantile.
    ct = coeftable(fit; level = 0.975)
    halfwidth = 2.241402727604947 .* ct.cols[2]
    @test all(isfinite, halfwidth)
    @test ct.cols[5] ≈ ct.cols[1] .- halfwidth
    @test ct.cols[6] ≈ ct.cols[1] .+ halfwidth
end
