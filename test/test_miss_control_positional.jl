# #2026: drmTMB's positional `miss_control` calls, and `nothing` for R's NULL.
using DRModels, Test

@testset "miss_control by position and with nothing (#2026)" begin
    @test miss_control("drop") == miss_control(response="drop")
    @test miss_control("include", "model") == miss_control(response="include", predictor="model")
    @test miss_control(:drop, nothing) == miss_control(response="drop")
    @test miss_control("include"; predictor="model") == miss_control("include", "model")
    @test miss_control(response=nothing) == miss_control(response="drop")
    @test miss_control(predictor=nothing) == miss_control()
    # The native default is unchanged.
    @test miss_control() == miss_control(response="fail", predictor="fail")
    @test_throws "both by position and by name" miss_control("drop"; response="drop")
    @test_throws "both by position and by name" miss_control("drop", "fail"; predictor="fail")
    @test_throws "`response` must be one of" miss_control("omit")
    @test_throws "`predictor` must be one of" miss_control("drop", "drop")

    # Data and log likelihood of the #2026 reproduction: pinned drmTMB 99bb72f65
    # uses 21 complete rows and reports 10.558426712033258.
    x = collect(range(-1.0, 1.0; length=24))
    y = 1 .+ 2 .* x .+ .2 .* cos.(1:24)
    xm = Vector{Union{Missing,Float64}}(x)
    ym = Vector{Union{Missing,Float64}}(y)
    xm[[5, 17]] .= missing
    ym[11] = missing
    for control in (miss_control("drop"), miss_control(response=nothing))
        fit = @test_logs (:warn,) match_mode=:any drm(
            bf(@formula(y ~ x)), Gaussian(); data=(; x=xm, y=ym), missing=control)
        @test nobs(fit) == 21
        @test loglik(fit) ≈ 10.558426712033258 atol=1e-6
    end
end
