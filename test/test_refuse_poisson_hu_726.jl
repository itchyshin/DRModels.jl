# #726: DRModels.jl refuses `hu` on Poisson(), as drmTMB does. `TruncatedPoisson()` + `hu` is the
# hurdle Poisson (#2170).
using DRModels
using Test, Random

@testset "Poisson hu refusal (#726)" begin
    Random.seed!(726)
    n = 60; x = randn(n)
    y = Float64.(rand(0:5, n))
    d = (; y, x)
    ypos = Float64.(rand(1:5, n)); dpos = (; y = ypos, x)
    hu_form = bf(@formula(y ~ x), @formula(hu ~ 1))
    expected = "Poisson models only support mu and optional zi. Unsupported parameter: \"hu\"."
    for (fam, dat) in ((Poisson(), d), (Poisson(), dpos))
        err = try; drm(hu_form, fam; data = dat); nothing; catch e; e; end
        @test err isa ArgumentError
        @test (err isa ArgumentError ? err.msg : nothing) == expected
    end
    @test isfinite(loglik(drm(hu_form, TruncatedPoisson(); data = d)))
    # non-hu cases keep working
    @test isfinite(loglik(drm(bf(@formula(y ~ x)), Poisson(); data = d)))
    @test isfinite(loglik(drm(bf(@formula(y ~ x)), TruncatedPoisson(); data = dpos)))
    # hurdle NB2 is untouched
    fnb = drm(bf(@formula(y ~ x), @formula(hu ~ 1)), NegBinomial2(); data = d)
    @test isfinite(loglik(fnb))
end
