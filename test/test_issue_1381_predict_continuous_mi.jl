# refs #1381 — `predict(fit)` and `fitted(fit)` for continuous `mi()` fits. Reference values are
# drmTMB 0.9.0 `predict(fit)` / `predict(fit, dpar = "sigma")` on the same deterministic data.
using DRModels, Test

@testset "issue 1381: predict(fit) for continuous mi() fits" begin
    i = 1:40
    z = sin.(i)
    x = 0.5 .+ 0.8 .* z .+ 0.4 .* cos.(3.1 .* i)
    w = -0.2 .+ 0.5 .* z .+ 0.3 .* cos.(2.3 .* i)
    y1 = 1 .+ 0.6 .* x .- 0.3 .* z .+ 0.3 .* sin.(5.1 .* i)
    y2 = 1 .+ 0.6 .* x .- 0.4 .* w .- 0.3 .* z .+ 0.3 .* sin.(5.1 .* i)
    gaps(v, rows) = (u = Vector{Union{Missing,Float64}}(v); u[rows] .= missing; u)
    ctl = miss_control(response = "include", predictor = "model")
    ix = impute_model(@formula(x ~ z); family = Gaussian())
    iw = impute_model(@formula(w ~ z); family = Gaussian())
    ib = impute_model(@formula(b ~ z); family = Binomial())
    s = @formula(sigma ~ z)

    one = drm(bf(@formula(y ~ z + mi(x)), s), Gaussian(); missing = ctl, impute = (x = ix,),
              data = (; y = gaps(y1, [5, 11]), x = gaps(x, [3, 11, 20]), z))
    two = drm(bf(@formula(y ~ z + mi(x) + mi(w)), s), Gaussian(); missing = ctl,
              impute = (x = ix, w = iw),
              data = (; y = gaps(y2, [5, 11]), x = gaps(x, [3, 11, 20]), w = gaps(w, [7, 20]), z))
    bin = drm(bf(@formula(y ~ z + mi(b)), s), Gaussian(); missing = ctl, impute = (b = ib,),
              data = (; y = gaps(y2, [5, 11]), b = gaps(Float64.(x .> 0.5), [3, 11, 20]), z))
    @test one isa JointDrmFit && two isa JointTwoDrmFit && bin isa JointDrmFit

    rows = [1, 3, 5, 7, 11, 20]
    @test predict(two)[rows] ≈ [1.182301369, 1.220708496, 1.123149743, 1.082515142,
                                1.307447594, 1.576604498] rtol = 1e-6
    @test predict(two; dpar = :sigma)[rows] ≈ [0.1989297993, 0.2099268063, 0.2284400265,
                                               0.2017694399, 0.2291619010, 0.1978404173] rtol = 1e-6
    @test predict(one)[[1, 3, 5, 11, 20]] ≈ [1.1635551686, 1.2752272675, 0.9150628658,
                                             1.1693331906, 1.6063634469] rtol = 1e-6
    @test predict(bin)[rows] ≈ [1.308718233, 1.371089823, 1.481440101, 1.317423281,
                                1.481873387, 1.310079103] rtol = 1e-6

    for fit in (one, two, bin)
        @test length(predict(fit)) == 40 > nobs(fit)   # rows with a missing response are kept
        @test fitted(fit) == predict(fit) == predict(fit; type = :link)
        @test predict(fit; dpar = :sigma, type = :link) ≈ log.(predict(fit; dpar = :sigma))
        @test_throws ArgumentError predict(fit; se = true)
        @test_throws ArgumentError predict(fit; dpar = :nu)
        @test_throws ArgumentError predict(fit; type = :mean)
        @test_throws ArgumentError predict(fit, (; z = [0.0]))
    end
end
