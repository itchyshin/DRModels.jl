using Test, DRModels, ForwardDiff

# Totoro, 1 core, drmTMB main 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b (0.9.0).
# pkgload::load_all(); d <- read.csv("test/fixtures/musigma_ranef_745/data.csv")
# drmTMB(bf(y ~ x + (1|g), sigma ~ (1|g)), gaussian(), d,
#        control = drm_control(logsigma_clamp = c(-.55, .4), logsigma_clamp_margin = .8))
@testset "Gaussian log-sigma limits and repeatability (#2138)" begin
    rows = split.(readlines(joinpath(@__DIR__, "fixtures", "musigma_ranef_745", "data.csv"))[2:end], ',')
    d = (y = parse.(Float64, first.(rows)), x = parse.(Float64, getindex.(rows, 2)),
         g = replace.(last.(rows), '"' => ""))
    @test DRMControl(logsigma_clamp_margin = 1).logsigma_clamp == (-12.0, 12.0)
    @test DRMControl(logsigma_clamp = [-1, 1]).logsigma_clamp_margin == 3.0
    @test !DRModels._drmcontrol_same(DRMControl(), DRMControl(logsigma_clamp = (-12, 12)))
    for bad in ((1, 1), [2, 1], (0, Inf), (NaN, 0), (false, 1), [1], 2, (-1, 1, 3))
        @test_throws ArgumentError DRMControl(logsigma_clamp = bad)
    end
    for bad in (0, -1, Inf, NaN, true, "3")
        @test_throws ArgumentError DRMControl(logsigma_clamp = nothing, logsigma_clamp_margin = bad)
    end
    # Both tails and an interior point in one group. Check the mode equations
    # independently by differentiating the conditional negative log density.
    r, η0 = [0.8, -0.4, 0.2], [-1.1, -0.25, 0.7]
    band = (-0.55, 0.4, 0.8)
    function joint(z)
        b, δ = z
        η = DRModels._softclamp.(η0 .+ δ, band...)
        sum(η .+ (r .- b).^2 .* exp.(-2 .* η) ./ 2) + b^2 / 0.5 + δ^2 / 0.18
    end
    z = [0.12, -0.05]
    h, gb, gδ, Hbb, Hbδ, Hδδ = DRModels._musig_terms(r, η0, z..., 0.25, 0.09, band)
    @test h ≈ joint(z) atol = 1e-12
    @test [gb, gδ] ≈ ForwardDiff.gradient(joint, z) atol = 1e-12
    @test [Hbb Hbδ; Hbδ Hδδ] ≈ ForwardDiff.hessian(joint, z) atol = 1e-12

    f = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ (1 | g)))
    bounds = [-0.55, 0.4]
    c = DRMControl(logsigma_clamp = bounds, logsigma_clamp_margin = 0.8)
    bounds[1] = -10.0
    fit = drm(f, Gaussian(); data = d, control = c)
    @test control_info(fit).control.logsigma_clamp == (-0.55, 0.4)
    @test control_info(fit).control.logsigma_clamp_margin == 0.8
    @test fit.converged
    @test fit.loglik ≈ -825.107506659060 atol = 1e-6
    @test fit.theta ≈ [1.26077055291906, -0.58760000367078, -0.183737800416468,
                       -0.736606035392831, -1.02322334257837] atol = 1e-6
    @test minimum(fit.scales[:cond_fit_sigma]) ≈ 0.413561898407465 atol = 1e-6
    @test maximum(fit.scales[:cond_fit_sigma]) ≈ 1.71656119535043 atol = 1e-6
    # The intercept is inside the band. Only the assembled group predictors cross it.
    for ratio in (repeatability, icc, heritability)
        @test_throws "clamp" ratio(fit)
    end
    @test_throws "clamp" repeatability(fit; method = :profile)
    for band in ((-2, 2), nothing)
        free = drm(f, Gaussian(); data = d,
                   control = DRMControl(logsigma_clamp = band, logsigma_clamp_margin = 0.8))
        @test free.loglik ≈ -824.617382271532 atol = 1e-6
        r = repeatability(free)
        @test r.estimate ≈ 0.203150362914015 atol = 1e-6
        @test r.se ≈ 0.0470921743836736 atol = 1e-6
        @test r.ci.lower ≈ 0.110851397168336 atol = 1e-6
        @test r.ci.upper ≈ 0.295449328659695 atol = 1e-6
    end
    @test fit.nll(fit.theta) ≈ -fit.loglik atol = 1e-10

    narrow = DRMControl(logsigma_clamp = (-0.02, 0.03), logsigma_clamp_margin = 0.8)
    fixed = bf(@formula(y ~ x), @formula(sigma ~ x))
    native = drm(fixed, Gaussian(); data = d, control = DRMControl())
    @test !haskey(native.scales, :clamp_sigma)
    explicit = drm(fixed, Gaussian(); data = d, control = DRMControl(logsigma_clamp = (-12, 12)))
    @test explicit.scales[:clamp_sigma] == [-12.0, 12.0, 3.0]
    @test explicit.loglik ≈ -889.840919654556 atol = 1e-6
    @test explicit.nll([0., 0., 20., 0.]) < native.nll([0., 0., 20., 0.])
    a = drm(fixed, Gaussian(); data = d, control = narrow)
    @test a.loglik ≈ -889.834142846677 atol = 1e-6
    @test minimum(sigma(a)) ≈ 0.866105016462585 atol = 1e-6
    @test maximum(sigma(a)) ≈ 1.25620013071912 atol = 1e-6
    @test predict_parameters(a, d)[:sigma] ≈ sigma(a)
    m = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = d, control = narrow)
    @test m.loglik ≈ -856.337570702157 atol = 1e-6
    @test only(coef(m, :sigma)) ≈ -0.059790327658775 atol = 1e-6
    @test first(sigma(m)) ≈ 0.94199289377286 atol = 1e-6
    @test repeatability(m).estimate ≈ 0.224815150925963 atol = 1e-6
    # Same reference call as the fixed fit, with d$y <- 1000 * d$y. A
    # standardized fit hitting the clamp is retried in the original units.
    large = merge(d, (y = 1000 .* d.y,))
    scaled = drm(fixed, Gaussian(); data = large, control = narrow)
    @test scaled.loglik ≈ -5034.49408704384 atol = 1e-6
    @test minimum(sigma(scaled)) ≈ 866.499545128002 rtol = 1e-6
    @test maximum(sigma(scaled)) ≈ 1259.09642277921 rtol = 1e-6
    @test predict_parameters(scaled, large)[:sigma] ≈ sigma(scaled)
    @test_throws ArgumentError drm(fixed, Gaussian(); data = d, method = :REML, control = narrow)
    @test_throws ArgumentError drm(fixed, Student(); data = d, control = narrow)
end
