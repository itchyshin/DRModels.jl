# D4 / W16D-05-F4: one scale-relative stationarity rule.
# The retired absolute rule `max |g| <= 1e-6` and
# `maximum(|g| .* max(1, |θ|)) / max(1, |objective|) <= 1e-4` disagree when
# `max |g| = 1e-5`, every `|θ_i| <= 1` and `|NLL| = 100` (relative gradient
# `1e-7`). REML and bivariate Student-t classification already call this rule
# through `convergence_status`; the SD-prior MAP gate now calls it too.
using DRModels
using Test
using ForwardDiff

@testset "absolute 1e-6 and scale-relative 1e-4 disagree" begin
    g = fill(1e-5, 2)
    θ = [0.25, -0.5]                 # |θ_i| <= 1
    nll = 100.0                      # |NLL_MAP| = 100
    relative = DRModels._scale_relative_gradient(g, θ, nll)
    @test relative ≈ 1e-7
    @test relative <= DRModels._TWIN_RELATIVE_GRADIENT_TOLERANCE
    @test DRModels._scale_relative_stationary(g, θ, nll)
    @test DRModels._sd_prior_stationary(g, θ, nll)
    rows = [(index = i,) for i in eachindex(θ)]
    @test DRModels._multi_sd_prior_converged(true, g, θ, rows, nll)
    @test !(maximum(abs, g) <= 1e-6)  # the retired absolute rule rejects this point

    # Parameter units: when |θ_i| > 1, scaling θ_i by s and g_i by 1/s is invariant.
    @test DRModels._scale_relative_gradient([1e-5, 2.5e-6], [0.25, -2.0], nll) ≈
          DRModels._scale_relative_gradient([1e-5, 2.5e-7], [0.25, -20.0], nll)
    # Objective units: scaling the score and the objective together is invariant.
    @test DRModels._scale_relative_gradient(8 .* g, θ, 8 * nll) ≈ relative
    @test DRModels._scale_relative_gradient(g, θ, -nll) ≈ relative

    above = fill(2e-2, 2)            # 2e-2 / 100 = 2e-4 > 1e-4
    @test DRModels._scale_relative_gradient(above, θ, nll) ≈ 2e-4
    @test !DRModels._scale_relative_stationary(above, θ, nll)
    @test !DRModels._sd_prior_stationary(above, θ, nll)
    @test !DRModels._multi_sd_prior_converged(true, above, θ, rows, nll)
    @test !DRModels._multi_sd_prior_converged(false, g, θ, rows, nll)
    @test !DRModels._multi_sd_prior_converged(true, fill(NaN, 2), θ, rows, nll)
    # The log-SD clamp is separate from the gradient rule.
    @test !DRModels._multi_sd_prior_converged(true, g, [0.25, -30.0], rows, nll)

    classify(; relative_gradient) = DRModels._fit_convergence_status(;
        optimizer_ok=true, objective_ok=true, relative_gradient,
        geometry_ok=true, at_boundary=false, hessian_pd=true,
        standard_errors_ok=true, inflated_se=false)
    @test classify(relative_gradient=relative) === :converged
    @test classify(relative_gradient=1e-4) === :converged
    @test classify(relative_gradient=nextfloat(1e-4)) === :not_converged
    @test classify(relative_gradient=2e-4) === :not_converged
end

@testset "SD-prior MAP fit uses the shared scale-relative rule" begin
    y = [0.1, 0.3, 0.9, 1.1, 1.7, 2.0]
    x = [-1.0, -1.0, 0.0, 0.0, 1.0, 1.0]
    grp = [1, 1, 2, 2, 3, 3]
    form = bf(@formula(y ~ 1 + x + (1 | g)), @formula(sigma ~ 1))
    function fit_at(c)
        drm(form, Gaussian(); data=(y = c .* y, x = x, g = grp),
            priors=drm_priors(drm_prior_sd_gamma(dpar="mu", group="g",
                                                 shape=2.0, rate=1.0 / c)))
    end
    fit = fit_at(1.0)
    scaled = fit_at(2.5)
    @test fit.estim_method === :MAP
    @test scaled.estim_method === :MAP
    for f in (fit, scaled)
        score = ForwardDiff.gradient(f.nll, f.theta)
        objective = f.nll(f.theta)
        relative = DRModels._scale_relative_gradient(score, f.theta, objective)
        @test relative ≈ DRModels._relative_objective_gradient(f)
        @test DRModels._sd_prior_stationary(score, f.theta, objective)
        @test relative <= DRModels._TWIN_RELATIVE_GRADIENT_TOLERANCE
        @test f.converged
        @test convergence_status(f) === :converged
        # Same point, objective units changed: the rule does not move.
        @test DRModels._scale_relative_stationary(4 .* score, f.theta, 4 * objective)
    end
end
