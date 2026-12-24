module TestJointMissingTwoPredictorUnitfreeConverged1050

using Test
using DRModels
using Random: Xoshiro, randn

@testset "Two-predictor prepared Gaussian unit-free convergence (#1050)" begin
    rng = Xoshiro(1050)
    n = 120
    xfull = randn(rng, n, 2)
    y = 0.4 .+ 0.75 .* xfull[:, 1] .- 0.5 .* xfull[:, 2] .+ 0.8 .* randn(rng, n)
    x = Matrix{Union{Missing,Float64}}(xfull)
    x[1:7:n, 1] .= missing
    x[3:9:n, 2] .= missing
    intercept = ones(n, 1)
    model = DRModels.prepared_joint_model(y, x, intercept, intercept,
        (intercept, intercept))

    @testset "Ordinary fit and imputation without standard errors" begin
        fitted = DRModels.fit_prepared_joint(model)
        @test fitted.fit.converged
        @test fitted.metadata.optimizer_status === :converged
        @test all(isfinite, fitted.fit.theta)
        @test all(isfinite, fitted.fit.vcov)

        # This route exposes se=false on imputation, not on fitting.
        tab = DRModels.imputed(fitted; variable = :x1, se = false)
        @test !isempty(tab.std_error)
        @test all(ismissing, tab.std_error)
        @test all(isfinite, tab.estimate)

        @testset "Changing the first predictor's units preserves convergence" begin
            factor = 1000.0
            scaled_x = copy(x)
            scaled_x[:, 1] .*= factor
            scaled_model = DRModels.prepared_joint_model(y, scaled_x, intercept,
                intercept, (intercept, intercept))

            # Map the fitted point into the new units, including the predictor
            # distribution, so this tests stationarity rather than initialization.
            ranges = DRModels._two_joint_ranges(model)
            initial = copy(fitted.fit.theta)
            initial[first(ranges.b)] /= factor
            initial[ranges.alpha1] .*= factor
            initial[ranges.kappa1] += log(factor)
            scaled = DRModels.fit_prepared_joint(scaled_model; initial = initial)
            @test scaled.fit.converged
            @test scaled.metadata.optimizer_status === :converged
            @test isapprox(scaled.fit.theta[first(ranges.b)] * factor,
                fitted.fit.theta[first(ranges.b)]; rtol = 1e-4, atol = 1e-6)
        end

        @testset "A loose Optim tolerance cannot certify a nonstationary point" begin
            initial = copy(fitted.fit.theta)
            initial[1] += 0.25
            # Optim accepts the initial gradient under this deliberately loose
            # tolerance, but the intercept remains far from stationary in SE units.
            stalled = DRModels.fit_prepared_joint(model; initial = initial, g_tol = 1e8)
            @test stalled.fit.theta == initial
            @test !stalled.fit.converged
            @test stalled.metadata.optimizer_status === :not_converged
        end
    end
end

end # module TestJointMissingTwoPredictorUnitfreeConverged1050
