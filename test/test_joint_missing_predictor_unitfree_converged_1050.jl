module TestJointMissingPredictorUnitfreeConverged1050

using Test
using DRModels
using Random: Xoshiro, rand, randn
using ForwardDiff

if !isdefined(DRModels, :PreparedJointModel)
    Base.include(DRModels, joinpath(@__DIR__, "..", "src", "joint_missing_predictor.jl"))
end

function joint_fixture(rng, predictor::Symbol)
    n = 120
    z = randn(rng, n)
    xfull = predictor === :gaussian ? randn(rng, n) : Float64.(rand(rng, n) .< 0.5)
    y = 0.6 .+ 0.4 .* z .+ 0.8 .* xfull .+ 0.9 .* randn(rng, n)
    x = Union{Missing,Float64}[v for v in xfull]
    x[5:7:end] .= missing
    intercept = ones(n, 1)
    function make_model(scale)
        Xmu = hcat(ones(n), scale .* z)
        return DRModels.prepared_joint_model(y, x, Xmu, intercept, intercept;
                                             predictor = predictor)
    end
    return make_model(1.0), make_model(1000.0)
end

@testset "Prepared joint unit-free convergence (#1050)" begin
    rng = Xoshiro(1050)
    for predictor in (:gaussian, :bernoulli)
        @testset "$predictor predictor" begin
            model, scaled_model = joint_fixture(rng, predictor)
            fit = DRModels.fit_prepared_joint(model)
            @test fit.fit.converged === true
            @test fit.metadata.optimizer_status === :converged
            @test fit.metadata.covariance_status === :observed_information_inverse

            # Rescale the continuous mean predictor, not the binary observations.
            scaled_fit = DRModels.fit_prepared_joint(scaled_model)
            @test scaled_fit.fit.converged === true
            @test scaled_fit.metadata.optimizer_status === :converged
            @test scaled_fit.metadata.covariance_status === :observed_information_inverse

            # A deliberately loose Optim tolerance accepts the initial point.
            # The independent stationarity check must still reject it.
            initial = zeros(length(DRModels.prepared_joint_initial(model)))
            nll = theta -> DRModels.prepared_joint_nll(model, theta)
            H = ForwardDiff.hessian(nll, initial)
            g = ForwardDiff.gradient(nll, initial)
            @test isfinite(nll(initial))
            @test maximum(abs, g) > 1.0
            @test !DRModels._unitfree_converged(H, g)
            stopped = DRModels.fit_prepared_joint(model; initial = initial, g_tol = 1e10)
            @test stopped.fit.converged === false
            @test stopped.metadata.optimizer_status === :not_converged

            # The shared AD pass must supply both derivatives at the same point.
            shared_H, shared_g = DRModels._joint_derivatives(nll, initial)
            @test shared_H ≈ H
            @test shared_g ≈ g
        end
    end

    @testset "Unavailable observed information" begin
        unavailable = theta -> throw(DomainError(theta, "unavailable derivatives"))
        theta = zeros(3)
        H, g = DRModels._joint_derivatives(unavailable, theta)
        @test !DRModels._unitfree_converged(H, g)
        covariance, status = DRModels._joint_hessian_covariance(unavailable, theta)
        @test status === :hessian_unavailable
        @test size(covariance) == (3, 3)
        @test all(isnan, covariance)
    end
end

end # module TestJointMissingPredictorUnitfreeConverged1050
