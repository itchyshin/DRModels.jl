module TestJointMissingFiniteUnitfree1050

using Test
using Random
using DRModels

const D = DRModels
const FD = DRModels.ForwardDiff
const Opt = DRModels.Optim

# Balanced observed states and symmetric, unit-RMS residuals give a known
# stationary point at zero. The two missing-state rows exercise the mixture
# likelihood, and the final two rows contribute only predictor information.
function finite_fixture(predictor::Symbol; scale = 1.0, singular = false)
    rng = Xoshiro(1050)
    r = randn(rng, 6)
    r ./= sqrt(sum(abs2, r) / length(r))
    residuals = vcat(r, -r)
    m = length(residuals)
    y = Union{Missing,Float64}[residuals; residuals; 1.0; -1.0; missing; missing]
    x = Union{Missing,Int}[fill(1, m); fill(2, m); missing; missing; 1; 2]
    n = length(y)
    X = ones(n, 2, 2)
    X[:, 1, 2] .= -scale
    X[:, 2, 2] .= scale
    singular && (X[:, :, 2] .= 0.0)
    z = vcat(ones(length(r)), -ones(length(r)))
    Xp = predictor === :ordinal ? reshape(vcat(z, z, zeros(4)), n, 1) : ones(n, 1)
    return D.prepared_joint_model(y, x, X, ones(n, 1), Xp;
                                  predictor = predictor, levels = [1, 2])
end

@testset "#1050 finite-state joint unit-free convergence" begin
    @testset "Stationarity and predictor units: $predictor" for predictor in (:ordinal, :categorical)
        for scale in (1.0, 1000.0)
            model = finite_fixture(predictor; scale = scale)
            nll = t -> D.prepared_joint_nll(model, t)
            theta = zeros(D._finite_joint_ntheta(model))
            theta[2] = 1e-5 / scale
            H = FD.hessian(nll, theta)
            g = FD.gradient(nll, theta)
            @test maximum(abs, g) > 1e-8
            @test D._unitfree_converged(H, g)

            # A deliberately loose Optim tolerance makes the supplied point
            # the returned minimizer. The statistical test must judge it itself.
            fit = D.fit_prepared_joint(model; initial = theta, g_tol = 1e4)
            summary = D.joint_missing_summary(fit)
            @test fit isa D.PreparedFiniteJointFit
            @test fit.fit.converged
            @test summary.optimizer_status === :converged
            @test summary.covariance_status === :observed_information_inverse
            @test summary.uncertainty_status === :not_computed
            @test summary.predictor_only_rows == 2
            @test all(isfinite, summary.conditional_probabilities)
            @test vec(sum(summary.conditional_probabilities; dims = 2)) ≈ ones(length(model.y))
            table = D.imputed(fit; rows = :missing)
            @test length(table.estimate) == 2
            if predictor === :ordinal
                @test all(==("ok"), table.uncertainty_status)
                @test all(v -> !ismissing(v) && isfinite(v), table.std_error)
            else
                @test all(==("route_conditional_se_unavailable"), table.uncertainty_status)
                @test all(ismissing, table.std_error)
            end

            # Optim's gradient criterion alone would accept this point too.
            # Its Newton displacement is appreciable in standard-error units.
            far = copy(theta)
            far[2] = 0.02 / scale
            Hfar = FD.hessian(nll, far)
            gfar = FD.gradient(nll, far)
            @test maximum(abs, gfar) < 1e4
            @test !D._unitfree_converged(Hfar, gfar)
            rejected = D.fit_prepared_joint(model; initial = far, g_tol = 1e4)
            rejected_summary = D.joint_missing_summary(rejected)
            @test !rejected.fit.converged
            @test rejected_summary.optimizer_status === :not_converged
            # Optimizer failure does not overwrite the covariance verdict.
            @test rejected_summary.covariance_status === :observed_information_inverse
        end
    end

    @testset "Raw Hessian reuse and covariance contract" begin
        for predictor in (:ordinal, :categorical), singular in (false, true)
            model = finite_fixture(predictor; singular = singular)
            theta = zeros(D._finite_joint_ntheta(model))
            nll = t -> D.prepared_joint_nll(model, t)
            reference_H = FD.hessian(nll, theta)
            reference_cov, reference_status = D._joint_hessian_covariance(nll, theta)
            info = D._FiniteJointInformation(nll, nothing)
            @test info.H === nothing
            covariance, status = D._joint_hessian_covariance(info, theta)
            @test info.H !== nothing
            @test info.H ≈ reference_H
            @test status === reference_status
            @test isequal(covariance, reference_cov)
            @test D._unitfree_converged(reference_H, FD.gradient(nll, theta))

            fit = D.fit_prepared_joint(model; initial = theta, g_tol = 1e-6)
            summary = D.joint_missing_summary(fit)
            @test fit.fit.converged
            @test summary.optimizer_status === :converged
            @test summary.covariance_status === reference_status
            if singular
                @test reference_status !== :observed_information_inverse
                @test all(ismissing, D.imputed(fit).std_error)
            else
                @test reference_status === :observed_information_inverse
            end
        end
    end

    @testset "Capped, invalid and barrier points cannot pass stationarity" begin
        bowl = t -> t[1]^2 + 9.0 * t[2]^2
        theta = zeros(2)
        H = FD.hessian(bowl, theta)
        stationary = Opt.optimize(bowl, theta, Opt.LBFGS(),
                                  Opt.Options(g_tol = 1e-10); autodiff = :forward)
        capped = Opt.optimize(bowl, ones(2), Opt.LBFGS(),
                              Opt.Options(iterations = 1, g_tol = 1e-14); autodiff = :forward)
        @test !D._optim_capped(stationary)
        @test D._optim_capped(capped)
        @test D._finite_joint_converged(stationary, bowl, theta, 0.0, H)
        # Supply a stationary point deliberately to isolate the cap guard.
        @test !D._finite_joint_converged(capped, bowl, theta, 0.0, H)
        for value in (NaN, Inf, -Inf, 1e18, 2e18)
            @test !D._finite_joint_converged(stationary, bowl, theta, value, H)
        end
        for value in (NaN, Inf, -Inf)
            @test !D._finite_joint_converged(stationary, bowl, [value, 0.0], 0.0, H)
            invalid_H = copy(H)
            invalid_H[1, 1] = value
            @test !D._finite_joint_converged(stationary, bowl, theta, 0.0, invalid_H)
        end
        @test !D._finite_joint_converged(stationary, bowl, theta, 0.0, nothing)
        @test !D._finite_joint_converged(stationary, bowl, theta, 0.0, [-1.0 0.0; 0.0 1.0])
        bad_gradient = t -> sqrt(t[1]) + t[2]^2
        @test !D._finite_joint_converged(stationary, bad_gradient, theta, 0.0, H)
        failed_gradient = t -> throw(DomainError(t))
        @test !D._finite_joint_converged(stationary, failed_gradient, theta, 0.0, H)
        interrupted = t -> throw(InterruptException())
        @test_throws InterruptException D._finite_joint_converged(stationary, interrupted, theta, 0.0, H)
    end

    @testset "Barrier rejection through the prepared fit" begin
        # The first two observations have fixed mean and scale. Their large
        # constant contribution crosses the barrier without affecting the
        # gradient or observed information of the remaining observations.
        y = [2e9, -2e9, 1.0, -1.0, 1.0, -1.0]
        x = [1, 2, 1, 2, 1, 2]
        X = ones(6, 2, 1)
        X[1:2, :, :] .= 0.0
        Xsigma = reshape([0.0, 0.0, 1.0, 1.0, 1.0, 1.0], 6, 1)
        model = D.prepared_joint_model(y, x, X, Xsigma, ones(6, 1);
                                       predictor = :categorical, levels = [1, 2])
        theta = zeros(D._finite_joint_ntheta(model))
        nll = t -> D.prepared_joint_nll(model, t)
        @test isfinite(nll(theta))
        @test nll(theta) >= 1e18
        @test D._unitfree_converged(FD.hessian(nll, theta), FD.gradient(nll, theta))
        fit = D.fit_prepared_joint(model; initial = theta)
        @test !fit.fit.converged
        @test fit.metadata.optimizer_status === :not_converged
        @test fit.metadata.covariance_status === :observed_information_inverse
    end

    @testset "Existing input validation" begin
        model = finite_fixture(:categorical)
        theta = zeros(D._finite_joint_ntheta(model))
        @test_throws ArgumentError D.fit_prepared_joint(model; initial = theta[1:end-1])
        theta[1] = NaN
        @test_throws ArgumentError D.fit_prepared_joint(model; initial = theta)
        for tol in (0.0, -1.0, Inf, NaN)
            @test_throws ArgumentError D.fit_prepared_joint(model; g_tol = tol)
        end
    end
end

end
