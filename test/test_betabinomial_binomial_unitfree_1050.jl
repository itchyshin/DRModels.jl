module TestBetaBinomialBinomialUnitfree1050

using Test, DRModels, LinearAlgebra

const D = DRModels
const O = DRModels.Optim
const FD = DRModels.ForwardDiff

# Count Hessian evaluations separately from Optim's first-order AD evaluations.
# This observes the restart decisions without changing the objective or Optim.
function counted_quadratic(scale, target, hessian_calls, gradient_calls = Ref(0))
    return function (θ)
        t = θ[1]
        if t isa FD.Dual
            if FD.value(t) isa FD.Dual
                hessian_calls[] += 1
            else
                gradient_calls[] += 1
            end
        end
        return (scale * t - target)^2 / 2
    end
end

@testset "Binomial and BetaBinomial unit-free convergence (#1050, #1220, #1430)" begin
    @testset "Retired absolute predicate is absent" begin
        for file in ("binomial.jl", "betabinomial.jl")
            source = read(joinpath(dirname(pathof(DRModels)), file), String)
            @test !occursin(r"\bdrm_optim_converged\s*\(", source)
        end
    end

    @testset "Fallback minimizes the same objective in different predictor units" begin
        for scale in (1.0, 1000.0)
            objective = θ -> (scale * θ[1] - 2.0)^2 / 2
            res = D._optimize_with_fallback(objective, [0.0], 1e-8; retry = true)
            θ = O.minimizer(res)
            @test all(isfinite, θ)
            @test scale * θ[1] ≈ 2.0 atol = 1e-6
            @test objective(θ) < 1e-12
            @test D._binomial_restart_stationary(objective, res)
        end
    end

    @testset "Stationarity uses SE units rather than the absolute gradient" begin
        # A loose optimizer tolerance holds the minimizer at zero, so both
        # parameterizations are evaluated at exactly the same physical point.
        for scale in (1.0, 1000.0)
            for (target, expected) in ((5e-4, true), (5e-3, false))
                objective = θ -> (scale * θ[1] - target)^2 / 2
                res = D._optimize_with_fallback(objective, [0.0], 10.0)
                @test O.minimizer(res) == [0.0]
                @test O.g_converged(res)
                @test D._binomial_restart_stationary(objective, res) == expected
            end
        end
    end

    @testset "Retry is opt-in and checks both BackTracking candidates" begin
        # At zero, |g| = 1e-10 satisfies Optim's default absolute criterion,
        # but the Newton displacement is one SE. Neither restart can move
        # with that absolute tolerance, so both must be attempted.
        calls = Ref(0)
        gradients = Ref(0)
        objective = counted_quadratic(1e-10, 1.0, calls, gradients)
        first = D._optimize_with_fallback(objective, [0.0], 1e-8; retry = false)
        @test O.g_converged(first)
        @test O.minimizer(first) == [0.0]
        @test calls[] == 0
        initial_gradients = gradients[]
        @test initial_gradients > 0
        gradients[] = 0
        retried = D._optimize_with_fallback(objective, [0.0], 1e-8; retry = true)
        @test calls[] == 3
        # Each stationarity check evaluates one gradient independently of
        # Optim. Both BackTracking runs must also evaluate their initial gradient.
        @test gradients[] >= initial_gradients + calls[] + 2
        @test objective(O.minimizer(retried)) <= objective(O.minimizer(first))
        @test !D._binomial_restart_stationary(objective, retried)

        # A stationary initial result must not trigger either restart.
        calls[] = 0
        stationary = counted_quadratic(1e-10, 5e-4, calls)
        accepted = D._optimize_with_fallback(stationary, [0.0], 1e-8; retry = true)
        @test calls[] == 1
        @test D._binomial_restart_stationary(stationary, accepted)
    end

    @testset "Invalid objectives, derivatives, caps and interrupts" begin
        objective = θ -> sum(abs2, θ) / 2
        res = D._optimize_with_fallback(objective, [0.0], 1e-8)
        @test D._binomial_restart_stationary(objective, res)
        @test !D._binomial_restart_stationary(θ -> oftype(θ[1], Inf), res)
        @test !D._binomial_restart_stationary(θ -> oftype(θ[1], NaN), res)
        @test !D._binomial_restart_stationary(θ -> sqrt(θ[1]), res)
        @test !D._binomial_restart_stationary(θ -> -θ[1]^2, res)
        @test !D._binomial_restart_stationary(θ -> throw(DomainError(θ[1])), res)
        @test_throws InterruptException D._binomial_restart_stationary(
            θ -> throw(InterruptException()), res)
        bad_hessian = θ -> begin
            t = θ[1]
            if t isa FD.Dual && FD.value(t) isa FD.Dual
                return t * oftype(t, NaN)
            end
            return t^2
        end
        @test !D._binomial_restart_stationary(bad_hessian, res)

        # One L-BFGS step cannot solve this anisotropic quadratic from [1, 1].
        anisotropic = θ -> (θ[1]^2 + 100.0 * θ[2]^2) / 2
        opts = O.Options(iterations = 1, g_tol = 1e-14)
        capped = D._optimize_with_fallback(anisotropic, ones(2), 1e-14; opts = opts)
        @test D._optim_capped(capped)
        @test !D._binomial_restart_stationary(θ -> zero(eltype(θ)), capped)
    end

    @testset "Separated BetaBinomial retains degenerate geometry with either SE setting" begin
        x = collect(range(-2.0, 2.0; length = 40))
        s = 10.0 .* (x .> 0)
        fl = 10.0 .- s
        form = bf(@formula(cbind(s, fl) ~ x), @formula(sigma ~ 1))
        for se in (true, false)
            fit = @test_logs (:warn, r"BetaBinomial fixed-effect fit shows") match_mode = :any drm(
                form, BetaBinomial(); data = (; s, fl, x), se = se)
            @test fit.geometry === :betabinomial_separation
            @test convergence_status(fit) === :degenerate
            @test !is_converged(fit)
            @test !check_drm(fit).ok
        end
    end

    @testset "Predictor rescaling preserves fixed-effect fit status" begin
        x = collect(range(-1.0, 1.0; length = 60))
        # Interior counts with genuine extra-binomial spread keep the
        # dispersion estimate away from the binomial limit.
        p = 1.0 ./ (1.0 .+ exp.(-(0.2 .+ 0.8 .* x .+ 0.9 .* sin.(7 .* (1:60)))))
        s = round.(Int, 20 .* p)
        fl = 20 .- s
        data = (; s, fl, x)
        scaled = merge(data, (; x = 1000.0 .* data.x))
        binform = bf(@formula(cbind(s, fl) ~ x))
        betaform = bf(@formula(cbind(s, fl) ~ x), @formula(sigma ~ 1))
        for (fam, form) in ((Binomial(), binform), (BetaBinomial(), betaform))
            original = drm(form, fam; data = data)
            rescaled = drm(form, fam; data = scaled)
            @test original.geometry === :ok
            @test rescaled.geometry === :ok
            @test is_converged(original)
            @test convergence_status(original) === :converged
            @test is_converged(rescaled) == is_converged(original)
            @test convergence_status(rescaled) === convergence_status(original)
            @test loglik(rescaled) ≈ loglik(original) atol = 1e-6
            β = coef(original, :mu)
            βscaled = coef(rescaled, :mu)
            @test βscaled[1] ≈ β[1] atol = 1e-5
            @test 1000.0 * βscaled[2] ≈ β[2] atol = 1e-5
        end
    end
end

end # module TestBetaBinomialBinomialUnitfree1050
