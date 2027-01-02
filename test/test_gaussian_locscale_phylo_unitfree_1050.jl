module TestGaussianLocscalePhyloUnitfree1050

using Test
using Random
using DRModels

@testset "Gaussian locscale phylo guarded unit-free convergence (#1050)" begin
    rng = Xoshiro(1050)

    @testset "Ordinary quadratic preserves the return contract" begin
        target = randn(rng, 3)
        initial = target .+ randn(rng, 3)
        obj(x) = 0.5 * sum(abs2, x .- target)
        grad!(g, x) = (g .= x .- target; nothing)

        result = DRModels._glsp_optimise(obj, grad!, copy(initial))
        @test result isa Tuple{Vector{Float64}, Bool}
        θ, converged = result
        @test converged
        @test θ ≈ target atol = 1e-8
        @test obj(θ) < 1e-14
    end

    @testset "Stationarity is invariant to parameter units" begin
        # The Newton displacement in SE units is abs(δ), independent of s.
        for s in (1e-4, 1.0, 1e3)
            for (δ, expected) in ((5e-4, true), (2e-3, false))
                obj = x -> 0.5 * (s * x[1])^2
                grad! = (g, x) -> (g[1] = s^2 * x[1]; nothing)
                x0 = [δ / s]
                θ, converged = DRModels._glsp_optimise(
                    obj, grad!, copy(x0); g_tol = 10.0)
                @test θ == x0
                @test converged === expected
                @test converged == DRModels._unitfree_converged(
                    reshape([s^2], 1, 1), [s^2 * θ[1]])
            end
        end
    end

    @testset "Full curvature rejects a saddle and a correlated nonstationary point" begin
        saddle(x) = x[1] * x[2]
        saddle_grad!(g, x) = (g[1] = x[2]; g[2] = x[1]; g)
        θ, converged = DRModels._glsp_optimise(saddle, saddle_grad!, zeros(2))
        @test θ == zeros(2)
        @test !converged

        H = [1.0 -0.99; -0.99 1.0]
        obj(x) = 0.5 * sum(x .* (H * x))
        grad!(g, x) = (g .= H * x; g)
        x0 = [0.01, 0.01]
        @test maximum(abs, H * x0) < 1e-3
        @test !DRModels._unitfree_converged(H, H * x0)
        θ, converged = DRModels._glsp_optimise(obj, grad!, copy(x0); g_tol = 1e-3)
        @test θ == x0
        @test !converged
    end

    @testset "Iteration cap overrides otherwise acceptable stationarity" begin
        H = [1.0 0.0; 0.0 2.0]
        obj(x) = 0.5 * sum(x .* (H * x))
        grad!(g, x) = (g .= H * x; g)
        x0 = [1e-4, 1e-4]
        θ, converged = DRModels._glsp_optimise(
            obj, grad!, copy(x0); g_tol = 1e-12, iterations = 1)
        @test DRModels._unitfree_converged(H, H * θ)
        @test maximum(abs, H * θ) > 1e-12
        @test !converged

        # Convergence on the final permitted iteration is not itself a cap.
        exact_obj(x) = 0.5 * sum(abs2, x)
        exact_grad!(g, x) = (g .= x; g)
        θlast, last_ok = DRModels._glsp_optimise(
            exact_obj, exact_grad!, [1.0]; g_tol = 1e-10, iterations = 1)
        @test θlast ≈ [0.0] atol = 1e-10
        @test last_ok
    end

    @testset "Flat barriers and non-finite objectives cannot converge" begin
        zero_grad!(g, x) = fill!(g, 0.0)
        for value in (1e17, 1e18, Inf, -Inf, NaN)
            obj = x -> value
            result = DRModels._glsp_optimise(obj, zero_grad!, [0.0]; iterations = 5)
            @test result isa Tuple{Vector{Float64}, Bool}
            @test !last(result)
        end

        # Use positive curvature to isolate the objective cutoff from
        # the stationarity helper's treatment of singular Hessians.
        quadratic_grad!(g, x) = (g .= x; g)
        for value in (prevfloat(1e17), -1e18)
            obj = x -> value + 0.5 * sum(abs2, x)
            θ, converged = DRModels._glsp_optimise(obj, quadratic_grad!, [0.0])
            @test θ == [0.0]
            @test converged
        end
    end

    @testset "Invalid curvature probes fail closed even with finite scores" begin
        # The minimizer is valid and stationary. A failed probe returns a
        # finite sentinel score, which alone would imply positive curvature.
        for value in (1e17, 1e18, Inf, -Inf, NaN), side in (-1, 1)
            obj = x -> side * x[1] > 0 ? value : 0.5 * x[1]^2
            grad! = (g, x) -> begin
                g[1] = side * x[1] > 0 ? 0.0 : x[1]
                return g
            end
            result = DRModels._glsp_optimise(obj, grad!, [0.0])
            @test result isa Tuple{Vector{Float64}, Bool}
            θ, converged = result
            @test θ == [0.0]
            @test !converged
        end
    end

    @testset "Unavailable curvature fails closed without changing the estimate" begin
        obj(x) = 0.5 * sum(abs2, x)
        function nonfinite_probe!(g, x)
            g[1] = iszero(x[1]) ? 0.0 : NaN
            return g
        end
        function throwing_probe!(g, x)
            iszero(x[1]) || throw(DomainError(x[1], "invalid score probe"))
            return fill!(g, 0.0)
        end
        function overflowing_curvature!(g, x)
            g[1] = iszero(x[1]) ? 0.0 : copysign(floatmax(Float64), x[1])
            return g
        end
        for grad! in (nonfinite_probe!, throwing_probe!, overflowing_curvature!)
            θ, converged = DRModels._glsp_optimise(obj, grad!, [0.0])
            @test θ == [0.0]
            @test !converged
        end

        function interrupted_probe!(g, x)
            iszero(x[1]) || throw(InterruptException())
            return fill!(g, 0.0)
        end
        @test_throws InterruptException DRModels._glsp_optimise(
            obj, interrupted_probe!, [0.0])
    end
end

end
