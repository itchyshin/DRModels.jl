module TestStudentStructuredUnitfree1430

using Test
using Random
using DRModels
using LinearAlgebra: Diagonal

const Opt = DRModels.Optim
const FD = DRModels.ForwardDiff

function structured_optimize(f, θ0; se = true, iterations = 1000, g_tol = 1e-8)
    opts = Opt.Options(g_tol = g_tol, iterations = iterations,
                       f_reltol = NaN, x_abstol = NaN, x_reltol = NaN)
    return DRModels._student_structured_optimize(f, θ0, opts; se = se)
end

@testset "Student structured unit-free stationarity (#1430)" begin
    rng = Xoshiro(1430)

    @testset "Student observation likelihood and covariance" begin
        # Symmetric observations give an interior stationary location at zero.
        u = 0.8 .* rand(rng, 24)
        y = vcat(u, -u)
        function student_nll(θ)
            μ = θ[1]
            ησ = zero(μ)
            ην = log(6.0) + zero(μ)
            return sum(first(DRModels._indep_obs_terms(Val(:student), yi, μ, ησ, ην))
                       for yi in y)
        end
        res, value, converged, V = structured_optimize(student_nll, [0.0])
        θ = Opt.minimizer(res)
        H = FD.hessian(student_nll, θ)
        g = FD.gradient(student_nll, θ)
        @test converged
        @test converged == (!DRModels._optim_capped(res) &&
                            DRModels._unitfree_converged(H, g))
        @test θ[1] ≈ 0.0 atol = 1e-10
        @test value ≈ student_nll(θ) rtol = 1e-13
        @test size(V) == (1, 1)
        @test V[1, 1] ≈ inv(H[1, 1]) rtol = 1e-10

        res0, value0, converged0, V0 = structured_optimize(student_nll, [0.0]; se = false)
        @test converged0 == converged
        @test Opt.minimizer(res0) ≈ θ atol = 1e-10
        @test value0 ≈ value rtol = 1e-13
        @test V0 isa Matrix{Float64}
        @test size(V0) == size(V)
        @test all(isnan, V0)
    end

    @testset "Unit-free verdict overrides a loose Optim stopping rule" begin
        # The Newton displacement in SE units is exactly abs(δ), independent
        # of the parameter scaling. A loose g_tol deliberately stops Optim at θ0.
        for scale in (1e-9, 1.0, 1e6), (δ, expected) in ((5e-4, true), (2e-3, false))
            f = θ -> 0.5 * (scale * θ[1] - δ)^2
            for se in (false, true)
                res, value, converged, V = structured_optimize(f, [0.0];
                                                               se = se, g_tol = 1e6)
                θ = Opt.minimizer(res)
                @test Opt.converged(res)
                @test !DRModels._optim_capped(res)
                @test θ == [0.0]
                @test value == f(θ)
                @test DRModels._unitfree_converged(FD.hessian(f, θ), FD.gradient(f, θ)) == expected
                @test converged == expected
                @test size(V) == (1, 1)
                if se
                    @test V[1, 1] ≈ inv(scale^2) rtol = 1e-9
                else
                    @test all(isnan, V)
                end
            end
        end
    end

    @testset "A capped fit cannot pass on a small Newton displacement" begin
        f = θ -> 0.5 * sum(abs2, θ)
        θ0 = [2e-4, -3e-4]
        @test DRModels._unitfree_converged(FD.hessian(f, θ0), FD.gradient(f, θ0))
        for se in (false, true)
            res, value, converged, V = structured_optimize(f, θ0;
                                                           se = se, iterations = 0)
            @test DRModels._optim_capped(res)
            @test !converged
            @test value == f(Opt.minimizer(res))
            @test size(V) == (2, 2)
            if se
                @test V ≈ Diagonal(ones(2))
            else
                @test all(isnan, V)
            end
        end
    end

    @testset "Barrier and non-finite objective sentinels" begin
        for sentinel in (1e17, 1e18, -Inf, NaN), se in (false, true)
            # Use a typed constant just like the structured Laplace barrier.
            f = θ -> oftype(θ[1], sentinel)
            res, value, converged, V = structured_optimize(f, zeros(2); se = se)
            @test !converged
            @test isequal(value, sentinel)
            @test isequal(value, f(Opt.minimizer(res)))
            @test V isa Matrix{Float64}
            @test size(V) == (2, 2)
            @test all(isnan, V)
        end
    end

    @testset "Stationary saddle is not a minimum" begin
        f = θ -> 0.5 * (θ[1]^2 - θ[2]^2)
        res, value, converged, V = structured_optimize(f, zeros(2); se = false)
        @test Opt.converged(res)
        @test all(iszero, FD.gradient(f, Opt.minimizer(res)))
        @test !converged
        @test value == 0.0
        @test all(isnan, V)
    end

    @testset "Non-finite curvature rejects an otherwise stationary point" begin
        f = θ -> abs(θ[1])^1.5
        θ0 = [0.0]
        @test isfinite(f(θ0))
        @test all(isfinite, FD.gradient(f, θ0))
        @test !all(isfinite, FD.hessian(f, θ0))
        _, value, converged, V = structured_optimize(f, θ0; se = false)
        @test !converged
        @test value == 0.0
        @test all(isnan, V)
    end

    @testset "One accepted Hessian serves stationarity and covariance" begin
        center = randn(rng, 3)
        curvature = 1.0 .+ rand(rng, 3)
        hessian_calls = Ref(0)
        function counted_nll(θ)
            if θ[1] isa FD.Dual && FD.value(θ[1]) isa FD.Dual
                hessian_calls[] += 1
            end
            return 0.5 * sum(curvature .* abs2.(θ .- center))
        end
        for se in (false, true)
            hessian_calls[] = 0
            res, value, converged, V = structured_optimize(counted_nll, copy(center); se = se)
            @test converged
            @test Opt.minimizer(res) == center
            @test value == 0.0
            # Three parameters fit in a single ForwardDiff Hessian chunk.
            @test hessian_calls[] == 1
            @test V isa Matrix{Float64}
            @test size(V) == (3, 3)
            if se
                @test V ≈ Diagonal(1.0 ./ curvature) rtol = 1e-11
            else
                @test all(isnan, V)
            end
        end
    end

    @testset "the reported logLik is the fit's own objective at the estimates" begin
        # One response raised by 1e4: the inner objective has several modes.
        for (seed, slope) in ((11, false), (3, false), (10, true), (7, true), (2, true))
            r = Xoshiro(seed); ns = 8; g = repeat(1:ns, inner = 2); n = length(g)
            xy = [rand(r, 2) for _ in 1:ns]
            coords = Dict(string(i) => xy[i] for i in 1:ns)
            x1 = randn(r, n); b = 0.6 .* randn(r, ns)
            y = 0.5 .+ 0.3 .* x1 .+ b[g] .+ 0.5 .* randn(r, n)
            y[1] += 1e4
            μ = slope ? @formula(y ~ x1 + spatial(1 + x1 | g)) : @formula(y ~ x1 + spatial(1 | g))
            fit = drm(bf(μ, @formula(sigma ~ 1)), Student(); data = (; y, x1, g = string.(g)),
                      coords = coords)
            @test isfinite(loglik(fit))
            @test loglik(fit) ≈ -fit.nll(fit.theta) rtol = 1e-8
        end
    end
end

end # module TestStudentStructuredUnitfree1430
