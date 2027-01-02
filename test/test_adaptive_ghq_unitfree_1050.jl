module TestAdaptiveGhqUnitfree1050

using Test
using Random
using DRModels

const O = DRModels.Optim
const FD = DRModels.ForwardDiff

function retry_status(f, res)
    return DRModels._corr_ranef_retry_status(f, res)
end

@testset "Adaptive GHQ guarded unit-free stationarity (#1050)" begin
    rng = Xoshiro(1050)

    @testset "Stationarity is invariant to parameter units" begin
        # A deliberately loose Optim tolerance leaves the candidate at zero.
        # For f(x) = (s*x + d)^2/2 the Newton displacement in SE units is |d|.
        for s in (1e-6, 1.0, 1e3), d in (5e-4, 2e-3)
            f = x -> (s * x[1] + d)^2 / 2
            res = O.optimize(f, [0.0], O.LBFGS(), O.Options(g_tol = 10.0); autodiff = :forward)
            @test O.minimizer(res) == [0.0]
            @test O.g_converged(res)
            @test !DRModels._optim_capped(res)
            value, stationary = retry_status(f, res)
            @test value == f(O.minimizer(res))
            @test stationary == (d <= 1e-3)
            H = FD.hessian(f, O.minimizer(res))
            g = FD.gradient(f, O.minimizer(res))
            @test stationary == DRModels._unitfree_converged(H, g)
        end
    end

    @testset "An iteration cap overrides a small SE displacement" begin
        f = x -> (x[1]^2 + 4 * x[2]^2) / 2
        res = O.optimize(f, [1e-4, 1e-4], O.LBFGS(),
            O.Options(iterations = 1, g_tol = 1e-14); autodiff = :forward)
        θ = O.minimizer(res)
        @test DRModels._optim_capped(res)
        @test DRModels._unitfree_converged(FD.hessian(f, θ), FD.gradient(f, θ))
        value, stationary = retry_status(f, res)
        @test value == f(θ)
        @test !stationary
    end

    @testset "Fresh objective and derivative guards" begin
        f = x -> x[1]^2 / 2
        res = O.optimize(f, [0.0], O.LBFGS(); autodiff = :forward)
        @test retry_status(f, res) == (0.0, true)

        # The result's cached objective is zero. The verdict must instead use
        # the supplied original objective evaluated at the returned point.
        shifted = x -> 7.0 + x[1]^2 / 2
        @test retry_status(shifted, res) == (7.0, true)
        for bad in (NaN, Inf, -Inf, 1e18, 1e20)
            barrier = x -> bad + zero(x[1])
            value, stationary = retry_status(barrier, res)
            @test value == Inf
            @test !stationary
        end

        # A finite value alone is insufficient: the first derivative of sqrt
        # is infinite at zero, and x^(3/2) has non-finite second derivative.
        bad_gradient = x -> sqrt(x[1])
        bad_hessian = x -> x[1]^1.5
        @test isfinite(bad_gradient([0.0]))
        @test !all(isfinite, FD.gradient(bad_gradient, [0.0]))
        @test !last(retry_status(bad_gradient, res))
        @test all(isfinite, FD.gradient(bad_hessian, [0.0]))
        @test !all(isfinite, FD.hessian(bad_hessian, [0.0]))
        @test !last(retry_status(bad_hessian, res))
        @test !last(retry_status(x -> -x[1]^2, res))

        # A non-finite parameter must be rejected even for a constant objective.
        O.minimizer(res)[1] = NaN
        @test retry_status(x -> zero(x[1]), res) == (Inf, false)
    end

    @testset "Default optimization retains the Optim result" begin
        target = randn(rng, 3)
        f = x -> sum(abs2, x .- target) / 2
        cache = zeros(2, 4)
        res = DRModels._optimize_corr_ranef(f, zeros(3), 1e-10, cache)
        @test O.minimizer(res) ≈ target atol = 1e-8
        @test O.converged(res)
        @test last(retry_status(f, res))
    end

    @testset "AssertionError fallback resets modes and uses the stationarity gate" begin
        for displacement in (5e-4, 0.25)
            cache = fill(3.0, 2, 3)
            first_call = Ref(true)
            reset_seen = Ref(false)
            hessian_seen = Ref(false)
            polish_seen = Ref(false)

            objective = function (x)
                if first_call[]
                    first_call[] = false
                    cache .= NaN
                    throw(AssertionError("simulated HagerZhang failure"))
                end
                if !reset_seen[]
                    reset_seen[] = all(iszero, cache)
                end
                # For this scalar objective the Hessian uses one nested-dual
                # evaluation. Any subsequent call is the attempted polish.
                if hessian_seen[]
                    polish_seen[] = true
                    cache .= NaN
                    throw(AssertionError("simulated polish failure"))
                end
                if x[1] isa FD.Dual && FD.value(x[1]) isa FD.Dual
                    hessian_seen[] = true
                end
                return (x[1] - displacement)^2 / 2
            end

            # Both retries satisfy Optim's loose absolute gradient criterion.
            # Only the smaller displacement should skip the default polish.
            res = DRModels._optimize_corr_ranef(objective, [0.0], 1.0, cache)
            @test reset_seen[]
            @test hessian_seen[]
            @test polish_seen[] == (displacement > 1e-3)
            @test O.minimizer(res) == [0.0]
            @test O.g_converged(res)
            @test all(iszero, cache)
        end
    end

    @testset "An end point the Hessian step cannot use gives way" begin
        # A synthetic objective, so that the verdict does not move with floating
        # point flags. The first call fails as HagerZhang does. The retry starts at
        # a loose optimum at 0; after the retry has been judged the objective moves
        # its minimum to 2, so the polish ends somewhere else. One of the two end
        # points is then given a non-finite Hessian.
        for (bad, lift, expected) in ((2.0, 0.0, 0.0), (0.0, 10.0, 2.0))
            first_call = Ref(true)
            judged = Ref(false)
            objective = function (x)
                if first_call[]
                    first_call[] = false
                    throw(AssertionError("simulated HagerZhang failure"))
                end
                nested = x[1] isa FD.Dual && FD.value(x[1]) isa FD.Dual
                value = judged[] ? (x[1] - 2)^2 / 2 + lift : (x[1] - 0.25)^2 / 2
                nested || return value
                judged[] = true
                return FD.value(FD.value(x[1])) == bad ? value * NaN : value
            end
            res = DRModels._optimize_corr_ranef(objective, [0.0], 1.0, zeros(2, 3))
            @test O.minimizer(res) == [expected]
        end
    end

    @testset "badly scaled Gamma slopes still return a fit" begin
        # Badly scaled slope data must still return a converged fit. The choice between
        # the two end points is covered by the synthetic objective above, because
        # which data sets reach it moves with floating point flags.
        r = Xoshiro(6024); G = 8 + 6024 % 3 * 4; m = 5; g = repeat(1:G, inner = m)
        n = length(g); x = randn(r, n); b0 = 0.4 .* randn(r, G); b1 = 0.2 .* randn(r, G)
        η = 0.3 .+ 0.2 .* x .+ b0[g] .+ b1[g] .* x
        y = [rand(r, DRModels.Distributions.Gamma(3, exp(e) / 3)) for e in η]
        fit = DRModels.drm(
            DRModels.bf(DRModels.@formula(y ~ x1 + (1 + x1 | g)), DRModels.@formula(sigma ~ 1)),
            DRModels.Gamma(); data = (; y, x1 = x .* 3e4, g = string.(g)))
        @test isfinite(fit.loglik)
        @test fit.converged
    end

    @testset "Unrelated exceptions propagate" begin
        broken = x -> throw(ArgumentError("not a line-search assertion"))
        @test_throws ArgumentError DRModels._optimize_corr_ranef(broken, [0.0], 1e-8, zeros(2, 1))
    end
end

end
