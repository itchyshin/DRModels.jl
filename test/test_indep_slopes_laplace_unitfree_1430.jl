module TestIndepSlopesLaplaceUnitfree1430

using Test
using Random
using DRModels

const O = DRModels.Optim
const FD = DRModels.ForwardDiff

# Stop at the supplied point so Optim's own convergence flag can deliberately
# disagree with the stationarity test at that point.
function loose_result(f, x)
    opts = O.Options(g_tol = 1e12, iterations = 20)
    return O.optimize(f, copy(x), O.BFGS(), opts; autodiff = :forward)
end

@testset "#1430 independent Laplace restart recovery" begin
    rng = Random.Xoshiro(1430)
    quadratic(x) = 0.5 * x[1]^2
    for initial_value in (NaN, Inf, -Inf)
        # Use genuine Optim results at prescribed points, independently of the
        # fresh objective values used by the production diagnostics.
        a = 1.0 + rand(rng)
        points = ([-1.0], [a], [2a], [-1.0], [0.0])
        initial = loose_result(quadratic, [-2.0])
        nll(x) = x[1] == -2.0 ? initial_value : x[1] == -1.0 ? Inf : quadratic(x)
        last_b = [rand(rng)]
        initial_b = copy(last_b)
        attempts = Int[]
        result = DRModels._indep_laplace_restarts(nll, initial, last_b) do incumbent, k
            push!(attempts, k)
            # The first failure preserves the initial mode. Once the finite
            # candidate is accepted, neither a worse nor an invalid trial wins.
            @test O.minimizer(incumbent) == (k <= 2 ? [-2.0] : [a])
            @test last_b == (k <= 2 ? initial_b : [2.0])
            last_b .= k
            return loose_result(quadratic, points[k])
        end
        res, value, H, converged = result
        @test attempts == collect(1:5)
        @test O.minimizer(res) == [0.0]
        @test value == 0.0
        @test H == ones(1, 1)
        @test converged
        @test last_b == [5.0]
    end

    @testset "exhausted invalid restarts preserve a finite incumbent" begin
        a = 1.0 + rand(rng)
        initial = loose_result(quadratic, [a])
        nll(x) = x[1] < 0 ? NaN : quadratic(x)
        last_b = [rand(rng)]
        initial_b = copy(last_b)
        attempts = Int[]
        result = DRModels._indep_laplace_restarts(nll, initial, last_b) do incumbent, k
            push!(attempts, k)
            @test incumbent === initial
            @test last_b == initial_b
            last_b .= -k
            return loose_result(quadratic, [-1.0])
        end
        res, value, H, converged = result
        @test attempts == collect(1:8)
        @test res === initial
        @test value == quadratic([a])
        @test H == ones(1, 1)
        @test !converged
        @test last_b == initial_b
    end
end

@testset "#1430 independent Laplace outer stationarity" begin
    @testset "unit-free verdict rather than Optim's stopping flag" begin
        for scale in (1.0, 1e6)
            near(x) = 0.5 * (scale * x[1] - 2e-4)^2
            res = loose_result(near, [0.0])
            @test O.converged(res)
            @test O.minimizer(res) == [0.0]
            value, H, ok = DRModels._indep_laplace_diagnostics(near, res)
            @test value ≈ near([0.0])
            @test H ≈ reshape([scale^2], 1, 1)
            @test ok
            @test ok == DRModels._unitfree_converged(H, FD.gradient(near, O.minimizer(res)))

            far(x) = 0.5 * (scale * x[1] - 0.1)^2
            resfar = loose_result(far, [0.0])
            @test O.converged(resfar)
            @test !DRModels._optim_capped(resfar)
            valuefar, Hfar, okfar = DRModels._indep_laplace_diagnostics(far, resfar)
            @test valuefar ≈ far([0.0])
            @test all(isfinite, Hfar)
            @test !okfar
        end
    end

    @testset "iteration cap overrides a small Newton step" begin
        f(x) = 0.5 * (x[1]^2 + 4 * x[2]^2)
        opts = O.Options(iterations = 1, g_tol = 0.0, f_reltol = NaN,
                         x_abstol = NaN, x_reltol = NaN)
        res = O.optimize(f, [1e-4, 1e-4], O.BFGS(), opts; autodiff = :forward)
        @test DRModels._optim_capped(res)
        value, H, ok = DRModels._indep_laplace_diagnostics(f, res)
        x = O.minimizer(res)
        @test value ≈ f(x)
        @test all(isfinite, H)
        @test DRModels._unitfree_converged(H, FD.gradient(f, x))
        @test !ok
    end

    @testset "fresh objective, barriers, invalid derivatives and saddles" begin
        quadratic(x) = sum(abs2, x)
        res = loose_result(quadratic, [0.0])
        @test O.converged(res)
        @test O.minimum(res) == 0.0

        # The diagnostics must evaluate the supplied objective, not the cached
        # Optim minimum. A flat failure sentinel has zero gradient and Hessian.
        for bad in (1e17, 1e18, Inf, -Inf, NaN)
            barrier(x) = oftype(x[1], bad)
            value, H, ok = DRModels._indep_laplace_diagnostics(barrier, res)
            @test isequal(value, bad)
            @test size(H) == (1, 1)
            @test !ok
        end

        saddle(x) = -x[1]^2
        value, H, ok = DRModels._indep_laplace_diagnostics(saddle, res)
        @test iszero(value)
        @test H[1, 1] < 0
        @test !ok

        badderiv(x) = x[1] * sqrt(x[1])
        @test isfinite(badderiv([0.0]))
        @test !all(isfinite, FD.gradient(badderiv, [0.0]))
        @test !last(DRModels._indep_laplace_diagnostics(badderiv, res))

        badres = loose_result(quadratic, [0.0])
        O.minimizer(badres)[1] = NaN
        @test !last(DRModels._indep_laplace_diagnostics(quadratic, badres))
    end
end

# Balanced groups with substantial intercept and slope variation keep both
# variance components away from the lower wall. Counts remain strictly positive.
function poisson_fixture()
    rng = Xoshiro(1430)
    G = 8
    group = repeat(collect(1:G); inner = 8)
    x = repeat([-1.0, 1.0], 4 * G)
    a = repeat([-0.5, -0.5, 0.5, 0.5], 2)
    b = repeat([-0.4, 0.4, -0.4, 0.4], 2)
    y = [round(Int, exp(2.0 + a[j] + (0.15 + b[j]) * z)) + rand(rng, -1:1)
         for (j, z) in zip(group, x)]
    return (; y, x, group, G)
end

function fit_poisson(d; scale = 1.0, g_tol = 1e-8, start = nothing)
    n = length(d.y)
    x = scale .* d.x
    X = hcat(ones(n), x)
    comps = [(ones(n), d.group, d.G, "g"), (x, d.group, d.G, "g:x")]
    return DRModels._fit_indep_re_laplace(
        DRModels.Poisson(), Val(:poisson), d.y, X, nothing, nothing,
        comps, ["(Intercept)", "x"], String[], String[], g_tol; start = start)
end

@testset "#1430 independent Poisson Laplace integration" begin
    d = poisson_fixture()

    @testset "regular fit, inner mode, covariance and predictor units" begin
        fit = fit_poisson(d)
        @test fit.converged
        @test length(fit.theta) == 4
        @test all(isfinite, fit.theta)
        @test fit.marginal == :Laplace
        @test fit.nll(fit.theta) ≈ fit.nll.cold(fit.theta) atol = 1e-7

        H = FD.hessian(fit.nll, fit.theta)
        g = FD.gradient(fit.nll, fit.theta)
        @test DRModels._unitfree_converged(H, g)
        V = DRModels.vcov(fit)
        @test size(V) == (4, 4)
        @test all(isfinite, V)
        @test V ≈ inv(H) rtol = 1e-5 atol = 1e-8

        scale = 100.0
        scaled = fit_poisson(d; scale = scale)
        @test scaled.converged
        @test scaled.nll(scaled.theta) ≈ scaled.nll.cold(scaled.theta) atol = 1e-7
        @test scaled.nll(scaled.theta) ≈ fit.nll(fit.theta) atol = 1e-5
        back = copy(scaled.theta)
        back[2] *= scale
        back[4] += log(scale)
        @test back ≈ fit.theta rtol = 1e-4 atol = 1e-4
    end

    @testset "loose Optim tolerance cannot certify a nonstationary fit" begin
        start = [1.0, 0.0, log(0.3), log(0.3)]
        fit = fit_poisson(d; g_tol = 1e12, start = start)
        @test fit.theta == start
        @test isfinite(fit.nll(fit.theta))
        @test fit.nll(fit.theta) < 1e17
        @test !fit.converged
        @test !DRModels._unitfree_converged(FD.hessian(fit.nll, fit.theta),
                                             FD.gradient(fit.nll, fit.theta))
    end

    @testset "flat log-SD barrier cannot certify convergence" begin
        start = [2.0, 0.0, DRModels._INDEP_LOGSD_GUARD + 1.0, log(0.3)]
        fit = @test_logs (:warn, r"Hessian at the optimum is not finite") match_mode = :any fit_poisson(d; start = start)
        @test !fit.converged
        @test all(isnan, DRModels.vcov(fit))
    end

    @testset "no log-likelihood that the fit's objective does not repeat" begin
        r = Xoshiro(13); g = repeat(1:5, inner = 4); n = length(g); x = randn(r, n)
        b0 = 0.4 .* randn(r, 5); b1 = 0.3 .* randn(r, 5)
        η = 0.5 .+ 0.2 .* x .+ b0[g] .+ b1[g] .* x
        foreach(e -> rand(r, DRModels.Distributions.Poisson(exp(e))), η)   # keep the probe's stream
        y = η .+ 0.5 .* rand(r, DRModels.Distributions.TDist(4), n)
        fit = DRModels.drm(
            DRModels.bf(DRModels.@formula(y ~ x + (1 | g) + (0 + x | g)),
                        DRModels.@formula(sigma ~ 1)),
            DRModels.Student(); data = (; y, x, g = string.(g)))
        own = -fit.nll(fit.theta)
        @test isnan(DRModels.loglik(fit)) || isapprox(DRModels.loglik(fit), own; rtol = 1e-8)
    end

    @testset "barrier and non-finite Hessian covariance" begin
        rng = Xoshiro(1430)
        # Non-finite Hessians handed to the covariance step.
        k = 4
        for bad in (NaN, Inf, -Inf)
            H = Matrix{Float64}(I, k, k)
            H[1 + rand(rng, 0:k-1), 1] = bad
            err = try
                DRModels._vcov_from_hessian(H;
                    context = "Laplace Poisson (independent random intercepts/slopes)")
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("contains Inf or NaN entries", sprint(showerror, err))
        end
        # The barrier diagnostics still hand a non-finite Hessian to that step.
        res = loose_result(x -> sum(abs2, x), [0.0])
        _, H, ok = DRModels._indep_laplace_diagnostics(x -> oftype(x[1], 1e18), res)
        @test !ok
        @test !all(isfinite, H)
        @test_throws ArgumentError DRModels._vcov_from_hessian(H)
        # A finite Hessian still yields a finite covariance.
        @test all(isfinite, DRModels._vcov_from_hessian(Matrix{Float64}(I, k, k)))
    end
end

end