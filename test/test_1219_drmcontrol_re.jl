# Issue #1219: DRMControl(maxit, start, multi_start) on random-effect routes (drmTMB parity).
using DRModels, Test, Random, Statistics
import Distributions

@testset "DRMControl multi_start on Gaussian (1 | g) location-scale" begin
    g = repeat(1:14, 6)
    n = length(g)
    rng = MersenneTwister(20261031)
    age = randn(rng, n)
    y = 1.0 .+ 0.3 .* age .+ 0.2 .* (age .^ 2) .+ 0.5 .* randn(rng, n) .+ randn(rng, 14)[g]
    d = (; y = Float64.(y), age = Float64.(age), Seed = string.(g))
    f = bf(@formula(y ~ age + age^2 + (1 | Seed)), @formula(sigma ~ age))
    base = drm(f, Gaussian(); data = d, control = DRMControl(se = false))
    ms = redirect_stderr(devnull) do
        drm(f, Gaussian(); data = d, control = DRMControl(multi_start = 5, maxit = 2000, se = false))
    end
    info = control_info(ms)
    @test length(info.start_logliks) == 5
    @test 1 <= info.kept_start <= 5
    @test loglikelihood(ms) >= loglikelihood(base) - 1e-6
    @test loglikelihood(ms) == maximum(filter(isfinite, info.start_logliks))
end

@testset "DRMControl maxit on Poisson (1 | g)" begin
    g = repeat(1:12, 8)
    n = length(g)
    rng = MersenneTwister(7)
    x = randn(rng, n)
    λ = exp.(0.2 .+ 0.25 .* x)
    y = Float64.([rand(rng, Distributions.Poisson(li)) for li in λ])
    d = (; y, x, g = string.(g))
    f = bf(@formula(y ~ 1 + x + (1 | g)))
    capped = redirect_stderr(devnull) do
        drm(f, DRModels.Poisson(); data = d, control = DRMControl(maxit = 3, se = false))
    end
    @test niterations(capped) <= 3
end

# Rosenbrock does not meet `g_tol` in one LBFGS step, so the recorded polish
# iteration count is the polish cap. Explicit `maxit` must cap that polish;
# a looser cap must not raise the route's polish budget (15).
@testset "ordinary Laplace polish honours explicit maxit" begin
    function fg(θ, b0, grad)
        x = θ[1]; y = θ[2]
        val = (1 - x)^2 + 100 * (y - x^2)^2
        grad || return (val, Float64[], true)
        g = [-2 * (1 - x) - 400 * x * (y - x^2), 200 * (y - x^2)]
        return (val, g, Float64[], true)
    end
    function polish_iterations(maxit)
        scope = DRModels._ControlScope(DRMControl(maxit = maxit, se = false), nothing, nothing,
                                       false, false, false, Float64[], 0, NamedTuple[], :none)
        Base.task_local_storage(:DRModels_drm_control_scope, scope) do
            DRModels._ordinary_laplace_optimize(fg, [-1.2, 1.0], 10, 0, 1e-8;
                                                se = false, context = "maxit polish")
        end
        return only(scope.optimizer_runs).iterations
    end
    @test polish_iterations(1) == 1
    @test polish_iterations(40) <= 15
end

# Start 1's fast step stops at 0. Its polish is baited to 6, which wins the
# polished objective, then the truth landscape makes 6 worse than 0. Start 2's
# fast step stops at 6. The post-polish check must compare the winner with
# start 1's fast result and restore 0; the last start's fast result would keep 6.
@testset "ordinary Laplace multistart compares the winning start's fast result" begin
    x0 = [8.0]
    jitter = 0.5
    x2 = (x0 .+ jitter .* max.(abs.(x0), 1.0) .* randn(Xoshiro(1), length(x0)))[1]
    phase = Ref(0)
    function fg(θ, b0, grad)
        x = θ[1]
        if x == x0[1]
            phase[] = 0
        elseif x == x2
            phase[] = 1
        end
        tag = phase[]
        if tag == 0
            val = x^2
            g = 2x
        elseif tag == 1
            val = (x - 6)^2 - 80
            g = 2 * (x - 6)
        else
            val = x^2
            g = 0.0
        end
        if !grad
            if tag == 0 && abs(x) < 0.2
                phase[] = 1
            elseif tag == 1 && abs(x - 6) < 0.2
                phase[] = 2
            end
        end
        return grad ? (val, [g], [0.0], true) : (val, [0.0], true)
    end
    scope = DRModels._ControlScope(
        DRMControl(maxit = 1, multi_start = 2, start = x0, seed = 1, jitter = jitter, se = false),
        nothing, nothing, false, false, false, Float64[], 0, NamedTuple[], :none)
    out = Base.task_local_storage(:DRModels_drm_control_scope, scope) do
        DRModels._ordinary_laplace_optimize(fg, x0, 10, 1, 1e-8;
                                            se = false, context = "multistart fast")
    end
    @test scope.kept == 1
    @test scope.start_nll[1] ≈ -80 atol = 1e-6
    @test only(out[1]) ≈ 0 atol = 1e-8
    @test out[2] ≈ 0 atol = 1e-6
end