# #1705: a Ctrl-C (InterruptException) must reach the caller. The polish stage of the
# ordinary Laplace loop is tested in test_ordinary_laplace_polish_interrupt.jl; these are
# other `catch` blocks in src that wrapped an optimiser, an objective evaluation, a
# bootstrap refit or a formula probe and kept going after an interrupt.
using DRModels
using Test, Random

@testset "#1705 an interrupt is not swallowed" begin
    @testset "bootstrap refit" begin
        rng = MersenneTwister(1705)
        x = randn(rng, 40)
        y = 0.3 .+ 0.5 .* x .+ 0.4 .* randn(rng, 40)
        data = (; y, x)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = data)
        refit = _ -> throw(InterruptException())
        @test_throws InterruptException DRModels._bootstrap_result(
            fit, fit.formula, data, 3, 0.95, MersenneTwister(1), false, refit)
        # An ordinary refit error is still recorded per replicate and reported at the end.
        @test_throws "all 3 bootstrap replicates failed" DRModels._bootstrap_result(
            fit, fit.formula, data, 3, 0.95, MersenneTwister(1), false, _ -> error("refit failed"))
    end

    @testset "q4 stage diagnostic" begin
        rows = NamedTuple[]
        first_bad = Ref{Any}(nothing)
        @test_throws InterruptException DRModels._q4_diag_exception!(
            rows, first_bad, :inner_mode, InterruptException())
        @test isempty(rows)
        @test DRModels._q4_diag_exception!(rows, first_bad, :inner_mode, ErrorException("x")) === false
        @test length(rows) == 1
    end

    @testset "MAP prior Hessian and objective probes" begin
        # ForwardDiff fails first (an ordinary error), then call `k` is interrupted:
        # 1 is the centre, 2 and 3 the diagonal steps, 4 the cross steps.
        for k in 1:4
            calls = Ref(0)
            function data_nll(x)
                eltype(x) === Float64 || error("not dual-number safe")
                (calls[] += 1) == k && throw(InterruptException())
                return sum(abs2, x)
            end
            @test_throws InterruptException DRModels._prior_data_hessian(data_nll, [0.1, 0.2])
        end
        @test_throws InterruptException DRModels._prior_data_hessian(
            _ -> throw(InterruptException()), [0.1, 0.2])
        @test DRModels._prior_data_hessian(_ -> error("x"), [0.1, 0.2]) === nothing
    end

    @testset "objective value and the gradient note of show" begin
        x = collect(range(-1, 1; length = 30))
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian();
                  data = (; y = 0.5 .* x .+ sin.(7 .* x), x))
        with_nll(nll) = DRModels.DrmFit(
            (name === :nll ? nll : getfield(fit, name) for name in fieldnames(typeof(fit)))...)
        stop = with_nll(_ -> throw(InterruptException()))
        @test_throws InterruptException DRModels._map_objective_nll(stop)
        @test_throws InterruptException DRModels._final_gradient_note(IOBuffer(), stop)
        @test isnan(DRModels._map_objective_nll(with_nll(_ -> error("x"))))
    end

    # The remaining sites sit inside fitters that take no injectable kernel, so they are
    # pinned at source level. A bare `catch` (no named exception, on its own line or in a
    # one-line `try`) is allowed only where listed here.
    @testset "no unlisted bare catch in src" begin
        allowed = Dict(
            # The block ends in a throw, so the call stops and nothing carries on.
            "temporal.jl" => 2,             # missing column; unreadable random-effect bar
            "gaussian_bivariate.jl" => 1,   # unusable `coords`
            "inference.jl" => 1,            # rethrows the earlier gradient error
            # Formula, column or term-label probes with no fit or refit inside. Their files
            # are being changed by open PR 1855, so they are left for a later change.
            "gaussian_core.jl" => 2,
            "lognormal.jl" => 1,
            "tweedie.jl" => 1,
            "bridge.jl" => 10,              # 5 such probes and 5 that end in a throw
        )
        src = joinpath(dirname(@__DIR__), "src")
        found = Dict{String,Int}()
        for (dir, _, files) in walkdir(src), file in files
            endswith(file, ".jl") || continue
            path = joinpath(dir, file)
            n = count(line -> !startswith(lstrip(line), "#") &&
                              occursin(r"\bcatch\b\s*(;|#|$|end\b)", line), eachline(path))
            n > 0 && (found[relpath(path, src)] = n)
        end
        @test found == allowed
    end
end
