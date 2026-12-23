# #1705: a Ctrl-C (InterruptException) must reach the caller. The polish stage of the
# ordinary Laplace loop is tested in test_ordinary_laplace_polish_interrupt.jl; these are
# the other `catch` blocks in src that wrapped an optimiser, an objective evaluation, a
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

    # The remaining sites sit inside fitters that take no injectable kernel, so they are
    # pinned at source level: in these files no `catch` is left without a named exception.
    @testset "no bare catch left in the swept files" begin
        src = joinpath(dirname(@__DIR__), "src")
        for file in ("sparse_laplace_glmm.jl", "cumulative.jl", "heritability.jl",
                     "location_only.jl", "gaussian_structured.jl", "convergence_status.jl",
                     "ordinary_laplace.jl", "binomial.jl", "fixed_priors.jl", "comparison.jl",
                     "finite_inputs.jl", "sparse_phy.jl", "missing_data.jl", "control.jl")
            bare = [i for (i, line) in enumerate(eachline(joinpath(src, file)))
                    if occursin(r"^\s*catch\s*$", line)]
            @test isempty(bare)
        end
    end
end
