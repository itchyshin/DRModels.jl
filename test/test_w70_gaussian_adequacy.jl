# Numerical reference runs in the normal suite. To exercise the drawn layers too:
# julia --project=<plot-env> -e 'using CairoMakie, AlgebraOfGraphics; include("test/test_w70_gaussian_adequacy.jl")'
module TestW70GaussianAdequacy

using DRModels
using Test
using LinearAlgebra: norm
import Distributions

function grouped_fit(policy)
    i = 1:48
    x = ((i .- 1) .% 6 .- 2.5) ./ 3
    group = (i .- 1) .÷ 6 .+ 1
    y = Union{Missing, Float64}[0.5 + 0.8*x[j] + sin(2*group[j]) + 0.3*cos(2*j) for j in i]
    y[7] = missing
    drm(bf(@formula(y ~ x + (1 | g))), Gaussian();
        data=(; x, y, g=string.(group)), missing=miss_control(response=policy))
end

function reference()
    path = joinpath(@__DIR__, "fixtures", "w70_gaussian_adequacy", "conditional.tsv")
    rows = [parse.(Float64, split(line, '\t')) for line in readlines(path)[2:end]]
    (; x=first.(rows), qq=getindex.(rows, 2), worm=last.(rows))
end

const draw = Base.get_extension(DRModels, :DRModelsMakieExt) !== nothing &&
             Base.find_package("CairoMakie") !== nothing
if draw
    import CairoMakie
    const conditional_panel = Base.get_extension(DRModels, :DRModelsGaussianAdequacyExt).conditional_panel
    include("makie/test_w70_gaussian_adequacy.jl")
else
    # Exercise the extension's calculations in CI without a graphics backend.
    include(joinpath(@__DIR__, "..", "ext", "DRModelsGaussianAdequacyExt", "panel.jl"))
end

@testset "Gaussian adequacy at the fitted group modes (#2088)" begin
    ref = reference()
    @test length(ref.x) == 47
    @test ref.x ≈ Distributions.quantile.(Distributions.Normal(), ((1:47) .- 0.5) ./ 47) atol=1e-12
    @test ref.qq - ref.x ≈ ref.worm atol=1e-12
    for policy in ("drop", "include")
        @testset "$policy" begin
            fit = grouped_fit(policy)
            @test nobs(fit) == 47
            plugin = residuals(fit; type=:quantile, quantile_reference=:plugin)
            @test plugin ≈ residuals(fit) ./ sigma(fit) atol=1e-10
            @test maximum(abs, sort(plugin) - ref.qq) < 2e-5
            marginal = qq_data(fit; seed=74).sample
            @test norm(marginal - ref.qq, Inf) > 0.4
            for kind in (:qq, :worm)
                panel = conditional_panel(fit, kind; nsim=3, seed=74)
                @test panel.kind === kind
                @test panel.sim == repeat(1:3; inner=47)
                @test panel.rank == repeat(1:47, 3)
                @test maximum(abs, panel.theoretical - repeat(ref.x, 3)) < 1e-12
                @test maximum(abs, panel.sample - repeat(ref.qq, 3)) < 2e-5
                @test maximum(abs, panel.deviation - repeat(ref.worm, 3)) < 2e-5
                @test conditional_panel(fit, kind; seed=19).sample == panel.sample[1:47]
                @test_throws ArgumentError conditional_panel(fit, kind; nsim=0)
                @test_throws ArgumentError conditional_panel(fit, kind; response=1)
            end
            if draw
                check_grouped_panels(fit, ref, marginal)
            end
        end
    end
    @testset "zero weights after a missing response" begin
        # The missing row precedes both zero weights. Apply the mask on the
        # measured rows before computing the nine small-sample R positions.
        i = 1:12
        x = (i .- 6) ./ 5
        y = Union{Missing, Float64}[.5 + .8*x[j] + cos(2*j) for j in i]
        y[3] = missing
        w = ones(12)
        w[[8, 10]] .= 0
        fit = drm(bf(@formula(y ~ x)), Gaussian(); data=(; x, y), weights=w,
                  missing=miss_control(response="include"))
        expected = sort((residuals(fit) ./ sigma(fit))[setdiff(1:11, [7,9])])
        q = Distributions.quantile.(Distributions.Normal(), ((1:9) .- 3/8) ./ 9.25)
        panel = conditional_panel(fit, :qq)
        @test panel.theoretical ≈ q atol=1e-12
        @test panel.sample ≈ expected atol=1e-10
        @test panel.deviation ≈ expected - q atol=1e-10
        if draw
            check_weighted_panels(fit, q, expected)
        end
    end
end

end
