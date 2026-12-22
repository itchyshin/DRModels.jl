# Opt-in drawing test for `worm_plot`, `qq_plot` and `centile_chart`. The default suite does not
# load Makie, so `runtests.jl` does not include this file. Run it in an environment that has
# DRModels, CairoMakie and AlgebraOfGraphics:
#     julia --project=<env> test/makie/adequacy_figures.jl
using CairoMakie, AlgebraOfGraphics
using DRModels: DRModels, @formula, bf, drm, drm_figure, worm_plot, qq_plot, centile_chart, worm_data
using Test

@testset "adequacy figures render (CairoMakie)" begin
    x = collect(range(-2, 2; length=40))
    data = (; y=1 .+ 0.5 .* x .+ sin.(7 .* (1:40)), x, z=cos.(3 .* (1:40)))
    fit = drm(bf(@formula(y ~ x + z), @formula(sigma ~ x)), DRModels.Gaussian(); data)
    kinds(fig) = [nameof(typeof(p).parameters[1]) for p in only(a for a in fig.content if a isa Axis).scene.plots]
    renders(fig) = (io = IOBuffer(); show(io, MIME"image/png"(), fig); position(io) > 1000)

    w = worm_plot(fit; seed=1, nsim=3)
    @test kinds(w) == [:band, :lines, :lines, :hlines, :scatter, :lines]   # envelope, zero line, points, trend
    @test renders(w)
    q = qq_plot(fit; seed=1)
    @test kinds(q) == [:ablines, :scatter]                                 # no envelope for one realization
    @test renders(q)
    c = centile_chart(fit, data; covariate=:x, prob=[0.1, 0.5, 0.5, 0.9])
    @test kinds(c) == [:lines, :lines, :lines]
    @test renders(c)

    @test_throws ArgumentError worm_plot(fit; colour=:red)
    none = (; sim=Int[], rank=Int[], theoretical=Float64[], sample=Float64[], deviation=Float64[], kind=:worm)
    @test renders(drm_figure(none))
end
