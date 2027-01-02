# Opt-in drawing test for `worm_plot`, `qq_plot` and `centile_chart`. The default suite does not
# load Makie, so `runtests.jl` does not include this file. Run it in an environment that has
# DRModels, CairoMakie and AlgebraOfGraphics:
#     julia --project=<env> test/makie/adequacy_figures.jl
using CairoMakie, AlgebraOfGraphics
using DRModels: DRModels, @formula, bf, drm, drm_figure, worm_plot, qq_plot, centile_chart,
                centile_data, worm_data
using Test

function _check_centile_caption_visible(fig, expected_caption::AbstractString)
    io = IOBuffer()
    show(io, MIME"image/png"(), fig)
    @test position(io) > 1000

    ax = only(a for a in fig.content if a isa Axis)
    lbl = only(a for a in fig.content if a isa Label)
    @test ax.subtitle[] == "Plug-in centiles at θ̂, not a population reference standard."
    @test lbl.text[] == expected_caption
    @test lbl.word_wrap[] === true
    @test lbl.tellwidth[] === false

    vp = fig.scene.viewport[]
    @test vp.widths[1] == 720 && vp.widths[2] == 480
    vp_left, vp_bottom = vp.origin[1], vp.origin[2]
    vp_right, vp_top = vp_left + vp.widths[1], vp_bottom + vp.widths[2]

    subtitle_plot = only(p for p in ax.blockscene.plots
                         if haskey(p, :text) && p.text[] isa AbstractString &&
                            p.text[] == ax.subtitle[])
    sbb = CairoMakie.boundingbox(subtitle_plot, :data)
    @test sbb.origin[1] >= vp_left
    @test sbb.origin[1] + sbb.widths[1] <= vp_right
    @test sbb.origin[2] >= vp_bottom
    @test sbb.origin[2] + sbb.widths[2] <= vp_top

    caption_plot = only(lbl.blockscene.plots)
    cbb = CairoMakie.boundingbox(caption_plot, :data)
    @test cbb.origin[1] >= vp_left
    @test cbb.origin[1] + cbb.widths[1] <= vp_right
    @test cbb.origin[2] >= vp_bottom
    @test cbb.origin[2] + cbb.widths[2] <= vp_top

    abb = ax.layoutobservables.computedbbox[]
    @test cbb.origin[2] + cbb.widths[2] <= abb.origin[2] - ax.layoutobservables.protrusions[].bottom + 1e-3
    return (; sbb, cbb)
end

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

    # #1965: held predictor reference values render in a wrapped caption inside 720x480.
    i = 1:40
    xf = repeat(range(-1.0, 1.0; length=10), 4)
    flag = repeat(vcat(trues(10), falses(10)), 2)
    df = (; x=xf, flag, y=0.4 .+ 0.7 .* xf .+ 1.5 .* flag .+ cos.(i))
    ff = drm(bf(@formula(y ~ x + flag)), DRModels.Gaussian(); data=df)
    cd = centile_data(ff, df; covariate=:x)
    c_flag = centile_chart(ff, df; covariate=:x)
    single_bb = _check_centile_caption_visible(c_flag, DRModels._centile_caption(cd.reference))

    c_bool = drm_figure(merge(cd, (; reference=(; flag=true))); kind=:centile)
    _check_centile_caption_visible(c_bool, "Other covariates held at reference values: flag = true.")

    c_none = drm_figure(merge(cd, (; reference=(;))); kind=:centile)
    _check_centile_caption_visible(c_none, "No other covariates in the model.")

    many_ref = (; flag=true, elevation=125.4, treatment="high_dose",
                habitat="alpine_meadow", observer="north_team", season=2.5)
    c_many = drm_figure(merge(cd, (; reference=many_ref)); kind=:centile)
    many_bb = _check_centile_caption_visible(c_many, DRModels._centile_caption(many_ref))
    @test many_bb.cbb.widths[2] > single_bb.cbb.widths[2]

    @test_throws ArgumentError worm_plot(fit; colour=:red)
    none = (; sim=Int[], rank=Int[], theoretical=Float64[], sample=Float64[], deviation=Float64[], kind=:worm)
    @test renders(drm_figure(none))
end
