# test_centile_caption_1965.jl — Regression tests for DRModels.jl #1965:
# centile_chart places held predictor reference values in a wrapped caption
# below the axis rather than a single clipped axis subtitle.
#
# Caption formatting runs unconditionally (no Makie required). The CairoMakie
# layout/visibility assertions run whenever CairoMakie + AlgebraOfGraphics are
# available in the active environment.

module TestCentileCaption1965

using DRModels
using Test

const _HAS_MAKIE = Base.find_package("CairoMakie") !== nothing &&
    Base.find_package("AlgebraOfGraphics") !== nothing

if _HAS_MAKIE
    using CairoMakie, AlgebraOfGraphics
end

function _repro_1965()
    i = 1:40
    x = repeat(range(-1.0, 1.0; length=10), 4)
    flag = repeat(vcat(trues(10), falses(10)), 2)
    data = (; x, flag, y=0.4 .+ 0.7 .* x .+ 1.5 .* flag .+ cos.(i))
    fit = drm(bf(@formula(y ~ x + flag)), Gaussian(); data)
    return fit, data
end

@testset "centile_chart caption formatting (#1965)" begin
    @test DRModels._centile_caption((;)) == "No other covariates in the model."
    @test DRModels._centile_caption((; flag=0.5)) ==
        "Other covariates held at reference values: flag = 0.5."
    @test DRModels._centile_caption((; flag=true)) ==
        "Other covariates held at reference values: flag = true."
    @test DRModels._centile_caption((; flag=false)) ==
        "Other covariates held at reference values: flag = false."
    @test DRModels._centile_caption((; z=1.23456, grp="control")) ==
        "Other covariates held at reference values: z = 1.23, grp = control."
    @test DRModels._centile_caption((; flag=true, z=-2.5, grp=:ctrl, n=12)) ==
        "Other covariates held at reference values: flag = true, z = -2.5, grp = ctrl, n = 12."

    fit, data = _repro_1965()
    cd = centile_data(fit, data; covariate=:x)
    @test keys(cd.reference) == (:flag,)
    expected_val = DRModels._centile_reference_text(cd.reference.flag)
    @test DRModels._centile_caption(cd.reference) ==
        "Other covariates held at reference values: flag = $(expected_val)."
end

if _HAS_MAKIE
    function _check_centile_layout(fig, expected_caption::AbstractString)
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

    @testset "centile_chart wrapped caption visibility at 720x480 (#1965)" begin
        fit, data = _repro_1965()
        cd = centile_data(fit, data; covariate=:x)

        fig_native = centile_chart(fit, data; covariate=:x)
        single_bb = _check_centile_layout(fig_native, DRModels._centile_caption(cd.reference))

        fig_bool = drm_figure(merge(cd, (; reference=(; flag=true))); kind=:centile)
        _check_centile_layout(fig_bool, "Other covariates held at reference values: flag = true.")

        fig_none = drm_figure(merge(cd, (; reference=(;))); kind=:centile)
        _check_centile_layout(fig_none, "No other covariates in the model.")

        many_ref = (; flag=true, elevation=125.4, treatment="high_dose",
                    habitat="alpine_meadow", observer="north_team", season=2.5)
        fig_many = drm_figure(merge(cd, (; reference=many_ref)); kind=:centile)
        many_bb = _check_centile_layout(fig_many, DRModels._centile_caption(many_ref))
        @test many_bb.cbb.widths[2] > single_bb.cbb.widths[2]
    end
end

end # module
