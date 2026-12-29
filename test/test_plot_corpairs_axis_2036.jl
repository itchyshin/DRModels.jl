# Issue #2036: long correlation labels must not collapse the x-axis in plot_corpairs,
# and rows with missing conf.low / conf.high must render estimate-only markers.
using DRModels
using Test

const _HAS_MAKIE_2036 = Base.find_package("CairoMakie") !== nothing &&
    Base.find_package("AlgebraOfGraphics") !== nothing

@testset "issue #2036: plot_corpairs table preparation and missing intervals" begin
    long_param = "cor(mu1:(Intercept),mu2:(Intercept) | p | species)[sp_1]"
    pairs = (
        level=["residual", "phylogenetic"],
        class=["residual", "mean-mean"],
        parameter=["rho12", long_param],
        estimate=[0.062, 0.119],
        modelled=[false, true],
        var"conf.low"=[-0.075, missing],
        var"conf.high"=[0.197, missing],
    )

    prep = DRModels._corpairs_table_data(pairs)
    @test prep.labels == [
        "residual | residual | rho12",
        "phylogenetic | mean-mean | $long_param",
    ]
    @test prep.estimate == [0.062, 0.119]
    @test prep.available == BitVector([true, false])
    @test prep.low[1] == -0.075
    @test prep.high[1] == 0.197
    @test isnan(prep.low[2]) && isnan(prep.high[2])
    @test prep.colour == "level"
    @test prep.interval_style == "eye"

    # Estimate-only when all interval bounds are missing or omitted.
    all_missing = (
        level=["residual", "phylogenetic"],
        class=["residual", "mean-mean"],
        parameter=["rho12", long_param],
        estimate=[0.062, 0.119],
        modelled=[false, true],
        var"conf.low"=[missing, missing],
        var"conf.high"=[missing, missing],
    )
    prep_missing = DRModels._corpairs_table_data(all_missing)
    @test prep_missing.available == BitVector([false, false])
    @test prep_missing.estimate == [0.062, 0.119]

    omitted_ci = (
        level=["residual", "phylogenetic"],
        class=["residual", "mean-mean"],
        parameter=["rho12", long_param],
        estimate=[0.062, 0.119],
        modelled=[false, true],
    )
    prep_omitted = DRModels._corpairs_table_data(omitted_ci)
    @test prep_omitted.available == BitVector([false, false])
    @test prep_omitted.estimate == [0.062, 0.119]

    # Provenance columns still gate interval availability when supplied.
    with_status = merge(pairs, (
        var"conf.low"=[-0.075, 0.01],
        var"conf.high"=[0.197, 0.25],
        var"conf.status"=["profile", "clamp_limited"],
        interval_source=["profile", "profile"],
    ))
    prep_status = DRModels._corpairs_table_data(with_status)
    @test prep_status.available == BitVector([true, false])

    # Validation guards.
    @test_throws ArgumentError DRModels._corpairs_table_data((; estimate=[0.2]))
    @test_throws ArgumentError DRModels._corpairs_table_data(
        merge(omitted_ci, (; var"conf.low"=[-0.1, 0.0])),
    )
    @test_throws ArgumentError DRModels._corpairs_table_data(pairs; interval=1)
    @test_throws ArgumentError DRModels._corpairs_table_data(pairs; interval_style="none")
    @test_throws ArgumentError DRModels._corpairs_table_data(pairs; colour="unknown")
    @test_throws ArgumentError DRModels._corpairs_table_data(pairs; facet="unknown")
    @test_throws ArgumentError DRModels._corpairs_table_data(pairs; label="unknown")

    if isempty(methods(drm_figure))
        err_kw = try
            plot_corpairs(; data=pairs)
            nothing
        catch e
            e
        end
        err_pos = try
            plot_corpairs(pairs)
            nothing
        catch e
            e
        end
        @test err_kw isa MethodError && occursin("drm_figure", sprint(showerror, err_kw))
        @test err_pos isa MethodError && occursin("drm_figure", sprint(showerror, err_pos))
    end
end

if _HAS_MAKIE_2036
    using CairoMakie, AlgebraOfGraphics
end

@testset "issue #2036: rendered plot_corpairs keeps usable axis width for long labels" begin
    if !_HAS_MAKIE_2036
        @test_skip "CairoMakie + AlgebraOfGraphics not installed"
    else
        long_param = "cor(mu1:(Intercept),mu2:(Intercept) | p | species)[sp_1]"
        pairs_long = (
            level=["residual", "phylogenetic"],
            class=["residual", "mean-mean"],
            parameter=["rho12", long_param],
            estimate=[0.062, 0.119],
            modelled=[false, true],
            var"conf.low"=[-0.075, missing],
            var"conf.high"=[0.197, missing],
        )
        pairs_short = (
            level=["residual", "phylogenetic"],
            class=["residual", "mean-mean"],
            parameter=["rho12", "cor_p"],
            estimate=[0.062, 0.119],
            modelled=[false, true],
            var"conf.low"=[-0.075, missing],
            var"conf.high"=[0.197, missing],
        )

        plot_kind(p) = nameof(typeof(p).parameters[1])
        fig_width(fig) = CairoMakie.Makie.widths(fig.scene.viewport[])[1]
        axis_width(ax) = CairoMakie.Makie.widths(ax.scene.viewport[])[1]
        function renders_png(fig)
            io = IOBuffer()
            show(io, MIME"image/png"(), fig)
            return position(io) > 1000
        end

        fig_long = plot_corpairs(; data=pairs_long)
        fig_short = plot_corpairs(; data=pairs_short)
        @test fig_long isa CairoMakie.Figure
        @test fig_short isa CairoMakie.Figure
        @test renders_png(fig_long)
        @test renders_png(fig_short)

        ax_long = only(obj for obj in fig_long.content if obj isa CairoMakie.Axis)
        ax_short = only(obj for obj in fig_short.content if obj isa CairoMakie.Axis)

        # Panel axis keeps its minimum usable width instead of collapsing, and figure width expands.
        @test axis_width(ax_long) >= 350
        @test axis_width(ax_short) >= 350
        @test fig_width(fig_long) > fig_width(fig_short)
        @test fig_width(fig_long) > axis_width(ax_long)
        @test any(obj -> obj isa CairoMakie.Legend, fig_long.content)
        @test ax_long.yticks[][2] == [
            "residual | residual | rho12",
            "phylogenetic | mean-mean | $long_param",
        ]

        # Residual row renders interval + marker; phylogenetic row (missing interval) renders estimate only.
        scatters = filter(p -> plot_kind(p) === :scatter, ax_long.scene.plots)
        @test length(scatters) == 2
        @test [only(p[1][])[1] for p in scatters] ≈ [0.062, 0.119] atol=1e-6 rtol=0
        @test count(p -> plot_kind(p) === :band, ax_long.scene.plots) == 1

        # Line interval style and positional table dispatch behave the same way.
        fig_line = plot_corpairs(pairs_long; interval_style="line")
        ax_line = only(obj for obj in fig_line.content if obj isa CairoMakie.Axis)
        @test axis_width(ax_line) >= 350
        @test count(p -> plot_kind(p) === :scatter, ax_line.scene.plots) == 2
        @test count(p -> plot_kind(p) === :lines, ax_line.scene.plots) == 1
        @test renders_png(fig_line)

        # Estimate-only rendering when all intervals are missing or columns are absent.
        pairs_no_ci = (
            level=["residual", "phylogenetic"],
            class=["residual", "mean-mean"],
            parameter=["rho12", long_param],
            estimate=[0.062, 0.119],
            modelled=[false, true],
            var"conf.low"=[missing, missing],
            var"conf.high"=[missing, missing],
        )
        fig_no_ci = plot_corpairs(; data=pairs_no_ci)
        ax_no_ci = only(obj for obj in fig_no_ci.content if obj isa CairoMakie.Axis)
        @test axis_width(ax_no_ci) >= 350
        @test fig_width(fig_no_ci) > fig_width(fig_short)
        @test count(p -> plot_kind(p) === :scatter, ax_no_ci.scene.plots) == 2
        @test count(p -> plot_kind(p) === :band, ax_no_ci.scene.plots) == 0
        @test count(p -> plot_kind(p) === :lines, ax_no_ci.scene.plots) == 0
        @test renders_png(fig_no_ci)
    end
end
