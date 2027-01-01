module ProfileTable2035

using DRModels, Markdown, StatsModels, Test

# drmTMB main 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b, Totoro, one core.
# ggplot_build(plot(x)) for a profile.drmTMB table at level 0.95 with
# profile_value = -1, 0, 1 and delta_deviance = 4, 0, 4.
@testset "plot_profile data: 95% reference line (#2138)" begin
    data = (x = collect(0.0:5.0), y = [0.3, 1.1, 0.2, 1.9, 1.2, 2.4])
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
    curve = profile_curve(fit, 2; npoints = 3, level = 0.95)
    @test curve.cutoff ≈ 3.841458820694124 atol = 1e-12 rtol = 0
end

# Main has only plot_profile(fit, k). Run the documented raw-table example
# itself so the decisions are testable without introducing a plotting method.
page = Markdown.parse_file(joinpath(@__DIR__, "..", "docs", "src", "reference", "visualization.md"))
example = only(b.code for b in page.content
               if b isa Markdown.Code && b.language == "@example profile_table_2035")
Base.include_string(@__MODULE__, example, "visualization.md")

@testset "accepted profile table differences (#2035)" begin
    # R used profile_source_extra for the caption when profile_source was absent.
    mixed = profile_guides(table)
    @test ismissing(mixed.source)
    exact = merge(table, (profile_source = fill("exact", 3),))
    @test profile_guides(exact).source == fill("exact", 3)

    # R's built endpoint layers each contained a finite intercept and an NA.
    @test length(mixed.intervals) == 1
    @test only(mixed.intervals)[1] ≈ -0.8 atol = 1e-12 rtol = 0
    @test only(mixed.intervals)[2] ≈ 0.9 atol = 1e-12 rtol = 0
    unknown = merge(table, (var"conf.status" = fill(missing, 3),))
    @test isempty(profile_guides(unknown).intervals)
end

end
