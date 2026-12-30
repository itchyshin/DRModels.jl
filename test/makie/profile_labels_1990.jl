# Opt-in drawing test for the labels of `plot_profile` (refs #1990).
# The default suite does not load Makie, so `runtests.jl` does not include this file.
#     julia --project=<env> test/makie/profile_labels_1990.jl
using CairoMakie, AlgebraOfGraphics
using DRModels: drm_figure
using Test

axis_of(fig) = only(a for a in fig.content if a isa Axis)
subtitle_of(fig) = axis_of(fig).subtitle[]
# Number of vertical endpoint lines: two-point `lines!` with one shared x.
function endpoints(fig)
    n = 0
    for p in axis_of(fig).scene.plots
        p isa Lines || continue
        pts = p[1][]
        length(pts) == 2 && pts[1][1] == pts[2][1] && (n += 1)
    end
    return n
end

@testset "profile subtitle names only bracketed endpoints (#1990)" begin
    prof(dev) = drm_figure((x = [-1.0, 0.0, 1.0], deviance = dev, estimate = 0.0,
        cutoff = 3.84, param = :mu, coef = "x", level = 0.95); kind = :profile)

    both = prof([4.0, 0.0, 4.0])
    @test occursin("95% profile interval [-0.96, 0.96]", subtitle_of(both))
    @test !occursin("not reached", subtitle_of(both))
    @test endpoints(both) == 2

    none = prof([0.04, 0.0, 0.03])
    @test occursin("95% profile interval [not reached, not reached]", subtitle_of(none))
    @test occursin("widen `span`", subtitle_of(none))
    @test endpoints(none) == 0

    lower = prof([4.0, 0.0, 0.03])
    @test occursin("[-0.96, not reached]", subtitle_of(lower))
    @test endpoints(lower) == 1

    upper = prof([0.03, 0.0, 4.0])
    @test occursin("[not reached, 0.96]", subtitle_of(upper))
    @test endpoints(upper) == 1

    # A non-finite neighbour does not bracket a crossing.
    gap = prof([NaN, 0.0, 4.0])
    @test occursin("[not reached, 0.96]", subtitle_of(gap))
end
