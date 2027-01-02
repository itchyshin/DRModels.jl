# Included from test_w70_gaussian_adequacy.jl when the plotting extension is loaded.
axis(fig) = only(a for a in fig.content if a isa CairoMakie.Axis)
mark(p) = nameof(typeof(p).parameters[1])
coords(p, dim) = getindex.(p[1][], dim)

function check_grouped_panels(fit, ref, marginal)
    for (plot, kind, expected) in ((qq_plot, :qq, ref.qq), (worm_plot, :worm, ref.worm))
        @testset "$kind" begin
            native = axis(plot(fit; seed=74))
            base_points = only(p for p in native.scene.plots if mark(p) == :scatter)
            @test coords(base_points, 2) ≈ (kind == :qq ? marginal : marginal - ref.x) atol=1e-6
            @test !startswith(native.subtitle[], "Conditional-model adequacy")
            explicit = axis(plot(fit; rule=:native, seed=74))
            @test explicit.subtitle[] == native.subtitle[]
            @test only(p for p in explicit.scene.plots if mark(p) == :scatter)[1][] == base_points[1][]

            for nsim in (1, 3)
                fig = plot(fit; rule=:drmtmb, seed=74, nsim)
                ax = axis(fig)
                @test startswith(ax.subtitle[], "Conditional-model adequacy")
                @test occursin(kind == :qq ? "diagonal" : "near zero", ax.subtitle[])
                @test !occursin("Fixed-effect", ax.subtitle[])
                @test ax.title[] == native.title[]
                layers = ax.scene.plots
                marks = kind == :qq ? [:ablines, :scatter] : [:hlines, :scatter, :lines]
                @test mark.(layers) == (nsim == 1 ? marks : vcat([:band, :lines, :lines], marks))
                # Continuous residuals are deterministic, so both envelope edges
                # coincide with the sample. Check the band itself as well.
                if nsim > 1
                    for side in (1, 2)
                        edge = layers[1][side][]
                        @test getindex.(edge, 1) ≈ ref.x atol=1e-6
                        @test maximum(abs, getindex.(edge, 2) - expected) < 2e-5
                    end
                end
                for p in (nsim == 1 ? layers[2:2] : layers[[2,3,5]])
                    @test maximum(abs, coords(p, 1) - ref.x) < 1e-7
                    @test maximum(abs, coords(p, 2) - expected) < 2e-5
                end
                if kind == :worm
                    # Compare the fitted polynomial, independent of drawing resolution.
                    b = [x^k for x in ref.x, k in 0:3] \ expected
                    @test maximum(abs(y - evalpoly(x, b)) for (x, y) in layers[end][1][]) < 2e-5
                end
                io = IOBuffer()
                show(io, MIME"image/png"(), fig)
                @test position(io) > 1000
            end
            @test_throws ArgumentError plot(fit; rule=:invalid)
            @test_throws ArgumentError plot(fit; rule=:drmtmb, nsim=0)
            @test_throws ArgumentError plot(fit; rule=:drmtmb, response=1)
            @test_throws ArgumentError plot(fit; rule=:drmtmb, colour=:red)
            @test_throws ArgumentError plot(fit; rule=:drmtmb, kind=kind == :qq ? :worm : :qq)
        end
    end
end

function check_weighted_panels(fit, q, expected)
    for (plot, ordinate) in ((qq_plot, expected), (worm_plot, expected - q))
        ax = axis(plot(fit; rule=:drmtmb, seed=74))
        @test startswith(ax.subtitle[], "Conditional-model adequacy")
        scatter = only(p for p in ax.scene.plots if mark(p) == :scatter)
        @test coords(scatter, 1) ≈ q atol=1e-6
        @test coords(scatter, 2) ≈ ordinate atol=1e-6
    end
end
