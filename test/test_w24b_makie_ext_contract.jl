module TestW24BMakieExtContract

using Test, DRModels

const _HAS_MAKIE = Base.find_package("CairoMakie") !== nothing &&
    Base.find_package("AlgebraOfGraphics") !== nothing

if _HAS_MAKIE
    using CairoMakie, AlgebraOfGraphics

    @testset "Makie drawing contracts" begin
        prof = (x=[-2., -1., 0., 1., 2.], deviance=[4., 1., 0., 1., 4.],
                cutoff=3.84, estimate=0.0)
        surface = (x=[0., 1.], y=[-1., 0., 1.], z=[1. 0. 1.; 2. 1. 2.], k1=1, k2=2)
        varying = (rho=[-0.2, 0.1, 0.4], constant=false)

        @testset "Allowed options and inferred kinds" begin
            @test drm_figure(prof; title="Profile", hue=:purple) isa Figure
            @test drm_figure(merge(prof, (level=0.95,))) isa Figure
            @test drm_figure(surface; title="Surface") isa Figure
            for data in ((rho=Float64[], constant=false), (rho=[0.2], constant=true), varying)
                @test drm_figure(data; title="Correlations") isa Figure
            end
        end

        @testset "Unsupported options for $kind" for (kind, data, allowed) in (
            (:profile, prof, ("title", "hue")),
            (:parameter_surface, surface, ("title",)),
            (:corpairs, varying, ("title",)),
            (:worm, (kind=:worm,), ()),
            (:qq, (kind=:qq,), ()),
            (:centile, (kind=:centile,), ()),
        )
            err = try
                drm_figure(data; kind=kind, bad_option=true, extra_option=1)
            catch e
                e
            end
            @test err isa ArgumentError
            if err isa ArgumentError
                for name in (string(kind), "bad_option", "extra_option", allowed...)
                    @test occursin(name, err.msg)
                end
            end
        end
        @test_throws ArgumentError drm_figure(surface; hue=:red)
        @test_throws ArgumentError drm_figure(varying; hue=:red)

        @testset "Invalid profiles" begin
            for change in ((x=Float64[], deviance=Float64[]), (x=Float64[],),
                           (deviance=Float64[],), (deviance=[1.0, 2.0],))
                @test_throws ArgumentError drm_figure(merge(prof, change))
            end
            for value in (NaN, Inf, -Inf, missing)
                @test_throws ArgumentError drm_figure(merge(prof, (estimate=value,)))
                @test_throws ArgumentError drm_figure(merge(prof, (cutoff=value,)))
            end
            for level in (NaN, Inf, -Inf, -0.1, 0.0, 1.0, 1.1, missing)
                @test_throws ArgumentError drm_figure(merge(prof, (; level)))
            end
        end

        @testset "Invalid surfaces and correlations" begin
            for change in ((x=Float64[], z=zeros(0, 3)), (y=Float64[], z=zeros(2, 0)),
                           (z=zeros(3, 2),), (z=zeros(2, 2),), (z=zeros(6),))
                @test_throws ArgumentError drm_figure(merge(surface, change))
            end
            for value in (NaN, Inf, -Inf, missing), constant in (true, false)
                @test_throws ArgumentError drm_figure((rho=[0.2, value], constant=constant))
            end
        end

        @test_throws ArgumentError drm_figure(prof; kind=:unknown)
        @test_throws ArgumentError drm_figure((x=[1.0],))
    end
else
    @testset "Makie drawing contracts" begin
        @test_skip false
    end
end

end # module
