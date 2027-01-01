# D21 prototype tests: table routes plot_corpairs(; data) and
# plot_parameter_surface(data, x). Backend-free: the routes return prepared
# plot data and never draw.
using DRModels
using Test
using Random
using Tables

# A Tables.jl column table that is not a NamedTuple, as a DataFrame is not.
struct _D21ColumnTable{T<:NamedTuple}
    cols::T
end
Tables.istable(::Type{<:_D21ColumnTable}) = true
Tables.columnaccess(::Type{<:_D21ColumnTable}) = true
Tables.columns(t::_D21ColumnTable) = getfield(t, :cols)

@testset "D21 plot table routes" begin
    @testset "plot_corpairs(; data): point-only table" begin
        tbl = (; level = ["residual", "group", "group"],
               class = ["rho12", "mu", "mu"],
               parameter = ["rho12", "cor_mu1_mu2", "cor_mu1_mu2"],
               estimate = [0.31, 0.52, -0.2],
               modelled = [false, false, true])
        out = plot_corpairs(; data = tbl)
        @test out.kind === :corpairs_table
        @test out.data === tbl || out.data == tbl
        @test out.row == [1, 2, 3]
        @test out.y == [3, 2, 1]                       # first row at the top, as in R
        @test out.label == tbl.parameter
        @test out.colour_by === :level                  # R default colour = "level"
        @test out.colour == tbl.level
        @test out.facet === nothing
        @test out.interval == true
        @test out.interval_style === :eye
        @test out.draw_interval == falses(3)            # no bounds: point-only
        @test out.xlim == (-1.0, 1.0)

        # row tables and string options
        rows = Tables.rowtable(tbl)
        @test plot_corpairs(; data = rows).label == out.label
        o2 = plot_corpairs(; data = tbl, colour = nothing, label = "class",
                           facet = "level", interval_style = "line", interval = false)
        @test o2.colour === nothing && o2.colour_by === nothing
        @test o2.label == tbl.class
        @test o2.facet == tbl.level && o2.facet_by === :level
        @test o2.interval_style === :line
    end

    @testset "plot_corpairs(; data): interval provenance" begin
        tbl = (; level = fill("g", 7), class = fill("mu", 7), parameter = fill("p", 7),
               estimate = fill(0.2, 7), modelled = fill(false, 7),
               conf_low = [0.1, 0.1, 0.1, 0.1, NaN, 0.1, 0.1],
               conf_high = [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
               conf_status = ["wald", "profile", "bootstrap", "not_requested", "wald", "wald", "clamp_limited"],
               interval_source = ["wald", "profile", "bootstrap", "not_available", "wald", "not_available", "wald"])
        out = plot_corpairs(; data = tbl)
        @test out.draw_interval == [true, true, true, false, false, false, false]
        @test plot_corpairs(; data = tbl, interval = false).draw_interval == falses(7)
        # bounds without provenance columns: treated as not_requested / not_available
        nb = (; level = ["g"], class = ["mu"], parameter = ["p"], estimate = [0.2],
              modelled = [false], conf_low = [0.1], conf_high = [0.3])
        @test plot_corpairs(; data = nb).draw_interval == [false]
    end

    @testset "plot_corpairs(; data): errors" begin
        tbl = (; level = ["g"], class = ["mu"], parameter = ["p"], estimate = [0.2], modelled = [false])
        @test_throws ArgumentError plot_corpairs()
        @test_throws ArgumentError plot_corpairs(; data = merge(tbl, (; estimate = ["a"])))
        @test_throws ArgumentError plot_corpairs(; data = (; level = ["g"], estimate = [0.2]))
        @test_throws ArgumentError plot_corpairs(; data = merge(tbl, (; conf_low = [0.1])))
        @test_throws ArgumentError plot_corpairs(; data = merge(tbl, (; conf_low = ["a"], conf_high = [0.3])))
        @test_throws ArgumentError plot_corpairs(; data = tbl, colour = :nope)
        @test_throws ArgumentError plot_corpairs(; data = tbl, facet = :nope)
        @test_throws ArgumentError plot_corpairs(; data = tbl, label = :nope)
        @test_throws ArgumentError plot_corpairs(; data = tbl, interval = 1)
        @test_throws ArgumentError plot_corpairs(; data = tbl, interval_style = :band)
        @test_throws ArgumentError plot_corpairs(; data = tbl, eye = true)
        @test_throws ArgumentError plot_corpairs(; data = (; level = String[], class = String[],
            parameter = String[], estimate = Float64[], modelled = Bool[]))
        @test_throws ArgumentError plot_corpairs(; data = 3)
    end

    @testset "plot_corpairs(fit) unchanged without the extension" begin
        rng = MersenneTwister(21)
        n = 120
        x = randn(rng, n)
        y1 = 0.3 .+ 0.5 .* x .+ randn(rng, n)
        y2 = -0.2 .+ 0.4 .* x .+ 0.3 .* (y1 .- 0.3 .- 0.5 .* x) .+ randn(rng, n)
        fit = drm(bf(; mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
                     sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
                     rho12 = @formula(rho12 ~ 1)), Gaussian(); data = (; x, y1, y2))
        @test isempty(methods(drm_figure))
        @test_throws MethodError plot_corpairs(fit)
        @test_throws MethodError plot_parameter_surface(fit, 1, 2)
        @test_throws ArgumentError plot_corpairs(; data = fit)
        @test_throws ArgumentError plot_parameter_surface(fit, :x)   # a fit is not a table
    end

    # long prediction table in the D19 format = :table layout
    x = collect(range(-1.0, 1.5; length = 6))
    m = length(x)
    pt = (; row = repeat(collect(1:m), 2),
          dpar = repeat([:mu, :sigma]; inner = m),
          type = fill(:response, 2m),
          estimate = vcat(1 .+ 0.5 .* x, fill(0.55, m) .+ 0.08 .* x),
          conf_status = fill("not_requested", 2m),
          interval_source = fill("not_available", 2m),
          x = repeat(x, 2),
          habitat = repeat(repeat(["reef", "sand"]; inner = 3), 2))

    @testset "plot_parameter_surface(data, x): point table" begin
        out = plot_parameter_surface(pt, :x)
        @test out.kind === :parameter_surface_table
        @test out.x == pt.x
        @test out.x_by === :x
        @test out.estimate == pt.estimate
        @test out.facet_by === :dpar                     # R default facet = "dpar"
        @test out.facet == pt.dpar
        @test out.group == string.(pt.dpar)              # default grouping by dpar (+facet)
        @test out.draw_interval == falses(2m)
        @test out.interval_style === :ribbon             # numeric x
        @test out.y_label == "Estimate"                  # two parameters
        @test out.line == true && out.point == true && out.interval == true
        @test plot_parameter_surface(pt, "x").x == out.x
        @test plot_parameter_surface(Tables.rowtable(pt), :x).estimate == out.estimate

        one = plot_parameter_surface(pt, :x; dpar = :sigma)
        @test all(==(:sigma), one.data.dpar)
        @test one.y_label == "sigma estimate (response scale)"
        @test plot_parameter_surface(pt, :x; dpar = "mu", type = :response).y_label ==
              "mu estimate (response scale)"
        mixed = merge(pt, (; type = vcat(fill(:response, m), fill(:link, m))))
        @test plot_parameter_surface(mixed, :x; dpar = :mu).y_label == "mu estimate (response scale)"
        @test plot_parameter_surface(mixed, :x).y_label == "Estimate"

        hc = plot_parameter_surface(pt, :habitat)
        @test hc.interval_style === :errorbar            # discrete x
        cg = plot_parameter_surface(pt, :x; colour = :habitat, facet = nothing)
        @test cg.colour == pt.habitat && cg.facet === nothing
        @test cg.group == [string(d) * "." * h for (d, h) in zip(pt.dpar, pt.habitat)]
        @test plot_parameter_surface(pt, :x; group = :habitat).group == pt.habitat
    end

    @testset "any Tables.jl table is accepted" begin
        ref = plot_parameter_surface(pt, :x)
        for tab in (_D21ColumnTable(pt), Dict(pairs(pt)), Tables.columntable(pt))
            out = plot_parameter_surface(tab, :x)
            @test out.estimate == ref.estimate
            @test out.x == ref.x
        end
        cp = (; level = ["g"], class = ["mu"], parameter = ["p"], estimate = [0.2],
              modelled = [false])
        for tab in (_D21ColumnTable(cp), Dict(pairs(cp)))
            @test plot_corpairs(; data = tab).label == ["p"]
        end
        @test_throws ArgumentError plot_parameter_surface(3, :x)
        @test_throws ArgumentError plot_parameter_surface([1.0 2.0], :x)
    end

    @testset "plot_parameter_surface(data, x): interval provenance" begin
        wi = merge(pt, (; conf_low = pt.estimate .- 0.1, conf_high = pt.estimate .+ 0.1,
                        conf_status = fill("wald", 2m), interval_source = fill("wald", 2m)))
        @test plot_parameter_surface(wi, :x).draw_interval == trues(2m)
        bad = merge(wi, (; conf_status = vcat(["not_requested"], fill("wald", 2m - 1))))
        @test plot_parameter_surface(bad, :x).draw_interval == vcat([false], trues(2m - 1))
        inf = merge(wi, (; conf_high = vcat([Inf], wi.conf_high[2:end])))
        @test plot_parameter_surface(inf, :x).draw_interval[1] == false
        @test plot_parameter_surface(wi, :x; interval = false).draw_interval == falses(2m)
        sel = plot_parameter_surface(bad, :x; dpar = :sigma)
        @test sel.draw_interval == trues(m)
    end

    @testset "plot_parameter_surface(data, x): errors" begin
        @test_throws ArgumentError plot_parameter_surface(pt, :nope)
        @test_throws ArgumentError plot_parameter_surface(pt, :x; colour = :nope)
        @test_throws ArgumentError plot_parameter_surface(pt, :x; group = :nope)
        @test_throws ArgumentError plot_parameter_surface(pt, :x; facet = :nope)
        @test_throws ArgumentError plot_parameter_surface(pt, :x; dpar = :rho12)
        @test_throws ArgumentError plot_parameter_surface(pt, :x; type = :link)
        @test_throws ArgumentError plot_parameter_surface(pt, :x; dpar = Symbol[])
        @test_throws ArgumentError plot_parameter_surface(pt, :x; line = false, point = false)
        @test_throws ArgumentError plot_parameter_surface(pt, :x; interval = "yes")
        @test_throws ArgumentError plot_parameter_surface(pt, :x; conf_int = true)
        @test_throws ArgumentError plot_parameter_surface(merge(pt, (; conf_low = pt.estimate)), :x)
        miss = (; dpar = pt.dpar, type = pt.type, estimate = pt.estimate, x = pt.x)
        @test_throws ArgumentError plot_parameter_surface(miss, :x)
        @test_throws ArgumentError plot_parameter_surface(merge(pt, (; estimate = string.(pt.estimate))), :x)
    end

    @testset "composition with predict_parameters(format = :table) when available" begin
        if any(:format in Base.kwarg_decl(m) for m in methods(predict_parameters))
            rng = MersenneTwister(5)
            n = 80
            xx = randn(rng, n)
            yy = 1 .+ 0.5 .* xx .+ randn(rng, n)
            fit = drm(bf(@formula(yy ~ xx), @formula(sigma ~ xx)), Gaussian(); data = (; xx, yy))
            grid = (; xx = collect(range(-2, 2; length = 9)))
            tab = predict_parameters(fit, grid; format = :table)
            out = plot_parameter_surface(tab, :xx)
            @test out.estimate == tab.estimate
            @test length(out.x) == 18
            @test out.draw_interval == falses(18)
        else
            @test_skip "predict_parameters(format = :table) not present (D19 patch not applied)"
        end
    end
end
