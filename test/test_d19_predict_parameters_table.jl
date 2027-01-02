using Test
using Random
using DRModels
using StatsModels: @formula
using Tables

const _D19_POINT_COLUMNS = (:row, :row_label, :dpar, :component, :type, :estimate,
                            :conf_status, :interval_source)

function _d19_check_point_table(table, points, ordered, scale)
    @test Tables.istable(typeof(table))
    @test keys(table)[1:8] == _D19_POINT_COLUMNS
    @test map(typeof, values(table)[1:8]) ==
        (Vector{Int}, Vector{String}, Vector{Symbol}, Vector{String},
         Vector{Symbol}, Vector{Float64}, Vector{String}, Vector{String})
    n = length(points[first(ordered)])
    row = repeat(collect(1:n), length(ordered))
    @test all(length(col) == length(row) for col in values(table))
    @test table.row == row
    @test table.row_label == string.(row)
    @test table.dpar == repeat(ordered; inner = n)
    @test table.type == fill(scale, length(row))
    @test table.estimate == vcat((points[p] for p in ordered)...)
    @test table.conf_status == fill("not_requested", length(row))
    @test table.interval_source == fill("not_available", length(row))
end

@testset "D19 predict_parameters point tables" begin
    rng = MersenneTwister(1919)
    n = 100
    x = randn(rng, n)
    z = randn(rng, n)
    e1 = randn(rng, n)
    e2 = randn(rng, n)
    y = @. 0.9 + 0.7 * x + exp(-0.2 + 0.2 * z) * e1
    nd = (x = [-0.8, 0.2, 1.3], z = [0.4, -0.2, 0.9])

    @testset "Gaussian location-scale and legacy standard errors" begin
        f = bf(@formula(y ~ x), @formula(sigma ~ z))
        fit = drm(f, Gaussian(); data = (; y, x, z))
        point = predict_parameters(fit, nd)
        @test point isa Dict{Symbol,Vector{Float64}}
        @test Set(keys(point)) == Set((:mu, :sigma))
        @test point == predict_parameters(fit, nd; format = :dict, include_newdata = false)

        for scale in (:response, :link)
            points = predict_parameters(fit, nd; type = scale)
            ses = predict_parameters(fit, nd; type = scale, se = true)
            @test ses isa Dict{Symbol,NamedTuple}
            @test Set(keys(ses)) == Set(keys(points))
            V = DRModels.vcov(fit)
            for (p, covariate) in ((:mu, nd.x), (:sigma, nd.z))
                X = hcat(ones(length(covariate)), covariate)
                r = only(r for (block, r) in fit.blocks if block === p)
                eta = X * DRModels.coef(fit, p)
                expected = p === :sigma && scale === :response ? exp.(eta) : eta
                expected_se = sqrt.(max.(vec(sum((X * V[r, r]) .* X; dims = 2)), 0.0))
                p === :sigma && scale === :response && (expected_se .*= expected)
                @test points[p] ≈ expected
                @test keys(ses[p]) == (:value, :se)
                @test ses[p].value == points[p]
                @test ses[p].se ≈ expected_se
            end
            table = predict_parameters(fit, nd; type = scale, format = :table)
            _d19_check_point_table(table, points, [:mu, :sigma], scale)
            @test keys(table) == (_D19_POINT_COLUMNS..., :x, :z)
            @test table.component == repeat(["location", "distributional-scale"]; inner = 3)
            @test table.x == repeat(nd.x, 2)
            @test table.z == repeat(nd.z, 2)
        end

        subset = predict_parameters(fit, nd; format = :table, dpar = :sigma,
                                    include_newdata = false)
        _d19_check_point_table(subset, point, [:sigma], :response)
        @test keys(subset) == _D19_POINT_COLUMNS
        reordered = predict_parameters(fit, nd; format = :table, dpar = ("sigma", :mu, :sigma))
        _d19_check_point_table(reordered, point, [:mu, :sigma], :response)

        collision = (; nd..., row = [7, 8, 9], newdata_row = ["a", "b", "c"],
                     newdata_row_1 = [true, false, true], std_error = [4, 5, 6],
                     conf_status = ["x", "y", "z"])
        renamed = predict_parameters(fit, collision; format = :table)
        _d19_check_point_table(renamed, point, [:mu, :sigma], :response)
        @test keys(renamed) == (_D19_POINT_COLUMNS..., :x, :z, :newdata_row,
                                :newdata_row_2, :newdata_row_1, :newdata_std_error,
                                :newdata_conf_status)
        @test renamed.newdata_row == repeat(collision.row, 2)
        @test renamed.newdata_row_2 == repeat(collision.newdata_row, 2)
        @test renamed.newdata_row_1 == repeat(collision.newdata_row_1, 2)
        @test renamed.newdata_std_error == repeat(collision.std_error, 2)
        @test renamed.newdata_conf_status == repeat(collision.conf_status, 2)

        @test_throws ArgumentError predict_parameters(fit, nd; format = :wide)
        @test_throws ArgumentError predict_parameters(fit, nd; dpar = :mu)
        @test_throws ArgumentError predict_parameters(fit, nd; format = :table, se = true)
        for invalid in (:rho12, [:mu, :unknown], Symbol[], (), "")
            @test_throws ArgumentError predict_parameters(fit, nd; format = :table, dpar = invalid)
        end
    end

    @testset "Bivariate Gaussian" begin
        y1 = y
        y2 = @. -0.4 + 0.3 * x + exp(0.1 - 0.15 * z) * (0.4 * e1 + sqrt(0.84) * e2)
        f = bf(; mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ z),
               sigma2 = @formula(sigma2 ~ z), rho12 = @formula(rho12 ~ 1))
        fit = drm(f, Gaussian(); data = (; y1, y2, x, z), control = DRMControl(se = false))
        components = Dict(:mu1 => "location", :mu2 => "location",
                          :sigma1 => "distributional-scale", :sigma2 => "distributional-scale",
                          :rho12 => "residual-correlation")
        for scale in (:response, :link)
            points = predict_parameters(fit, nd; type = scale)
            @test points isa Dict{Symbol,Vector{Float64}}
            @test Set(keys(points)) == Set(keys(components))
            ordered = [p for (p, _) in fit.blocks if haskey(points, p)]
            table = predict_parameters(fit, nd; format = :table, type = scale,
                                       include_newdata = false)
            _d19_check_point_table(table, points, ordered, scale)
            @test keys(table) == _D19_POINT_COLUMNS
            @test table.component == [components[p] for p in table.dpar]
        end
    end

    # Tweedie and Binomial dispatch to their own predict_parameters methods
    # (src/tweedie.jl, src/binomial_sd_regression.jl), which forward the table
    # keywords. Check the default dictionary contract, the table, dpar
    # selection, and the se = true rejection on both.
    function _d19_check_family_methods(fit, nd; expect)
        default_pts = predict_parameters(fit, nd)
        @test default_pts isa Dict{Symbol,Vector{Float64}}
        @test expect ⊆ Set(keys(default_pts))
        dict_pts = predict_parameters(fit, nd; format = :dict)
        @test dict_pts isa Dict{Symbol,Vector{Float64}}
        @test dict_pts == default_pts
        @test predict_parameters(fit, nd; format = :dict, include_newdata = false) == default_pts

        ses = predict_parameters(fit, nd; se = true)
        @test ses isa Dict{Symbol,NamedTuple}
        ses_dict = predict_parameters(fit, nd; se = true, format = :dict)
        @test ses_dict isa Dict{Symbol,NamedTuple}
        @test keys(ses_dict) == keys(ses)
        for p in keys(ses)
            @test ses_dict[p].value == ses[p].value
            @test ses_dict[p].se == ses[p].se
        end

        for scale in (:response, :link)
            points = predict_parameters(fit, nd; type = scale)
            @test predict_parameters(fit, nd; type = scale, format = :dict) == points
            ordered = [p for (p, _) in fit.blocks if haskey(points, p)]
            append!(ordered, sort!(setdiff(collect(keys(points)), ordered)))

            table = predict_parameters(fit, nd; type = scale, format = :table)
            _d19_check_point_table(table, points, ordered, scale)
            @test keys(table) == (_D19_POINT_COLUMNS..., keys(nd)...)
            for c in keys(nd)
                @test getproperty(table, c) == repeat(collect(getproperty(nd, c)), length(ordered))
            end

            bare = predict_parameters(fit, nd; type = scale, format = :table, include_newdata = false)
            _d19_check_point_table(bare, points, ordered, scale)
            @test keys(bare) == _D19_POINT_COLUMNS

            for p in ordered
                one = predict_parameters(fit, nd; type = scale, format = :table, dpar = p,
                                         include_newdata = false)
                _d19_check_point_table(one, points, [p], scale)
                @test all(==(p), one.dpar)
            end
            two = ordered[end:-1:max(end - 1, 1)]
            sel = predict_parameters(fit, nd; type = scale, format = :table,
                                     dpar = Tuple(string.(two)), include_newdata = false)
            expected_order = [p for p in ordered if p in two]
            _d19_check_point_table(sel, points, expected_order, scale)

            @test_throws ArgumentError predict_parameters(fit, nd; type = scale, format = :table, se = true)
        end
        @test_throws ArgumentError predict_parameters(fit, nd; format = :table, dpar = :not_a_parameter)
        @test_throws ArgumentError predict_parameters(fit, nd; dpar = first(expect))
        @test_throws ArgumentError predict_parameters(fit, nd; format = :wide)
    end

    @testset "Tweedie method (src/tweedie.jl)" begin
        rng_t = MersenneTwister(19191)
        nt = 240
        xt = randn(rng_t, nt)
        mut = exp.(0.3 .+ 0.4 .* xt)
        function _d19_rpois(rng, lam)
            L = exp(-lam); s = L; u = rand(rng); k = 0
            while u > s
                k += 1
                L *= lam / k
                s += L
            end
            return k
        end
        yt = map(mut) do m
            phi, pw = 0.6^2, 1.5
            c0 = _d19_rpois(rng_t, m^(2 - pw) / (phi * (2 - pw)))
            c0 == 0 && return 0.0
            shape = c0 * (2 - pw) / (pw - 1)
            scale = phi * (pw - 1) * m^(pw - 1)
            return rand(rng_t, DRModels.Distributions.Gamma(shape, scale))
        end
        ft = bf(@formula(yt ~ xt), @formula(sigma ~ 1), @formula(nu ~ 1))
        fitt = drm(ft, Tweedie(); data = (; yt, xt))
        ndt = (xt = [-1.0, 0.0, 0.5, 1.2],)
        _d19_check_family_methods(fitt, ndt; expect = Set((:mu, :sigma, :nu)))
        tbl = predict_parameters(fitt, ndt; format = :table, include_newdata = false)
        @test Set(tbl.component) ⊆ Set(["location", "distributional-scale", "shape",
                                       "distributional-parameter"])
    end

    @testset "Binomial SD-regression method (src/binomial_sd_regression.jl)" begin
        rng_b = MersenneTwister(2026101717)
        G, m, trials = 28, 8, 12
        g = repeat(1:G, inner = m)
        zgroup = repeat([0.0, 1.0], inner = G ÷ 2)
        z = zgroup[g]
        zfactor = ifelse.(z .== 0, "low", "high")
        xb = randn(rng_b, length(g))
        b = exp.(-0.5 .+ 0.5 .* zgroup) .* randn(rng_b, G)
        pb = 1.0 ./ (1.0 .+ exp.(-(0.1 .+ 0.4 .* xb .+ b[g])))
        successes = Float64.([count(rand(rng_b) < pi_ for _ in 1:trials) for pi_ in pb])
        datb = (; successes, failures = Float64.(trials) .- successes, xb, zfactor, g)
        fitb = drm(bf(@formula(cbind(successes, failures) ~ xb + (1 | g)),
                      @formula(sd(g) ~ zfactor)), Binomial(); data = datb)
        ndb = (xb = datb.xb[1:12], zfactor = datb.zfactor[1:12], g = datb.g[1:12])
        _d19_check_family_methods(fitb, ndb; expect = Set((:mu, :sd)))
        tbl = predict_parameters(fitb, ndb; format = :table, dpar = :sd, include_newdata = false)
        @test all(==("random-effect-sd-model"), tbl.component)
        @test tbl.estimate ≈ predict_parameters(fitb, ndb)[:sd]
    end
end
