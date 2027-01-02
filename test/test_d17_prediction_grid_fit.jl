using Test
using Random
using DRModels
using Statistics

@testset "D17 prediction_grid" begin
    @testset "NamedTuple overload is unchanged" begin
        ref = (; x = [1.0, 3.0], group = ["b", "a"], flag = true)
        @test prediction_grid(ref; n = 0) == (; x = [2.0], group = ["b"], flag = [true])
        @test prediction_grid(ref; group = ["a", "b"], z = 1:2) ==
            (; group = ["a", "b", "a", "b"], z = [1, 1, 2, 2],
               x = fill(2.0, 4), flag = fill(true, 4))
    end

    rng = MersenneTwister(17)
    x = repeat([-2.0, -1.0, 1.0, 3.0], 24)
    group = repeat(["b", "a", "c"], 32)
    z = randn(rng, length(x))
    y = 1.0 .+ 0.6 .* x .+ 0.4 .* (group .== "b") .+
        exp.(0.2 .* (group .== "c") .+ 0.15 .* abs.(z)) .* randn(rng, length(x))
    data = (; y, z, group, x, abs = zeros(length(x)))
    formula = bf(@formula(y ~ x + group), @formula(sigma ~ abs(z) + group))
    fit = DRModels.drm(formula, Gaussian(); data = data)

    @testset "Mean reference" begin
        @test prediction_grid(fit, data) == (; x = [mean(x)], group = ["b"], z = [mean(z)])
        @test prediction_grid(fit, data; focal = "x", n = 3) ==
            (; x = [-2.0, 0.5, 3.0], group = fill("b", 3), z = fill(mean(z), 3))
        @test prediction_grid(fit, data; focal = (:group, "group"), condition = Dict("z" => [0.25])) ==
            (; x = fill(mean(x), 3), group = ["b", "a", "c"], z = fill(0.25, 3))
        @test prediction_grid(fit, data; focal = :group, at = (; group = "a")).group == ["a"]

        partial = (; x = [missing, Inf, 2.0, NaN, -3.0, -Inf, 2.0],
                    group = [missing, "b", "a", "b", "c", "a", "b"])
        @test prediction_grid(fit, partial; focal = :x, n = 2) ==
            (; x = [-3.0, 2.0], group = ["b", "b"])
        @test prediction_grid(fit, partial; focal = :x, n = 1).x == [-3.0]
        @test prediction_grid(fit, partial; focal = :group, condition = (; x = 0.0)).group ==
            ["b", "a", "c"]
        @test prediction_grid(fit, (; x = [true, missing, false, true]); focal = :x, n = 1) ==
            (; x = [false, true])
    end

    @testset "Empirical rows" begin
        idx = [3, 1, 2]
        rows = [(; x = x[i], group = group[i], z = z[i]) for i in idx]
        @test prediction_grid(fit, rows; margin = :empirical) ==
            (; x = x[idx], group = group[idx], z = z[idx])
        grid = prediction_grid(fit, rows; focal = :x, at = Dict("x" => [2.0, -1.0]),
                               margin = :empirical)
        @test grid == (; x = repeat([2.0, -1.0]; inner = 3),
                        group = repeat(group[idx], 2), z = repeat(z[idx], 2))
        @test prediction_grid(fit, rows; focal = :x, at = (; x = [2.0, -1.0]),
                              condition = (; group = "a"), margin = :empirical,
                              weights = :proportional) == merge(grid, (; group = fill("a", 6)))
        @test prediction_grid(fit, rows; focal = :x, at = (; x = [2.0, -1.0]),
                              margin = :empirical, weights = :proportional) == grid
    end

    @testset "Prediction composition" begin
        grid = prediction_grid(fit, data; focal = ["x", "group"],
                               at = (; x = [-3.0, 4.0], group = ["c", "a"]),
                               condition = (; z = 0.25))
        manual = (; x = [-3.0, 4.0, -3.0, 4.0], group = ["c", "c", "a", "a"], z = fill(0.25, 4))
        @test grid == manual
        @test DRModels.predict(fit, grid) == DRModels.predict(fit, manual)
        params = DRModels.predict_parameters(fit, grid)
        @test params == DRModels.predict_parameters(fit, manual)
        @test length(params[:mu]) == length(params[:sigma]) == 4
        @test all(isfinite, params[:mu])
        @test all(v -> isfinite(v) && v > 0, params[:sigma])
    end

    @testset "Grouping columns are left out, as in drmTMB" begin
        n = 120
        id = repeat(1:10, inner = 12)
        g2 = repeat(["u", "v", "w"], 40)
        xr = randn(rng, n)
        s = randn(rng, n)
        w = collect(range(-1, 1; length = 10))[id]
        u = randn(rng, 10)
        yr = 1.0 .+ 0.5 .* xr .+ u[id] .+ 0.3 .* randn(rng, n)
        d = (; y = yr, x = xr, s, w, id, g2)
        s1 = @formula(sigma ~ 1)
        cases = [
            (bf(@formula(y ~ x + (1 | id)), s1), (:x,)),
            (bf(@formula(y ~ x + (1 | id) + (1 | g2)), s1), (:x,)),
            (bf(@formula(y ~ x + (1 + s | id)), s1), (:x,)),
            (bf(@formula(y ~ x + (0 + s | id)), s1), (:x,)),
            (bf(@formula(y ~ x + (1 | id)), s1, @formula(sd(id) ~ w)), (:x, :w)),
            # a grouping column that is also a fixed predictor stays
            (bf(@formula(y ~ x + g2 + (1 | g2)), s1), (:x, :g2)),
        ]
        for (form, names) in cases
            m = DRModels.drm(form, Gaussian(); data = d)
            for kw in ((;), (; focal = :x, n = 4), (; margin = :empirical))
                grid = prediction_grid(m, d; kw...)
                @test keys(grid) == names
                @test DRModels.predict(m, grid) == DRModels.predict(m, merge(grid, (; id = fill(1, length(grid.x)))))
                params = DRModels.predict_parameters(m, grid)
                @test all(isfinite, params[:mu])
            end
            @test_throws ArgumentError prediction_grid(m, d; focal = :id)
        end
    end

    @testset "Validation" begin
        @test_throws ArgumentError prediction_grid(fit, data; margin = :other)
        @test_throws ArgumentError prediction_grid(fit, data; weights = :other)
        @test_throws ArgumentError prediction_grid(fit, data; n = 0)
        @test_throws ArgumentError prediction_grid(fit, 42)
        @test_throws ArgumentError prediction_grid(fit, (; x = Float64[]))
        for name in (:y, :abs, :unknown, "")
            @test_throws ArgumentError prediction_grid(fit, data; focal = name)
        end
        @test_throws ArgumentError prediction_grid(fit, data; focal = 1)
        @test_throws ArgumentError prediction_grid(fit, data; focal = [:x, missing])
        @test_throws ArgumentError prediction_grid(fit, (; x); focal = :z)
        @test_throws ArgumentError prediction_grid(fit, data; focal = :x, at = [1.0])
        @test_throws ArgumentError prediction_grid(fit, data; focal = :x, at = Dict(1 => [1.0]))
        @test_throws ArgumentError prediction_grid(fit, data; focal = :x, at = (; z = [1.0]))
        @test_throws ArgumentError prediction_grid(fit, data; at = (; unknown = [1.0]))
        for values in (Float64[], missing, [1.0, missing])
            @test_throws ArgumentError prediction_grid(fit, data; focal = :x, at = (; x = values))
        end
        @test_throws ArgumentError prediction_grid(fit, data; focal = :group, at = (; group = ["a", "new"]))
        @test_throws ArgumentError prediction_grid(fit, data; condition = [:x => 1.0])
        @test_throws ArgumentError prediction_grid(fit, data; condition = Dict(1 => 1.0))
        @test_throws ArgumentError prediction_grid(fit, data; condition = (; y = 1.0))
        @test_throws ArgumentError prediction_grid(fit, data; focal = :x, condition = (; x = 1.0))
        for value in (Float64[], [1.0, 2.0], (1.0,), fill(1.0, 1, 1), [[1.0]])
            @test_throws ArgumentError prediction_grid(fit, data; condition = (; x = value))
        end
    end
end
