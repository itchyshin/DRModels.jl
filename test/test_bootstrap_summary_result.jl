using Test
using Random: Xoshiro
using DRModels: @formula, Gaussian, Poisson, bf, bootstrap_result, bootstrap_summary, drm

# Rows are compared with `isequal`, not `==`: fewer than 10 kept refits give NaN
# limits (#1650), and `NaN == NaN` is false.
@testset "bootstrap_summary extracts stored bootstrap_result summaries" begin
    # Deterministic location-scale data with a categorical mean predictor.
    i = collect(1:72)
    x = collect(range(-1.0, 1.0; length=length(i)))
    z = cos.(0.37 .* i)
    f = [isodd(j) ? "A" : "B" for j in i]
    noise = sin.(1.71 .* i) .+ 0.45 .* cos.(2.39 .* i)
    y = 1.2 .+ 0.7 .* x .+ 0.35 .* (f .== "B") .+ exp.(-0.3 .+ 0.25 .* z) .* noise
    d = (; y, x, f, z)
    formula = bf(@formula(y ~ x + f), @formula(sigma ~ z))

    @testset "Gaussian formula result and existing formula API" begin
        res = bootstrap_result(
            formula, Gaussian(); data = d, B = 10, rng = Xoshiro(20261223)
        )
        @test res.attempted == 10
        @test !isempty(res.summary)
        @test bootstrap_summary(res) === res.summary
        @test isequal(bootstrap_summary(res), res.summary)

        # Replaying the same seed through the existing API must give the same rows.
        rows = bootstrap_summary(
            formula, Gaussian(); data = d, B = 10, rng = Xoshiro(20261223)
        )
        @test isequal(rows, res.summary)
        @test isequal(rows, bootstrap_summary(res))
    end

    @testset "Gaussian fit result and existing fit API" begin
        fit = drm(formula, Gaussian(); data = d)
        res = bootstrap_result(fit; data = d, B = 8, rng = Xoshiro(20261224))
        @test res.attempted == 8
        @test !isempty(res.summary)
        # Below the floor: no limits, but the standard error stays.
        @test all(r -> isnan(r.lower) && isnan(r.upper), res.summary)
        @test all(r -> isfinite(r.std_error), res.summary)
        @test bootstrap_summary(res) === res.summary
        @test isequal(bootstrap_summary(res), res.summary)

        rows = bootstrap_summary(fit; data = d, B = 8, rng = Xoshiro(20261224))
        @test isequal(rows, res.summary)
        @test isequal(rows, bootstrap_summary(res))
    end

    @testset "Poisson result" begin
        counts = [1 + mod(7 * j, 5) + (j > 36 ? 1 : 0) for j in i]
        dp = (; y = counts, x)
        poisson_formula = bf(@formula(y ~ x))
        res = bootstrap_result(
            poisson_formula, Poisson(); data = dp, B = 6, rng = Xoshiro(20261225)
        )
        @test res.attempted == 6
        @test !isempty(res.summary)
        # Below the floor: no limits, but the standard error stays.
        @test all(r -> isnan(r.lower) && isnan(r.upper), res.summary)
        @test all(r -> isfinite(r.std_error), res.summary)
        @test bootstrap_summary(res) === res.summary
        @test isequal(bootstrap_summary(res), res.summary)
        rows = bootstrap_summary(
            poisson_formula, Poisson(); data = dp, B = 6, rng = Xoshiro(20261225)
        )
        @test isequal(rows, res.summary)
    end

    @testset "NamedTuple validation" begin
        for invalid in ((; a = 1), (; summary = 42), (; summary = nothing),
                        (; summary = (1, 2)), (; summary = zeros(2, 2)))
            err = try
                bootstrap_summary(invalid)
                nothing
            catch ex
                ex
            end
            @test err isa ArgumentError
            if err isa ArgumentError
                @test occursin("bootstrap_result", sprint(showerror, err))
            end
        end

        # Accept AbstractVector implementations without materializing a copy.
        rows = [(estimate = 1.0,), (estimate = 2.0,)]
        stored = view(rows, 1:1)
        @test bootstrap_summary((; summary = stored)) === stored
        empty_rows = NamedTuple[]
        @test bootstrap_summary((; summary = empty_rows)) === empty_rows
    end
end
