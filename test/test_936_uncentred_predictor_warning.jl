# refs #936, #1649: a predictor with a large mean and a small spread (`year`, not centred)
# makes the raw Hessian look singular, because its smallest to largest eigenvalue ratio
# depends on units and origin. The fit is ordinary, so there is nothing to warn about.
using DRModels
using Test, LinearAlgebra, Logging, Random
import Distributions

@testset "an uncentred predictor is not a singular Hessian (#936)" begin
    singular(logs) = [r for r in logs if occursin("numerically singular", string(r.message))]
    function fitted_with_logs(form, fam, data)
        logger = Test.TestLogger(min_level = Logging.Warn)
        fit = with_logger(() -> drm(form, fam; data), logger)
        return fit, singular(logger.logs)
    end
    rng = MersenneTwister(1649)
    n = 240
    g = repeat(1:24, 10)
    year = Float64.(rand(rng, 1990:2020, n))
    eta = 0.6 .+ 0.02 .* (year .- 2005) .+ (0.5 .* randn(rng, 24))[g]
    y = eta .+ 0.7 .* randn(rng, n)
    d = (; g, year, y, centred = year .- 2005, pos = exp.(y),
         count = [rand(rng, Distributions.Poisson(exp(e))) for e in eta],
         bin = [rand(rng) < 1 / (1 + exp(0.6 - e)) ? 1 : 0 for e in eta],
         copy = year .+ 1e-6 .* randn(rng, n),
         big = 1e4 .* year, bigcopy = 1e4 .* year .+ 0.1 .* randn(rng, n))

    @testset "$(nameof(typeof(fam)))" for (fam, raw, centred) in (
            (Gaussian(), bf(@formula(y ~ year)), bf(@formula(y ~ centred))),
            (Gaussian(), bf(@formula(y ~ year + (1 | g))), bf(@formula(y ~ centred + (1 | g)))),
            (Gaussian(), bf(@formula(y ~ year), @formula(sigma ~ year)),
             bf(@formula(y ~ centred), @formula(sigma ~ centred))),
            # The fixed-effect fit that starts this route flagged the slant because of `year`.
            (SkewNormal(), bf(@formula(y ~ year + (1 | g))), bf(@formula(y ~ centred + (1 | g)))),
            (Gamma(), bf(@formula(pos ~ year)), bf(@formula(pos ~ centred))),
            (Poisson(), bf(@formula(count ~ year + (1 | g))), bf(@formula(count ~ centred + (1 | g)))),
            (Binomial(), bf(@formula(bin ~ year)), bf(@formula(bin ~ centred))))
        fit, warned = fitted_with_logs(raw, fam, d)
        @test isempty(warned)
        @test is_converged(fit)
        # The same model as with the centred predictor: same slope and same slope SE.
        ref, _ = fitted_with_logs(centred, fam, d)
        @test stderror(fit)[2] ≈ stderror(ref)[2] rtol = 1e-4
    end

    @testset "a real singular Hessian still warns" begin
        # Two predictors that cannot be told apart, in ordinary and in large units.
        for (form, fam) in ((bf(@formula(y ~ year + copy)), Gaussian()),
                            (bf(@formula(count ~ year + copy)), Poisson()),
                            (bf(@formula(y ~ big + bigcopy)), Gaussian()))
            _, warned = fitted_with_logs(form, fam, d)
            @test length(warned) == 1
        end
        # A variance boundary beside an uncentred predictor: no overdispersion to estimate.
        under = merge(d, (; count = [2 + mod(i, 2) for i in 1:n]))
        fit, warned = fitted_with_logs(bf(@formula(count ~ year)), NegBinomial2(), under)
        @test length(warned) == 1 && isnan(stderror(fit)[3])
    end

    @testset "the guard itself" begin
        X = hcat(ones(n), year)
        H = X' * X
        V = @test_logs DRModels._vcov_from_hessian(H)
        T = [1.0 -2005.0; 0.0 1.0]      # (1, centred) = (1, year) * T
        @test V ≈ T * inv(T' * H * T) * T' rtol = 1e-6
        X3 = hcat(X, year .+ 1e-6 .* randn(rng, n))
        @test_logs (:warn, r"numerically singular") DRModels._vcov_from_hessian(X3' * X3)
        # A saddle is not hidden by the rescaling.
        S = [1.0 1.0; 1.0 0.9]
        @test all(isnan, @test_logs (:warn, r"not positive definite") DRModels._vcov_from_hessian(S))
    end

    # refs #1649, second check. Unit diagonal removes the units of a predictor, not its
    # origin: with sd / mean below about 3.5e-4 the predictor is nearly proportional to the
    # intercept column and the unit-diagonal Hessian is still under the cut. The intercept
    # of the block is swept out first, which centres the predictor.
    @testset "the origin of a predictor" begin
        m = 240
        # `Dates.value(Date(2022, 1, 1)) == 738156`: the days of one year as `Dates.value`.
        sets = (("two adjacent years", Float64.(rand(rng, 2023:2024, m))),
                ("Dates.value over one year", 738156.0 .+ rand(rng, 0:364, m)))
        @testset "$label" for (label, t) in sets
            c = t .- sum(t) / m
            sd = sqrt(sum(abs2, c) / m)
            eta = 0.6 .+ 0.3 .* c ./ sd
            y = eta .+ 0.7 .* randn(rng, m)
            e = (; t, c, y, pos = exp.(y), f = repeat(["a", "b", "c", "d"], 60),
                 count = [rand(rng, Distributions.Poisson(exp(v))) for v in eta],
                 copy = t .+ 1e-6 .* sd .* randn(rng, m))
            @testset "$(nameof(typeof(fam)))" for (fam, raw, centred, twice) in (
                    (Gaussian(), bf(@formula(y ~ t)), bf(@formula(y ~ c)), bf(@formula(y ~ t + copy))),
                    (Poisson(), bf(@formula(count ~ t)), bf(@formula(count ~ c)),
                     bf(@formula(count ~ t + copy))),
                    (Gamma(), bf(@formula(pos ~ t)), bf(@formula(pos ~ c)), bf(@formula(pos ~ t + copy))))
                fit, warned = fitted_with_logs(raw, fam, e)
                @test isempty(warned)
                ref, _ = fitted_with_logs(centred, fam, e)
                @test stderror(fit)[2] ≈ stderror(ref)[2] rtol = 1e-4
                @test all(isfinite, stderror(fit))
                # True collinearity of two predictors that are not centred still warns.
                _, warned = fitted_with_logs(twice, fam, e)
                @test length(warned) == 1
            end
            # Without an intercept there is nothing to sweep. One predictor alone is not
            # singular; beside a copy of itself it is.
            _, warned = fitted_with_logs(bf(@formula(y ~ 0 + t)), Gaussian(), e)
            @test isempty(warned)
            _, warned = fitted_with_logs(bf(@formula(y ~ 0 + t + copy)), Gaussian(), e)
            @test length(warned) == 1
            # Known limit: the columns of a factor add up to the intercept column, but no
            # coordinate is named as one, so this ordinary fit still warns.
            _, warned = fitted_with_logs(bf(@formula(y ~ 0 + f + t)), Gaussian(), e)
            @test_broken isempty(warned)
        end

        t = sets[1][2]
        X = hcat(ones(m), t)
        H = X' * X
        # A bare matrix does not say which coordinate is the intercept.
        @test_logs (:warn, r"numerically singular") DRModels._vcov_from_hessian(H)
        @test DRModels._inverse_if_unit_diagonal_regular(H) === nothing
        V = DRModels._inverse_if_unit_diagonal_regular(H, [1 => [2]])
        T = [1.0 -sum(t)/m; 0.0 1.0]      # (1, centred) = (1, t) * T
        @test V ≈ T * inv(T' * H * T) * T' rtol = 1e-6
        # Still singular once centred: a copy of the predictor, and a constant column.
        X3 = hcat(X, t .+ 1e-6 .* randn(rng, m))
        @test DRModels._inverse_if_unit_diagonal_regular(X3' * X3, [1 => [2, 3]]) === nothing
        Xc = hcat(ones(m), fill(2023.0, m))
        @test DRModels._inverse_if_unit_diagonal_regular(Xc' * Xc, [1 => [2]]) === nothing
    end
end
