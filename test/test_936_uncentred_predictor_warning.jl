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
end
