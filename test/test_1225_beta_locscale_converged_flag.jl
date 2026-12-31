# #1225 / #1050: the fixed-effect Beta location-scale route must not report
# `converged = true` when the fit stopped far from stationary. Data: agridat
# wedderburn.barley, frozen in test/fixtures/beta_locscale_1225. The likelihood has
# no maximum (test_1225_beta_locscale_clamp_warning.jl).
using DRModels
using Test
using DelimitedFiles
using Logging

function _barley_1225_flag()
    m, h = readdlm(joinpath(@__DIR__, "fixtures", "beta_locscale_1225", "wedderburn_barley.csv"),
                   ',', Any; header = true)
    nm = String.(vec(h))
    col(n) = m[:, findfirst(==(n), nm)]
    y = Float64.(col("y")); n = length(y)
    return (; y = (y ./ 100 .* (n - 1) .+ 0.5) ./ n,
            site = String.(col("site")), gen = String.(col("gen")))
end

@testset "#1225 Beta location-scale converged flag (unit-free)" begin
    d = _barley_1225_flag()
    quiet(f) = with_logger(f, NullLogger())

    # sigma ~ site: stalls with max|grad| ~ 5e4, so it must not be called converged.
    fm = bf(@formula(y ~ site + gen), @formula(sigma ~ site))
    fit = quiet(() -> drm(fm, Beta(); data = d))
    @test maximum(abs, gradient(fit)) > 1.0
    @test !fit.converged

    fit5 = quiet(() -> drm(fm, Beta(); data = d, control = DRMControl(multi_start = 5)))
    @test maximum(abs, gradient(fit5)) > 1.0
    @test !fit5.converged
    # The multi-start search still reaches the higher point the default start misses.
    @test loglik(fit5) > 241.5

    # Control: sigma ~ 1 is a clean stationary fit and stays converged.
    fm0 = bf(@formula(y ~ site + gen), @formula(sigma ~ 1))
    fit0 = quiet(() -> drm(fm0, Beta(); data = d))
    @test maximum(abs, gradient(fit0)) < 1e-4
    @test fit0.converged

    @testset "changing predictor units preserves the reported flag" begin
        # Each predictor level has the same complementary pair with y(1-y) = exp(-2),
        # so zero mean coefficients and precision 2 give a stationary point.
        lo = (1 - sqrt(1 - 4 * exp(-2))) / 2
        y = [lo, 1 - lo, lo, 1 - lo]
        x = [-1.0, -1.0, 1.0, 1.0]
        fm_units = bf(@formula(y ~ x), @formula(sigma ~ 1))

        # Perturb the slope, then evaluate the same point in each set of units.
        # Both starts satisfy Optim's g_tol, so it stops without taking a step.
        function fit_in_units(c)
            start = [0.0, 2.0^-24 / c, -0.5 * log(2)]
            fit = quiet(() -> drm(fm_units, Beta(); data = (; y, x = c .* x),
                                  g_tol = 1e-2, control = DRMControl(start = copy(start))))
            @test fit.theta == start
            return fit
        end
        base = fit_in_units(1.0)
        scaled = fit_in_units(2048.0)
        @test maximum(abs, gradient(base)) < 1e-4 < maximum(abs, gradient(scaled))
        @test base.converged == scaled.converged == true
    end

    @testset "converging on the last allowed iteration counts as converged" begin
        capped(k) = quiet(() -> drm(fm0, Beta(); data = d, control = DRMControl(maxit = k)))
        free = capped(1000)
        k = niterations(free)
        @test free.converged && 1 < k < 1000
        last = capped(k)
        @test niterations(last) == k && last.theta == free.theta
        @test last.converged
        @test !capped(2).converged          # stopped by the cap, far from stationary
    end
end
