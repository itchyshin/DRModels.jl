# The boundary flag of the Hessian guard does not depend on units (DRModels.jl#1383).
#
# A coordinate is flagged only for a real boundary or non-identification, never because a
# covariate or the response is measured in large or small units. The criterion
# (`_flat_units_free`, src/vcov_guard.jl): a coordinate that carries the units of a
# covariate or of the response is not flagged for being small next to another
# coordinate (it is flagged only when its curvature is exactly zero, or, for a coefficient
# in a log or logit block, per unit of its own design column); every other coordinate is
# flagged when its curvature is at most 3e-8 times the number of observations.

using DRModels
using Test
using Random
using LinearAlgebra
using Logging
using StableRNGs
import Distributions

const _DVS = DRModels

_quiet(f) = Logging.with_logger(f, Logging.NullLogger())

@testset "scale-free boundary flag" begin
    @testset "unit: the criterion on matrices" begin
        unit = [true, true, false, false]
        # a covariate in units of 1e5 (curvature 1e13 next to 1e3): nothing is flagged
        H = Diagonal([4.0e3, 4.0e13, 480.0, 96.0])
        @test _DVS._flat_units_free(H, unit, 240) == Int[]
        # the same covariate in units of 1e-5 (curvature 1e-7): nothing is flagged
        H = Diagonal([4.0e3, 4.0e-7, 480.0, 96.0])
        @test _DVS._flat_units_free(H, unit, 240) == Int[]
        # a flat dimensionless coordinate is flagged, whatever the units of the others
        for u in (1e-5, 1.0, 1e5)
            H = Diagonal([4.0e3 * u^2, 4.0e3 / u^2, 480.0, 9.85e-16])
            @test _DVS._flat_units_free(H, unit, 240) == [4]
        end
        # a coordinate with exactly zero curvature is flagged whatever its kind
        @test _DVS._flat_units_free(Diagonal([4.0e3, 0.0, 480.0, 96.0]), unit, 240) == [2]
        @test _DVS._flat_units_free(zeros(4, 4), unit, 240) == [1, 2, 3, 4]
        # the number of observations is the reference for a dimensionless coordinate
        unit1 = [true, true, true, false]
        @test _DVS._flat_units_free(Diagonal([1e13, 1e-9, 4e3, 480.0]), unit1, 240) == Int[]
        @test _DVS._flat_units_free(Diagonal([1e13, 1e-9, 4e3, 1e-9]), unit1, 240) == [4]
        # invariance: rescaling the unit-bearing coordinates (H -> S H S) never changes the flags
        rng = MersenneTwister(1)
        B = randn(rng, 4, 4); H = B * B' + 0.1I; H[4, :] .*= 1e-12; H[:, 4] .*= 1e-12; H[4, 4] = 1e-15
        base = _DVS._flat_units_free(H, unit, 240)
        @test base == [4]
        for s1 in (1e-5, 1e-2, 1.0, 1e3, 1e5), s2 in (1e-5, 1.0, 1e5)
            S = Diagonal([s1, s2, 1.0, 1.0])
            @test _DVS._flat_units_free(S * H * S, unit, 240) == base
        end
    end

    # Gaussian y ~ x + (1 | g), sigma ~ x: a well identified fit.
    function _sf_gaussian(; xscale = 1.0, yscale = 1.0)
        rng = MersenneTwister(1503)
        n = 240; G = 24
        g = repeat(1:G, inner = n ÷ G)
        x0 = randn(rng, n); b = 0.4 .* randn(rng, G)
        y = 0.3 .+ 0.5 .* x0 .+ b[g] .+ exp.(-0.3 .+ 0.15 .* x0) .* randn(rng, n)
        return _quiet() do
            drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ x)), Gaussian();
                data = (; y = yscale .* y, x = xscale .* x0, g))
        end
    end

    @testset "invariance: a well identified Gaussian fit, covariate and response units" begin
        base = _sf_gaussian()
        se0 = stderror(base)
        @test isempty(bridge_diagnostics(base).boundary)
        @test is_converged(base)
        @test all(isfinite, se0)
        # a covariate in units of 1e5 and 1e-5: no flag, finite SEs that rescale as theory says
        for u in (1e-5, 1e5)
            fit = _sf_gaussian(xscale = u)
            se = stderror(fit)
            @test isempty(bridge_diagnostics(fit).boundary)
            @test all(isfinite, se) && all(isfinite, vcov(fit))
            @test se[2] * u ≈ se0[2] rtol = 2e-3          # slope of mu: per unit of x
            @test se[4] * u ≈ se0[4] rtol = 2e-3          # slope of log sigma
            @test se[[1, 3, 5]] ≈ se0[[1, 3, 5]] rtol = 2e-3
        end
        @test is_converged(_sf_gaussian(xscale = 1e5))
        # the response in units of 1e3: mu coefficients scale with it, log scale ones do not
        fit = _sf_gaussian(yscale = 1e3)
        se = stderror(fit)
        @test isempty(bridge_diagnostics(fit).boundary)
        @test all(isfinite, se)
        @test se[1:2] ≈ 1e3 .* se0[1:2] rtol = 2e-3
        @test se[3:5] ≈ se0[3:5] rtol = 2e-3
        @test is_converged(fit)
        # both at once: the response is fitted as y / sd(y) and mapped back, so the stored
        # covariance is not the one the guard returned; the flag must follow it
        fit = _sf_gaussian(xscale = 1e5, yscale = 1e3)
        @test isempty(bridge_diagnostics(fit).boundary) && all(isfinite, stderror(fit))
        for u in (1e-5, 1e5), v in (1e-3, 1e3)
            fit = _sf_gaussian(xscale = u, yscale = v)
            @test isempty(bridge_diagnostics(fit).boundary)
            @test stderror(fit) ≈ se0 .* [v, v / u, 1, 1 / u, 1] rtol = 2e-3
        end
        # an aliased column on the same rescaled path: only that coefficient is flagged
        rng = MersenneTwister(3)
        x0 = randn(rng, 100)
        y0 = 0.2 .+ 0.4 .* x0 .+ 0.3 .* randn(rng, 100)
        fit = _quiet() do
            drm(bf(@formula(y ~ x + z), @formula(sigma ~ 1)), Gaussian();
                data = (; y = 1e4 .* y0, x = 1e5 .* x0, z = 3e5 .* x0))
        end
        @test bridge_diagnostics(fit).boundary == [3]
        @test stderror(fit)[3] == Inf && all(isfinite, stderror(fit)[[1, 2, 4]])
        @test check_drm(fit).fixed_effect_rank_deficiency !== nothing
    end

    @testset "invariance: a REML covariance assembled from two blocks" begin
        # The guard sees the sigma block only; the stored covariance adds the mean block.
        rng = MersenneTwister(1503)
        n = 240
        x0 = randn(rng, n)
        y1 = 0.3 .+ 0.5 .* x0 .+ exp.(-0.3 .+ 0.15 .* x0) .* randn(rng, n)
        y2 = 0.1 .+ 0.3 .* x0 .+ 0.4 .* y1 .+ randn(rng, n)
        # (Units above about 1e3 stop the REML optimiser itself, so only small ones are read.)
        uni(u) = _quiet() do
            drm(bf(@formula(y1 ~ x), @formula(sigma ~ x)), Gaussian(); data = (; y1, x = u .* x0), method = :REML)
        end
        biv(u) = _quiet() do
            drm(bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ x),
                   sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1)), Gaussian();
                data = (; y1, y2, x = u .* x0), method = :REML)
        end
        for (fitu, slopes) in ((uni, [2, 4]), (biv, [2, 4, 6]))
            a, b = fitu(1e-2), fitu(1e-5)
            @test isempty(bridge_diagnostics(a).boundary) && isempty(bridge_diagnostics(b).boundary)
            r = ones(length(a.theta)); r[slopes] .= 1e3
            @test stderror(b) ≈ stderror(a) .* r rtol = 2e-3
        end
    end

    @testset "unit: a flagged variance coordinate does not remove the mean block" begin
        J = [0.1 0.2; 0.3 0.4; 0.0 0.5]
        Vb = [2.0 0.1 0.0; 0.1 1.0 0.0; 0.0 0.0 3.0]
        Vt = [0.5 0.1; 0.1 0.7]
        V = _DVS._joint_vcov(Vb, J, Vt)
        @test V == [Vb .+ (J * Vt) * J' J * Vt; (J * Vt)' Vt]
        V = _DVS._joint_vcov(Vb, J, [0.5 NaN; NaN NaN])
        @test V[1:4, 1:4] ≈ [Vb .+ 0.5 .* J[:, 1] * J[:, 1]' 0.5 .* J[:, 1]; 0.5 .* J[:, 1]' 0.5]
        @test all(isnan, V[5, :]) && all(isnan, V[:, 5])
        # nothing computed for the variance block: the mean block is the one at fixed variances
        V = _DVS._joint_vcov(Vb, J, fill(NaN, 2, 2))
        @test V[1:3, 1:3] == Vb && all(isnan, V[4:5, :])
    end

    @testset "unit: the units of another covariate do not flag a coordinate" begin
        # curvature 1e-6 is below 3e-8 times n = 100 but not small next to the intercept
        unit = [false, true, false]
        for u in (1.0, 10.0, 1e5)
            H = Diagonal([1.0, u^2, 1e-6])
            @test _DVS._flat_units_free(H, unit, 100) == Int[]
            @test _DVS._flat_units_free(H, unit, 100; colnorm2 = [NaN, 100 * u^2, NaN]) == Int[]
        end
        @test _DVS._flat_units_free(Diagonal([1.0, 1e10, 1e-9]), unit, 100) == [3]
    end

    @testset "invariance: sd(g) ~ z slope, units of z" begin
        rng = MersenneTwister(21)
        G = 60; m = 6; n = G * m
        g = repeat(1:G, inner = m)
        z0 = randn(rng, G)
        x = randn(rng, n)
        y = 0.3 .+ 0.5 .* x .+ (exp.(-0.2 .+ 0.5 .* z0) .* randn(rng, G))[g] .+ 0.5 .* randn(rng, n)
        fitz(u) = _quiet() do
            drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ z)), Gaussian();
                data = (; y, x, g, z = u .* z0[g]))
        end
        base = fitz(1.0)
        k = length(base.theta)
        for u in (1e-5, 1e5)
            fit = fitz(u)
            @test isempty(bridge_diagnostics(fit).boundary)
            @test stderror(fit)[k] * u ≈ stderror(base)[k] rtol = 5e-3
            @test stderror(fit)[1:(k - 1)] ≈ stderror(base)[1:(k - 1)] rtol = 5e-3
        end
        # a slope is not a log SD, whatever its size
        @test isempty(_DVS._re_logsd_coords(merge((; family = Poisson(), base.blocks, base.coefnames), (; theta = fill(-10.0, k)))))
    end

    @testset "invariance: a Poisson random-intercept fit, covariate units" begin
        function pois(u)
            rng = MersenneTwister(77)
            G = 20; n = 200
            g = repeat(1:G, inner = n ÷ G)
            x0 = randn(rng, n); b = 0.5 .* randn(rng, G)
            y = Float64.([rand(rng, Distributions.Poisson(exp(0.3 + 0.4 * x0[i] + b[g[i]]))) for i in 1:n])
            return _quiet() do
                drm(bf(@formula(y ~ x + (1 | g))), Poisson(); data = (; y, x = u .* x0, g))
            end
        end
        base = pois(1.0)
        @test isempty(bridge_diagnostics(base).boundary)
        for u in (1e-5, 1e5)
            fit = pois(u)
            se = stderror(fit)
            @test isempty(bridge_diagnostics(fit).boundary)
            @test all(isfinite, se)
            @test se[2] * u ≈ stderror(base)[2] rtol = 5e-3
            @test se[[1, 3]] ≈ stderror(base)[[1, 3]] rtol = 5e-3
        end
    end

    @testset "unit: the units-free covariance never inverts negative curvature" begin
        # A retained block that is not positive definite is not a covariance: NaN, never a
        # negative variance, a pseudo-inverse of it, or a finite-looking standard error.
        for H in ([2.0 0 0; 0 -1 0; 0 0 3],                   # saddle, negative diagonal
                  Matrix(Diagonal([1e9, 1.0, -1e-3])),         # tiny negative curvature next to a huge one
                  [5.0 5.0001; 5.0001 5.0])                    # negative eigenvalue with positive diagonal
            V = _DVS._vcov_units_free(H, Int[])
            @test all(isnan, V)
        end
        # flagged coordinates stay NaN and the positive definite rest is still inverted
        V = _DVS._vcov_units_free(Matrix(Diagonal([4.0, 0.0, 2.0])), [2])
        @test isnan(V[2, 2]) && V[1, 1] ≈ 0.25 && V[3, 3] ≈ 0.5
        # a positive definite matrix in very different units is unchanged
        V = _DVS._vcov_units_free(Matrix(Diagonal([1e13, 1e-7, 3.0])), Int[])
        @test V ≈ Diagonal([1e-13, 1e7, 1 / 3])
    end

    @testset "true boundaries stay flagged at every covariate unit" begin
        # random-effect SD at zero: group means of the residual are exactly zero
        function re_zero(u)
            rng = MersenneTwister(5)
            G = 20; m = 8; n = G * m
            g = repeat(1:G, inner = m)
            x0 = randn(rng, n)
            e = 0.5 .* randn(rng, n)
            for i in 1:G
                r = g .== i
                e[r] .-= sum(e[r]) / m
            end
            return _quiet() do
                drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian();
                    data = (; y = 0.3 .+ 0.5 .* x0 .+ e, x = u .* x0, g))
            end
        end
        for u in (1e-5, 1.0, 1e5)
            fit = re_zero(u)
            @test bridge_diagnostics(fit).boundary == [4]
            @test isnan(stderror(fit)[4]) && all(isfinite, stderror(fit)[1:3])
            # the status also applies the rule on inflated SEs (units of 1e-5 give a slope
            # SE in the thousands, the same rule as drmTMB), so it is read at the other two
            u == 1e-5 || @test convergence_status(fit) === :boundary
        end

        # NB2 fitted to Poisson data: the size runs to infinity
        function nb2(u)
            rng = MersenneTwister(11)
            n = 150
            x0 = randn(rng, n)
            y = Float64.([rand(rng, Distributions.Poisson(exp(0.5 + 0.3 * x0[i]))) for i in 1:n])
            return _quiet() do
                drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), NegBinomial2(); data = (; y, x = u .* x0))
            end
        end
        # The flag is the same at every unit. When the size runs off (log size below -8, as
        # on Julia 1.13) it is the log size; the optimiser on Julia 1.10 stops at a finite
        # size on this data, and then nothing is flagged, at every unit.
        fits = [nb2(u) for u in (1e-5, 1.0, 1e5)]
        flags = [bridge_diagnostics(f).boundary for f in fits]
        @test all(==(flags[2]), flags)
        for f in fits
            if f.theta[3] < -8
                @test bridge_diagnostics(f).boundary == [3]
                @test isnan(stderror(f)[3]) && all(isfinite, stderror(f)[1:2])
            else
                @test isempty(bridge_diagnostics(f).boundary) && all(isfinite, stderror(f))
            end
        end

        # complete separation: flagged by the separation screen, whatever the units
        xs = collect(range(-2, 2; length = 40))
        ys = Float64.(xs .> 0)
        for u in (1e-5, 1.0, 1e5)
            fit = _quiet() do
                drm(bf(@formula(y ~ x)), Binomial(); data = (; y = ys, x = u .* xs))
            end
            @test bridge_diagnostics(fit).boundary == [1, 2]
            @test convergence_status(fit) === :degenerate
        end

        # an aliased column: NaN in vcov and Inf standard error for the aliased coefficient,
        # not converged
        for u in (1e-5, 1.0, 1e5)
            rng = MersenneTwister(3)
            x0 = randn(rng, 100)
            fit = _quiet() do
                drm(bf(@formula(y ~ x + z), @formula(sigma ~ 1)), Gaussian();
                    data = (; y = 0.2 .+ 0.4 .* x0 .+ 0.3 .* randn(rng, 100), x = u .* x0, z = 2 .* u .* x0 .+ 1))
            end
            @test !is_converged(fit)
            @test any(isnan, vcov(fit)) && any(isinf, stderror(fit))
        end

        # a residual correlation at its boundary (atanh rho about 5.7): the Hessian stays
        # regular there, so no coordinate is flagged; the status says boundary
        for u in (1e-5, 1.0, 1e5)
            rng = MersenneTwister(9)
            n = 60
            x0 = randn(rng, n)
            y1 = 0.3 .+ 0.5 .* x0 .+ randn(rng, n)
            y2 = 1 .+ 0.8 .* y1 .+ 0.005 .* randn(rng, n)
            fit = _quiet() do
                drm(bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ 1),
                       sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1)), Gaussian();
                    data = (; x = u .* x0, y1, y2))
            end
            # nothing flagged: the correlation is at its boundary, the Hessian is not singular
            @test isempty(bridge_diagnostics(fit).boundary)
            @test all(isfinite, stderror(fit))
            u == 1.0 && @test convergence_status(fit) === :boundary
        end
    end

    @testset "the flag is read once, from the fit: stored all-flagged marker" begin
        # every coordinate flagged: stderror is NaN everywhere (not Inf), as vcov
        n = 200
        x = randn(MersenneTwister(3), n)
        fit = _quiet() do
            drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1)), Tweedie();
                data = (; y = zeros(n), x))
        end
        @test bridge_diagnostics(fit).boundary == 1:4
        @test all(isnan, vcov(fit))
        @test all(isnan, stderror(fit))
        ci = confint(fit; method = :wald)
        @test all(r -> isnan(r.lower) && isnan(r.upper), ci)
        @test all(isnan, coeftable(fit).cols[2])
        # a covariance that was never computed (se = false) is not a boundary: Inf as before
        fit2 = _quiet() do
            drm(bf(@formula(y ~ x)), Poisson(); data = (; y = Float64.(rand(MersenneTwister(1), 0:3, n)), x), se = false)
        end
        @test all(isnan, vcov(fit2))
        @test all(==(Inf), stderror(fit2))
        @test bias_correct(fit2, th -> th[1]).se == Inf
        @test isnan(bias_correct(fit, th -> th[1]).se)
    end
end
