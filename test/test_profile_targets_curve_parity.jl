# Parity contract for drmTMB profile targets and likelihood-ratio curves.
using Test, DRModels, Random
import Distributions

@testset "Profile targets and likelihood curves: parity" begin
    rng = Random.Xoshiro(20260623)
    n = 144
    x = randn(rng, n)
    z = randn(rng, n)
    f = repeat([:a, :b, :c], n ÷ 3)
    gid = repeat(1:12; inner = 12)
    g = Symbol.("g", gid)
    b = 0.55 .* randn(rng, 12)
    fx = 0.35 .* (f .== :b) .- 0.25 .* (f .== :c)
    y = 0.4 .+ 0.65 .* x .+ fx .+ b[gid] .+
        exp.(-0.5 .+ 0.3 .* z) .* randn(rng, n)
    lambda = exp.(0.3 .+ 0.35 .* x .+ fx)
    ypo = [rand(rng, Distributions.Poisson(v)) for v in lambda]
    prob = 1.0 ./ (1.0 .+ exp.(-0.2 .- 0.6 .* x))
    ybin = Int.(rand(rng, n) .< prob)
    data = (; y, ypo, ybin, x, z, f, g)

    gauss = drm(bf(@formula(y ~ x + f), @formula(sigma ~ z)), Gaussian(); data = data)
    pois = drm(bf(@formula(ypo ~ x + f)), Poisson(); data = data)
    bin = drm(bf(@formula(ybin ~ x)), Binomial(); data = data)
    mixed = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = data)

    target_name(t) = t.parm
    target_block(t) = t.param
    target_key(t) = (param = target_block(t), parm = target_name(t))

    targets = profile_targets(gauss)
    @testset "ft_profile_targets: fixed effects, scale and random SD" begin
        for (fit, rows, nmu, nsigma, nresd) in (
            (gauss, targets, 4, 2, 0),
            (pois, profile_targets(pois), 4, 0, 0),
            (bin, profile_targets(bin), 2, 0, 0),
            (mixed, profile_targets(mixed), 2, 1, 1),
        )
            @test !isempty(rows)
            @test allunique(target_key.(rows))
            @test [t.index for t in rows] == collect(1:length(rows))
            @test all(t -> t.profile_ready, rows)
            @test all(t -> !isempty(strip(target_name(t))), rows)
            mu = filter(t -> target_block(t) === :mu, rows)
            sigma = filter(t -> target_block(t) === :sigma, rows)
            resd = filter(t -> target_block(t) === :resd, rows)
            @test length(mu) == nmu
            @test length(sigma) == nsigma
            @test length(resd) == nresd
            @test count(t -> target_name(t) == "x", mu) == 1
            if fit === gauss || fit === pois
                @test count(t -> startswith(target_name(t), "f:"), mu) == 2
            end
            if fit === gauss
                @test count(t -> target_name(t) == "z", sigma) == 1
            elseif fit === mixed
                @test count(t -> target_name(t) == "g", resd) == 1
            end
        end
    end

    @testset "ft_profile_curve: MLE and likelihood-ratio crossings" begin
        # Sample the two sides of each profile through the public profile-CI
        # interface. The likelihood calculation below is independent of DRModels.
        inner_level = 0.50
        outer_level = 0.90
        inner_rows = confint(gauss; method = :profile, level = inner_level)
        outer_rows = confint(gauss; method = :profile, level = outer_level)
        chisq = Distributions.Chisq(1)
        inner_cutoff = Distributions.quantile(chisq, inner_level)
        outer_cutoff = Distributions.quantile(chisq, outer_level)

        # For log(sigma) = a + slope*z, weighted least squares eliminates
        # the free mean coefficients. The scale intercept a also has a
        # closed-form optimum, leaving -2 log likelihood up to a constant.
        X0 = hcat(ones(n), f .== :b, f .== :c)
        X = hcat(X0, x)
        sumz = sum(z)
        function concentrated_deviance(response, design, slope)
            weights = exp.(-slope .* z)
            A = design .* weights
            u = response .* weights
            residual = u - A * (A \ u)
            return n * log(sum(abs2, residual) / n) + 2 * slope * sumz
        end

        # With the mean slope fixed, the only remaining numerical nuisance
        # parameter is the scale slope. Use a bounded scalar search on this
        # deterministic fixture rather than repeatedly fitting whole models.
        function minimize_scale_slope(response, design)
            lo, hi = -2.0, 2.0
            for _ in 1:45
                step = (hi - lo) / 3
                left, right = lo + step, hi - step
                if concentrated_deviance(response, design, left) <
                   concentrated_deviance(response, design, right)
                    hi = right
                else
                    lo = left
                end
            end
            return concentrated_deviance(response, design, (lo + hi) / 2)
        end

        optimum = minimize_scale_slope(y, X)
        mu_deviance(value) = minimize_scale_slope(y .- value .* x, X0)
        sigma_deviance(value) = concentrated_deviance(y, X, value)

        for (block, term, deviance_at) in (
            (:mu, "x", mu_deviance),
            (:sigma, "z", sigma_deviance),
        )
            target = only(filter(t -> target_block(t) === block && target_name(t) == term, targets))
            matches = r -> r.param === target_block(target) && r.coef == term
            inner = only(filter(matches, inner_rows))
            outer = only(filter(matches, outer_rows))

            @test inner.estimate ≈ outer.estimate atol = 1e-8
            grid = [outer.lower, inner.lower, inner.estimate, inner.upper, outer.upper]
            @test all(isfinite, grid)
            @test all(diff(grid) .> 0)

            # Both endpoints at each confidence level must lie on the
            # corresponding chi-square likelihood-ratio contour.
            dev = deviance_at.(grid) .- optimum
            @test all(isfinite, dev)
            @test all(d -> d >= -1e-6, dev)
            @test argmin(dev) == 3
            @test abs(dev[3]) <= 1e-4
            @test dev[1] > dev[2] > dev[3]
            @test dev[3] < dev[4] < dev[5]
            for i in (2, 4)
                @test dev[i] ≈ inner_cutoff atol = 0.05
            end
            for i in (1, 5)
                @test dev[i] ≈ outer_cutoff atol = 0.05
            end

            # Direct profile_curve(gauss, k) parity against the independent
            # likelihood-ratio deviance and exact chi-square(1) cutoff.
            curve = profile_curve(gauss, target.index)
            @test curve.k == target.index
            @test curve.param === block
            @test curve.coef == term
            @test curve.estimate == target.estimate
            @test curve.estimate ≈ inner.estimate atol = 1e-8
            @test curve.level == 0.95
            @test curve.cutoff == Distributions.quantile(chisq, curve.level)
            @test length(curve.x) == length(curve.deviance)
            @test !isempty(curve.x)
            @test all(isfinite, curve.x)
            @test all(diff(curve.x) .> 0)
            @test all(isfinite, curve.deviance)
            @test all(d -> d >= 0.0, curve.deviance)
            mid = only(findall(==(curve.estimate), curve.x))
            @test curve.deviance[mid] == 0.0
            curve_dev = deviance_at.(curve.x) .- optimum
            @test all(isfinite, curve_dev)
            @test maximum(abs.(curve.deviance .- curve_dev)) <= 1e-5

            curve_outer = profile_curve(gauss, target.index; npoints = 9, level = outer_level)
            @test curve_outer.level == outer_level
            @test curve_outer.cutoff == outer_cutoff
            @test maximum(abs.(curve_outer.deviance .- (deviance_at.(curve_outer.x) .- optimum))) <= 1e-5
        end
    end
end
