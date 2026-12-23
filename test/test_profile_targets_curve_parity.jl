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

    function target_name(t)
        t isa Union{AbstractString, Symbol} && return t
        for key in (:target, :name, :parm, :label)
            hasproperty(t, key) && return getproperty(t, key)
        end
        error("Missing profile target identifier: $(propertynames(t))")
    end

    tokens(t) = split(lowercase(string(target_name(t))), r"[^a-z0-9]+"; keepempty = false)

    function target_block(t)
        for key in (:param, :block)
            hasproperty(t, key) && return Symbol(getproperty(t, key))
        end
        parts = tokens(t)
        "mu" in parts && return :mu
        "sigma" in parts && return :sigma
        any(s -> s in ("resd", "sd", "logsd"), parts) && return :resd
        return nothing
    end

    # Coefficient names such as (Intercept) can occur in multiple blocks.
    # Preserve the block and any separate target, name and coefficient fields.
    function target_key(t)
        return (
            block = target_block(t),
            target = target_name(t),
            name = hasproperty(t, :name) ? t.name : nothing,
            coef = hasproperty(t, :coef) ? t.coef : nothing,
        )
    end

    has_term(t, term) = hasproperty(t, :coef) ? string(t.coef) == term : term in tokens(t)

    targets = DRModels.profile_targets(gauss)
    @testset "ft_profile_targets: fixed effects, scale and random SD" begin
        for (fit, rows, nmu, nsigma, nresd) in (
            (gauss, targets, 4, 2, 0),
            (pois, DRModels.profile_targets(pois), 4, 0, 0),
            (bin, DRModels.profile_targets(bin), 2, 0, 0),
            (mixed, DRModels.profile_targets(mixed), 2, 1, 1),
        )
            @test !isempty(rows)
            @test allunique(target_key.(rows))
            @test all(t -> !isempty(strip(string(target_name(t)))), rows)
            mu = filter(t -> target_block(t) === :mu, rows)
            sigma = filter(t -> target_block(t) === :sigma, rows)
            resd = filter(t -> target_block(t) === :resd, rows)
            @test length(mu) == nmu
            @test length(sigma) == nsigma
            @test length(resd) == nresd
            @test count(t -> has_term(t, "x"), mu) == 1
            if fit === gauss || fit === pois
                @test count(t -> hasproperty(t, :coef) ? startswith(string(t.coef), "f") :
                                 "f" in tokens(t), mu) == 2
            end
            if fit === gauss
                @test count(t -> has_term(t, "z"), sigma) == 1
            elseif fit === mixed
                @test any(t -> has_term(t, "g"), resd)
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
            target = only(filter(t -> target_block(t) === block && has_term(t, term), targets))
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
        end
    end
end
