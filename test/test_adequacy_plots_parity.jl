module TestAdequacyPlotsParity

using Test
using Random: Xoshiro
using Statistics: mean
using StatsModels: @formula
import Distributions
import DRModels

# Keep the location formula identical across families so that the residual
# contracts are exercised on the same well-conditioned predictor design.
function adequacy_formulas()
    @static if isdefined(DRModels, Symbol("@drmformula"))
        location = DRModels.@drmformula(y ~ 1 + x + z)
        location_scale = DRModels.@drmformula(y ~ 1 + x + z, sigma ~ 1 + x)
    elseif isdefined(DRModels, Symbol("@drm_formula"))
        location = DRModels.@drm_formula(y ~ 1 + x + z)
        location_scale = DRModels.@drm_formula(y ~ 1 + x + z, sigma ~ 1 + x)
    else
        mu = @formula(y ~ 1 + x + z)
        sigma = @formula(sigma ~ 1 + x)
        builder = isdefined(DRModels, :drm_formula) ? DRModels.drm_formula : DRModels.DrmFormula
        location = builder(mu)
        location_scale = applicable(builder, mu, sigma) ? builder(mu, sigma) : builder(mu; sigma)
    end
    return location, location_scale
end

function adequacy_fixtures()
    rng = Xoshiro(13782026)
    n = 120
    # Descending x checks that the centile grid is sorted independently of
    # observation order. Repeated z also exercises the unique-value grid.
    x = collect(range(1.0, -1.0; length = n))
    z = repeat([0.0, 1.0, 2.0, 1.0], n ÷ 4)
    mu = 2.0 .+ 1.1 .* x .+ 0.4 .* z
    noise = randn(rng, n)
    constant = (; x, z, y = mu .+ 0.55 .* noise)
    varying = (; x, z, y = mu .+ 0.55 .* exp.(0.65 .* x) .* noise)

    positive_mu = exp.(1.1 .+ 0.7 .* x .+ 0.25 .* z)
    gamma = (; x, z, y = [rand(rng, Distributions.Gamma(6.0, m / 6.0)) for m in positive_mu])
    poisson = (; x, z, y = [rand(rng, Distributions.Poisson(m)) for m in positive_mu])
    size = 2.0
    nb2 = (; x, z, y = [rand(rng, Distributions.NegativeBinomial(size, size / (size + m)))
                        for m in positive_mu])

    location, location_scale = adequacy_formulas()
    return (;
        constant = (DRModels.drm(location, DRModels.Gaussian(); data = constant), constant),
        varying = (DRModels.drm(location_scale, DRModels.Gaussian(); data = varying), varying),
        gamma = (DRModels.drm(location, DRModels.Gamma(); data = gamma), gamma),
        poisson = (DRModels.drm(location, DRModels.Poisson(); data = poisson), poisson),
        nb2 = (DRModels.drm(location, DRModels.NegBinomial2(); data = nb2), nb2),
    )
end

function check_residual_tables(fit, n; discrete)
    seed = 271828
    nsim = 3
    worm = DRModels.worm_data(fit; seed, nsim)
    qq = DRModels.qq_data(fit; seed, nsim)
    expected_keys = (:sim, :rank, :theoretical, :sample, :deviation, :kind)

    # Independent R ppoints oracle for these fixtures (n > 10).
    normal = Distributions.Normal()
    expected_q = [Distributions.quantile(normal, (i - 0.5) / n) for i in 1:n]
    expected_sim = repeat(collect(1:nsim); inner = n)
    expected_rank = repeat(collect(1:n), nsim)

    for (d, kind) in ((worm, :worm), (qq, :qq))
        @test d isa NamedTuple
        @test keys(d) == expected_keys
        @test d.kind === kind
        for column in (d.sim, d.rank, d.theoretical, d.sample, d.deviation)
            @test column isa AbstractVector{<:Real}
            @test length(column) == n * nsim
            @test all(isfinite, column)
        end
        @test d.sim == expected_sim
        @test d.rank == expected_rank
        @test d.theoretical == repeat(expected_q, nsim)
        @test d.deviation == d.sample .- d.theoretical
        for j in 1:nsim
            rows = ((j - 1) * n + 1):(j * n)
            @test issorted(d.theoretical[rows])
            @test issorted(d.sample[rows])
            @test d.theoretical[rows] == expected_q
        end
    end

    # The aliases must differ only in their plotting tag, including for
    # randomized residuals from count families.
    @test qq == merge(worm, (; kind = :qq))
    @test DRModels.worm_data(fit; seed, nsim) == worm
    @test DRModels.qq_data(fit; seed, nsim) == qq

    single = DRModels.worm_data(fit; seed, nsim = 1)
    @test single == DRModels.worm_data(fit; seed)
    @test DRModels.qq_data(fit; seed) == merge(single, (; kind = :qq))
    @test single.sim == ones(Int, n)
    @test single.rank == collect(1:n)
    @test single.theoretical == expected_q
    @test single.sample == worm.sample[1:n]
    @test single.deviation == worm.deviation[1:n]

    samples = reshape(worm.sample, n, nsim)
    other_seed = DRModels.worm_data(fit; seed = seed + 1, nsim)
    if discrete
        # Each simulation advances one seeded stream, rather than reseeding
        # for every block or returning a single repeated realization.
        @test samples[:, 1] != samples[:, 2]
        @test samples[:, 2] != samples[:, 3]
        @test samples[:, 1] != samples[:, 3]
        @test other_seed.sample != worm.sample
        @test other_seed.theoretical == worm.theoretical
    else
        residual = DRModels.residuals(fit; type = :quantile, rng = Xoshiro(314159))
        expected_sample = sort(Float64.(filter(isfinite, residual)))
        @test length(expected_sample) == n
        @test worm.sample == repeat(expected_sample, nsim)
        @test other_seed == worm
    end

    # Check the actual rank-wise drawing envelopes for both ordinates, not
    # merely their dimensions or the ordering of their bounds.
    for (d, ordinate) in ((worm, worm.deviation), (qq, qq.sample))
        envelope = DRModels._adequacy_envelope(d, ordinate)
        blocks = reshape(ordinate, n, nsim)
        @test keys(envelope) == (:x, :lo, :hi)
        @test envelope.x == expected_q
        @test envelope.lo == vec(minimum(blocks; dims = 2))
        @test envelope.hi == vec(maximum(blocks; dims = 2))
        if discrete
            @test any(envelope.lo .< envelope.hi)
        else
            @test envelope.lo == envelope.hi
        end
    end

    for data_function in (DRModels.worm_data, DRModels.qq_data)
        @test_throws ArgumentError data_function(fit; seed, nsim = 0)
        @test_throws ArgumentError data_function(fit; seed, nsim = -1)
        @test_throws ArgumentError data_function(fit; seed, response = 1)
    end
end

function check_gaussian_centiles(fit, data; varying_sigma)
    n = 19
    prob = [0.1, 0.5, 0.9]
    xs = collect(range(minimum(data.x), maximum(data.x); length = n))
    reference_z = mean(data.z)
    grid = (; x = xs, z = fill(reference_z, n))
    pars = DRModels.predict_parameters(fit, grid)
    mu = pars[:mu]
    sigma = pars[:sigma]
    @test length(mu) == n
    @test length(sigma) == n
    @test all(isfinite, mu)
    @test all(s -> isfinite(s) && s > 0, sigma)
    if varying_sigma
        @test maximum(sigma) > minimum(sigma)
    else
        @test all(==(first(sigma)), sigma)
    end

    d = DRModels.centile_data(fit, data; covariate = :x, prob, n)
    @test d isa NamedTuple
    @test keys(d) == (:x, :prob, :value, :covariate, :reference, :kind)
    @test d.kind === :centile
    @test d.covariate === :x
    @test d.reference == (; z = reference_z)
    @test d.x == repeat(xs, length(prob))
    @test d.prob == repeat(prob; inner = n)
    @test length(d.value) == n * length(prob)
    @test all(isfinite, d.value)
    @test DRModels.centile_data(fit, data; covariate = "x", prob, n, dpar = :mu) == d

    values = reshape(d.value, n, length(prob))
    @test all(values[:, 1] .< values[:, 2])
    @test all(values[:, 2] .< values[:, 3])
    for (j, p) in enumerate(prob)
        # Gaussian location-scale identity, independently of _centile_dist.
        q = Distributions.quantile(Distributions.Normal(), p)
        @test values[:, j] ≈ mu .+ sigma .* q rtol = 1e-13 atol = 1e-13
    end
    @test values[:, 2] == mu
    @test values[:, 3] .- values[:, 2] ≈ values[:, 2] .- values[:, 1] rtol = 1e-13 atol = 1e-13

    median_data = DRModels.centile_data(fit, data; covariate = :x, prob = [0.5], n)
    @test median_data.x == xs
    @test median_data.prob == fill(0.5, n)
    @test median_data.value == mu
    @test median_data.value == values[:, 2]

    # centile_data preserves the requested order and repetitions in its long
    # table. It is the chart's curve helper that sorts and deduplicates them.
    requested = [0.9, 0.1, 0.5, 0.1, 0.9]
    repeated = DRModels.centile_data(fit, data; covariate = :x, prob = requested, n)
    @test repeated.x == repeat(xs, length(requested))
    @test repeated.prob == repeat(requested; inner = n)
    @test repeated.value == vec(values[:, [3, 1, 2, 1, 3]])
    curves = DRModels._centile_curves(repeated)
    @test length(curves) == length(prob)
    @test [curve.prob for curve in curves] == prob
    @test curves == DRModels._centile_curves(d)
    for (j, curve) in enumerate(curves)
        @test keys(curve) == (:prob, :x, :value)
        @test curve.x == xs
        @test length(unique(curve.x)) == n
        @test curve.value == values[:, j]
    end

    # A one-point R-style grid uses the lower endpoint. A predictor with
    # fewer distinct values than n must not be interpolated or padded.
    lower = DRModels.centile_data(fit, data; covariate = :x, prob = [0.5], n = 1)
    @test lower.x == [minimum(data.x)]
    @test only(lower.value) ≈ first(mu) rtol = 1e-13 atol = 1e-13
    sparse = DRModels.centile_data(fit, data; covariate = :z, prob = [0.5], n)
    zs = sort(unique(data.z))
    @test sparse.x == zs
    # The evenly spaced x fixture has an exact mean at its midpoint.
    # Avoid summation roundoff when checking its zero reference value.
    reference_x = (first(data.x) + last(data.x)) / 2
    @test sparse.reference == (; x = reference_x)
    sparse_grid = (; x = fill(reference_x, length(zs)), z = zs)
    @test sparse.value == DRModels.predict_parameters(fit, sparse_grid)[:mu]

    @test_throws ArgumentError DRModels.centile_data(fit, data; covariate = :absent, prob, n)
    @test_throws ArgumentError DRModels.centile_data(fit, data; covariate = :y, prob, n)
    nonnumeric = merge(data, (; x = string.(data.x)))
    @test_throws ArgumentError DRModels.centile_data(fit, nonnumeric; covariate = :x, prob, n)
    for bad_prob in (Float64[], [0.0], [1.0], [-0.1], [1.1], [0.5, NaN], [0.1, Inf])
        @test_throws ArgumentError DRModels.centile_data(fit, data; covariate = :x, prob = bad_prob, n)
    end
    @test_throws ArgumentError DRModels.centile_data(fit, data; covariate = :x, prob, n = 0)
    @test_throws ArgumentError DRModels.centile_data(fit, data; covariate = :x, prob, n, dpar = :sigma)
end

@testset "Adequacy plots: drmTMB value-level parity" begin
    fixtures = adequacy_fixtures()

    @testset "R ppoints boundary" begin
        @test DRModels._ppoints(1) == [0.5]
        @test DRModels._ppoints(10) == [(i - 3 / 8) / (10 + 1 - 2 * (3 / 8)) for i in 1:10]
        @test DRModels._ppoints(11) == [(i - 0.5) / 11 for i in 1:11]
    end

    @testset "ft_worm_plot and ft_qq_plot: $name" for name in (:varying, :gamma, :poisson, :nb2)
        fit, data = getproperty(fixtures, name)
        check_residual_tables(fit, length(data.y); discrete = name in (:poisson, :nb2))
    end

    @testset "ft_centile_chart: Gaussian $name sigma" for name in (:constant, :varying)
        fit, data = getproperty(fixtures, name)
        check_gaussian_centiles(fit, data; varying_sigma = name === :varying)
    end

    @testset "ft_centile_chart: Gamma is explicitly unsupported" begin
        # The current response-quantile implementation supports Gaussian and
        # Student only. Gamma must not silently receive Gaussian centiles.
        fit, data = fixtures.gamma
        @test_throws ArgumentError DRModels.centile_data(fit, data; covariate = :x,
                                                        prob = [0.1, 0.5, 0.9], n = 19)
        @test_throws "Gamma is not supported yet" DRModels.centile_data(fit, data;
            covariate = :x, prob = [0.5], n = 19)
        @test_throws ArgumentError DRModels.centile_data(fit, data; covariate = :absent,
                                                        prob = [0.5], n = 19)
        @test_throws ArgumentError DRModels.centile_data(fit, data; covariate = :x,
                                                        prob = [0.5, 1.0], n = 19)
    end

    @testset "Plot exports and Makie extension boundary" begin
        for name in (:worm_plot, :qq_plot, :centile_chart)
            @test name in names(DRModels)
            @test isdefined(DRModels, name)
            @test getfield(DRModels, name) isa Function
        end
        if Base.get_extension(DRModels, :DRModelsMakieExt) === nothing
            fit, data = fixtures.varying
            # Without Makie, drm_figure has no matching NamedTuple method.
            @test_throws MethodError DRModels.worm_plot(fit; seed = 271828, nsim = 3)
            @test_throws MethodError DRModels.qq_plot(fit; seed = 271828, nsim = 3)
            @test_throws MethodError DRModels.centile_chart(fit, data; covariate = :x,
                                                           prob = [0.1, 0.5, 0.9], n = 19)
        end
    end
end

end # module TestAdequacyPlotsParity
