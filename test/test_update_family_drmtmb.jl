using DRModels, Test, Random

# #2084: `update(fit; rule = :drmtmb, family = ...)` refits with another family, as drmTMB's
# `update()` does. The reference is the direct `drm` call with the new family.
@testset "update(rule = :drmtmb) changes the response family (#2084)" begin
    rng = MersenneTwister(2084)
    n = 72
    x = randn(rng, n)
    g = repeat(string.(1:12); inner = 6)
    count = [rand(rng, 0:3) + (xi > 0) * rand(rng, 0:3) for xi in x]
    success = [rand(rng, 0:8) for _ in 1:n]
    failure = 10 .- success
    data = (; x, g, count, success, failure)
    same(a, b) = coef(a) == coef(b) && loglik(a) == loglik(b) && nobs(a) == nobs(b)

    form = bf(@formula(count ~ x))
    seed = drm(form, Gaussian(); data)
    direct = drm(form, Poisson(); data)
    refit = update(seed; rule = :drmtmb, family = Poisson(), data)
    @test refit.family isa Poisson
    @test same(refit, direct)

    # The native rule is unchanged.
    @test_throws r"keeps the fitted family" update(seed; family = Poisson(), data)
    @test_throws r"evaluate" update(seed; data, evaluate = false)
    @test_throws r"rule" update(seed; data, rule = :other)
    @test same(update(seed; data), seed)
    @test same(update(seed; rule = :drmtmb, data), seed)

    # Deferred evaluation, reordered rows and prior weights.
    w = repeat([1.0, 0.5, 2.0], 24)
    weighted = drm(form, Gaussian(); data, weights = w)
    @test_throws r"prior `weights`" update(weighted; rule = :drmtmb, family = Poisson(), data)
    rows = n:-1:1
    reversed = map(v -> v[rows], data)
    delayed = update(weighted; rule = :drmtmb, family = Poisson(), data = reversed,
                     weights = w[rows], evaluate = false)
    later = delayed()
    @test same(later, drm(form, Poisson(); data = reversed, weights = w[rows]))
    @test weights(later) == w[rows]
    cleared = update(weighted; rule = :drmtmb, family = Poisson(), data, weights = nothing)
    @test same(cleared, direct)

    # A full formula replacement for a grouped Binomial model.
    grouped = bf(@formula(cbind(success, failure) ~ x + (1 | g)))
    b = update(seed, grouped; rule = :drmtmb, family = Binomial(), data, marginal = :Laplace)
    @test same(b, drm(grouped, Binomial(); data, marginal = :Laplace))

    # Saved priors are not moved to another family without being asked for.
    prior = drm(form, Gaussian(); data, priors = drm_priors(drm_prior_normal(dpar = "mu", coef = "x", mean = 0.0, sd = 1.0)))
    @test_throws r"stores `priors`" update(prior; rule = :drmtmb, family = Poisson(), data)
    dropped = update(prior; rule = :drmtmb, family = Poisson(), data, priors = nothing)
    @test same(dropped, direct)
end
