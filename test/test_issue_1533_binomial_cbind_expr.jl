# Issue #1533: `cbind(y, trials - y)` must not leak `FunctionTerm has no field sym`.
using DRModels
using Random
import Distributions
using Test

@testset "Binomial cbind arithmetic failures column (#1533)" begin
    Random.seed!(20)
    n = 45
    x = randn(n)
    trials = fill(10, n)
    p = (@. 1 / (1 + exp(-(0.1 + 0.5 * x))))
    y = Float64[rand(Distributions.Binomial(t, pr)) for (t, pr) in zip(trials, p)]
    fail = Float64.(trials .- y)
    d = (; y, succ = y, fail, x, trials = Float64.(trials))

    # Precomputed failures column (control).
    fit_ok = drm(bf(@formula(cbind(succ, fail) ~ x)), DRModels.Binomial(); data = d)
    fit_expr = drm(bf(@formula(cbind(y, trials - y) ~ x)), DRModels.Binomial(); data = d)

    @test coef(fit_expr) ≈ coef(fit_ok) atol = 1e-10
    @test loglik(fit_expr) ≈ loglik(fit_ok) atol = 1e-10
    @test nobs(fit_expr) == nobs(fit_ok) == n
end

@testset "cbind failures expression on the other routes (#1533)" begin
    rng = Random.MersenneTwister(1533)
    G = 12; m = 8; n = G * m
    g = repeat(1:G; inner = m)
    x = randn(rng, n)
    trials = rand(rng, 8:14, n)
    b = 0.6 .* randn(rng, G)
    p = @. 1 / (1 + exp(-(0.2 + 0.5 * x + b[g])))
    y = [rand(rng, Distributions.Binomial(trials[i], p[i])) for i in 1:n]
    fail = trials .- y
    f1 = fail .÷ 2; f2 = fail .- f1
    d = (; y, succ = copy(y), fail, f1, f2, trials, x, g, half = trials ./ 2)
    same(a, b) = coef(a) ≈ coef(b) && loglik(a) ≈ loglik(b) && nobs(a) == nobs(b)

    plain = drm(bf(@formula(cbind(succ, fail) ~ x)), DRModels.Binomial(); data = d)
    # sums and products are arithmetic here, not model terms
    @test same(drm(bf(@formula(cbind(y, f1 + f2) ~ x)), DRModels.Binomial(); data = d), plain)
    @test same(drm(bf(@formula(cbind(y, 2 * half - y) ~ x)), DRModels.Binomial(); data = d), plain)

    # random intercept, Beta-binomial, Beta-binomial with a random intercept
    @test same(drm(bf(@formula(cbind(y, trials - y) ~ x + (1 | g))), DRModels.Binomial(); data = d),
               drm(bf(@formula(cbind(succ, fail) ~ x + (1 | g))), DRModels.Binomial(); data = d))
    @test same(drm(bf(@formula(cbind(y, trials - y) ~ x), @formula(sigma ~ 1)), BetaBinomial(); data = d),
               drm(bf(@formula(cbind(succ, fail) ~ x), @formula(sigma ~ 1)), BetaBinomial(); data = d))
    @test same(drm(bf(@formula(cbind(y, trials - y) ~ x + (1 | g)), @formula(sigma ~ 1)), BetaBinomial(); data = d),
               drm(bf(@formula(cbind(succ, fail) ~ x + (1 | g)), @formula(sigma ~ 1)), BetaBinomial(); data = d))

    # a missing success count or a missing number of trials drops the row
    ym = Vector{Union{Missing,Int}}(y); ym[3] = missing
    tm = Vector{Union{Missing,Int}}(trials); tm[10] = missing
    keep = setdiff(1:n, (3, 10))
    dm = merge(d, (; y = ym, trials = tm))
    dk = map(v -> v[keep], d)
    @test same(drm(bf(@formula(cbind(y, trials - y) ~ x)), DRModels.Binomial(); data = dm),
               drm(bf(@formula(cbind(succ, fail) ~ x)), DRModels.Binomial(); data = dk))

    # bootstrap: the refits keep the original trials
    boot(form) = bootstrap_result(drm(form, DRModels.Binomial(); data = d); data = d, B = 10,
                                  rng = Random.MersenneTwister(1)).summary
    a = boot(bf(@formula(cbind(y, trials - y) ~ x))); c = boot(bf(@formula(cbind(succ, fail) ~ x)))
    @test [r.lower for r in a] ≈ [r.lower for r in c]
    @test [r.upper for r in a] ≈ [r.upper for r in c]
    # failures that do not follow the simulated successes would change the trials
    err = try boot(bf(@formula(cbind(y, trials - succ) ~ x))) catch e; sprint(showerror, e) end
    @test err isa String && occursin("number of trials changes", err)

    # `trials` is part of the response, not a predictor
    @test_throws ArgumentError centile_data(plain, d; covariate = :trials)
    fe = drm(bf(@formula(cbind(y, trials - y) ~ x)), DRModels.Binomial(); data = d)
    @test_throws ArgumentError centile_data(fe, d; covariate = :trials)
end

@testset "cbind refuses what it cannot read (#1533)" begin
    msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
    @test occursin("arithmetic on columns", msg(() -> bf(@formula(cbind(y, log(f)) ~ x))))
    @test occursin("arithmetic on columns", msg(() -> bf(@formula(cbind(y, 5) ~ x))))
    @test occursin("must be a plain column", msg(() -> bf(@formula(cbind(trials - f, f) ~ x))))
    @test occursin("exactly two", msg(() -> bf(@formula(cbind(y, f, z) ~ x))))
end
