# #2154: Beta fits with an independent random slope returned the failed-fit value (-1e18), or
# stopped 100+ log-likelihood units below the fixed-effect model they contain, when the rows of one
# `sigma` level were tightly clustered. Two causes: rounding in the Beta log-density at a very large
# precision, and a start at slope SD 0.3 from which the outer optimiser never reached SD -> 0.
using DRModels, Test, Random, SpecialFunctions

module Beta2154
using DRModels, Random
# The issue's design: groups 1-10 have one tight row each (level "a").
function tight(seed, noise; extra = 0)
    Random.seed!(seed)
    N = 200; g = repeat(string.("g", 1:20), 10); x = randn(N)
    foreach(_ -> randn(20), 1:extra)
    lev = [i <= 10 ? "a" : "b" for i in 1:N]
    y = [clamp(0.55 + 0.08randn() + 0.02x[i], 0.01, 0.99) for i in 1:N]
    z = randn(N)
    for i in 1:10
        y[i] = 0.5 + noise * z[i]
    end
    return (; y, x, g, lev)
end
const FIXED = bf(@formula(y ~ lev + x), @formula(sigma ~ lev))
const SLOPE = bf(@formula(y ~ lev + x + (0 + x | g)), @formula(sigma ~ lev))
const BOTH = bf(@formula(y ~ lev + x + (1 | g) + (0 + x | g)), @formula(sigma ~ lev))
fit(f, d) = drm(f, DRModels.Beta(); data = d)
const THREE = bf(@formula(y ~ x + (1 | g) + (0 + x | g) + (0 + w | g)), @formula(sigma ~ 1))
const TWO = bf(@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(sigma ~ lev))
# 160 rows in 16 groups, slopes on `x`, no true intercept effect; the first 32 rows are level "a".
function slopes_only(name, seed, σa, σb)
    rng = MersenneTwister(52_000 + 977seed + 13 * sum(Int, collect(name)))
    N = 160; g = repeat(1:16, 10); x = randn(rng, N); randn(rng, N); w = randn(rng, N)
    lev = [i <= 32 ? "a" : "b" for i in 1:N]
    randn(rng, 16); b = 0.4 .* randn(rng, 16)
    y = [clamp(1 / (1 + exp(-(0.2 + 0.3x[i] + b[g[i]] * x[i] + (i <= 32 ? σa : σb) * randn(rng)))),
               1e-9, 1 - 1e-9) for i in 1:N]
    return (; y, x, w, g = string.(g), lev)
end
end

@testset "#2154 Beta random slope with a tight sigma level" begin
    @testset "kernel at large precision" begin
        # Reference: the same density in 256-bit arithmetic (asymptotic digamma; arguments > 1e5).
        dig(x) = log(x) - 1 / (2x) - 1 / (12x^2) + 1 / (120x^4) - 1 / (252x^6)
        function ref(y, η, lσ)
            setprecision(BigFloat, 256) do
                yb = big(y); μ = 1 / (1 + exp(-big(η))); φ = exp(-2 * big(lσ)); a = μ * φ; b = (1 - μ) * φ
                v = -(loggamma(φ) - loggamma(a) - loggamma(b) + (a - 1) * log(yb) + (b - 1) * log(1 - yb))
                Float64(v), Float64(φ * (dig(a) - dig(b) - (log(yb) - log(1 - yb))) * μ * (1 - μ))
            end
        end
        for lσ in (-8.0, -11.0, -14.0), y in (0.5003, 0.12, 0.93), j in (-3.0, -0.4, 0.0, 1.7)
            η = log(y / (1 - y)) + j * exp(lσ)
            v, g1 = DRModels._indep_obs_terms(Val(:beta), y, η, lσ, 0.0)
            rv, rg = ref(y, η, lσ)
            @test v ≈ rv atol = 1e-6
            @test g1 ≈ rg atol = 1e-6 * exp(-lσ)
        end
    end

    # (seed, noise): cases B and C of the issue, one more -1e18 dataset, a local optimum 0.8 below the
    # fixed fit, and a milder one that stopped 0.57 below it; the last two were reported as converged.
    @testset "slope fit is no worse than the fixed fit (seed $seed, noise $noise)" for (seed, noise) in
            ((1, 1e-7), (4, 1e-6), (2, 1e-7), (3, 1e-6), (3, 1e-3))
        d = Beta2154.tight(seed, noise)
        fixed = Beta2154.fit(Beta2154.FIXED, d)
        for f in (Beta2154.SLOPE, Beta2154.BOTH)
            r = Beta2154.fit(f, d)
            @test r.loglik > -1e17
            @test r.loglik >= fixed.loglik - 1e-3
            # The returned point is a maximum of the objective, not a point where it gave up.
            @test r.nll(r.theta) ≈ -r.loglik atol = 1e-6
            @test r.nll.cold(r.theta) ≈ -r.loglik atol = 1e-6
            # At noise 1e-7 log sigma is past its limit of -15 and both SDs can sit at zero, where the sign
            # of a 1e-14 Hessian entry decides the flag; it is only asserted inside the limit.
            noise >= 1e-6 && @test r.converged
        end
    end

    # The refit from the fixed-effect model starts with both SDs at zero, where the gradient in log SD
    # vanishes. It stayed there, 5.2 below a point with a positive slope SD, and was reported converged.
    @testset "a zero SD is not kept where a positive one is better" begin
        d = Beta2154.tight(105, 1e-2; extra = 2)      # two unused draws of 20 after x give the data that failed
        better = [-0.019764777, 0.23047337, 0.0040780002, -11.617522, 9.7609656, -3.093129]
        r1 = Beta2154.fit(Beta2154.SLOPE, d)
        @test r1.loglik >= -r1.nll.cold(better) - 1e-3
        @test r1.converged
        r2 = Beta2154.fit(Beta2154.BOTH, d)
        @test r2.loglik >= r1.loglik - 1e-3
    end

    # Two datasets where the fit kept a zero SD below a point with a smaller sigma in level "a" and a
    # positive slope SD, which the previous release reached. The bounds are its exact log-likelihoods.
    @testset "the random effect can take up the tight level (seed $seed)" for (seed, ref) in
            ((105, 295.961), (114, 293.147314))
        d = Beta2154.tight(seed, 1e-4; extra = 2)
        r1 = Beta2154.fit(Beta2154.SLOPE, d)
        @test r1.loglik >= ref - 1e-3
        @test r1.nll.cold(r1.theta) ≈ -r1.loglik atol = 1e-6
        r2 = Beta2154.fit(Beta2154.BOTH, d)
        @test r2.loglik >= r1.loglik - 1e-3
    end

    # Datasets where the fit ended below the previous release and was reported as converged. In the
    # first two it stayed at the fixed-effect restart point, every SD at zero, hundreds of units low:
    # sigma read from that fit shows no tight level. In the last two the search had taken another path
    # to a lower local optimum. The bounds are the previous release's log-likelihoods, which differ
    # between Julia 1.10 and 1.13 for these data.
    old = VERSION < v"1.11"
    @testset "no worse than the previous release ($name, seed $seed)" for (name, seed, σa, σb, f, ref) in
            (("all_tight_nob0", 10, 0.02, 0.02, Beta2154.THREE, old ? 555.033579 : 574.689742),
             ("tight_one_nob0", 7, 1e-3, 0.3, Beta2154.TWO, old ? 307.728362 : 288.064973),
             ("all_tight_nob0", 19, 0.02, 0.02, Beta2154.THREE, old ? 563.430027 : 576.932266),
             ("tight_one_nob0", 27, 1e-3, 0.3, Beta2154.TWO, old ? 280.485091 : 296.993567))
        r = Beta2154.fit(f, Beta2154.slopes_only(name, seed, σa, σb))
        @test r.loglik >= ref - 1e-2
        @test r.nll.cold(r.theta) ≈ -r.loglik atol = 1e-6
        @test r.converged
    end

    # An SD of zero is common in ordinary data. Each restart is a whole fit, so they run only with a
    # tightly clustered `sigma` level: here the whole fit must not cost thousands of evaluations more.
    # Allocations stand in for time, which is too noisy to assert on. The ratio is about 2200 with the one
    # repeated search and was 3800+ with the restarts as well.
    @testset "no restarts when sigma has no tight level (seed $seed)" for seed in (1, 3)
        Random.seed!(seed)
        x = randn(150); g = repeat(1:15, 10); b = 0.6 .* randn(15)
        y = [clamp(1 / (1 + exp(-(3.5 + 0.3x[i] + b[g[i]] * x[i] + 0.4randn()))), 1e-6, 1 - 1e-6) for i in 1:150]
        d = (; y, x, g = string.(g))
        f = bf(@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(sigma ~ 1))
        r = Beta2154.fit(f, d)
        @test r.theta[end-1] < -10                      # the intercept SD does end at zero
        r.nll(r.theta)
        whole = @allocated Beta2154.fit(f, d)
        one = @allocated r.nll(r.theta)
        @test whole < 3000 * one
    end

    @testset "exact ties: unbounded likelihood" begin
        d = Beta2154.tight(2, 0.0)
        fixed = Beta2154.fit(Beta2154.FIXED, d)
        # No finite maximum exists: the fit names the clamp and is not reported as converged.
        r = @test_logs (:warn, r"log sigma at its lower clamp") match_mode = :any Beta2154.fit(Beta2154.SLOPE, d)
        @test r.loglik > -1e17
        @test r.loglik >= fixed.loglik - 1e-3
        @test !r.converged
        @test minimum(r.scales[:sigma]) >= exp(-18.0)      # the scored sigma, not exp of the raw predictor
    end

    @testset "ordinary fits are unchanged" begin
        # Values from main at a8ff05575, before the fix.
        Random.seed!(1)
        x = randn(160); g = repeat(1:16, 10); b = 0.5 .* randn(16)
        y = [1 / (1 + exp(-(0.2 + 0.3x[i] + b[g[i]] * x[i] + 0.2randn()))) for i in 1:160]
        d = (; y, x, g = string.(g))
        r1 = Beta2154.fit(bf(@formula(y ~ x + (0 + x | g)), @formula(sigma ~ 1)), d)
        r2 = Beta2154.fit(bf(@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(sigma ~ x)), d)
        @test r1.converged && r2.converged
        @test r1.loglik ≈ 226.98481175612196 rtol = 1e-9
        @test r2.loglik ≈ 228.13026255226137 rtol = 1e-9
    end
end
