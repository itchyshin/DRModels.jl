# DRModels.jl #1246 item 5: `confint(; method=:profile)` on a `marginal=:VA` fit.
# `test_profile_ci.jl` covers Laplace / Gaussian only. This cell is the independent
# check that was missing: a small Poisson `(1 | g)` VA fit, StableRNG(20261202).
# Cloud probe 2026-12-02 (Julia 1.10.14, OPENBLAS_NUM_THREADS=1): slope profile
# (−0.16256, 0.39414) sat next to Wald (−0.16242, 0.39245); the `:resd` profile
# was finite on the log-SD scale. Those numbers are not pinned here — the
# assertions are the structural ones (finite, brackets the MLE, mean ≈ Wald).
using DRModels
using Test
using StableRNGs
import Distributions

@testset "#1246 item 5: :VA profile intervals" begin
    rng = StableRNG(20261202)
    G = 12
    per = 4
    n = G * per
    g = repeat(1:G, inner = per)
    x = randn(rng, n)
    bg = 0.5 .* randn(rng, G)
    y = Float64.([rand(rng, Distributions.Poisson(exp(0.3 + 0.4 * x[i] + bg[g[i]])))
                  for i in 1:n])
    fit = drm(bf(@formula(y ~ x + (1 | g))), Poisson(); data = (; y, x, g),
              marginal = :VA)
    @test fit.marginal === :VA
    @test is_converged(fit)
    @test fit.nll !== nothing

    wald_mu = confint(fit; method = :wald, parm = :mu)
    prof_mu = confint(fit; method = :profile, parm = :mu)
    @test [r.coef for r in prof_mu] == [r.coef for r in wald_mu]
    @test all(r.estimate ≈ w.estimate for (r, w) in zip(prof_mu, wald_mu))
    @test all(isfinite(r.lower) && isfinite(r.upper) for r in prof_mu)
    @test all(r.lower < r.estimate < r.upper for r in prof_mu)
    # Slope is well identified; intercept with a random intercept is more
    # skewed, so Wald agreement is asserted only for `x` (cloud probe 2026-12-02:
    # profile (−0.16256, 0.39414) vs Wald (−0.16242, 0.39245)).
    xrow = only(r for r in prof_mu if r.coef == "x")
    xwald = only(r for r in wald_mu if r.coef == "x")
    @test xrow.lower ≈ xwald.lower atol = 0.03
    @test xrow.upper ≈ xwald.upper atol = 0.03

    pres = profile_result(fit; parm = :mu => "x")
    @test pres.failed == 0
    @test pres.attempted == pres.used == 1
    @test pres.autodiff in (:stored, :forward, :finite)
    @test all(s.evaluations > 0 for s in pres.stats)
    @test !any(s.lower_endpoint_failed || s.upper_endpoint_failed for s in pres.stats)

    prof_resd = confint(fit; method = :profile, parm = :resd)
    @test length(prof_resd) == 1
    @test only(prof_resd).coef == "g"
    @test only(prof_resd).scale === :log_sd
    @test isfinite(only(prof_resd).lower) && isfinite(only(prof_resd).upper)
    @test only(prof_resd).lower < only(prof_resd).estimate < only(prof_resd).upper
end
