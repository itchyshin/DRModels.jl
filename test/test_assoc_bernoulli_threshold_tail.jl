using Test, DRModels
using Distributions: Normal, quantile, logpdf

# W7D-W01-F3: the Bernoulli latent threshold is qnorm(p, lower.tail = FALSE).
# Forming quantile(Z, 1 - p) rounds 1 - p to 1 for tiny p and returns +Inf.
@testset "associate_pairs: Bernoulli threshold keeps tiny upper-tail p finite" begin
    D = DRModels
    p = 2.0^-60
    thr = -quantile(Normal(), p)              # exact by symmetry
    @test isfinite(thr) && thr > 8
    lo, hi = D._assoc_bernoulli_endpoints([0, 1], [p, p])
    @test hi[1] ≈ thr rtol = 1e-12            # y = 0: (-Inf, thr]
    @test lo[2] ≈ thr rtol = 1e-12            # y = 1: [thr, Inf)
    @test lo[1] == -Inf && hi[2] == Inf
    # Ordinary p values are unchanged by the tail-safe form.
    for q in (0.03, 0.5, 0.97)
        _, h = D._assoc_bernoulli_endpoints([0], [q])
        @test h[1] ≈ quantile(Normal(), 1 - q) rtol = 1e-12
    end

    # Frozen Gaussian-Bernoulli row: z = thr / η puts the conditional threshold
    # at 0, so the binary contribution is log(1/2), not 0.
    η = 0.9
    alpha = atanh(η / D._ASSOC_ETA_GUARD)
    @test D._assoc_eta(alpha) ≈ η
    z = thr / η
    c = (; gaussian_y = [z], gaussian_mu = [0.0], gaussian_sigma = [1.0],
         binary_y = [0], binary_p = [p])
    ll = D._assoc_loglik_gaussian_bernoulli(alpha, c)
    @test ll ≈ logpdf(Normal(), z) + log(0.5) rtol = 1e-10
end
