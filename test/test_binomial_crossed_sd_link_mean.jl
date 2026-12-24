using Test, DRModels, Random

# W7D-W05-F1: crossed Binomial SD regression fitted with a probit or cloglog
# link must store the inverse-link mean, not logistic(Xβ), like drmTMB's
# REPORT(mu) = exp(drm_binom_log_mu(eta, link)).
@testset "crossed Binomial SD regression stores the link's inverse mean" begin
    D = DRModels
    rng = MersenneTwister(20261213)
    n = 240
    x = randn(rng, n)
    gi = rand(rng, 1:12, n); hi = rand(rng, 1:10, n)
    ug = 0.6 .* randn(rng, 12); uh = 0.5 .* randn(rng, 10)
    ntr = rand(rng, 3:8, n)
    eta = -0.3 .+ 0.6 .* x .+ ug[gi] .+ uh[hi]
    p = -expm1.(-exp.(eta))
    s = [sum(rand(rng, ntr[i]) .< p[i]) for i in 1:n]
    data = (; s = Float64.(s), f = Float64.(ntr .- s), x,
            g = string.("g", gi), h = string.("h", hi))
    for link in (:cloglog, :probit)
        fam = D.Binomial(link = link)
        fit = drm(bf(@formula(cbind(s, f) ~ x + (1 | g) + (1 | h)),
                     @formula(sd(g, coef(intercept)) ~ 1),
                     @formula(sd(h, coef(intercept)) ~ 1)), fam; data = data)
        β = fit.theta[Dict(fit.blocks)[:mu]]
        etahat = hcat(ones(n), x) * β
        @test fit.means[:mu] ≈ D._binomial_mean.(Ref(fam), etahat) rtol = 1e-12
        @test !(fit.means[:mu] ≈ D._logistic.(etahat))
    end
end
