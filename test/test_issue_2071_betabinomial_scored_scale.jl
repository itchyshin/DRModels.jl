# Refs #2071: Beta-binomial fits must store the dispersion scale scored by the
# likelihood (`exp.(clamp.(eta_sigma, -15.0, 15.0))`) while keeping the working
# log-dispersion coefficient and guard unchanged.

module TestIssue2071BetaBinomialScoredScale

using DRModels
using Test, Random
import Distributions

function _underdispersed_fixture()
    i = 1:120
    x = sin.(i)
    g = repeat(1:12, inner = 10)
    trials = 8 .+ mod.(i, 4)
    k = round.(Int, trials ./ (1 .+ exp.(-0.2 .- 0.7 .* x)))
    return (; x, k, fail = trials .- k, trials, g)
end

function _interior_fixture()
    rng = MersenneTwister(2071)
    G = 12
    m = 15
    n = G * m
    g = repeat(1:G, inner = m)
    x = randn(rng, n)
    b0 = 0.4 .* randn(rng, G)
    b1 = 0.25 .* randn(rng, G)
    trials = fill(20, n)
    phi = 8.0
    mu = 1 ./ (1 .+ exp.(-(0.2 .+ 0.6 .* x .+ b0[g] .+ b1[g] .* x)))
    k = [rand(rng, Distributions.BetaBinomial(trials[i], mu[i] * phi, (1 - mu[i]) * phi)) for i in 1:n]
    return (; x, k, fail = trials .- k, trials, g)
end

@testset "BetaBinomial fixed-effect scored scale (Refs #2071)" begin
    # Active lower guard (reproducer from #2071)
    d = _underdispersed_fixture()
    fit = drm(bf(@formula(cbind(k, fail) ~ x)), BetaBinomial();
              data = (; d.x, d.k, d.fail), control = DRMControl(se = false))
    b_sigma = only(coef(fit, :sigma))
    @test b_sigma < -15.0
    @test all(==(exp(-15.0)), fit.scales[:sigma])
    @test sigma(fit) == fit.scales[:sigma]
    @test fit.scales[:sigma][1] != exp(b_sigma)

    # Rebuilding the likelihood from stored mu and stored sigma reproduces loglik(fit)
    b_mu = coef(fit, :mu)
    eta_mu = b_mu[1] .+ b_mu[2] .* d.x
    sig = fit.scales[:sigma]
    ll_rebuilt = sum(
        DRModels._betabinomial_logit_ll(d.trials[i], d.k[i], eta_mu[i], inv(sig[i]^2))
        for i in eachindex(d.k)
    )
    @test ll_rebuilt ≈ loglik(fit) rtol = 1e-10

    # Interior fit: guard is identity, stored scale equals exp(coef) bit-for-bit
    di = _interior_fixture()
    fi = drm(bf(@formula(cbind(k, fail) ~ x)), BetaBinomial();
             data = (; di.x, di.k, di.fail), control = DRMControl(se = false))
    bi_sigma = only(coef(fi, :sigma))
    @test abs(bi_sigma) < 15.0
    @test fi.scales[:sigma] == fill(exp(bi_sigma), length(di.k))
    @test sigma(fi) == fi.scales[:sigma]
    bi_mu = coef(fi, :mu)
    eta_mui = bi_mu[1] .+ bi_mu[2] .* di.x
    sigi = fi.scales[:sigma]
    ll_i = sum(
        DRModels._betabinomial_logit_ll(di.trials[i], di.k[i], eta_mui[i], inv(sigi[i]^2))
        for i in eachindex(di.k)
    )
    @test ll_i ≈ loglik(fi) rtol = 1e-10
end

@testset "BetaBinomial ordinary grouped (1 | g) scored scale (Refs #2071)" begin
    d = _underdispersed_fixture()
    di = _interior_fixture()
    for marg in (:LA, :Laplace)
        fit = drm(bf(@formula(cbind(k, fail) ~ x + (1 | g)), @formula(sigma ~ 1)),
                  BetaBinomial(); data = (; d.x, d.k, d.fail, d.g),
                  se = false, marginal = marg)
        b_sigma = only(coef(fit, :sigma))
        @test b_sigma < -15.0
        @test all(==(exp(-15.0)), fit.scales[:sigma])
        @test sigma(fit) == fit.scales[:sigma]

        fi = drm(bf(@formula(cbind(k, fail) ~ x + (1 | g)), @formula(sigma ~ 1)),
                 BetaBinomial(); data = (; di.x, di.k, di.fail, di.g),
                 se = false, marginal = marg)
        bi_sigma = only(coef(fi, :sigma))
        @test abs(bi_sigma) < 15.0
        @test fi.scales[:sigma] == fill(exp(bi_sigma), length(di.k))
        @test sigma(fi) == fi.scales[:sigma]
    end
end

@testset "BetaBinomial correlated grouped (1 + x | g) scored scale (Refs #2071)" begin
    d = _underdispersed_fixture()
    fit = drm(bf(@formula(cbind(k, fail) ~ x + (1 + x | g)), @formula(sigma ~ 1)),
              BetaBinomial(); data = (; d.x, d.k, d.fail, d.g), se = false)
    b_sigma = only(coef(fit, :sigma))
    @test b_sigma < -15.0
    @test all(==(exp(-15.0)), fit.scales[:sigma])
    @test sigma(fit) == fit.scales[:sigma]

    di = _interior_fixture()
    fi = drm(bf(@formula(cbind(k, fail) ~ x + (1 + x | g)), @formula(sigma ~ 1)),
             BetaBinomial(); data = (; di.x, di.k, di.fail, di.g), se = false)
    bi_sigma = only(coef(fi, :sigma))
    @test abs(bi_sigma) < 15.0
    @test fi.scales[:sigma] == fill(exp(bi_sigma), length(di.k))
    @test sigma(fi) == fi.scales[:sigma]
end

@testset "BetaBinomial SD-regression routes scored scale (Refs #2071)" begin
    d = _underdispersed_fixture()
    di = _interior_fixture()

    # Mean SD regression: sd(g) ~ 1
    fsd = drm(bf(@formula(cbind(k, fail) ~ x + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ 1)),
              BetaBinomial(); data = (; d.x, d.k, d.fail, d.g), se = false)
    @test only(coef(fsd, :sigma)) < -15.0
    @test all(==(exp(-15.0)), fsd.scales[:sigma])
    @test sigma(fsd) == fsd.scales[:sigma]

    fsdi = drm(bf(@formula(cbind(k, fail) ~ x + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ 1)),
               BetaBinomial(); data = (; di.x, di.k, di.fail, di.g), se = false)
    bsdi = only(coef(fsdi, :sigma))
    @test abs(bsdi) < 15.0
    @test fsdi.scales[:sigma] == fill(exp(bsdi), length(di.k))
    @test sigma(fsdi) == fsdi.scales[:sigma]

    # Sigma SD regression: sd(g, sigma) ~ 1
    fssd = drm(bf(@formula(cbind(k, fail) ~ x), @formula(sigma ~ 1 + (1 | g)), @formula(sd(g, sigma) ~ 1)),
               BetaBinomial(); data = (; d.x, d.k, d.fail, d.g), se = false)
    bssd = only(coef(fssd, :sigma))
    @test bssd < -15.0
    @test all(==(exp(-15.0)), fssd.scales[:sigma_fixed])
    modes = fssd.scales[:sigma_random_effect]
    @test fssd.scales[:sigma] == exp.(clamp.(clamp(bssd, -15.0, 15.0) .+ modes[d.g], -15.0, 15.0))
    @test sigma(fssd) == fssd.scales[:sigma]

    fssdi = drm(bf(@formula(cbind(k, fail) ~ x), @formula(sigma ~ 1 + (1 | g)), @formula(sd(g, sigma) ~ 1)),
                BetaBinomial(); data = (; di.x, di.k, di.fail, di.g), se = false)
    bssdi = only(coef(fssdi, :sigma))
    @test abs(bssdi) < 15.0
    @test fssdi.scales[:sigma_fixed] == fill(exp(bssdi), length(di.k))
    modesi = fssdi.scales[:sigma_random_effect]
    @test fssdi.scales[:sigma] == exp.(clamp.(bssdi .+ modesi[di.g], -15.0, 15.0))
    @test sigma(fssdi) == fssdi.scales[:sigma]
end

end # module
