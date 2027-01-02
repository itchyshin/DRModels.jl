# Refs #2138: `associate_pairs()` positional signature, post-fit accessors,
# explicit drmTMB refusals, and 5-class numerical parity against drmTMB 0.9.0
# (Totoro R 4.6.1, OPENBLAS_NUM_THREADS=1).
using DRModels
import Distributions
using Test

@testset "associate_pairs() against drmTMB (#2138)" begin
    # Deterministic 160-row dataset matching the Totoro drmTMB 0.9.0 reference run
    n = 160
    k = collect(1:n)
    x = collect(range(-1.2, 1.2; length = n))
    z1 = @. sin(k * 1.13) + 0.55 * cos(k * 2.41)
    z2 = @. 0.45 * z1 + sqrt(1 - 0.45^2) * (cos(k * 1.67) - 0.45 * sin(k * 2.93))
    z3 = @. -0.35 * z1 + sqrt(1 - 0.35^2) * (sin(k * 2.11) + 0.50 * cos(k * 3.07))

    N01 = Distributions.Normal()
    y_g = @. 0.3 + 0.5 * x + 0.7 * z1
    p_b1 = @. 1 / (1 + exp(-(0.1 + 0.4 * x)))
    y_b1 = Float64.([Distributions.cdf(N01, z2[i]) > (1 - p_b1[i]) ? 1 : 0 for i in 1:n])
    p_b2 = @. 1 / (1 + exp(-(-0.2 + 0.5 * x)))
    y_b2 = Float64.([Distributions.cdf(N01, z3[i]) > (1 - p_b2[i]) ? 1 : 0 for i in 1:n])

    function _nb2_q(u, r, mu)
        d = Distributions.NegativeBinomial(r, r / (r + mu))
        return Float64(Distributions.quantile(d, clamp(u, 1e-6, 1 - 1e-6)))
    end
    y_nb1 = [_nb2_q(Distributions.cdf(N01, z2[i]), 2.0, exp(0.6 + 0.3 * x[i])) for i in 1:n]
    y_nb2 = [_nb2_q(Distributions.cdf(N01, z3[i]), 1.5, exp(0.4 - 0.25 * x[i])) for i in 1:n]

    dat = (; x, y_g, y_b1, y_b2, y_nb1, y_nb2)

    fg   = drm(bf(@formula(y_g ~ x), @formula(sigma ~ 1)), Gaussian(); data = dat)
    fb1  = drm(bf(@formula(y_b1 ~ x)), Binomial(); data = dat)
    fb2  = drm(bf(@formula(y_b2 ~ x)), Binomial(); data = dat)
    fnb1 = drm(bf(@formula(y_nb1 ~ x), @formula(sigma ~ 1)), NegBinomial2(); data = dat)
    fnb2 = drm(bf(@formula(y_nb2 ~ x), @formula(sigma ~ 1)), NegBinomial2(); data = dat)

    @testset "positional kernel/association and 5-class drmTMB 0.9.0 parity" begin
        a_gb_pos = associate_pairs(fg, fb1, latent_normal())
        a_gb_pos2 = associate_pairs(fg, fb1, latent_normal(), @formula(association ~ 1))
        a_gb_kw = associate_pairs(fg, fb1; kernel = latent_normal())
        @test isapprox(a_gb_pos.eta, a_gb_kw.eta; atol = 1e-12)
        @test isapprox(a_gb_pos2.eta, a_gb_kw.eta; atol = 1e-12)
        @test isapprox(a_gb_pos.eta, 0.457819630004; atol = 1e-5)
        @test isapprox(a_gb_pos.loglik, -232.353865282101; atol = 1e-5)
        @test isapprox(only(coef(a_gb_pos)), 0.494549810378; atol = 1e-5)

        a_gn = associate_pairs(fg, fnb1, latent_normal())
        @test isapprox(a_gn.eta, 0.447576649001; atol = 1e-5)
        @test isapprox(loglikelihood(a_gn), -390.528549029119; atol = 1e-5)
        @test isapprox(only(coef(a_gn)), 0.481666293789; atol = 1e-5)

        a_bb = associate_pairs(fb1, fb2, latent_normal())
        @test isapprox(a_bb.eta, -0.207440622672; atol = 1e-5)
        @test isapprox(loglik(a_bb), -212.415017508720; atol = 1e-5)
        @test isapprox(only(coef(a_bb)), -0.210495608533; atol = 1e-5)

        a_bn = associate_pairs(fb1, fnb2, latent_normal())
        @test isapprox(a_bn.eta, -0.122086673102; atol = 1e-5)
        @test isapprox(loglik(a_bn), -351.178321256776; atol = 1e-5)
        @test isapprox(only(coef(a_bn)), -0.122698853738; atol = 1e-5)

        a_nn = associate_pairs(fnb1, fnb2, latent_normal())
        @test isapprox(a_nn.eta, -0.145808680846; atol = 1e-5)
        @test isapprox(loglik(a_nn), -513.232460537566; atol = 1e-5)
        @test isapprox(only(coef(a_nn)), -0.146855520160; atol = 1e-5)
    end

    @testset "PairAssociation accessors: nobs, loglik, loglikelihood, coef, coefnames, fitted" begin
        a_gb = associate_pairs(fg, fb1, latent_normal())
        @test nobs(a_gb) == n
        @test loglik(a_gb) == a_gb.loglik
        @test loglikelihood(a_gb) == a_gb.loglik
        @test coef(a_gb) == a_gb.coefficients
        @test coefnames(a_gb) == ["(Intercept)"]
        # Returning a copy prevents accidental mutation of the fit
        c = coef(a_gb); c[1] = 99.0
        @test coef(a_gb) == a_gb.coefficients

        # fitted(a) returns n x 2 matrix of frozen marginal fitted means in (fit_1, fit_2) order
        # drmTMB 0.9.0 head: col1 = [-0.28455866, -0.27721762, -0.26987657],
        #                    col2 = [ 0.33179919,  0.33311101,  0.33442542]
        F = fitted(a_gb)
        @test F isa Matrix{Float64}
        @test size(F) == (n, 2)
        @test isapprox(F[1:3, 1], [-0.28455866, -0.27721762, -0.26987657]; atol = 1e-5)
        @test isapprox(F[1:3, 2], [ 0.33179919,  0.33311101,  0.33442542]; atol = 1e-5)
        @test F[:, 1] == fitted(fg)
        @test F[:, 2] == fitted(fb1)

        # Swapping margin order preserves eta/loglik and swaps fitted() columns
        a_bg = associate_pairs(fb1, fg, latent_normal())
        @test isapprox(a_bg.eta, a_gb.eta; atol = 1e-12)
        F_rev = fitted(a_bg)
        @test size(F_rev) == (n, 2)
        @test F_rev[:, 1] == fitted(fb1)
        @test F_rev[:, 2] == fitted(fg)

        # Works for all rectangle classes too (e.g. NB2 x NB2)
        a_nn = associate_pairs(fnb1, fnb2, latent_normal())
        F_nn = fitted(a_nn)
        @test size(F_nn) == (n, 2)
        @test F_nn[:, 1] == fitted(fnb1)
        @test F_nn[:, 2] == fitted(fnb2)
    end

    @testset "explicit drmTMB-matching refusals on PairAssociation" begin
        a_gb = associate_pairs(fg, fb1, latent_normal())
        @test_throws ArgumentError update(a_gb)
        @test_throws ArgumentError rho12(a_gb)
        @test_throws ArgumentError corpairs(a_gb)
        @test_throws ArgumentError corpairs(a_gb; format = :table)
        @test_throws ArgumentError residuals(a_gb)
        @test_throws ArgumentError sigma(a_gb)
    end
end
