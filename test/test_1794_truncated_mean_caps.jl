# #1794: the zero-truncated and hurdle NB2 likelihoods use the log mean as supplied (no +-20 cap,
# as drmTMB's `drm_count_kernels.h`), and the BetaBinomial `sigma` random-effect route guards only
# the total log sigma. At size r = 1 the zero-truncated NB2 is closed form:
# log P(k) = -log1pexp(eta) - (k - 1) * log1pexp(-eta).
using Test, DRModels, Random, ForwardDiff
using SpecialFunctions: loggamma, logbeta
import Distributions

_sp1794(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))
_tlp1794(eta, k) = -_sp1794(eta) - (k - 1) * _sp1794(-eta)

@testset "#1794 kernel against a high-precision reference" begin
    setprecision(BigFloat, 3000) do
        for eta in (-800.0, -60.0, -37.5, -20.0, 0.3, 20.0, 45.0, 800.0),
                r in (1e-6, 0.7, 1.0, 1e6), k in (1, 2, 40)
            mu = exp(big(eta)); br = big(r)
            l1p = log1p(mu / br)
            ref = sum(log(br + j) for j in 0:(k-1)) - loggamma(big(k + 1)) - br * l1p +
                  k * (big(eta) - log(br) - l1p) - log(-expm1(-br * l1p))
            @test DRModels._truncnb2_logpmf(r, eta, k) ≈ Float64(ref) rtol = 1e-9 atol = 1e-9
            d = ForwardDiff.derivative(e -> DRModels._truncnb2_logpmf(r, e, k), eta)
            @test isfinite(d)
            h = big"1e-40"
            f(e) = (m = exp(e); L = log1p(m / br); -br * L + k * (e - log(br) - L) - log(-expm1(-br * L)))
            @test d ≈ Float64((f(big(eta) + h) - f(big(eta) - h)) / 2h) rtol = 1e-8 atol = 1e-8
        end
    end
end

@testset "#1794 truncated and hurdle routes score the log mean beyond +-20" begin
    rng = MersenneTwister(1794)
    ng, m = 12, 8; n = ng * m
    g = repeat(1:ng; inner = m)
    yt = [1 + rand(rng, 0:4) for _ in 1:n]
    yh = [i % 4 == 0 ? 0 : yt[i] for i in 1:n]
    data = (; g, yt = Float64.(yt), yh = Float64.(yh))
    sig = @formula(sigma ~ 1); hu = @formula(hu ~ 1); sdg = @formula(sd(g) ~ 1)
    routes = (
        ("truncated fixed", TruncatedNegBinomial2(), bf(@formula(yt ~ 1), sig), yt, false, false),
        ("hurdle fixed", NegBinomial2(), bf(@formula(yh ~ 1), sig, hu), yh, true, false),
        ("truncated sd()", TruncatedNegBinomial2(), bf(@formula(yt ~ 1 + (1 | g)), sig, sdg), yt, false, true),
        ("hurdle sd()", NegBinomial2(), bf(@formula(yh ~ 1 + (1 | g)), sig, hu, sdg), yh, true, true),
        ("truncated (1 | g)", TruncatedNegBinomial2(), bf(@formula(yt ~ 1 + (1 | g)), sig), yt, false, true),
        ("hurdle (1 | g)", NegBinomial2(), bf(@formula(yh ~ 1 + (1 | g)), sig, hu), yh, true, true),
    )
    for (label, fam, form, y, hurdle, ranef) in routes
        @testset "$label" begin
            fit = drm(form, fam; data)
            @test !haskey(fit.scales, :clamp_mu)
            for eta in (-45.0, -25.0, 25.0, 45.0)
                # intercept = eta, log sigma = 0, hu logit = 0, random-effect SD e^-30
                theta = [eta; 0.0; hurdle ? [0.0] : Float64[]; ranef ? [-30.0] : Float64[]]
                want = -sum(k == 0 ? log(0.5) : (hurdle ? log(0.5) : 0.0) + _tlp1794(eta, k) for k in y)
                @test fit.nll(theta) ≈ want rtol = 1e-8
                # slope in the intercept agrees with the value
                npos = count(>(0), y)
                slope = npos / (1 + exp(-eta)) - sum(k - 1 for k in y if k > 0) / (1 + exp(eta))
                h = 1e-4
                e1 = copy(theta); e1[1] += h; e0 = copy(theta); e0[1] -= h
                @test (fit.nll(e1) - fit.nll(e0)) / 2h ≈ slope rtol = 1e-4 atol = 1e-4
            end
        end
    end
end

@testset "#1794 BetaBinomial sigma random effect guards the total only" begin
    rng = MersenneTwister(17940)
    ng, m = 6, 40; n = ng * m
    g = repeat(1:ng; inner = m); tr = fill(20, n)
    s = [rand(rng, Distributions.BetaBinomial(20, 0.6, 0.4)) for _ in 1:n]
    data = (; g, s = Float64.(s), f = Float64.(tr .- s))
    fit = drm(bf(@formula(cbind(s, f) ~ 1), @formula(sigma ~ 1 + (1 | g)), @formula(sd(g, sigma) ~ 1)),
              BetaBinomial(); data)
    eta0, tau = 16.0, 16.0           # fixed log sigma above the +-15 guard; b near -16 offsets it
    z = range(-2.0, 0.0; length = 40_001)
    function group_ll(rows, zv)
        phi = exp(-2 * clamp(eta0 + tau * zv, -15.0, 15.0))
        a = 0.5phi; b = 0.5phi
        sum(loggamma(21) - loggamma(s[i] + 1) - loggamma(21 - s[i]) +
            logbeta(s[i] + a, 20 - s[i] + b) - logbeta(a, b) for i in rows) -
            0.5 * zv^2 - 0.5 * log(2pi)
    end
    want = -sum(1:ng) do gi
        rows = findall(==(gi), g)
        v = [group_ll(rows, zv) for zv in z]
        top = maximum(v)
        top + log(sum(exp.(v .- top)) * step(z))
    end
    @test fit.nll([0.0, eta0, log(tau)]) ≈ want rtol = 1e-6
    # the reported sigma is the guarded total the likelihood scored
    @test all(exp(-15.0) .<= fit.scales[:sigma] .<= exp(15.0))
end
