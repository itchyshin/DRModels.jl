# D22-F1: the truncated LKJ normaliser (support guard < 1) was integrated by
# adaptive quadrature with atol = 1e-14. At very large eta the integrand
# (1 - rho^2)^(eta - 1) is a spike of width ~ 1/sqrt(eta) and true integral
# ~ sqrt(pi/eta), which is well above 1e-14 at eta = 1.6e6, yet quadgk's nodes
# missed the peak and returned ~ 1.9e-15 (a constant error of about 27 nat in
# the reported penalised objective). The normaliser is now the closed form
# B(1/2, eta) * P(Beta(1/2, eta) <= g^2) in log space.
using DRModels
using QuadGK
using SpecialFunctions: loggamma
using Test

const _LKJN = DRModels._lkj_log_normalizer

# High-precision reference: the integral of (1 - rho^2)^(eta - 1) over (-g, g)
# via the same Beta identity in BigFloat (substitution u = rho^2).
function _lkj_ref(eta, g; prec = 192)
    setprecision(BigFloat, prec) do
        e = BigFloat(eta); gg = BigFloat(g)
        # The integrand is a spike of width ~ 1/sqrt(e): beyond 40/sqrt(e) it is
        # below exp(-1600), so integrate (0, min(g, 40/sqrt(e))) and double.
        top = min(gg, 40 / sqrt(e))
        f(r) = (1 - r^2)^(e - 1)
        val, _ = QuadGK.quadgk(f, zero(BigFloat), top; rtol = BigFloat(10)^-25)
        log(2 * val)
    end
end

@testset "LKJ log-normaliser at large eta (D22-F1)" begin
    g = 0.9999
    # Reported case: eta ~ 1.6e6, true integral ~ 1.4e-3, quadgk returned ~1.9e-15.
    eta = 1.65e6
    want = _lkj_ref(eta, g)
    @test exp(want) > 1e-3
    @test _LKJN(eta, g) ≈ Float64(want) atol = 1e-9          # was off by about 27 nat on main

    for eta in (3.0, 12.5, 200.0, 5e3, 1e5, 1.6e6, 1e8), g in (0.5, 0.95, 0.9999)
        @test _LKJN(eta, g) ≈ Float64(_lkj_ref(eta, g)) atol = 1e-9
    end

    # Ordinary eta agrees with the previous quadrature to its own tolerance.
    for eta in (1.5, 2.5, 4.0, 10.0, 50.0), g in (0.3, 0.8, 0.99)
        q, _ = quadgk(rho -> (1 - rho^2)^(eta - 1), -g, g; rtol = 1e-12, atol = 1e-14)
        @test _LKJN(eta, g) ≈ log(q) atol = 1e-10
    end

    # Unchanged special cases.
    @test _LKJN(2.0, 0.7) == log(2 * (0.7 - 0.7^3 / 3))
    @test _LKJN(3.5, 1.0) == loggamma(0.5) + loggamma(3.5) - loggamma(4.0)

    # Argument checks are unchanged.
    @test_throws ArgumentError _LKJN(1.0, 0.9)
    @test_throws ArgumentError _LKJN(3.0, 0.0)
end
