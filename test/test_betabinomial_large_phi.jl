# D07-F1: the beta-binomial log-pmf lost precision at large precision phi.
# `_betabinomial_logit_ll` subtracted loggamma terms that are each of size
# about phi * log(phi); at phi = exp(30) (the clamped default start for
# log sigma = -15) float64 rounding left n = k = 1, mu = 0.5 at -0.6875 instead
# of -log(2) = -0.6931 (error grows with phi). The large-phi branch now takes
# the loggamma differences in an O(1)-cancellation form.
using DRModels
using ForwardDiff
using SpecialFunctions: loggamma
using Test

const _BBLL = DRModels._betabinomial_logit_ll

# Exact reference for integer n, k: the log rising factorials summed in BigFloat.
function _bb_ref(n, k, η, φ; prec = 512)
    setprecision(BigFloat, prec) do
        e = BigFloat(η); f = BigFloat(φ)
        α = f / (1 + exp(-e)); β = f / (1 + exp(e))
        rf(x, m) = sum((log(x + j) for j in 0:(m - 1)); init = zero(BigFloat))
        lc = loggamma(BigFloat(n) + 1) - loggamma(BigFloat(k) + 1) - loggamma(BigFloat(n - k) + 1)
        lc + rf(α, k) + rf(β, n - k) - rf(f, n)
    end
end

# The expression used on main, for the bit-for-bit check at ordinary phi.
function _bb_old(n, k, η, φ)
    η = clamp(η, -700.0, 700.0)
    α = φ * (1 / (1 + exp(-η))); β = φ * (1 / (1 + exp(η)))
    return DRModels._logchoose(n, k) + (loggamma(k + α) + loggamma(n - k + β) - loggamma(n + α + β)) -
           (loggamma(α) + loggamma(β) - loggamma(α + β))
end

@testset "beta-binomial log-pmf at large precision (D07-F1)" begin
    # The reported case.
    φ = exp(30.0)
    @test _BBLL(1, 1, 0.0, φ) ≈ -log(2) atol = 1e-12     # was -0.6875 on main
    @test abs(_BBLL(1, 1, 0.0, φ) + 0.6875) > 1e-3

    # Accuracy against the exact reference across a wide phi / eta / count grid.
    for lφ in (8.0, 12.0, 20.0, 30.0, 40.0, 60.0), η in (-3.0, 0.0, 0.4, 2.7),
        (n, k) in ((1, 0), (1, 1), (5, 2), (30, 17), (200, 3))
        got = _BBLL(n, k, η, exp(lφ))
        want = Float64(_bb_ref(n, k, η, exp(BigFloat(lφ))))
        @test got ≈ want atol = 1e-10 rtol = 1e-10
    end

    # Ordinary phi (below the switch-over) is identical to the old expression.
    for φ in (0.05, 0.7, 3.0, 12.0, 150.0, 999.0), η in (-4.0, -0.5, 0.0, 1.3, 5.0),
        (n, k) in ((1, 0), (1, 1), (8, 3), (25, 25), (40, 11))
        @test _BBLL(n, k, η, φ) === _bb_old(n, k, η, φ)
    end

    # Gradients through ForwardDiff stay finite and accurate at large phi
    # (reference: a high-precision central difference of the exact value).
    cd(f, x) = (h = BigFloat(10)^-20; setprecision(BigFloat, 512) do
                    (f(BigFloat(x) + h) - f(BigFloat(x) - h)) / (2h) end)
    for (η0, lφ) in ((0.0, 30.0), (0.6, 25.0))
        g = ForwardDiff.derivative(e -> _BBLL(7, 3, e, exp(lφ)), η0)
        gref = cd(e -> _bb_ref(7, 3, e, exp(BigFloat(lφ))), η0)
        @test isfinite(g)
        @test g ≈ Float64(gref) atol = 1e-8
        h = ForwardDiff.derivative(l -> _BBLL(7, 3, η0, exp(l)), lφ)
        href = cd(l -> _bb_ref(7, 3, η0, exp(l)), lφ)
        @test isfinite(h)
        @test h ≈ Float64(href) atol = 1e-8
    end
end

@testset "beta-binomial large phi: finite curvature in the separated directions" begin
    φ = exp(30.0)
    for (k, η) in ((3, 700.0), (0, -700.0))
        h = DRModels.ForwardDiff.hessian(
            p -> DRModels._betabinomial_logit_ll(3, k, p[1], exp(p[2])), [η, log(φ)])
        @test all(isfinite, h)
    end
end
