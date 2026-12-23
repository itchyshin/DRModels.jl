# The Tweedie random-effect likelihood guards only the complete predictor (fixed part plus latent
# effect), not the fixed part on its own (#1794, W14D-12-F3). The references are independent of the
# fitters: QuadGK for the quadrature routes, a one-dimensional Laplace value for `relmat`.
using DRModels, Test, Random, LinearAlgebra
import Distributions, ForwardDiff, QuadGK

const _T94 = DRModels
_t94_quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())

_t94_row(y, eta) = _T94._logpdf_tweedie(y, exp(clamp(eta, -30.0, 30.0)), 1.0, 1.5)   # phi = 1, p = 1.5

function _t94_mode(f)
    grid = -80.0:0.01:80.0
    b = grid[argmax(f.(grid))]
    for _ in 1:30
        b -= ForwardDiff.derivative(f, b) / ForwardDiff.derivative(t -> ForwardDiff.derivative(f, t), b)
    end
    return b
end
_t94_f(ys, zs, eta0, s) = b -> sum(_t94_row(ys[i], eta0 + zs[i] * b) for i in eachindex(ys)) - b^2 / (2s^2)
function _t94_marginal(ys, zs, eta0, s)                       # -log of the exact integral
    f = _t94_f(ys, zs, eta0, s); b = _t94_mode(f); top = f(b)
    val, _ = QuadGK.quadgk(t -> exp(f(t) - top), b - 15, b - 3, b - 1, b, b + 1, b + 3, b + 15; rtol = 1e-10)
    return -(top + log(val) - log(s) - 0.5 * log(2pi))
end
function _t94_laplace(ys, zs, eta0, s)                        # -log of the Laplace value
    f = _t94_f(ys, zs, eta0, s); b = _t94_mode(f)
    h = -ForwardDiff.derivative(t -> ForwardDiff.derivative(f, t), b)
    return -(f(b) - log(s) - 0.5 * log(h))
end

@testset "#1794 Tweedie: only the complete predictor is guarded" begin
    # by hand: y = 0, fixed 31, latent -31, phi = 1, p = 1.5: NLL = mu^0.5 / 0.5 = 2 (the double clip gave 2e^-0.5)
    @test -_t94_row(0.0, 31.0 - 31.0) ≈ 2 atol = 1e-14

    rng = MersenneTwister(94); G, m = 8, 6
    id = repeat(1:G, inner = m); w = repeat(Float64.(isodd.(1:G)), inner = m)
    s = repeat(0.9 .+ 0.2 .* rand(rng, m), G); x = randn(rng, G * m)
    b = randn(rng, G) .* 0.7
    y = map(1:(G * m)) do i
        mu = exp(0.4 + b[id[i]])
        k = rand(rng, Distributions.Poisson(2sqrt(mu)))
        k == 0 ? 0.0 : rand(rng, Distributions.Gamma(k, 0.5sqrt(mu)))
    end
    @test any(iszero, y)
    d = (; y, x, s, w, id)
    fits = _t94_quiet() do
        ("(1 | g)" => (drm(bf(@formula(y ~ x + (1 | id)), @formula(sigma ~ 1), @formula(nu ~ 1)), Tweedie(); data = d), :one, _t94_marginal),
         "(0 + s | g)" => (drm(bf(@formula(y ~ x + (0 + s | id)), @formula(sigma ~ 1), @formula(nu ~ 1)), Tweedie(); data = d), :s, _t94_marginal),
         "sd(g) ~ w" => (drm(bf(@formula(y ~ x + (1 | id)), @formula(sigma ~ 1), @formula(nu ~ 1), @formula(sd(id) ~ w)),
                             Tweedie(); data = d), :one, _t94_marginal),
         "relmat" => (drm(bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ 1), @formula(nu ~ 1), @formula(sd(id, relmat) ~ w)),
                          Tweedie(); data = d, K = Matrix(1.0I, G, G)), :one, _t94_laplace))
    end
    for (name, (fit, load, ref)) in fits
        @testset "$name" begin
            zs = load === :s ? s : ones(length(y))
            # theta = [intercept, x, log sigma, logit power, log SD(, slope of the log SD)]
            theta(e) = (t = zeros(length(fit.theta)); t[1] = e; t[5] = log(10.0); t)
            exact(e) = sum(ref(y[id .== g], zs[id .== g], e, 10.0) for g in 1:G)
            for e in (0.5, 29.0, 31.0, 36.0, -31.0, -36.0)
                @test fit.nll(theta(e)) ≈ exact(e) atol = 0.01
            end
            # the value does not depend on where the mode solver was last
            v = fit.nll(theta(31.0)); fit.nll(theta(-36.0))
            @test fit.nll(theta(31.0)) ≈ v atol = 1e-8
        end
    end

    # the conditional fitted value adds the mode to the fixed predictor itself
    g, ginv = _T94._fitted_link(Tweedie())
    @test ginv(g(exp(-40.0)) + 40.0) ≈ 1 atol = 1e-12
end
