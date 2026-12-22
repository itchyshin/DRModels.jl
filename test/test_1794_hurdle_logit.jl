# The hurdle logit is scored as it is, not clipped at +/-30, as drmTMB does (#1794, W14D-08-F2).
using DRModels, Test, Random
import Distributions, ForwardDiff

const _G94 = DRModels
_g94_quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())

@testset "#1794 hurdle logit: log terms by hand" begin
    # y = 0 at logit -40: NLL = log(1 + e^40) = 40, score 1; the mirror for y > 0 at +40
    @test -_G94._log_hurdle(-40.0) ≈ 40 atol = 1e-12
    @test ForwardDiff.derivative(_G94._log_hurdle, -40.0) ≈ 1 atol = 1e-12
    @test -_G94._log1m_hurdle(40.0) ≈ 40 atol = 1e-12
    @test ForwardDiff.derivative(_G94._log1m_hurdle, 40.0) ≈ -1 atol = 1e-12
    # no overflow in value, slope or curvature
    @test _G94._log_hurdle(-1000.0) == -1000
    @test ForwardDiff.derivative(_G94._log_hurdle, -1000.0) == 1
    @test ForwardDiff.derivative(t -> ForwardDiff.derivative(_G94._log_hurdle, t), -1000.0) == 0
    # inside the old band the value is the old one, bit for bit
    @test all(_G94._log_hurdle(e) === _G94._log_logistic(e) &&
              _G94._log1m_hurdle(e) === _G94._log1m_logistic(e) for e in -30.0:0.37:30.0)
    # random-intercept row: a zero carries only the hurdle term, whatever the count parameters
    for eta in (-3.0, 0.0, 5.0), ls in (-1.0, 0.5)
        @test _G94._indep_obs_terms(Val(:hnb), 0.0, eta, ls, -40.0)[1] ≈ 40 atol = 1e-12
    end
end

function _g94_hurdle_data(rng)
    n = 120; id = repeat(1:12, inner = 10); z = repeat(randn(rng, 12), inner = 10)
    x = randn(rng, n); b = 0.6 .* randn(rng, 12)
    draw(m) = (while true; k = rand(rng, Distributions.NegativeBinomial(3.0, 3 / (3 + m))); k > 0 && return float(k); end)
    pos = [draw(exp(0.8 + 0.3x[i] + b[id[i]])) for i in 1:n]
    y = [rand(rng) < 0.4 ? 0.0 : pos[i] for i in 1:n]
    return (; y, pos, x, z, id)
end

_g94_hurdle_routes() = (
    "Poisson" => d -> drm(bf(@formula(y ~ x), @formula(hu ~ 1)), _G94.Poisson(); data = d),
    "NB2" => d -> drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(hu ~ 1)), NegBinomial2(); data = d),
    "NB2 (1 | id)" => d -> drm(bf(@formula(y ~ x + (1 | id)), @formula(sigma ~ 1), @formula(hu ~ 1)),
                               NegBinomial2(); data = d),
    "NB2 sd(id)" => d -> drm(bf(@formula(y ~ x + (1 | id)), @formula(sigma ~ 1), @formula(hu ~ 1),
                                @formula(sd(id) ~ z)), NegBinomial2(); data = d))

@testset "#1794 hurdle logit: every route scores the raw logit" begin
    d = _g94_hurdle_data(MersenneTwister(1794)); n = length(d.y)
    n0 = count(iszero, d.y); n1 = n - n0
    for (name, route) in _g94_hurdle_routes()
        @testset "$name" begin
            fit = _g94_quiet(() -> route(d))
            k = only(last(only(filter(p -> first(p) === :hu, fit.blocks))))
            at(h) = (t = copy(fit.theta); t[k] = h; fit.nll(t))
            base = at(0.0) - n * log(2)              # the count part, free of the logit
            @test at(-40.0) - base ≈ 40n0 atol = 1e-6
            @test at(40.0) - base ≈ 40n1 atol = 1e-6
            @test at(-41.0) - at(-40.0) ≈ n0 atol = 1e-6
            @test at(41.0) - at(40.0) ≈ n1 atol = 1e-6
        end
    end
end

@testset "#1794 hurdle with all zeros or no zeros is not an ordinary converged fit" begin
    d = _g94_hurdle_data(MersenneTwister(1794))
    for (data, routes) in ((merge(d, (; y = zero(d.y))), _g94_hurdle_routes()[1:3]),
                           (merge(d, (; y = d.pos)), _g94_hurdle_routes()[1:3])), (name, route) in routes
        fit = _g94_quiet(() -> route(data))
        @test !is_converged(fit)
        @test convergence_status(fit) in (:degenerate, :not_converged)
        k = only(last(only(filter(p -> first(p) === :hu, fit.blocks))))
        @test !(stderror(fit)[k] < 1e3)
    end
end
