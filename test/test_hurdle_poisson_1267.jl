# drmTMB#1267: hurdle Poisson, spelled as in R: `TruncatedPoisson()` + `hu`
# (`truncated_poisson()` + `hu`). `Poisson()` + `hu` stays refused.
using DRModels
using Test, Random, DelimitedFiles
import Distributions

_logis1267(η) = 1 / (1 + exp(-η))
_rtp1267(rng, λ) = (while true; k = rand(rng, Distributions.Poisson(λ)); k > 0 && return k; end)

function _hp1267_data(n = 200; seed = 1267)
    rng = Random.MersenneTwister(seed)
    x = randn(rng, n); w = randn(rng, n)
    y = Float64[rand(rng) < _logis1267(-0.4 + 0.6 * w[i]) ? 0 : _rtp1267(rng, exp(0.5 + 0.4 * x[i])) for i in 1:n]
    return (; y, x, w)
end

_hu1267() = bf(@formula(y ~ x), @formula(hu ~ w))

@testset "hurdle Poisson: likelihood equals the hand computation" begin
    d = _hp1267_data()
    fit = drm(_hu1267(), TruncatedPoisson(); data = d)
    @test fit.converged && fit.family isa TruncatedPoisson
    hand(θ) = sum(eachindex(d.y)) do i
        π0 = _logis1267(θ[3] + θ[4] * d.w[i]); λ = exp(θ[1] + θ[2] * d.x[i])
        d.y[i] == 0 ? log(π0) :
            log1p(-π0) + Distributions.logpdf(Distributions.Poisson(λ), Int(d.y[i])) - log(-expm1(-λ))
    end
    @test loglik(fit) ≈ hand(fit.theta) atol = 1e-10
    rng = Random.MersenneTwister(1)
    for _ in 1:5
        θ = fit.theta .+ 0.7 .* randn(rng, 4)
        @test -fit.nll(θ) ≈ hand(θ) atol = 1e-10
    end
    # prior weights are row log-likelihood multipliers
    fw = drm(_hu1267(), TruncatedPoisson(); data = d, weights = fill(2.0, length(d.y)))
    @test fw.theta ≈ fit.theta atol = 1e-6
    @test loglik(fw) ≈ 2 * loglik(fit) atol = 1e-6
end

@testset "hurdle Poisson: post-fit methods use the hurdle part" begin
    d = _hp1267_data()
    fit = drm(_hu1267(), TruncatedPoisson(); data = d)
    pp = predict_parameters(fit, d)
    λ, π0 = pp[:mu], pp[:hu]
    Ey = (1 .- π0) .* λ ./ (-expm1.(-λ))
    @test fitted(fit) ≈ Ey atol = 1e-10
    @test residuals(fit) ≈ d.y .- Ey atol = 1e-10
    @test DRModels._bridge_fitted_marginal(fit)[1] ≈ Ey atol = 1e-10
    ys = simulate(fit; rng = Random.MersenneTwister(3), nsim = 200)
    draws = reduce(hcat, ys)
    @test any(==(0), draws)
    @test sum(draws .== 0) / length(draws) ≈ sum(π0) / length(π0) atol = 0.01
    @test sum(draws) / length(draws) ≈ sum(Ey) / length(Ey) atol = 0.03
    # quantile residuals randomise within the mixture CDF (a zero sits in [0, π])
    r = residuals(fit; type = :quantile, rng = Random.MersenneTwister(4))
    @test all(isfinite, r)
    z = findall(==(0), d.y)
    Φr = Distributions.cdf.(Distributions.Normal(), r)
    @test all(Φr[z] .<= π0[z] .+ 1e-8)
    pos = findall(>(0), d.y)
    @test all(Φr[pos] .>= π0[pos] .- 1e-8)
end

@testset "hurdle Poisson: intervals and comparison with hurdle NB2" begin
    d = _hp1267_data()
    fit = drm(_hu1267(), TruncatedPoisson(); data = d)
    b = bootstrap_result(fit; data = d, B = 20, rng = Random.MersenneTwister(5))
    @test b.failed == 0
    @test all(isfinite(r.lower) && isfinite(r.upper) for r in b.summary)
    ci = confint(fit; method = :profile)
    @test all(isfinite(r.lower) && isfinite(r.upper) for r in ci)
    nb = drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(hu ~ w)), NegBinomial2(); data = d)
    lr = lrtest(fit, nb)
    @test lr.dof == 1
    @test lr.statistic ≈ 2 * (loglik(nb) - loglik(fit)) atol = 1e-8
end

@testset "hurdle Poisson: refusals" begin
    d = _hp1267_data(60)
    msg(f) = try; f(); ""; catch e; sprint(showerror, e); end
    @test occursin("TruncatedPoisson()", msg(() -> drm(_hu1267(), Poisson(); data = d)))
    @test occursin("`hu ~ 0`", msg(() -> drm(bf(@formula(y ~ x), @formula(hu ~ 0)), TruncatedPoisson(); data = d)))
    @test occursin("does not support `offset", msg(() ->
        drm(bf(@formula(y ~ x + offset(w)), @formula(hu ~ 1)), TruncatedPoisson(); data = d)))
    @test occursin("at least one positive count", msg(() ->
        drm(_hu1267(), TruncatedPoisson(); data = (; y = zeros(60), x = d.x, w = d.w))))
    y2 = copy(d.y); y2[1] = 1.5
    @test occursin("non-negative integer", msg(() ->
        drm(_hu1267(), TruncatedPoisson(); data = (; y = y2, x = d.x, w = d.w))))
    g = repeat(1:10, inner = 6)
    @test occursin("fixed effects only", msg(() ->
        drm(bf(@formula(y ~ x + (1 | g)), @formula(hu ~ 1)), TruncatedPoisson(); data = (; y = d.y, x = d.x, g))))
end

# The drmTMB#1267 data: n = 120, `set.seed(20290905)`, x, w ~ N(0, 1), z ~ Bernoulli(plogis(-0.3 + 0.5w)),
# y ~ Poisson(exp(0.5 + 0.45x)) redrawn until positive, then set to 0 where z = 1.
# Reference: drmTMB 0.9.0, `drmTMB(bf(y ~ 1 + x, hu ~ 1 + w), family = truncated_poisson())`.
@testset "hurdle Poisson: matches drmTMB truncated_poisson() on the #1267 data" begin
    m, _ = readdlm(joinpath(@__DIR__, "fixtures", "hurdle_poisson_1267.csv"), ','; header = true)
    d = (; y = Float64.(m[:, 1]), x = Float64.(m[:, 2]), w = Float64.(m[:, 3]))
    fit = drm(bf(@formula(y ~ 1 + x), @formula(hu ~ 1 + w)), TruncatedPoisson(); data = d)
    @test fit.converged
    @test loglik(fit) ≈ -180.727425089 atol = 1e-6
    @test coef(fit, :mu) ≈ [0.396942050642, 0.436853382714] atol = 1e-5
    @test coef(fit, :hu) ≈ [-0.720525794700, 0.324879721912] atol = 1e-5
    @test sqrt.([vcov(fit)[i, i] for i in 1:4]) ≈
          [0.113406450701, 0.102199078568, 0.196792182015, 0.218250548049] atol = 1e-5
    @test fitted(fit)[1:5] ≈
          [1.363195010252, 1.488822261078, 0.963777107374, 1.923880699529, 1.218703841690] atol = 1e-5
end
