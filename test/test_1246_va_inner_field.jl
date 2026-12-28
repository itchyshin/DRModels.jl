# refs #1246 items 1 and 2: a `marginal = :VA` fit records how well each group's inner solve
# ended, `check_drm` reports it, and `converged` does not depend on the order of the rows.

module Test1246VAInnerField

using DRModels
using Test, Logging, Random, StableRNGs
import Distributions
const DR = DRModels
quiet(f) = with_logger(f, NullLogger())

function _data(rng, family; G = 12, m = 5)
    g = repeat(1:G, inner = m); x = randn(rng, G * m)
    eta = 0.4 .+ 0.3 .* x .+ (0.6 .* randn(rng, G))[g]
    mu = exp.(eta); p = 1 ./ (1 .+ exp.(-eta))
    y = [family isa DR.Poisson ? rand(rng, Distributions.Poisson(mu[i])) :
         family isa DR.NegBinomial2 ? rand(rng, Distributions.NegativeBinomial(3.0, 3 / (3 + mu[i]))) :
         family isa DR.Gamma ? rand(rng, Distributions.Gamma(3.0, mu[i] / 3)) :
         family isa DR.Beta ? rand(rng, Distributions.Beta(6p[i], 6 * (1 - p[i]))) :
         rand(rng, Distributions.Bernoulli(p[i])) for i in eachindex(mu)]
    return (y = Float64.(y), x = x, g = g)
end
_form(family) = family isa Union{DR.Poisson,DR.Binomial} ? bf(@formula(y ~ x + (1 | g))) :
    bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1))

@testset "check_drm reports the inner solves: $(nameof(typeof(family)))" for family in
        (DR.Poisson(), DR.Binomial(), DR.NegBinomial2(), DR.Gamma(), DR.Beta())
    d = _data(StableRNG(1246), family)
    fit = drm(_form(family), family; data = d, marginal = :VA, se = false)
    report = quiet(() -> check_drm(fit))
    @test report.va_inner.converged
    @test report.va_inner.groups_not_solved == 0
    @test 0 <= report.va_inner.max_ratio <= 1
    @test length(fit.scales[:va_inner_ratio]) == 12
    # The record is not a scale: `sigma`, `predict` and `simulate` do not see it.
    @test DR._scales_bookkeeping_key(:va_inner_ratio)
    s = sigma(fit)
    @test !(s isa AbstractDict) || !haskey(s, :va_inner_ratio)
    @test length(quiet(() -> simulate(fit; newdata = (x = [0.0, 1.0], g = [1, 2]), rng = StableRNG(1)))) == 2
end

@testset "an inner failure is told from an outer one" begin
    d = _data(StableRNG(1246), DR.Poisson())
    X = hcat(ones(length(d.y)), d.x)
    fitter(; g_tol = 1e-8, kw...) = quiet(() -> DR._fit_poisson_ranef_va(DR.Poisson(), d.y, X, d.g, 12,
        ["(Intercept)", "x"], :g, g_tol; kw...))
    inner = fitter(va_inner = (iters = 1, maxiters = 1))      # inner solve stopped short
    outer = fitter(g_tol = 1e3)                               # outer optimiser stopped at its start
    @test !inner.converged && !outer.converged
    a, b = quiet(() -> check_drm(inner)), quiet(() -> check_drm(outer))
    @test !a.va_inner.converged && a.va_inner.groups_not_solved > 0 && a.va_inner.max_ratio > 1
    @test b.va_inner.converged && b.va_inner.groups_not_solved == 0
    @test DR._va_inner_fields(DR.DrmFit(DR.Poisson(), inner.blocks, inner.coefnames, inner.theta,
        inner.vcov, inner.loglik, inner.nobs, false, inner.means, inner.obs,
        Dict(:va_inner_ratio => [0.1, NaN]))).va_inner ==
        (converged = false, groups_not_solved = 1, max_ratio = Inf)
end

# Item 2. With the absolute rule `max|g| <= 1e-8` that #1050 replaced, 52 of 200 such data sets
# passed for some row orders and not for others (125 of the 200 have the SD at zero).
@testset "row order does not decide `converged` at a zero random-effect SD" begin
    at_zero = 0
    for seed in 1:12
        rng = StableRNG(seed); G, m = 20, 6; n = G * m
        g = repeat(1:G, inner = m); x = randn(rng, n); b = 0.05 .* randn(rng, G)
        y = Float64.([rand(rng, Distributions.Poisson(exp(0.5 + 0.3x[i] + b[g[i]]))) for i in 1:n])
        fits = map(0:3) do r
            p = r == 0 ? collect(1:n) : randperm(StableRNG(1000seed + r), n)
            drm(_form(DR.Poisson()), DR.Poisson(); data = (y = y[p], x = x[p], g = g[p]),
                marginal = :VA, se = false)
        end
        @test all(f -> f.converged, fits)
        @test length(unique(convergence_status.(fits))) == 1
        at_zero += last(first(fits).theta) < -4
    end
    @test at_zero >= 3
end

@testset "other fits keep the ordinary report" begin
    d = _data(StableRNG(1246), DR.Poisson())
    fit = drm(_form(DR.Poisson()), DR.Poisson(); data = d, se = false)
    @test !haskey(quiet(() -> check_drm(fit)), :va_inner)
end

end # module
