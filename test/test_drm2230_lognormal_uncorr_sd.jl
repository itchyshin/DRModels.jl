# LogNormal() `(1 | id) + (0 + x | id)` with `sd(id, coef(·)) ~ w` (drmTMB#2230). log y is
# Gaussian given the random effects, so the per-group Laplace value is the exact marginal.
module TestDrm2230LogNormalUncorrSD

using DRModels, Test, LinearAlgebra, Random, DelimitedFiles, TOML
import Distributions
const D = DRModels

const DIR = joinpath(@__DIR__, "fixtures", "drm2230_uncorr_sd")
const REF = TOML.parsefile(joinpath(DIR, "lognormal.toml"))
const G, M = 100, 28
const DATA = (; y = vec(readdlm(joinpath(DIR, "lognormal_y.csv"))), x = repeat(REF["x"], G),
              w = repeat(REF["w"], inner = M), id = repeat(1:G, inner = M))

const MU = @formula(y ~ x + (1 | id) + (0 + x | id))
const S0 = @formula(sd(id, coef(intercept)) ~ w)
const S1 = @formula(sd(id, coef(x)) ~ w)
const C0 = @formula(sd(id, coef(intercept)) ~ 1)
const C1 = @formula(sd(id, coef(x)) ~ 1)
const FORMS = Dict("slope" => bf(MU, @formula(sigma ~ 1), S1),
                   "intercept" => bf(MU, @formula(sigma ~ 1), S0),
                   "both" => bf(MU, @formula(sigma ~ 1), S0, S1),
                   "plain" => bf(MU, @formula(sigma ~ 1), C0, C1))

function small_data(; G = 14, m = 7, seed = 2230)
    rng = MersenneTwister(seed)
    id = repeat(1:G, inner = m); w = collect(range(-1, 1; length = G))[id]
    x = randn(rng, G * m); z = randn(rng, G * m); h = repeat(1:7, outer = (G * m) ÷ 7)
    b0 = 0.4 .* randn(rng, G); b1 = 0.6 .* randn(rng, G)
    y = exp.(0.5 .+ 0.3 .* x .+ b0[id] .+ b1[id] .* x .+ 0.4 .* randn(rng, G * m))
    return (; y, x, z, w, id, h, xg = Float64.(id) ./ G)
end

@testset "R parity: $nm" for nm in ("slope", "intercept", "both", "plain")
    ref = REF[nm]
    @test ref["converged"]
    fit = drm(FORMS[nm], LogNormal(); data = DATA)
    @test is_converged(fit)
    @test loglik(fit) ≈ ref["loglik"] atol = 5e-9 rtol = 0
    @test fit.theta ≈ ref["theta"] atol = 1e-7
    # the marginal is exact, so one node (Laplace) and five nodes per axis agree with R and each other
    o = fit.nll
    o5 = D._PairSdNll(o.kind, o.y, o.Xμ, o.Xσ, o.W, o.Z1, o.Z2, o.members, D._AGHQRule(2, 5))
    for (θ, ll) in ((ref["theta"], ref["loglik"]), (ref["theta_off"], ref["loglik_off"]))
        @test -o(θ) ≈ ll atol = 5e-9 rtol = 0
        @test -o5(θ) ≈ ll atol = 5e-9 rtol = 0
        @test o(θ) ≈ o5(θ) atol = 5e-9 rtol = 0
    end
end

@testset "recovery of the slope SD regression" begin
    fit = drm(FORMS["slope"], LogNormal(); data = DATA)
    a = coef(fit, :sd)                              # intercept log SD; slope (Intercept), w
    @test D._block_coefnames(fit, :sd) == ["id: (Intercept)", "id x: (Intercept)", "id x: w"]
    @test abs(a[1] - log(0.3)) < 0.25
    @test abs(a[2] - log(0.5)) < 0.25
    @test abs(a[3] - 0.45) < 0.1
    @test all(iszero, fit.scales[:cond_inner_fisher])
    @test length(fitted(fit)) == length(DATA.y) && fitted(fit) != fitted(fit; re = :zero)
    # quantile residuals are taken at the conditional modes, not at zero random effects
    q = residuals(fit; type = :quantile)
    @test q ≈ (log.(DATA.y) .- log.(fit.means[:mu]) .- fit.scales[:cond_eta_re]) ./ sigma(fit) atol = 1e-6
end

@testset "dense covariance oracle" begin
    d = small_data()
    fit = drm(FORMS["both"], LogNormal(); data = d)
    θ = fit.theta .+ [0.1, -0.1, 0.05, 0.2, -0.3, 0.1, 0.25]
    ll = -sum(log, d.y)
    for g in unique(d.id)
        r = findall(==(g), d.id); wg = d.w[r[1]]
        s0 = exp(θ[4] + θ[5] * wg); s1 = exp(θ[6] + θ[7] * wg)
        V = exp(2θ[3]) * I(length(r)) .+ s0^2 .+ s1^2 .* (d.x[r] * d.x[r]')
        ll += Distributions.logpdf(Distributions.MvNormal(θ[1] .+ θ[2] .* d.x[r], Symmetric(V)), log.(d.y[r]))
    end
    @test -fit.nll(θ) ≈ ll atol = 1e-10 rtol = 0
end

@testset "agrees with the general Gaussian route and the no-formula fit" begin
    d = small_data()
    fit = drm(FORMS["both"], LogNormal(); data = d)
    dense = D._fit_lognormal_multi_sd(LogNormal(), FORMS["both"], d, 1e-8)
    @test loglik(fit) ≈ loglik(dense) atol = 1e-7
    @test fit.theta ≈ dense.theta atol = 1e-4
    @test fit.vcov ≈ dense.vcov rtol = 1e-3
    @test fit.blocks == dense.blocks && fit.coefnames == dense.coefnames
    plain = drm(bf(MU, @formula(sigma ~ 1)), LogNormal(); data = d)
    @test loglik(drm(FORMS["plain"], LogNormal(); data = d)) ≈ loglik(plain) atol = 1e-6
    # term order in the formula does not matter
    swapped = drm(bf(@formula(y ~ x + (0 + x | id) + (1 | id)), @formula(sigma ~ 1), S0, S1), LogNormal(); data = d)
    @test loglik(swapped) ≈ loglik(fit) atol = 1e-8
    @test swapped.theta[[1, 2, 3, 6, 7, 4, 5]] ≈ fit.theta atol = 1e-5
end

@testset "refusals" begin
    d = small_data()
    go(f; data = d, kw...) = drm(f, LogNormal(); data, kw...)
    s1 = @formula(sigma ~ 1)
    @test_throws r"ambiguous" go(bf(MU, s1, @formula(sd(id) ~ w)))
    @test_throws r"varies within" go(bf(MU, s1, @formula(sd(id, coef(x)) ~ z)))
    @test_throws r"names a coefficient" go(bf(MU, s1, @formula(sd(id, coef(z)) ~ w)))
    @test_throws r"rank" go(bf(MU, s1, @formula(sd(id, coef(x)) ~ w + w2)); data = merge(d, (; w2 = 2 .* d.w)))
    @test_throws Exception go(bf(@formula(y ~ x + (1 | p | id) + (0 + x | p | id)), s1, S1))
    @test_throws Exception go(bf(@formula(y ~ x + (1 | id) + (0 + x | id) + (0 + z | id)), s1, S1))
    @test_throws Exception go(bf(@formula(y ~ x + (1 | id) + (0 + x | id) + (1 | h)), s1, S1))
    @test_throws Exception go(bf(MU, @formula(sigma ~ 1 + (1 | id)), S1))
    @test_throws ArgumentError go(bf(MU, s1, S1); method = :REML)
    @test_throws ArgumentError go(bf(MU, s1, S1); weights = ones(length(d.y)))
    miss = merge(d, (; y = [missing; d.y[2:end]]))
    @test_throws r"observed responses" go(bf(MU, s1, S1); data = miss)
    @test_throws r"positive" go(bf(MU, s1, S1); data = merge(d, (; y = [-1.0; d.y[2:end]])))
    # drmTMB does NOT refuse a slope variable that is constant within every group on this
    # independent route (it does for the correlated block); neither does this route.
    @test isfinite(loglik(go(bf(@formula(y ~ xg + (1 | id) + (0 + xg | id)), s1, @formula(sd(id, coef(xg)) ~ w)))))
end

end # module
