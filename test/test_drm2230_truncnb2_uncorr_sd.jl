# TruncatedNegBinomial2() `(1 | id) + (0 + x | id)` with `sd(id, coef(·)) ~ w` (drmTMB#2230):
# drmTMB's Laplace objective, with the observed inner Hessian.
module TestDrm2230TruncNB2UncorrSD

using DRModels, Test, Random, DelimitedFiles, TOML
import Distributions, ForwardDiff
const D = DRModels

const DIR = joinpath(@__DIR__, "fixtures", "drm2230_uncorr_sd")
const REF = TOML.parsefile(joinpath(DIR, "truncated_nbinom2.toml"))
const G, M = 100, 28
const DATA = (; y = vec(readdlm(joinpath(DIR, "truncated_nbinom2_y.csv"))), x = repeat(REF["x"], G),
              w = repeat(REF["w"], inner = M), id = repeat(1:G, inner = M))

const MU = @formula(y ~ x + (1 | id) + (0 + x | id))
const S0 = @formula(sd(id, coef(intercept)) ~ w)
const S1 = @formula(sd(id, coef(x)) ~ w)
const FORMS = Dict("slope" => bf(MU, @formula(sigma ~ 1), S1),
                   "intercept" => bf(MU, @formula(sigma ~ 1), S0),
                   "both" => bf(MU, @formula(sigma ~ 1), S0, S1),
                   "plain" => bf(MU, @formula(sigma ~ 1), @formula(sd(id, coef(intercept)) ~ 1),
                                 @formula(sd(id, coef(x)) ~ 1)))

# log s_g of the intercept and slope terms from an R-ordered θ
function log_sds(nm, θ)
    a = θ[4:end]; w = REF["w"]
    nm == "slope" && return fill(a[1], G), a[2] .+ a[3] .* w
    nm == "intercept" && return a[1] .+ a[2] .* w, fill(a[3], G)
    nm == "both" && return a[1] .+ a[2] .* w, a[3] .+ a[4] .* w
    return fill(a[1], G), fill(a[2], G)
end

@testset "R parity: $nm" for nm in ("slope", "intercept", "both", "plain")
    ref = REF[nm]
    @test ref["converged"]
    fit = drm(FORMS[nm], TruncatedNegBinomial2(); data = DATA)
    @test is_converged(fit) && fit.marginal === :Laplace
    @test loglik(fit) ≈ ref["loglik"] atol = 5e-9 rtol = 0
    @test fit.theta ≈ ref["theta"] atol = 1e-7
    o = fit.nll
    @test -o(ref["theta"]) ≈ ref["loglik"] atol = 5e-9 rtol = 0
    @test -o(ref["theta_off"]) ≈ ref["loglik_off"] atol = 5e-9 rtol = 0

    # 2×2 inner Hessian blocks: the observed weights reproduce TMB's exact Hessian, the expected do not
    θ = ref["theta"]; l0, l1 = log_sds(nm, θ)
    _, U, fisher = D._pair_eval(o, θ)
    @test !any(fisher)
    η0 = o.Xμ * θ[1:2]; lσ = fill(θ[3], length(DATA.y))
    gap = 0.0
    for (j, g) in enumerate(Int.(ref["h_group"]))
        args = (o.kind, o.members[g], o.y, η0, lσ, o.W, exp(l0[g]), exp(l1[g]), U[1, g], U[2, g])
        R = [ref["h11"][j], ref["h12"][j], ref["h22"][j]]
        @test collect(D._pair_group_terms(args...)[4:6]) ≈ R rtol = 1e-8
        gap = max(gap, maximum(abs, collect(D._pair_group_terms(args...; expected = true)[4:6]) .- R))
    end
    @test gap > 1e-2
end

@testset "recovery of the slope SD regression" begin
    fit = drm(FORMS["slope"], TruncatedNegBinomial2(); data = DATA)
    a = coef(fit, :sd)
    @test D._block_coefnames(fit, :sd) == ["id: (Intercept)", "id:x: (Intercept)", "id:x: w"]
    @test abs(a[1] - log(0.3)) < 0.25
    @test abs(a[2] - log(0.5)) < 0.25
    @test abs(a[3] - 0.45) < 0.1
    @test length(fitted(fit)) == length(DATA.y) && fitted(fit) != fitted(fit; re = :zero)
    # quantile residuals are taken at the conditional modes, not at zero random effects
    @test 0.85 < sqrt(sum(abs2, residuals(fit; type = :quantile)) / length(DATA.y)) < 1.1
    @test loglik(update(fit; data = DATA)) ≈ loglik(fit) atol = 1e-8
end

@testset "row terms" begin
    k = Val(:tnb)
    for lσ in (-9.0, -2.0, -0.9, 0.0, 1.2), η in (-9.0, -2.0, 0.3, 2.0, 5.0), y in (1.0, 2.0, 7.0, 60.0)
        v, d1, w, _ = D._pair_obs_terms(k, y, η, lσ)
        f = h -> D._pair_obs_terms(k, y, h, lσ)[1]
        @test d1 ≈ ForwardDiff.derivative(f, η) atol = 1e-7 rtol = 1e-7
        @test w ≈ ForwardDiff.derivative(h -> D._pair_obs_terms(k, y, h, lσ)[2], η) atol = 1e-7 rtol = 1e-7
    end
    # density and expected weight against direct sums over the zero-truncated law
    r = exp(1.8); μ = exp(0.7); d = Distributions.NegativeBinomial(r, r / (r + μ))
    pr = [Distributions.pdf(d, j) / (1 - Distributions.pdf(d, 0)) for j in 1:400]
    t = [D._pair_obs_terms(k, Float64(j), 0.7, -0.9) for j in 1:400]
    @test exp(-t[3][1]) ≈ pr[3] rtol = 1e-12
    @test sum(pr .* getindex.(t, 3)) ≈ t[1][4] rtol = 1e-10
    @test abs(sum(pr .* getindex.(t, 2))) < 1e-10
end

@testset "positive-definiteness guard" begin
    # y = 1 at a large mean and heavy overdispersion has negative observed curvature
    k = Val(:tnb); n = 10; y = ones(n); lσ = fill(-0.5 * log(0.1), n); η = fill(log(100.0), n)
    @test D._pair_obs_terms(k, 1.0, η[1], lσ[1])[3] < 0
    W = hcat(ones(n), collect(range(-1, 1; length = n)))
    raw = D._pair_group_terms(k, 1:n, y, η, lσ, W, 5.0, 5.0, 0.0, 0.0)
    @test !D._pair_pd(raw[4:6]...)
    t, fisher = D._pair_terms_pd(k, 1:n, y, η, lσ, W, 5.0, 5.0, 0.0, 0.0)
    @test fisher && D._pair_pd(t[4:6]...)
    @test t[1:3] == raw[1:3]
    val, _, _, flag = D._pair_group_nll(k, 1:n, y, η, lσ, W, 5.0, 5.0, D._AGHQRule(2, 1))
    @test isfinite(val) && !flag                    # the mode itself has a positive-definite block
    # no θ gives NaN
    o = drm(FORMS["slope"], TruncatedNegBinomial2(); data = DATA, se = false).nll
    for v in (-60.0, -10.0, 10.0, 60.0), j in 1:6
        θ = copy(REF["slope"]["theta"]); θ[j] = v
        @test !isnan(o(θ))
    end
end

@testset "refusals" begin
    rng = MersenneTwister(2230); n = 98
    id = repeat(1:14, inner = 7)
    d = (; y = Float64.(1 .+ rand(rng, 0:5, n)), x = randn(rng, n), z = randn(rng, n), id,
         w = collect(range(-1, 1; length = 14))[id], h = repeat(1:7, outer = 14), xg = id ./ 14)
    go(f; data = d, kw...) = drm(f, TruncatedNegBinomial2(); data, kw...)
    s1 = @formula(sigma ~ 1)
    @test_throws r"ambiguous" go(bf(MU, s1, @formula(sd(id) ~ w)))
    @test_throws r"varies within" go(bf(MU, s1, @formula(sd(id, coef(x)) ~ z)))
    @test_throws r"names a coefficient" go(bf(MU, s1, @formula(sd(id, coef(z)) ~ w)))
    @test_throws r"rank" go(bf(MU, s1, @formula(sd(id, coef(x)) ~ w + w2)); data = merge(d, (; w2 = 2 .* d.w)))
    @test_throws Exception go(bf(@formula(y ~ x + (1 | p | id) + (0 + x | p | id)), s1, S1))
    @test_throws ArgumentError go(bf(@formula(y ~ x + (1 | id) + (0 + x | id) + (0 + z | id)), s1, S1))
    @test_throws ArgumentError go(bf(@formula(y ~ x + (1 | id) + (0 + x | id) + (1 | h)), s1, S1))
    @test_throws ArgumentError go(bf(@formula(y ~ x + (1 | id) + (1 | h)), s1, @formula(sd(id) ~ w)))
    @test_throws ArgumentError go(bf(@formula(y ~ x + (1 | h) + (0 + x | id)), s1, S1))
    @test_throws Exception go(bf(MU, @formula(sigma ~ 1 + (1 | id)), S1))
    @test_throws ArgumentError go(bf(MU, s1, @formula(hu ~ 1), S1))
    @test_throws ArgumentError go(bf(MU, s1, S1); method = :REML)
    @test_throws ArgumentError go(bf(MU, s1, S1); weights = ones(n))
    @test_throws ArgumentError go(bf(MU, s1, S1); nAGQ = 5)
    @test_throws r"observed" go(bf(MU, s1, S1); data = merge(d, (; y = [missing; d.y[2:end]])))
    @test_throws r"positive integer" go(bf(MU, s1, S1); data = merge(d, (; y = [0.0; d.y[2:end]])))
    # as in drmTMB, a slope variable constant within every group is not refused on this route
    @test isfinite(loglik(go(bf(@formula(y ~ xg + (1 | id) + (0 + xg | id)), s1, @formula(sd(id, coef(xg)) ~ w)))))
end

end # module
