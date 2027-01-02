# refs #2102 — vc() / re_sd() on fits whose `sd(g, coef(...)) ~ 1` formulas are all constant.
#
# A correlated block stores its correlation in `:recov`, on a scale that depends on the route:
# Gaussian `theta(...)` Cholesky parameters, `g:atanh_rho` (Poisson, NegBinomial2, Binomial), or
# Binomial `g:atanh_partial_rho_*`. vc() used to read all of them as Cholesky parameters.
#
# Data: fixtures/vc_atanh_rho_2102/counts.csv, the simulation of #2102 (120 groups of 25 rows,
# seed 20260701, as in test_poisson_slope_re.jl; `y_nb2` drawn with size 2), stored because the
# default RNG stream may change between Julia versions.
# Reference values: drmTMB 0.9.0 at a16ca173, R 4.6.1, as tabulated in #2102.
using DRModels
using Test, LinearAlgebra, DelimitedFiles, StableRNGs
import Distributions

const _VC2102 = let
    raw, _ = readdlm(joinpath(@__DIR__, "fixtures", "vc_atanh_rho_2102", "counts.csv"), ',',
                     Float64; header = true)
    (; g = Int.(raw[:, 1]), x = raw[:, 2], y_poisson = raw[:, 3], y_nb2 = raw[:, 4])
end
_vc2102_data(col) = (; y = getproperty(_VC2102, col), x = _VC2102.x, g = _VC2102.g)
_vc2102_rho(V) = V[1, 2] / sqrt(V[1, 1] * V[2, 2])

const _VC2102_CASES = (
    (name = "Poisson", family = Poisson(), col = :y_poisson,
     corr = (loglik = -4668.911755, var = [0.196848, 0.155116], cov = 0.061638, rho = 0.352743),
     indep = (sd = [0.449500, 0.393982],)),
    (name = "NegBinomial2", family = NegBinomial2(), col = :y_nb2,
     corr = (loglik = -4953.254005, var = [0.238797, 0.123547], cov = 0.056913, rho = 0.331347),
     indep = (sd = [0.498594, 0.354517],)),
)

@testset "#2102 $(c.name): correlated block, constant sd() formulas" for c in _VC2102_CASES
    data = _vc2102_data(c.col)
    both = drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sd(g, coef(intercept)) ~ 1),
                  @formula(sd(g, coef(x)) ~ 1)), c.family; data)
    @test last(only(filter(cn -> first(cn) === :recov, both.coefnames))) == ["g:atanh_rho"]
    one = drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sd(g, coef(x)) ~ 1)), c.family; data)
    plain = drm(bf(@formula(y ~ x + (1 + x | g))), c.family; data, marginal = :Laplace)
    for fit in (both, one, plain)
        @test loglik(fit) ≈ c.corr.loglik atol = 1e-5
        V = vc(fit)[:g]
        @test diag(V) ≈ c.corr.var atol = 5e-6
        @test V[1, 2] ≈ c.corr.cov atol = 5e-6
        @test V ≈ transpose(V)
        @test _vc2102_rho(V) ≈ c.corr.rho atol = 1e-5
        sds = re_sd(fit)
        @test [sds[:g_intercept], sds[:g_slope]] ≈ sqrt.(diag(V))
    end
    eta = only(coef(both, :recov))
    @test _vc2102_rho(vc(both)[:g]) ≈ 0.999999 * tanh(eta) atol = 1e-10
end

@testset "#2102 $(c.name): uncorrelated pair, constant sd() formulas" for c in _VC2102_CASES
    data = _vc2102_data(c.col)
    fit = drm(bf(@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(sd(g, coef(intercept)) ~ 1),
                 @formula(sd(g, coef(x)) ~ 1)), c.family; data)
    plain = drm(bf(@formula(y ~ x + (1 | g) + (0 + x | g))), c.family; data)
    @test loglik(fit) ≈ loglik(plain) atol = 1e-6
    sds, V = re_sd(fit), vc(fit)
    # same keys and values as the model without the formulas, and as drmTMB
    @test keys(sds) == keys(re_sd(plain)) == Set([:g, Symbol("g:x")])
    @test keys(V) == keys(vc(plain))
    @test [sds[:g], sds[Symbol("g:x")]] ≈ c.indep.sd atol = 5e-6
    for k in keys(sds)
        @test sds[k] ≈ re_sd(plain)[k] atol = 1e-6
        @test V[k] ≈ fill(sds[k]^2, 1, 1)
    end
    @test exp.(coef(fit, :sd)) ≈ c.indep.sd atol = 5e-6
end

@testset "#2102 Gaussian: uncorrelated pair, constant sd() formulas" begin
    rng = StableRNG(2107)
    G, m = 60, 12; n = G * m
    g = repeat(1:G, inner = m); x = randn(rng, n)
    b0, b1 = 0.7 .* randn(rng, G), 0.5 .* randn(rng, G)
    y = 0.3 .+ 0.4 .* x .+ b0[g] .+ b1[g] .* x .+ 0.8 .* randn(rng, n)
    data = (; y, x, g)
    fit = drm(bf(@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(sd(g, coef(intercept)) ~ 1),
                 @formula(sd(g, coef(x)) ~ 1)), Gaussian(); data)
    plain = drm(bf(@formula(y ~ x + (1 | g) + (0 + x | g))), Gaussian(); data)
    @test loglik(fit) ≈ loglik(plain) atol = 1e-6
    sds, V = re_sd(fit), vc(fit)
    @test keys(sds) == keys(re_sd(plain)) == Set([:g, Symbol("g:x")])
    @test keys(V) == keys(vc(plain))
    for k in keys(sds)
        @test sds[k] ≈ re_sd(plain)[k] atol = 1e-4
        @test V[k] ≈ fill(sds[k]^2, 1, 1)
    end
end

@testset "#2102: a covariate in one sd() formula keeps the refusal" begin
    data = merge(_vc2102_data(:y_poisson), (; z = Float64.(iseven.(_VC2102.g))))
    fit = drm(bf(@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(sd(g, coef(intercept)) ~ z),
                 @formula(sd(g, coef(x)) ~ 1)), Poisson(); data)
    @test_throws ArgumentError vc(fit)
    @test_throws ArgumentError re_sd(fit)
end

# Layouts only: which stored blocks count as constant SDs.
@testset "#2102: constant independent SD layouts" begin
    blk(p...) = (; blocks = [first(q) => i:(i + length(last(q)) - 1) for (i, q) in
                             zip(cumsum([1; [length(last(q)) for q in p[1:(end - 1)]]]), p)],
                   coefnames = collect(p))
    decode = DRModels._indep_constant_sd_decode
    t(id) = Symbol("sdtarget_", bytes2hex(codeunits(id)))
    a, b = t("g|iid|mu|intercept|none"), t("g|iid|mu|x|none")
    one = ["(Intercept)"]
    @test first.(decode(blk(:mu => one, a => one, b => one))) == [:g, Symbol("g:x")]
    @test first.(decode(blk(:mu => one, :sd => ["g: (Intercept)", "h: (Intercept)"]))) == [:g, :h]
    @test first.(decode(blk(:mu => one, :sd => ["g: (Intercept)", "g x: (Intercept)"]))) ==
          [:g, Symbol("g:x")]
    @test decode(blk(:mu => one, a => ["(Intercept)", "z"], b => one)) === nothing
    @test decode(blk(:mu => one, :sd => ["g: (Intercept)", "g: z", "g:x: (Intercept)"])) === nothing
    @test decode(blk(:mu => one, a => one, b => one, :recov => ["g:atanh_rho"])) === nothing
    @test decode(blk(:mu => one, :sd => ["g: (Intercept)", "h: (Intercept)"], :sd_phylo => one)) === nothing
    @test decode(blk(:mu => one, t("g|animal|mu|intercept|none") => one, b => one)) === nothing
    @test decode(blk(:mu => one, t("g|iid|sigma|none|none") => one, b => one)) === nothing
    @test decode(blk(:mu => one, :resd => ["g"])) === nothing
end

@testset "#2102: Binomial correlated blocks" begin
    rng = StableRNG(2102)
    G, m = 40, 15; n = G * m
    g = repeat(1:G, inner = m); x = randn(rng, n); w = randn(rng, n)
    B = cholesky([0.6 0.3 0.1; 0.3 0.5 0.1; 0.1 0.1 0.4]).L * randn(rng, 3, G)
    eta = 0.2 .+ 0.4 .* x .+ B[1, g] .+ B[2, g] .* x .+ B[3, g] .* w
    s = Float64.([rand(rng, Distributions.Binomial(8, 1 / (1 + exp(-e)))) for e in eta])
    data = (; s, fl = 8 .- s, x, w, g)
    f_a, f_x, f_w = @formula(sd(g, coef(intercept)) ~ 1), @formula(sd(g, coef(x)) ~ 1),
                    @formula(sd(g, coef(w)) ~ 1)
    q2, q3 = @formula(cbind(s, fl) ~ x + (1 + x | g)), @formula(cbind(s, fl) ~ x + (1 + x + w | g))
    # `scales[:corpars]` holds the correlations the likelihood used
    pairs_of(V) = [V[i, j] / sqrt(V[i, i] * V[j, j]) for i in 1:(size(V, 1) - 1) for j in (i + 1):size(V, 1)]
    for form in (bf(q2, f_a, f_x), bf(q3, f_a, f_x, f_w))
        fit = drm(form, Binomial(); data)
        @test pairs_of(vc(fit)[:g]) ≈ fit.scales[:corpars] atol = 2e-6
    end
    # An SD formula on one coefficient stores `[g:log_sd_intercept, g:atanh_rho]` in `:recov`;
    # reading its length as a Cholesky block threw an InexactError inside drm().
    fit = drm(bf(q2, f_x), Binomial(); data)
    @test isfinite(loglik(fit))
    @test_throws ArgumentError vc(fit)
    @test_throws ArgumentError re_sd(fit)
end
