# #2149: the crossed Binomial SD fitter's observed information must not depend on
# the order of the mean random-intercept terms, nor on warm-start state left by
# earlier objective evaluations (the finite-difference Hessian stencil used to
# warm-start each latent-mode solve from the previous one).
using DRModels, Test, Random, LinearAlgebra
import Distributions

# 12 x 12 fully crossed grouped Binomial data, 144 rows, with an SD covariate per
# factor: sd(g) ~ z, sd(h) ~ w. Generated from a fixed seed (no external files).
function _fixture_2149()
    rng = MersenneTwister(2149)
    G, H, trials = 12, 12, 12
    g = repeat(1:G, inner = H)
    h = repeat(1:H, outer = G)
    zg = repeat([-1.0, 1.0], inner = G ÷ 2)
    wh = repeat([-1.0, 1.0], inner = H ÷ 2)
    tau_g = exp.(log(0.6) .+ 0.30 .* zg)
    tau_h = exp.(log(0.5) .+ 0.40 .* wh)
    b_g = tau_g .* randn(rng, G)
    b_h = tau_h .* randn(rng, H)
    eta = -0.2 .+ b_g[g] .+ b_h[h]
    p = 1.0 ./ (1.0 .+ exp.(-eta))
    s = [rand(rng, Distributions.Binomial(trials, pi_)) for pi_ in p]
    return (; s = Float64.(s), fail = Float64.(trials .- s), g, h, z = zg[g], w = wh[h])
end

# Re-order a fit's coefficient vector / covariance by block name so the two group
# orders (which swap the two SD blocks) are comparable.
function _aligned_2149(fit)
    names = sort!(String.(first.(fit.blocks)))
    ranges = Dict(String(p) => r for (p, r) in fit.blocks)
    idx = reduce(vcat, [collect(ranges[n]) for n in names])
    return (; names, coef_vec = fit.theta[idx], V = Matrix(vcov(fit))[idx, idx], idx)
end

function _fit_2149(data, order)
    mean_terms = order === :hg ? @formula(cbind(s, fail) ~ 1 + (1 | h) + (1 | g)) :
                                 @formula(cbind(s, fail) ~ 1 + (1 | g) + (1 | h))
    f = bf(mean_terms, @formula(sd(g) ~ z), @formula(sd(h) ~ w))
    return drm(f, Binomial(); data)
end

@testset "#2149 crossed Binomial SD vcov is order- and warm-start-invariant" begin
    data = _fixture_2149()
    @test length(data.s) == 144

    fit_hg = _fit_2149(data, :hg)
    fit_gh = _fit_2149(data, :gh)
    @test fit_hg.converged
    @test fit_gh.converged

    # Same likelihood and point estimates under both mean-group orders.
    @test fit_hg.loglik ≈ fit_gh.loglik atol = 1e-8
    a_hg, a_gh = _aligned_2149(fit_hg), _aligned_2149(fit_gh)
    @test a_hg.names == a_gh.names
    @test a_hg.coef_vec ≈ a_gh.coef_vec atol = 1e-6

    # Observed information: aligned covariance agrees across orders (the issue
    # reports 1.4e-7 for the direct fit; the bridged fit drifted by ~4e-3 in SE).
    @test a_hg.V ≈ a_gh.V atol = 1e-6
    @test sqrt.(diag(a_hg.V)) ≈ sqrt.(diag(a_gh.V)) atol = 1e-6
    @test issymmetric(a_hg.V) || isapprox(a_hg.V, a_hg.V'; atol = 1e-12)
    @test all(isfinite, a_hg.V)

    # 90% Wald intervals, matched by (block, coefficient label).
    ci_key(row) = (String(row.param), String(row.coef))
    ci_hg = Dict(ci_key(r) => r for r in confint(fit_hg; level = 0.90))
    ci_gh = Dict(ci_key(r) => r for r in confint(fit_gh; level = 0.90))
    @test keys(ci_hg) == keys(ci_gh)
    for k in keys(ci_hg)
        @test ci_hg[k].estimate ≈ ci_gh[k].estimate atol = 1e-6
        @test ci_hg[k].lower ≈ ci_gh[k].lower atol = 1e-5
        @test ci_hg[k].upper ≈ ci_gh[k].upper atol = 1e-5
    end

    # Deterministic repeated evaluation: refitting the same model in the same
    # process (after other fits have run) returns the same covariance and
    # intervals; no warm-start state leaks between evaluations or fits.
    fit_hg2 = _fit_2149(data, :hg)
    fit_gh2 = _fit_2149(data, :gh)
    @test fit_hg2.loglik ≈ fit_hg.loglik atol = 1e-10
    @test Matrix(vcov(fit_hg2)) ≈ Matrix(vcov(fit_hg)) atol = 1e-8
    @test Matrix(vcov(fit_gh2)) ≈ Matrix(vcov(fit_gh)) atol = 1e-8
    @test _aligned_2149(fit_hg2).V ≈ _aligned_2149(fit_gh2).V atol = 1e-6
    ci_hg2 = Dict(ci_key(r) => r for r in confint(fit_hg2; level = 0.90))
    for k in keys(ci_hg)
        @test ci_hg2[k].lower ≈ ci_hg[k].lower atol = 1e-8
        @test ci_hg2[k].upper ≈ ci_hg[k].upper atol = 1e-8
    end
end
