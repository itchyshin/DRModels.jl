# test_cumlogit_ranef.jl — iid random effects on the cumulative-logit (ordinal)
# mean (#563 S8).
#
# drmTMB 0.7.0 ground truth (R/drmTMB.R `validate_cumulative_logit_mu_random_terms()`,
# tests/testthat/test-cumulative-logit.R, test-arc2a-mu-random-intercept.R,
# test-arc2b-mu-random-slope.R): `cumulative_logit()` `mu` supports an ordinary
# random intercept `(1 | id)` and (separately) an INDEPENDENT random slope
# `(0 + x | id)`, but NOT the correlated form `(1 + x | id)` — that is
# explicitly rejected ("Only independent `cumulative_logit()` `mu` random
# intercepts and slopes are implemented in this slice."). Random-effect scale
# formulae (`sd(id) ~ 1`) are rejected outright, matching drmTMB's own
# Predictor-dependent random-intercept SD formulas are covered in
# `test_cumlogit_sd_regression.jl`. drmTMB *does* admit
# an unlabelled, intercept-only `phylo(1 | species)` structured effect on `mu`
# (`validate_ordinal_phylo_mu_structured_term()`) — that route IS now
# implemented (#563 S8 follow-on, test_cumlogit_phylo.jl) via the sparse
# augmented-state Laplace GLMM engine; the refusal test below covers
# `relmat`/`animal`/`spatial` structured markers only, which stay refused
# (DRModels.jl scope decision, not a drmTMB gap — drmTMB itself only admits `phylo`
# for `cumulative_logit()`).
#
# R oracle fixtures: test/parity/fixtures/cumlogit-mu-ranef/ (intercept) and
# test/parity/fixtures/cumlogit-mu-slope-ranef/ (independent slope), each
# originally generated and fitted with drmTMB. The retained data can be refit
# using tools/refit-parity-fixtures.R; that tool does not regenerate the data.
#
# The original fits used drmTMB 0.7.0 (`packageVersion("drmTMB")`), giving:
#
# intercept `(1 | id)` cell (DGP copied from drmTMB's own Arc 2a sentinel,
# seed 9, n_id=45, n_each=18, K=4, cutpoints c(-1,0,1), sd_id=0.7):
#   coef(fit, "mu")      = 0.7988354
#   cutpoints             = -1.022415, 0.02801576, 1.012281
#   sdpars$mu[["(1 | id)"]] = 0.6876018
#   logLik(fit)           = -1026.092
#   opt$convergence = 0, sdr$pdHess = TRUE
#
# independent slope `(0 + x | id)` cell (DGP copied from drmTMB's own Arc 2b
# `base_slope(20260724)`, n_id=40, n_each=15, K=4, cutpoints c(-1,0,1),
# slope_sd=0.5):
#   coef(fit, "mu")      = 0.7990546
#   cutpoints             = -1.029216, 0.1064309, 1.104362
#   sdpars$mu[["(0 + x | id)"]] = 0.3335849
#   logLik(fit)           = -775.3768
#   opt$convergence = 0, sdr$pdHess = TRUE
#
# TOLERANCE: drmTMB's route is TMB's Laplace approximation (one saddlepoint
# per group, exact analytic Hessian); DRModels.jl's route below is 41-node
# per-group ADAPTIVE Gauss–Hermite quadrature (src/adaptive_ghq.jl; it was
# 32-node non-adaptive GHQ when these tolerances were set). These are two DIFFERENT marginal-likelihood
# approximations of the same integral, not two runs of the same one, so exact
# bit parity is not the bar; same-target numerical agreement is. n_each >= 15
# obs/group keeps each group posterior close to Gaussian, so both
# approximations should land close to the same optimum. Tolerances below
# mirror the tweedie ranef sibling slice's measured-gap-derived margins
# (atol=1e-2 on beta/cutpoints, rtol=0.05 on the RE-SD, atol=1.0 on loglik —
# looser than tweedie's because the ordinal likelihood's curvature is flatter
# per observation, so the two quadratures can disagree by a larger absolute
# amount while still targeting the same optimum).

module TestCumlogitRanef

using DRModels
using Test
using DelimitedFiles: readdlm

const FIXTURE = joinpath(@__DIR__, "parity", "fixtures", "cumlogit-mu-ranef")
const FIXTURE_SLOPE = joinpath(@__DIR__, "parity", "fixtures", "cumlogit-mu-slope-ranef")
const FIXTURE_POLISH = joinpath(@__DIR__, "parity", "fixtures", "cumlogit-mu-ranef-polish")

function _load(dir)
    raw, header = readdlm(joinpath(dir, "data.csv"), ','; header = true)
    cols = Symbol.(strip.(string.(vec(header))))
    j = Dict(c => i for (i, c) in enumerate(cols))
    id = string.(raw[:, j[:id]])
    x = Float64[parse(Float64, string(v)) for v in raw[:, j[:x]]]
    y = Float64[parse(Float64, string(v)) for v in raw[:, j[:y_int]]]
    return (; id, x, y)
end

@testset "CumulativeLogit mu random effects (#563 S8)" begin
    data = _load(FIXTURE)

    @testset "(1 | g) random intercept — same-target vs drmTMB 0.7.0" begin
        fit = drm(bf(@formula(y ~ x + (1 | id))), CumulativeLogit(); data = data)

        @test isfinite(loglik(fit))

        # R oracle (see fixture header above).
        β_R = 0.7988354
        cuts_R = [-1.022415, 0.02801576, 1.012281]
        sdid_R = 0.6876018
        loglik_R = -1026.092

        @test coef(fit, :mu)[1] ≈ β_R atol = 1e-2
        δ = coef(fit, :cutpoints)
        cutŝ = similar(δ); cutŝ[1] = δ[1]
        for k in 2:length(δ); cutŝ[k] = cutŝ[k-1] + exp(δ[k]); end
        @test cutŝ ≈ cuts_R atol = 1e-2
        @test exp(coef(fit, :resd)[1]) ≈ sdid_R rtol = 0.05
        @test loglik(fit) ≈ loglik_R atol = 1.0
    end

    @testset "(1 + x | g) correlated slope — refused, matches drmTMB" begin
        @test_throws Exception drm(
            bf(@formula(y ~ x + (1 + x | id))), CumulativeLogit(); data = data)
    end

    @testset "(0 + x | g) independent random slope — same-target vs drmTMB 0.7.0" begin
        data_slope = _load(FIXTURE_SLOPE)
        fit = drm(bf(@formula(y ~ x + (0 + x | id))), CumulativeLogit(); data = data_slope)

        @test isfinite(loglik(fit))

        # R oracle (see fixture header above).
        β_R = 0.7990546
        cuts_R = [-1.029216, 0.1064309, 1.104362]
        sdslope_R = 0.3335849
        loglik_R = -775.3768

        @test coef(fit, :mu)[1] ≈ β_R atol = 1e-2
        δ = coef(fit, :cutpoints)
        cutŝ = similar(δ); cutŝ[1] = δ[1]
        for k in 2:length(δ); cutŝ[k] = cutŝ[k-1] + exp(δ[k]); end
        @test cutŝ ≈ cuts_R atol = 1e-2
        @test exp(coef(fit, :resd)[1]) ≈ sdslope_R rtol = 0.05
        @test loglik(fit) ≈ loglik_R atol = 1.0
    end

    @testset "independent intercept + slope on one group fits (Laplace); a correlated block with it is refused" begin
        # `(1 | id) + (0 + x | id)` used to be refused; it now fits by Laplace (drmTMB's objective),
        # pinned against drmTMB 0.8.1 in test_zi_re_laplace_parity.jl.
        fit2 = drm(bf(@formula(y ~ x + (1 | id) + (0 + x | id))), CumulativeLogit(); data = data)
        @test fit2.marginal === :Laplace && isfinite(loglik(fit2))
        @test_throws Exception drm(
            bf(@formula(y ~ x + (1 | id) + (1 + x | id))), CumulativeLogit(); data = data)
    end

    @testset "structured phylo marker on mu — refused (scope decision, not a drmTMB gap)" begin
        @test_throws Exception drm(
            bf(@formula(y ~ x + relmat(1 | id))), CumulativeLogit(); data = data)
    end

    @testset "SD formula with a mismatched group — refused" begin
        @test_throws Exception drm(
            bf(@formula(y ~ x + (1 | id)), @formula(sd(other) ~ 1)),
            CumulativeLogit(); data = merge(data, (; other = data.id)))
    end
end

# Second (1 | g) fixture: the parity scorecard's `re_ord_int_s2` row (main2 data, seed 20261207;
# n = 240, 12 unbalanced groups of 2 to 43 rows). drmTMB 0.7.0 on these data (TMB Laplace):
# mu:x 0.505678901349344, mu:fb -0.305352492953781, cutpoint increments -1.09852815093583,
# 0.176440641932913, -0.0653236955300743, sd(g) 0.147095266204811, logLik -319.743921840917,
# converged. Before `_optimize_cumulative_re`, L-BFGS stopped on its objective-change test at
# |g|_inf = 4.3e-8 > g_tol = 1e-8, so the fit reported converged = false at that same optimum.
@testset "CumulativeLogit (1 | g), unbalanced groups: converged at drmTMB's optimum" begin
    raw, _ = readdlm(joinpath(FIXTURE_POLISH, "data.csv"), ','; header = true)
    d = (g = string.(raw[:, 1]), x = Float64[parse(Float64, string(v)) for v in raw[:, 2]],
         f = string.(raw[:, 3]), y = Float64[parse(Float64, string(v)) for v in raw[:, 4]])
    fit = drm(bf(@formula(y ~ x + f + (1 | g))), CumulativeLogit(); data = d, marginal = :Laplace)
    @test is_converged(fit)
    @test loglik(fit) ≈ -319.743921840917 atol = 1e-6
    @test coef(fit)[1:5] ≈ [0.505678901349344, -0.305352492953781, -1.09852815093583,
                             0.176440641932913, -0.0653236955300743] atol = 1e-6
    @test re_sd(fit)[:g] ≈ 0.147095266204811 rtol = 1e-5
end

# `_optimize_cumulative_re` returns the first L-BFGS call untouched when it meets `g_tol`, so a fit
# that already converged is bit-for-bit what the plain call gave (PR #1720). The objective-call
# count would rise if a polish ran, so equal counts show it did not.
@testset "_optimize_cumulative_re: a run that met g_tol is returned unchanged, no polish" begin
    Optim = DRModels.Optim
    f(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
    θ0 = [-1.2, 1.0]
    ncalls = Ref(0)
    counted(x) = (ncalls[] += 1; f(x))
    plain = Optim.optimize(counted, θ0, Optim.LBFGS(), Optim.Options(g_tol = 1e-6); autodiff = :forward)
    n_plain = ncalls[]
    ncalls[] = 0
    res, iters = DRModels._optimize_cumulative_re(counted, θ0, 1e-6)
    @test DRModels.drm_optim_converged(plain)
    @test DRModels.drm_optim_converged(res)
    @test Optim.minimizer(res) == Optim.minimizer(plain)
    @test Optim.minimum(res) == Optim.minimum(plain)
    @test iters == Optim.iterations(plain)
    @test ncalls[] == n_plain
end

# A polish that runs to its end but stops higher is not kept (the first result is returned), and
# its iterations are still part of the reported count (PR #1720, 11 Dec audit: they were left out).
# The objective here is shifted and moved after the first pass, so the second pass does real
# iterations and ends 1.0 higher.
@testset "_optimize_cumulative_re: a polish that ends higher is dropped, its iterations counted" begin
    Optim = DRModels.Optim
    f(x) = exp(x[1]) - 3 * x[1] + exp(-x[2]) + 2 * x[2]
    f2(x) = f(x .- 0.5) + 1.0
    θ0 = [0.0, 0.0]
    ncalls = Ref(0)
    switch_after = Ref(typemax(Int))
    staged(x) = (ncalls[] += 1; ncalls[] > switch_after[] ? f2(x) : f(x))
    # g_tol = 0: L-BFGS stops on its objective-change test, so the gradient test is not met.
    first_pass = Optim.optimize(staged, θ0, Optim.LBFGS(), Optim.Options(g_tol = 0.0); autodiff = :forward)
    @test !DRModels.drm_optim_converged(first_pass)
    second_pass = Optim.optimize(f2, Optim.minimizer(first_pass), Optim.LBFGS(),
                                 Optim.Options(g_tol = 0.0); autodiff = :forward)
    @test Optim.iterations(second_pass) > 0
    @test Optim.minimum(second_pass) > Optim.minimum(first_pass) + 0.5
    switch_after[] = ncalls[]
    ncalls[] = 0
    res, iters = DRModels._optimize_cumulative_re(staged, θ0, 0.0)
    @test Optim.minimizer(res) == Optim.minimizer(first_pass)        # first result kept
    @test Optim.minimum(res) == Optim.minimum(first_pass)
    @test iters == Optim.iterations(first_pass) + Optim.iterations(second_pass)
end

end # module
