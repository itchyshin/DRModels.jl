# Parity-scorecard row `re_bb_int` (2026-12-03, #1692): `marginal = :Laplace` for BetaBinomial() with one
# ordinary random intercept `(1 | g)`. It was refused ("not available on this route") although Poisson,
# Binomial, NegBinomial2, Gamma, Beta and others take the opt-in; drmTMB fits this model by TMB's Laplace.
# The one-node adaptive quadrature of `_fit_betabinomial_ranef` (K = 1) is the Laplace approximation.
# Reference: drmTMB 0.7.1 on exactly this data (scorecard seed 20261203, columns ybb, failbb, x, f, g, h):
#   drmTMB(bf(cbind(ybb, failbb) ~ x + f + (1 | g), sigma ~ 1), family = beta_binomial(), data = d)
using DRModels, Test

@testset "BetaBinomial marginal = :Laplace on (1 | g) matches drmTMB (scorecard re_bb_int)" begin
    lines = readlines(joinpath(@__DIR__, "fixtures", "betabinomial_laplace_re_bb_int_1203.csv"))
    rows = [split(l, ',') for l in lines[2:end]]
    d = (ybb = [parse(Int, r[1]) for r in rows], failbb = [parse(Int, r[2]) for r in rows],
         x = [parse(Float64, r[3]) for r in rows], f = String[r[4] for r in rows],
         g = String[r[5] for r in rows], h = String[r[6] for r in rows])
    fm = bf(@formula(cbind(ybb, failbb) ~ x + f + (1 | g)), @formula(sigma ~ 1))
    fit = drm(fm, BetaBinomial(); data = d, marginal = :Laplace)
    @test fit.converged
    @test fit.marginal === :Laplace
    @test loglikelihood(fit) ≈ -735.5613823826 atol = 1e-6
    @test coef(fit, :mu) ≈ [0.1367954422, 0.5997169237, 0.3361992183] atol = 1e-5
    @test coef(fit, :sigma)[1] ≈ -0.8229727692 atol = 1e-5
    @test coef(fit, :resd)[1] ≈ -0.8194931954 atol = 1e-4
    # Without the keyword the default quadrature route is unchanged (a different integrator, so a different logLik).
    la = drm(fm, BetaBinomial(); data = d)
    @test la.marginal === :LA
    @test abs(loglikelihood(la) - loglikelihood(fit)) > 1e-6
    # Other shapes are refused, never rerouted.
    @test_throws ArgumentError drm(bf(@formula(cbind(ybb, failbb) ~ x + (1 | g) + (1 | h)), @formula(sigma ~ 1)),
                                   BetaBinomial(); data = d, marginal = :Laplace)
    @test_throws ArgumentError drm(bf(@formula(cbind(ybb, failbb) ~ x + (1 + x | g)), @formula(sigma ~ 1)),
                                   BetaBinomial(); data = d, marginal = :Laplace)
end

# Refusal paths of the new opt-in: every shape other than one ordinary mean `(1 | g)` keeps refusing under
# `marginal = :Laplace` (never rerouted to the quadrature route), and the other `marginal` values behave as before.
@testset "BetaBinomial marginal = :Laplace: other shapes and values still refuse" begin
    lines = readlines(joinpath(@__DIR__, "fixtures", "betabinomial_laplace_re_bb_int_1203.csv"))
    rows = [split(l, ',') for l in lines[2:end]]
    x = [parse(Float64, r[3]) for r in rows]
    d = (ybb = [parse(Int, r[1]) for r in rows], failbb = [parse(Int, r[2]) for r in rows],
         x = x, z = x .^ 2 .- 1, vi = fill(0.05, length(x)), g = String[r[5] for r in rows])
    refused(fm; kw...) = try
        drm(fm, BetaBinomial(); data = d, kw...)
        nothing
    catch e
        e isa InterruptException && rethrow()
        e
    end
    s1 = @formula(sigma ~ 1)
    shapes = (
        "no random effect" => bf(@formula(cbind(ybb, failbb) ~ x), s1),
        "slope-only (0 + x | g)" => bf(@formula(cbind(ybb, failbb) ~ x + (0 + x | g)), s1),
        "offset" => bf(@formula(cbind(ybb, failbb) ~ x + offset(z) + (1 | g)), s1),
        "random effect on sigma" => bf(@formula(cbind(ybb, failbb) ~ x + (1 | g)), @formula(sigma ~ 1 + (1 | g))),
        "meta_V" => bf(@formula(cbind(ybb, failbb) ~ x + (1 | g) + meta_V(vi)), s1))
    for (nm, fm) in shapes
        e = refused(fm; marginal = :Laplace)
        @test e isa ArgumentError
        e isa ArgumentError && @test occursin("marginal = :Laplace is not available for BetaBinomial()", e.msg)
    end
    # sd() regression on the intercept keeps its own `:LA`-only refusal
    e = refused(bf(@formula(cbind(ybb, failbb) ~ x + (1 | g)), s1, @formula(sd(g) ~ x)); marginal = :Laplace)
    @test e isa ArgumentError && occursin("supports `marginal = :LA` only", e.msg)
    # other marginal values: :AGHQ on a single (1 | g) and an unknown symbol are refused as before
    one = bf(@formula(cbind(ybb, failbb) ~ x + (1 | g)), s1)
    e = refused(one; marginal = :AGHQ)
    @test e isa ArgumentError && occursin("marginal = :AGHQ is not available for BetaBinomial()", e.msg)
    e = refused(one; marginal = :nonsense)
    @test e isa ArgumentError && occursin("unknown marginal method `:nonsense`", e.msg)
    # a fixed-effect sigma formula is accepted on the one-intercept shape and tagged :Laplace
    fz = drm(bf(@formula(cbind(ybb, failbb) ~ x + (1 | g)), @formula(sigma ~ z)), BetaBinomial(); data = d, marginal = :Laplace)
    @test fz.converged
    @test fz.marginal === :Laplace
end
