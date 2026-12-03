# Parity-scorecard row `re_student_crossed` (2026-12-03): Student() + (1 | g) + (1 | h) used to
# return its start values with loglik NaN (`converged = false`). The inner Newton for the random
# effects reached the mode (gradient ~1e-7, step ~3e-9) but its step test (1e-10 * (1 + |b|)) sits
# below the floating-point floor on this heavy-tailed data, so the inner solve reported failure at
# the very first outer evaluation (nll = 1e18, zero gradient), and LBFGS stopped at iteration 0.
# Reference: drmTMB 0.7.1 on exactly this data
#   drmTMB(bf(y ~ x + f + (1 | g) + (1 | h), sigma ~ 1, nu ~ 1), family = student(), data = d)
# gave logLik -406.76195342254 (scorecard seed 20261203; data in the fixture below).
using DRModels
using Test

@testset "Student crossed (1|g)+(1|h): inner Newton float-floor stall (scorecard re_student_crossed)" begin
    lines = readlines(joinpath(@__DIR__, "fixtures", "student_crossed_inner_stall_1203.csv"))
    rows = [split(l, ',') for l in lines[2:end]]
    d = (y = [parse(Float64, r[1]) for r in rows], x = [parse(Float64, r[2]) for r in rows],
         f = String[r[3] for r in rows], g = String[r[4] for r in rows], h = String[r[5] for r in rows])
    fit = drm(bf(@formula(y ~ x + f + (1 | g) + (1 | h)), @formula(sigma ~ 1), @formula(nu ~ 1)),
              Student(); data = d)
    @test fit.converged
    @test isfinite(loglikelihood(fit))
    @test loglikelihood(fit) ≈ -406.76195342254 atol = 1e-6
    @test coef(fit, :mu) ≈ [0.6026049872615, 0.5133351350375, 0.2916765041896] atol = 1e-5
    @test all(isfinite, stderror(fit))
end
