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
using LinearAlgebra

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

# 11 Dec audit of the decrement floor in the crossed inner Newton: with a nearly singular
# Hessian a decrement under the floor can come with a long step, and the step was taken
# without a check. Case: 2 x 2 cross, two rows per cell at +3 and -3 (each + 3e-13), Student
# scale 1 and df 3, random-effect precisions 4/3 + 1e-13, b = 0. The Hessian is positive
# definite with smallest eigenvalue 1e-13, the decrement is 8e-13 (floor 2.3e-12), the Newton
# step has norm 4.0 and raises the joint objective from 22.18 to 35.87.
@testset "Student crossed inner Newton: decrement floor is not taken for a long step" begin
    r = 1 / 3; p = 4 / 3 + 1e-13
    gi = repeat([1, 1, 2, 2], inner = 2); hi = repeat([1, 2, 1, 2], inner = 2)
    y = repeat([3.0, -3.0], 4) .+ 3e-13
    function joint(b)
        H = zeros(4, 4); g = zeros(4); J = 0.0
        for i in 1:8
            a = gi[i]; c = 2 + hi[i]; t = y[i] - b[a] - b[c]; d = 1 + r * t^2
            J += 0.5 * (1 / r + 1) * log1p(r * t^2)
            g1 = -(1 + r) * t / d; w = (1 + r) * (1 - r * t^2) / d^2
            g[a] += g1; g[c] += g1
            H[a, a] += w; H[c, c] += w; H[a, c] += w; H[c, a] += w
        end
        for j in 1:4
            g[j] += p * b[j]; H[j, j] += p
        end
        return J + 0.5 * p * sum(abs2, b), g, H
    end
    b = zeros(4)
    J0, g, H = joint(b)
    ch = cholesky(Symmetric(H); check = false)
    @test issuccess(ch)
    step = ch \ g
    @test DRModels._newton_decrement_floor(g, step, J0)          # the decrement alone is under the floor
    @test norm(step) > 1
    @test first(joint(b .- step)) > J0 + 1                       # the unchecked step raises the objective
    @test !DRModels._newton_decrement_floor(g, step, J0, b)      # so the crossed route leaves it to the line search
    # A short step under the floor (the stall this floor was added for) is still taken.
    @test DRModels._newton_decrement_floor(fill(1e-9, 4), fill(1e-9, 4), J0, b)
end
