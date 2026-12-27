# test_nb2_crossed_lower_runoff.jl -- NB2 crossed random intercepts `(1 | g) + (1 | h)` on small data
# (n = 100): the first LBFGS step threw log sigma from -0.24 to -6.5, below its lower clamp -4.
# Below the clamp the objective is flat in log sigma but the analytic gradient is not zero, so the
# fit stopped (not converged) at the best point of the flat region, logLik -234.163 against
# drmTMB 0.9.0's -226.592. The interior optimum (log sigma -0.946) exists and the re-fit inside the
# clamp box (`_crossed_nuisance_box_refit`, used before only for the upper clamp) reaches it.
#
# Data: parity-scorecard NB2 set w003 (n = 100, 12 g-levels, 8 h-levels), written out literally.
# Reference: drmTMB 0.9.0, nbinom2(), y ~ 1 + (1 | g) + (1 | h), sigma ~ 1: logLik -226.59152060153494,
# mu (Intercept) 1.1491814019987725, sigma (Intercept) -0.94552685769646827,
# sd(g) 0.3035674891036973, sd(h) 0.4818339294486087 (converged, maxgrad 1.5e-4).
using DRModels
using Test, Logging, LinearAlgebra

const _NB2LR_Y = [2,1,3,3,3,13,14,5,0,13,2,2,6,5,9,2,19,1,0,4,14,1,3,5,3,5,9,6,5,4,5,10,2,5,1,2,0,7,0,2,5,3,3,0,3,2,6,0,4,0,1,3,5,8,2,1,1,7,9,3,4,3,8,0,1,4,2,17,2,12,3,4,3,2,2,1,5,5,0,1,6,0,4,1,1,3,8,3,2,6,4,2,1,1,3,1,6,7,1,5]
const _NB2LR_G = [6,10,6,1,5,1,8,5,8,6,7,11,6,6,4,8,6,8,7,7,12,8,4,5,11,10,6,1,9,4,6,2,6,8,7,6,8,6,5,7,1,7,6,10,4,6,12,7,8,10,8,8,5,6,1,10,6,12,6,4,1,10,10,8,1,1,8,12,7,1,12,2,8,12,6,6,8,6,8,7,5,7,6,10,10,6,6,7,5,6,7,8,8,10,4,12,6,7,8,8]
const _NB2LR_H = [3,8,6,5,3,5,5,3,4,5,7,2,1,4,5,1,5,2,1,1,5,3,4,1,3,5,5,1,5,5,5,5,3,1,1,2,2,1,3,3,1,3,2,7,3,3,5,3,5,3,2,2,1,4,8,3,1,5,4,6,3,1,5,1,2,1,8,5,4,3,1,1,3,3,5,2,3,1,2,2,3,3,8,1,7,3,6,6,2,7,3,1,1,3,8,2,3,5,2,5]

@testset "NB2 crossed intercepts: log sigma thrown below its lower clamp is re-fitted inside the box" begin
    d = (y = Float64.(_NB2LR_Y), g = ["g" * lpad(string(k), 2, '0') for k in _NB2LR_G],
         h = ["h" * lpad(string(k), 2, '0') for k in _NB2LR_H])
    @test length(d.y) == 100
    fit = drm(bf(@formula(y ~ 1 + (1 | g) + (1 | h)), @formula(sigma ~ 1)), NegBinomial2(); data = d, se = false)
    θ = fit.theta                                   # [mu (Intercept), log sigma, log SD g, log SD h]
    @test fit.converged
    @test loglik(fit) ≈ -226.59152060153494 atol = 1e-4        # base: -234.1633
    @test θ[1] ≈ 1.1491814019987725 atol = 2e-3
    @test θ[2] ≈ -0.94552685769646827 atol = 5e-3              # base: -6.467 (past the clamp -4)
    @test exp(θ[3]) ≈ 0.3035674891036973 atol = 5e-3
    @test exp(θ[4]) ≈ 0.4818339294486087 atol = 5e-3
    g = zeros(length(θ)); fit.nllgrad(g, θ)
    @test norm(g, Inf) < 1e-5
end

# Every response in level c of `f` is zero, so its coefficient has no finite estimate. The re-fit ends on
# the edge of the clamp box with that coefficient near -1e9 and passes the gradient test there; it
# must not be adopted, and the fit must stay not converged (drmTMB 0.9.0 does not converge either).
@testset "a separated factor level stays not converged" begin
    y = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    f = [
        "b", "c", "a", "b", "c", "c", "c", "a", "b", "b",
        "c", "c", "c", "b", "b", "b", "c", "b", "c", "b",
        "a", "a", "c", "c", "c", "c", "b", "b", "c", "b",
        "c", "b", "b", "b", "b", "c", "c", "a", "b", "a",
        "c", "c", "c", "c", "a", "c", "a", "b", "a", "a",
        "c", "b", "c", "b", "b", "b", "a", "b", "b", "a"]
    g = [
        "g03", "g03", "g03", "g03", "g03", "g03", "g03", "g03", "g03", "g03",
        "g03", "g01", "g03", "g01", "g01", "g03", "g01", "g03", "g01", "g03",
        "g03", "g03", "g03", "g03", "g01", "g01", "g03", "g01", "g03", "g03",
        "g03", "g01", "g03", "g01", "g03", "g03", "g01", "g03", "g03", "g03",
        "g03", "g03", "g03", "g03", "g03", "g01", "g01", "g03", "g01", "g03",
        "g03", "g03", "g03", "g03", "g01", "g03", "g03", "g03", "g03", "g02"]
    h = [
        "h06", "h04", "h02", "h01", "h08", "h02", "h05", "h03", "h10", "h07",
        "h02", "h04", "h03", "h01", "h03", "h01", "h10", "h08", "h02", "h05",
        "h08", "h02", "h05", "h03", "h10", "h05", "h07", "h01", "h03", "h05",
        "h08", "h01", "h01", "h05", "h04", "h05", "h01", "h02", "h01", "h05",
        "h03", "h02", "h03", "h02", "h10", "h02", "h05", "h02", "h10", "h05",
        "h10", "h02", "h05", "h10", "h04", "h06", "h05", "h03", "h02", "h05"]
    fit = @test_logs min_level = Logging.Error drm(
        bf(@formula(y ~ f + (1 | g) + (1 | h)), @formula(sigma ~ 1)), NegBinomial2(); data = (; y, f, g, h), se = false)
    # Which failure is reported depends on the processor: the first pass either stops short
    # (:not_converged) or meets the gradient test with both SDs at zero (:boundary).
    @test DRModels.convergence_status(fit) in (:not_converged, :boundary)
    @test !DRModels.is_converged(fit)
    @test isapprox(loglikelihood(fit), -7.66296; atol = 1e-3)
    @test maximum(abs, coef(fit, :mu)) < 1e3
end
