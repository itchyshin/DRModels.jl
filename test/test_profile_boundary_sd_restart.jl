using DRModels
using Test

# `confint(fit; method = :profile)` for the mean and sigma coefficients of a one-intercept
# random-effect fit whose SD is estimated at the floor. The constrained solve was warm-started
# with log-SD at the floor, where the objective is flat in log-SD, so it stayed there although an
# interior SD gives a lower objective; the deviance at the limit was overstated and the limit
# fell short (too narrow, no flag). Each reported limit must sit where the independently
# re-minimised deviance equals the chi-square(1) 95% quantile. The profile intervals of `icc` with
# two random intercepts had the same fault; those limits are compared with a separate profile of the
# exact marginal likelihood (dense covariance, grid over the second variance).
#
# Literal data (a seed gives different data across Julia versions). The first dataset has a fitted
# log-SD below -17; the second has a clearly nonzero SD and is a control.

const _PBSR_CUT = 3.841458820694124

# Deviance at coefficient `k` fixed at `v`: 2 (min over the other parameters - nll at the fit),
# from interior log-SD starts so the minimum does not depend on the warm start.
function _pbsr_dev_at(fit, k, v)
    θ̂ = fit.theta
    nllhat = fit.nll(θ̂)
    idx = [i for i in eachindex(θ̂) if i != k]
    full(u) = (θ = zeros(eltype(u), length(θ̂)); θ[k] = v; θ[idx] .= u; θ)
    obj(u) = fit.nll(full(u))
    function grad!(G, u)                     # stored analytic gradient, as the profiler uses
        gfull = zeros(length(θ̂))
        fit.nllgrad(gfull, full(u))
        G .= gfull[idx]
    end
    best = Inf
    for s in (-3.0, 0.0)
        u0 = θ̂[idx]
        u0[end] = s                          # the SD is the last parameter of these fits
        opts = DRModels.Optim.Options(; iterations = 1000, g_tol = 1e-8)
        res = fit.nllgrad === nothing ?
            DRModels.Optim.optimize(obj, u0, DRModels.Optim.LBFGS(), opts; autodiff = :finite) :
            DRModels.Optim.optimize(obj, grad!, u0, DRModels.Optim.LBFGS(), opts)
        best = min(best, DRModels.Optim.minimum(res))
    end
    return 2 * (best - nllhat)
end

function _pbsr_check_limits(fit)
    rows = confint(fit; method = :profile, parm = [:mu => "(Intercept)", :sigma => "(Intercept)"])
    blocks = [(p => nm) for ((p, _), (_, nms)) in zip(fit.blocks, fit.coefnames) for nm in nms]
    ks = Dict(b => i for (i, b) in enumerate(blocks))
    n = 0
    for r in rows
        k = ks[r.param => r.coef]
        for v in (r.lower, r.upper)
            isfinite(v) || continue
            n += 1
            @test _pbsr_dev_at(fit, k, v) ≈ _PBSR_CUT atol = 0.01
        end
    end
    return n
end

@testset "profile limits when the random-effect SD is at the floor" begin
    @testset "Gaussian, y ~ x + (1 | g), sigma ~ 1" begin
        y = [1.7866, 0.5139, 0.6429, 0.0089, 0.0884, 1.6701, 2.0782, 0.7681, 1.1054, -0.9703,
             2.2061, 0.9101, 0.6712, 0.4222, 1.482, -1.2502, 1.3552, 0.0055, -0.8843, 0.1439,
             0.1108, 1.6981, 1.0479, 1.5887]
        x = [-0.6786, 1.1667, -1.5316, -0.2428, 1.4193, 0.7054, 1.1239, 0.1822, -0.9452,
             -0.6872, 0.9738, -0.1072, 0.1277, 0.8915, 1.3595, -2.236, 1.6465, -0.5804, 0.0754,
             0.3246, -0.5509, -0.7957, 0.0238, -0.5911]
        g = Symbol.(repeat(["g1", "g2", "g3", "g4", "g5", "g6"], inner = 4))
        fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = (; y, x, g))
        @test fit.theta[end] < log(1e-4)
        @test _pbsr_check_limits(fit) >= 4
    end
    @testset "Gaussian control, SD clearly nonzero" begin
        y = [0.679, -1.0352, 0.2278, -0.2046, -0.6529, -0.6603, -0.7696, -0.4406, 0.7368,
             0.8678, 1.0829, 0.7279, 0.9346, -0.8442, -1.2256, 0.0693]
        x = [1.6327, 1.1573, 0.545, -0.8025, -1.4275, -0.8623, -1.3018, 1.5424, -0.7313, 2.6514,
             -0.0541, 0.5858, 0.4889, -0.0382, 0.2284, -0.0449]
        g = Symbol.(repeat(["g1", "g2", "g3", "g4"], inner = 4))
        fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = (; y, x, g))
        @test fit.theta[end] > log(1e-2)
        @test _pbsr_check_limits(fit) >= 4
    end
    @testset "Poisson, y ~ x + (1 | g)" begin
        y = [1, 3, 0, 0, 1, 1, 0, 0, 1, 5, 2, 0, 0, 1, 0, 0, 1, 1, 0, 2, 1, 1, 1, 0]
        x = [-1.1373, 0.5947, -1.6208, 0.0206, 0.5178, -0.5363, -0.1148, -0.4284, -0.0702,
             0.4117, -0.0317, 0.4964, -0.1585, -0.5195, 0.1495, -0.6553, -1.3405, 0.1818,
             -1.1526, 1.3050, -1.4266, -0.4012, 0.8876, -0.0369]
        g = Symbol.(repeat(["g1", "g2", "g3", "g4", "g5", "g6"], inner = 4))
        fit = drm(bf(@formula(y ~ x + (1 | g))), Poisson(); data = (; y, x, g))
        @test fit.theta[end] < log(1e-4)
        r = only(confint(fit; method = :profile, parm = [:mu => "(Intercept)"]))
        @test _pbsr_dev_at(fit, 1, r.lower) ≈ _PBSR_CUT atol = 0.01      # main: -0.516, now -0.700
        @test _pbsr_dev_at(fit, 1, r.upper) ≈ _PBSR_CUT atol = 0.01
    end
    @testset "icc with two random intercepts, second SD at the floor" begin
        for (y, G, nh, upper) in (
            ([2.1512, 1.8724, 0.3044, 1.7913, 0.6047, -0.4170, 0.0084, -0.4105, -0.9020, 1.8553,
              1.0598, 2.2144, 0.7704, 1.3512, 0.9106, -0.8586, 1.6576, 0.0218, -0.0062, 0.0743],
             10, 5, 0.7211),                                              # main: 0.5889
            ([0.6291, 1.3439, 0.5068, 0.5864, 0.4231, -0.0182, -0.0265, 0.4025, 0.3170, 1.2227],
             5, 3, 0.8602),                                               # main: 0.7616
        )
            g = repeat(1:G, inner = 2); h = [mod1(7i + 3, nh) for i in 1:(2G)]
            fit = drm(bf(@formula(y ~ 1 + (1 | g) + (1 | h))), Gaussian(); data = (; y, g, h))
            r = icc(fit; component = :g, method = :profile)
            @test r.ci.lower == 0.0
            @test r.ci.upper ≈ upper atol = 0.005
        end
    end
end
