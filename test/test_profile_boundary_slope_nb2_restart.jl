using DRModels
using Test

# `confint(fit; method = :profile)` for a random-slope fit `y ~ x + (1 + x | g)` (the slope SD sits in the
# `:recov` block as a log-Cholesky diagonal) and for a NegBinomial2 fit with `(1 | g)` (the random-effect
# log-SD and the log dispersion). Each of these log-scale coefficients is flat once it is small, and a
# constrained solve that ends there (the fit itself may be interior: the constrained solve moves the
# coefficient that is held fixed) stayed, although an interior value gives a lower objective. The
# deviance at the limit was overstated and the limit fell short (too narrow, no flag). Each reported
# limit must sit where the independently re-minimised deviance equals the chi-square(1) 95% quantile;
# that minimum is taken over several starts for the log-scale coefficients, not from one warm start.
#
# Literal data (a seed gives different data across Julia versions). The first datasets of each family are
# the faulty ones; the last is a control with every such coefficient interior.

const _PSN_CUT = 3.841458820694124

# Deviance at coefficient `k` fixed at `v`: 2 (min over the other parameters - nll at the fit), the
# minimum over starts with the floor-prone coefficients `fl` at the fit, at -3, -1.5 and 0 together,
# and each alone at -1.5.
function _psn_dev_at(fit, k, v, fl)
    θ̂ = fit.theta
    nllhat = fit.nll(θ̂)
    idx = [i for i in eachindex(θ̂) if i != k]
    full(u) = (θ = zeros(eltype(u), length(θ̂)); θ[k] = v; θ[idx] .= u; θ)
    obj(u) = fit.nll(full(u))
    function grad!(G, u)                     # stored analytic gradient when the fit has one
        gfull = zeros(length(θ̂))
        fit.nllgrad(gfull, full(u))
        G .= gfull[idx]
    end
    starts = [copy(θ̂)]
    for s in (-3.0, -1.5, 0.0)
        t = copy(θ̂); t[fl] .= s; push!(starts, t)
    end
    for j in fl
        t = copy(θ̂); t[j] = -1.5; push!(starts, t)
    end
    best = Inf
    for t in starts
        opts = DRModels.Optim.Options(; iterations = 2000, g_tol = 1e-8)
        res = fit.nllgrad === nothing ?
            DRModels.Optim.optimize(obj, t[idx], DRModels.Optim.LBFGS(), opts; autodiff = :finite) :
            DRModels.Optim.optimize(obj, grad!, t[idx], DRModels.Optim.LBFGS(), opts)
        best = min(best, DRModels.Optim.minimum(res))
    end
    return 2 * (best - nllhat)
end

function _psn_check_limits(fit, parm, fl)
    rows = confint(fit; method = :profile, parm)
    blocks = [(p => nm) for ((p, _), (_, nms)) in zip(fit.blocks, fit.coefnames) for nm in nms]
    ks = Dict(b => i for (i, b) in enumerate(blocks))
    n = 0
    for r in rows
        k = ks[r.param => r.coef]
        for v in (r.lower, r.upper)
            isfinite(v) || continue
            n += 1
            @test _psn_dev_at(fit, k, v, fl) ≈ _PSN_CUT atol = 0.01
        end
    end
    return n
end

_psn_floor_idx(fit, names) = [i for (i, b) in enumerate(
    [(p => nm) for ((p, _), (_, nms)) in zip(fit.blocks, fit.coefnames) for nm in nms]) if b in names]

@testset "profile limits when a log-scale coefficient is held away from the floor" begin
    slope_parm = [:mu => "(Intercept)", :mu => "x", :sigma => "(Intercept)", :recov => "g:L11"]
    slope_floor = [:recov => "g:L11", :recov => "g:L22"]
    nb_parm = [:mu => "(Intercept)", :mu => "x", :sigma => "(Intercept)"]
    nb_floor = [:sigma => "(Intercept)", :resd => "g"]
    g6 = Symbol.(repeat(["g1", "g2", "g3", "g4", "g5", "g6"], inner = 3))
    g5 = Symbol.(repeat(["g1", "g2", "g3", "g4", "g5"], inner = 3))
    g5x4 = Symbol.(repeat(["g1", "g2", "g3", "g4", "g5"], inner = 4))

    @testset "Gaussian, y ~ x + (1 + x | g): slope SD at the floor" begin
        y = [0.4189, 0.4971, -0.9304, 1.5724, -0.9513, -1.772, 0.4659, 2.2506, -0.5702, 2.4668,
             -0.6334, -1.031, 0.8899, 0.8288, 0.4079, 1.0176, 0.3655, 0.4666]
        x = [0.372, -0.6303, 0.5553, 0.1268, -1.48, -1.8527, 1.4219, 2.1568, -0.5724, 1.6381,
             -0.4013, -0.5168, 1.1529, -0.1017, -1.0921, -0.6425, -0.171, 0.2163]
        fit = drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1)), Gaussian(); data = (; y, x, g = g6))
        @test fit.theta[_psn_floor_idx(fit, [:recov => "g:L22"])[1]] < log(1e-4)
        @test _psn_check_limits(fit, slope_parm, _psn_floor_idx(fit, slope_floor)) >= 6
    end
    @testset "Gaussian, y ~ x + (1 + x | g): second dataset" begin
        y = [-0.3675, -0.5378, -0.3356, 2.0493, 1.435, -1.4903, 1.345, 0.8452, 0.7126, 0.8182,
             -0.2429, 1.0507, -0.4268, 0.993, 0.8353, -1.8974, -1.2151, -0.3673]
        x = [-0.4583, -0.5135, -2.1462, 2.0333, 0.7404, -1.5274, 0.1123, 0.2091, -0.6418, 0.3273,
             0.2018, -0.1585, -1.4238, 1.6835, 0.2223, -2.4968, -1.1558, 0.2236]
        fit = drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1)), Gaussian(); data = (; y, x, g = g6))
        @test fit.theta[_psn_floor_idx(fit, [:recov => "g:L22"])[1]] < log(1e-4)
        @test _psn_check_limits(fit, slope_parm, _psn_floor_idx(fit, slope_floor)) >= 6
    end
    @testset "NegBinomial2, y ~ x + (1 | g), sigma ~ 1: dispersion at the floor" begin
        for (y, g) in (
            ([2, 3, 0, 0, 0, 1, 0, 0, 0, 6, 4, 1, 0, 0, 0], g5),
            ([2, 4, 1, 3, 1, 5, 5, 3, 5, 2, 3, 3, 0, 0, 0, 1, 2, 1, 2, 1], g5x4),
        )
            x = length(y) == 15 ?
                [-1.309, 0.7903, -1.3961, -0.4709, -1.3548, 0.539, 1.1054, 0.6581, -1.9709, 1.2483,
                 1.3777, 0.1178, -0.4197, 1.3113, -1.6944] :
                [-0.3315, 0.1863, -0.5034, -1.672, 0.8406, 0.0936, 0.9419, 0.075, 0.1663, 0.2053,
                 0.171, 1.7569, -0.3699, -0.2637, 1.0579, 0.3967, 1.9702, 0.1938, -0.4752, -0.5032]
            fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), NegBinomial2(); data = (; y, x, g))
            @test fit.theta[_psn_floor_idx(fit, [:sigma => "(Intercept)"])[1]] < log(1e-4)
            @test _psn_check_limits(fit, nb_parm, _psn_floor_idx(fit, nb_floor)) >= 4
        end
    end
    @testset "NegBinomial2: fit interior, a constrained solve ends at the random-effect SD floor" begin
        y = [1, 1, 1, 0, 2, 6, 2, 27, 3, 5, 3, 0, 0, 4, 7, 0, 1, 0, 0, 3]
        x = [0.1396, -0.9358, -0.8286, 1.8354, 0.259, 0.4486, -0.2477, 1.7003, -2.0456, 2.0201,
             -0.2708, 0.105, -0.3203, -0.2773, -0.5596, -0.7552, 0.6286, 0.765, -0.8694, 0.772]
        fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), NegBinomial2(); data = (; y, x, g = g5x4))
        @test all(fit.theta[_psn_floor_idx(fit, nb_floor)] .> log(1e-2))
        @test _psn_check_limits(fit, nb_parm, _psn_floor_idx(fit, nb_floor)) >= 5
    end
end
