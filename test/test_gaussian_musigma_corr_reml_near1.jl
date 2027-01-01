# Issue #1366 follow-up, REML: Gaussian `(1 | p | g)` in mu and sigma, method = :REML, true correlation near +-1.
# Before, the restricted objective was evaluated in the original coordinates, where the prior precision
# 1 / (1 - rho^2) is ~1e7 at atanh(rho) = 9; the inner mode solve failed and every fit with |atanh(rho)| above
# ~8 returned logLik = -1e18 / converged = false (107 of 245 simulated and fixture data sets on Julia 1.13.5,
# single thread; 5 of 245 after the change, all with a finite logLik).
# The restricted objective is now evaluated in whitened coordinates (see `_gmsc_joint_reml`): nll_R = F_u + 1/2 log det H_u - (p/2) log 2 pi, no log(1 - rho^2), no division by 1 - rho^2.
#   (1) the fixture of the ML near-1 test, a simulated true rho = -0.999 set (80 groups of 4) and the fixed-effect
#       sizes agree with drmTMB 0.8.2 (REML = TRUE, engine = "tmb"): |logLik_J - logLik_R| <= 1e-4;
#   (2) the restricted Laplace value at fixed log SDs and eta = 1, +-8, +-atanh(prevfloat(1.0)) against a 256-bit
#       reference in the ORIGINAL coordinates (own Newton with ForwardDiff derivatives, 1 - rho^2 = sech(eta)^2),
#       on an 8-group data set so that the dense BigFloat Hessian (2 * 8 + 5 unknowns) stays small.
using DRModels, Test, DelimitedFiles, Logging, LinearAlgebra, ForwardDiff, Statistics

function _rn_load(path)
    raw, _ = readdlm(path, ','; header = true)
    (; y = Float64.(raw[:, 1]), x1 = Float64.(raw[:, 2]), x2 = Float64.(raw[:, 3]), g = String.(raw[:, 4]))
end
const _RN_F = bf(@formula(y ~ x1 + x2 + (1 | p | g)), @formula(sigma ~ 1 + x1 + (1 | p | g)))

@testset "REML Gaussian (1|p|g) mu+sigma, correlation near +-1, vs drmTMB 0.8.2 (#1366)" begin
    for (name, path, ref) in (
            ("ML-fixture, rho near +1", joinpath(@__DIR__, "fixtures", "gaussian_musigma_corr_ml_near1", "data.csv"), -455.8354755940),
            ("simulated rho = -0.999", joinpath(@__DIR__, "fixtures", "gaussian_musigma_corr_reml_near1", "negedge.csv"), -264.1824063844))
        @testset "$name" begin
            fit = with_logger(NullLogger()) do
                drm(_RN_F, Gaussian(); data = _rn_load(path), method = :REML)
            end
            @test estimation_method(fit) === :REML
            @test fit.loglik > -1e17                              # not the failed-objective sentinel
            @test fit.converged
            @test loglik(fit) == reml_loglik(fit)
            @test isfinite(ml_loglik(fit))
            @test abs(reml_loglik(fit) - ref) <= 1e-4
            @test abs(fit.theta[end]) > 6                         # the correlation is at the edge (atanh scale)
        end
    end
end

# 256-bit reference of the restricted Laplace value at fixed alpha = (log s_mu, log s_sigma, eta), original coordinates.
function _rn_reference(y, Xμ, Xσ, gidx, G, α, w0)
    T = BigFloat
    p = size(Xμ, 2) + size(Xσ, 2); pμ = size(Xμ, 2)
    yb = T.(y); Xμb = T.(Xμ); Xσb = T.(Xσ)
    c = exp(T(α[1])); d = exp(T(α[2])); η = T(α[3])
    ρ = tanh(η); omr2 = 4 / (exp(η) + exp(-η))^2                 # 1 - rho^2 = sech(eta)^2, no cancellation
    l2π = log(2 * T(π))
    function F(w)
        va = w[1:G]; vb = w[(G+1):2G]
        lin = Xμb * w[(2G+1):(2G+pμ)]; eta = Xσb * w[(2G+pμ+1):end]
        r = yb .- lin .- c .* va[gidx]; e = eta .+ d .* vb[gidx]
        s = sum(e) + sum(abs2, r .* exp.(-e)) / 2 + length(y) * l2π / 2
        return s + (sum(abs2, va) - 2ρ * dot(va, vb) + sum(abs2, vb)) / (2 * omr2)
    end
    w = T.(w0)
    for _ in 1:60
        g = ForwardDiff.gradient(F, w); H = ForwardDiff.hessian(F, w)
        maximum(abs, g) < T(1e-50) && break
        w = w .- H \ g
    end
    g = ForwardDiff.gradient(F, w); H = ForwardDiff.hessian(F, w)
    maximum(abs, g) < T(1e-30) || error("reference Newton did not converge")
    isposdef(Symmetric(H)) || error("reference mode is not a minimum")
    return F(w) + logdet(Symmetric(H)) / 2 + G * log(omr2) / 2 - p * l2π / 2
end

@testset "REML Gaussian (1|p|g) mu+sigma value vs 256-bit reference near rho = +-1 (#1366)" begin
    setprecision(BigFloat, 256) do
        d = _rn_load(joinpath(@__DIR__, "fixtures", "gaussian_musigma_corr_reml_near1", "g8.csv"))
        gidx, G = DRModels._group_index(d.g)
        n = length(d.y)
        Xμ = hcat(ones(n), d.x1, d.x2); Xσ = hcat(ones(n), d.x1)
        pμ, pσ = 3, 2; p = pμ + pσ; q = 2G + p
        β0 = Xμ \ d.y
        αbase = [log(0.5 * std(d.y - Xμ * β0)), log(0.3)]
        ηedge = atanh(prevfloat(1.0))
        for η in (1.0, 8.0, -8.0, ηedge, -ηedge)
            α = vcat(αbase, η)
            joint = (w, deriv) -> DRModels._gmsc_joint_reml(d.y, Xμ, Xσ, gidx, G, exp(α[1]), exp(α[2]), α[3], w;
                                                           deriv = deriv)
            w0 = zeros(q); w0[(2G+1):(2G+pμ)] .= β0; w0[2G+pμ+1] = log(0.7 * std(d.y - Xμ * β0))
            w, ok = DRModels._gsl_mode(joint, w0)
            @test ok
            F, _, H = joint(w, true)
            val = F + 0.5 * logdet(Symmetric(H)) - 0.5 * p * log(2π)
            # the reference starts from the Float64 mode mapped back to the original coordinates
            tr = tanh(η); sr = 1 / cosh(η)
            wraw = copy(w); wraw[(G+1):2G] .= tr .* w[1:G] .+ sr .* w[(G+1):2G]
            ref = _rn_reference(d.y, Xμ, Xσ, gidx, G, α, wraw)
            @test isfinite(val)
            @test isapprox(val, Float64(ref); atol = 1e-6)
        end
    end
end

# The reported coefficients and the reported logLik must come from the SAME joint mode. The restricted objective
# can have more than one joint mode in (random effects, beta) at one alpha. The final mode solve used to start cold
# and, on this set (20 groups of 10, simulated true rho = 0.9), landed in a mode whose Laplace value was 30.5 above
# the one the optimiser had used: logLik was right (-262.1311, equal to drmTMB), beta_mu was not (-0.175 instead of
# -0.384). The check does not rely on a reference fit: it restarts the mode solve at the REPORTED random effects and
# coefficients and asks that the solve stays there and that the restricted value there is the reported logLik.
# (`converged` is not asserted: from a zero random-effect start this set has a second, worse joint mode, and the
# existing not-unique rule flags that.)
@testset "REML Gaussian (1|p|g) mu+sigma: coefficients and logLik come from one joint mode" begin
    d = _rn_load(joinpath(@__DIR__, "fixtures", "gaussian_musigma_corr_reml_near1", "mode_g20.csv"))
    fit = with_logger(NullLogger()) do
        drm(_RN_F, Gaussian(); data = d, method = :REML)
    end
    @test abs(reml_loglik(fit) - (-262.131101)) <= 1e-4                     # drmTMB and the base source agree
    @test isapprox(fit.theta[1:3], [-0.383856048, 0.760964119, 0.50206666]; atol = 1e-3)   # beta_mu from the base source
    gidx, G = DRModels._group_index(d.g)
    n = length(d.y)
    Xμ = hcat(ones(n), d.x1, d.x2); Xσ = hcat(ones(n), d.x1)
    pμ, pσ = 3, 2; p = pμ + pσ; q = 2G + p
    α = fit.theta[(p+1):(p+3)]
    re = ranef(fit)
    va = re[:g] ./ exp(α[1])                                                # whitened (za, zb) from the reported effects
    zb = (re[:g_logsigma] ./ exp(α[2]) .- tanh(α[3]) .* va) ./ sech(α[3])
    joint = (w, deriv) -> DRModels._gmsc_joint_reml(d.y, Xμ, Xσ, gidx, G, exp(α[1]), exp(α[2]), α[3], w;
                                                   deriv = deriv)
    w, ok = DRModels._gsl_mode(joint, vcat(va, zb, fit.theta[1:p]))
    @test ok
    @test isapprox(w[(2G+1):q], fit.theta[1:p]; atol = 1e-6)                # the reported beta is itself a mode
    F, _, H = joint(w, true)
    nll = F + 0.5 * logdet(Symmetric(H)) - 0.5 * p * log(2π)
    @test isapprox(nll, -reml_loglik(fit); atol = 1e-6)                     # and it has the reported value
end

# A fit that worked on the base source must not end lower here. On this set (35 groups of 1 + rgeom(0.25) observations,
# sd(mu) = 2, sd(sigma) = 1.5, true rho = -0.5; generator seed 20261222) the restricted objective has two joint modes
# at the base source's estimate. The base source reported -282.0432341 (converged = true); the whitened route alone ended in
# the worse basin at -303.3821 (converged = false). The fit now also follows the base source's own solution path and
# reports the lower value, so it must not be below -282.0432341. drmTMB reaches -270.9911; that gap is already on the
# base source and is not asserted here. `converged` is not asserted either: the not-unique rule flags this set.
@testset "REML Gaussian (1|p|g) mu+sigma: not lower than the base source on a two-mode set" begin
    d = _rn_load(joinpath(@__DIR__, "fixtures", "gaussian_musigma_corr_reml_near1", "geom_strong.csv"))
    fit = with_logger(NullLogger()) do
        drm(_RN_F, Gaussian(); data = d, method = :REML)
    end
    @test fit.loglik > -1e17
    @test reml_loglik(fit) >= -282.0432341 - 1e-4
end
