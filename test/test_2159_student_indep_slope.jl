# #2159: `Student()` with an independent random slope `(0 + x | g)` stopped at slope SD = 0 on
# near-Gaussian data, with a lower log-likelihood than drmTMB (and than its own objective at an
# interior point). The Laplace route now restarts from interior SDs when the first run ends with an
# SD below 1e-3 sigma (or unconverged) and keeps a candidate only if its fresh objective is lower.
#
# The data are generated here with StableRNGs (the same DGP as the R seed-505 repro: n = 200,
# G = 15, slope SD 0.15, sigma 0.9). They are NOT the R `set.seed(505)` draws, so the drmTMB
# log-likelihood for those draws is not available to this file; see the parity testset below.
module Test2159StudentIndepSlope

using DRModels
using Test, Random, Statistics, DelimitedFiles

function gen_2159(seed; n = 200, G = 15, slope_sd = 0.15, σ = 0.9, tdf = nothing)
    rng = MersenneTwister(seed)
    x = randn(rng, n)
    gi = rand(rng, 1:G, n)
    g = [string("g", lpad(k, 2, '0')) for k in gi]
    u = slope_sd .* randn(rng, G)
    e = tdf === nothing ? randn(rng, n) : randn(rng, n) ./ sqrt.(sum(abs2, randn(rng, n, tdf); dims = 2) ./ tdf)[:]
    y = 0.2 .+ 0.5 .* x .+ u[gi] .* x .+ σ .* e
    return (; y, x, g)
end

const FRM = bf(@formula(y ~ x + (0 + x | g)), @formula(sigma ~ 1), @formula(nu ~ 1))

# The default route vs the same objective started once from an interior point (`start` skips the
# restarts, so this is the old single-start behaviour from a good start).
function interior_start_fit(d; sd0, ν0 = log(2.0))
    gidx, G = DRModels._group_index(d.g)
    n = length(d.y)
    comps = [(Float64.(d.x), gidx, G, "g:x")]
    Xμ = hcat(ones(n), d.x); Xσ = ones(n, 1); Xν = ones(n, 1)
    nm = ["(Intercept)"]
    θ = [0.2, 0.5, log(0.9), ν0, log(sd0)]
    return DRModels._fit_indep_re_laplace(Student(), Val(:student), d.y, Xμ, Xσ, Xν, comps,
                                          ["(Intercept)", "x"], nm, nm, 1e-8; start = θ)
end

@testset "#2159 Student (0 + x | g): interior slope SD, near-Gaussian data" begin
    # Clear slope variance: the interior optimum must be found and reported as converged.
    for seed in (505, 506, 507)
        d = gen_2159(seed; n = 300, slope_sd = 0.4)
        fit = drm(FRM, Student(); data = d)
        sd = exp(only(coef(fit, :resd)))
        alt = interior_start_fit(d; sd0 = 0.4)
        @test fit.converged
        @test sd > 0.05
        @test fit.loglik >= alt.loglik - 1e-6          # never below the interior-start objective
    end

    # Seed-505-like DGP (slope SD 0.15 against sigma 0.9). Whatever the draw, the default fit is
    # at least as good as an interior-start fit; when the interior-start fit finds a non-zero SD
    # the default fit must be interior too (the #2159 failure was SD = 0 and a lower logLik).
    for seed in (505, 1505, 2505, 3505)
        d = gen_2159(seed)
        fit = drm(FRM, Student(); data = d)
        σhat = exp(only(coef(fit, :sigma)))
        sd = exp(only(coef(fit, :resd)))
        alts = [interior_start_fit(d; sd0 = s, ν0 = v) for s in (0.15, 0.4), v in (log(2.0), log(10.0))]
        @test fit.loglik >= maximum(a.loglik for a in alts) - 1e-6
        if exp(only(coef(alts[argmax([a.loglik for a in alts])], :resd))) > 1e-2 * σhat
            @test sd > 1e-3 * σhat
            @test fit.converged
        end
    end

    # Heavy tails (t5 noise) stay interior in nu and converged: the restart must not disturb them.
    d = gen_2159(11; n = 400, slope_sd = 0.4, tdf = 5)
    fit = drm(FRM, Student(); data = d)
    @test fit.converged
    @test exp(only(coef(fit, :resd))) > 0.05
    @test DRModels._student_nu_response(only(coef(fit, :nu))) < 200
end

@testset "#2159 Student (0 + x | g): exact drmTMB parity on R seed-505 data (Totoro)" begin
    raw, _ = readdlm(joinpath(@__DIR__, "fixtures", "student_slope_2159_r505.csv"), ','; header = true)
    d = (x = Float64.(raw[:, 1]), g = String.(raw[:, 2]), y = Float64.(raw[:, 3]))
    fit = drm(FRM, Student(); data = d)
    @test fit.converged
    @test convergence_status(fit) in (:converged, :boundary) # nu hits Gaussian limit (#969)
    # Reference values from drmTMB 0.7.0 on Totoro (R 4.6.1, seed 505):
    # ll = -252.3434386682, beta_mu = [0.2347646, 0.6351412], beta_sigma = -0.1690608, log_sd_mu = -1.9432962
    @test fit.loglik ≈ -252.3434386682 atol = 1e-3
    @test coef(fit, :mu) ≈ [0.2347646, 0.6351412] atol = 1e-2
    @test only(coef(fit, :sigma)) ≈ -0.1690608 atol = 1e-2
    @test only(coef(fit, :resd)) ≈ -1.9432962 atol = 2e-2
    @test exp(only(coef(fit, :resd))) > 0.1
end
end # module
