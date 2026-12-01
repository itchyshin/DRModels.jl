# Evidence spike for DRModels.jl #1393 (option A). Not a public REML route.
#
# Bernoulli random-intercept grid. ML is `_fit_binomial_ranef` (adaptive GHQ,
# default node count). REML is the existing Cox–Reid composite on that same
# marginal NLL: `_glsp_reml_refit_clean` + Wald `_glsp_reml_vcov`, with
# `grad_fn = θ -> ForwardDiff.gradient(nll, θ)`. That is the helper pair a
# Binomial `(1 | g)` wiring would reuse. It is not `method = :REML`, and it is
# not the experimental Newton `_glsp_reml_newton`.
#
# Objective: ℓ_CR = ℓ_ML − ½ log|I_ββ|, I_ββ the fixed-effect block of the
# AGHQ marginal Hessian. Shared quadrature, so ML−REML is the penalty only.
#
# Design (fixed): logit, trials = 1, β = (0, 1), x ~ N(0, 1), balanced
# `(1 | g)`, g_tol = 1e-8. Wald 95% intervals. RE SD interval is the
# exp(log σ ± z·se) map. Bias uses converged finite point estimates, including
# boundary σ̂ < 1e-6. Coverage uses only coordinates with a finite positive SE.
# Results stay out of the repo (stdout + /tmp).
#
#   JULIA_NUM_THREADS=1 julia --project=test scratch/binary_reml_1393.jl --reps 200
#   julia --project=test scratch/binary_reml_1393.jl --reps 1 --cells 30,5,1

using DRModels
using ForwardDiff
using LinearAlgebra
using Logging
using Random
using StableRNGs
using Statistics

const Z95 = 1.959963984540054
const BETA = (0.0, 1.0)
const GROUPS = (10, 30, 100)
const SIZES = (2, 5, 20)
const SDS = (0.3, 1.0, 2.0)

struct RepResult
    point::Bool          # finite converged point estimate (boundary σ̂ included)
    sigma::Float64
    beta::NTuple{2,Float64}
    se_sigma::Bool
    se_beta::NTuple{2,Bool}
    cover_sigma::Bool
    cover_beta::NTuple{2,Bool}
end

function cell_seed(G, n, sd, rep)
    gcode = G == 10 ? 1 : G == 30 ? 2 : 3
    ncode = n == 2 ? 1 : n == 5 ? 2 : 3
    sdcode = sd == 0.3 ? 1 : sd == 1.0 ? 2 : 3
    return 1_393_000_000 + gcode * 100_000 + ncode * 10_000 + sdcode * 1_000 + rep
end

function simulate_bernoulli(rng, G, n, sd)
    N = G * n
    gidx = Vector{Int}(undef, N)
    x = Vector{Float64}(undef, N)
    y = Vector{Float64}(undef, N)
    for g in 1:G
        b = sd * randn(rng)
        for j in 1:n
            i = (g - 1) * n + j
            gidx[i] = g
            x[i] = randn(rng)
            η = BETA[1] + BETA[2] * x[i] + b
            p = 1 / (1 + exp(-η))
            y[i] = rand(rng) < p ? 1.0 : 0.0
        end
    end
    X = hcat(ones(N), x)
    return y, X, gidx
end

function _se_ok(V, i)
    size(V, 1) >= i || return false
    vii = V[i, i]
    return isfinite(vii) && vii > 0
end

# Point estimates stay in the bias set when the variance hits the boundary
# (σ̂ ≈ 0, SE withheld). Coverage uses only coordinates with a finite positive SE.
function summarise_theta(converged, theta, V, σtrue)
    converged || return _FAIL
    length(theta) == 3 || return _FAIL
    all(isfinite, theta) || return _FAIL
    σhat = exp(theta[3])
    isfinite(σhat) || return _FAIL
    seσ = _se_ok(V, 3)
    seb = ntuple(i -> _se_ok(V, i), 2)
    cover_σ = false
    if seσ
        se = sqrt(V[3, 3])
        cover_σ = exp(theta[3] - Z95 * se) <= σtrue <= exp(theta[3] + Z95 * se)
    end
    cover_β = ntuple(i -> seb[i] && abs(theta[i] - BETA[i]) <= Z95 * sqrt(V[i, i]), 2)
    return RepResult(true, σhat, (theta[1], theta[2]), seσ, seb, cover_σ, cover_β)
end

const _FAIL = RepResult(false, NaN, (NaN, NaN), false, (false, false), false, (false, false))

function fit_ml(y, X, gidx, G)
    return DRModels._fit_binomial_ranef(
        DRModels.Binomial(), y, ones(length(y)), X, gidx, G,
        ["(Intercept)", "x"], :g, 1e-8)
end

function summarise_ml(fit, σtrue)
    return summarise_theta(fit.converged, fit.theta, fit.vcov, σtrue)
end

function summarise_reml(fit, σtrue)
    fit.converged || return _FAIL
    nll = fit.nll
    θml = fit.theta
    pμ = 2
    grad_fn = θ -> ForwardDiff.gradient(nll, θ)
    local θr, conv
    try
        θr, conv, _, _, _ = DRModels._glsp_reml_refit_clean(
            nll, grad_fn, θml, pμ; ml_converged = true)
    catch err
        err isa InterruptException && rethrow(err)
        return _FAIL
    end
    local V
    try
        V = conv ? DRModels._glsp_reml_vcov(grad_fn, θr, pμ) : fill(NaN, 3, 3)
    catch err
        err isa InterruptException && rethrow(err)
        V = fill(NaN, 3, 3)
    end
    return summarise_theta(conv, θr, V, σtrue)
end

_mcse(x) = length(x) < 2 ? NaN : std(x) / sqrt(length(x))

function metrics(rows, σtrue)
    pts = filter(r -> r.point, rows)
    ses = filter(r -> r.se_sigma, rows)
    sb0 = filter(r -> r.se_beta[1], rows)
    sb1 = filter(r -> r.se_beta[2], rows)
    n_pt = length(pts)
    if n_pt == 0
        return (n_pt = 0, n_bdry = 0, n_se_σ = 0, n_se_β0 = 0, n_se_β1 = 0,
            bias_σ = NaN, rmse_σ = NaN, mcse_σ = NaN, cover_σ = NaN,
            bias_β0 = NaN, bias_β1 = NaN, cover_β0 = NaN, cover_β1 = NaN)
    end
    sig = [r.sigma for r in pts]
    e = sig .- σtrue
    return (
        n_pt = n_pt,
        n_bdry = count(r -> r.sigma < 1e-6, pts),
        n_se_σ = length(ses),
        n_se_β0 = length(sb0),
        n_se_β1 = length(sb1),
        bias_σ = mean(e),
        rmse_σ = sqrt(mean(abs2, e)),
        mcse_σ = _mcse(sig),
        cover_σ = isempty(ses) ? NaN : mean(r.cover_sigma for r in ses),
        bias_β0 = mean(r.beta[1] - BETA[1] for r in pts),
        bias_β1 = mean(r.beta[2] - BETA[2] for r in pts),
        cover_β0 = isempty(sb0) ? NaN : mean(r.cover_beta[1] for r in sb0),
        cover_β1 = isempty(sb1) ? NaN : mean(r.cover_beta[2] for r in sb1),
    )
end

function run_cell(G, n, sd, reps)
    ml = Vector{RepResult}(undef, reps)
    reml = Vector{RepResult}(undef, reps)
    Threads.@threads for rep in 1:reps
        Logging.with_logger(Logging.NullLogger()) do
            y, X, gidx = simulate_bernoulli(StableRNG(cell_seed(G, n, sd, rep)), G, n, sd)
            local fit
            try
                fit = fit_ml(y, X, gidx, G)
            catch err
                err isa InterruptException && rethrow(err)
                ml[rep] = _FAIL
                reml[rep] = _FAIL
                return
            end
            ml[rep] = summarise_ml(fit, sd)
            reml[rep] = summarise_reml(fit, sd)
        end
    end
    return ml, reml
end

function parse_args(args)
    reps = 200
    cells = Tuple{Int,Int,Float64}[]
    i = 1
    while i <= length(args)
        if args[i] == "--reps"
            reps = parse(Int, args[i + 1]); i += 2
        elseif args[i] == "--cells"
            for piece in split(args[i + 1], ";")
                a, b, c = split(piece, ",")
                push!(cells, (parse(Int, a), parse(Int, b), parse(Float64, c)))
            end
            i += 2
        else
            error("unknown argument $(args[i])")
        end
    end
    isempty(cells) && (cells = [(G, n, sd) for G in GROUPS for n in SIZES for sd in SDS])
    return reps, cells
end

function main()
    BLAS.set_num_threads(1)
    reps, cells = parse_args(ARGS)
    println("julia ", VERSION, " threads ", Threads.nthreads(),
            " reps ", reps, " cells ", length(cells))
    println("K=", DRModels._BINOMIAL_RANEF_AGHQ_K, " g_tol=1e-8 logit Bernoulli β=(0,1)")
    flush(stdout)
    out = "/tmp/drm1393-binary-reml.csv"
    header = "G,n,sigma,reps,n_pt_ML,n_pt_REML,n_bdry_ML,n_bdry_REML,n_se_sigma_ML,n_se_sigma_REML,n_se_b0_ML,n_se_b0_REML,n_se_b1_ML,n_se_b1_REML,bias_sigma_ML,bias_sigma_REML,rmse_sigma_ML,rmse_sigma_REML,mcse_sigma_ML,mcse_sigma_REML,cover_sigma_ML,cover_sigma_REML,bias_b0_ML,bias_b0_REML,cover_b0_ML,cover_b0_REML,bias_b1_ML,bias_b1_REML,cover_b1_ML,cover_b1_REML,seconds"
    open(out, "w") do io
        println(io, header)
    end
    println(header)
    t_all = time()
    for (G, n, sd) in cells
        t0 = time()
        ml, reml = run_cell(G, n, sd, reps)
        m = metrics(ml, sd)
        r = metrics(reml, sd)
        sec = round(time() - t0; digits = 1)
        row = join((
            G, n, sd, reps, m.n_pt, r.n_pt, m.n_bdry, r.n_bdry,
            m.n_se_σ, r.n_se_σ, m.n_se_β0, r.n_se_β0, m.n_se_β1, r.n_se_β1,
            m.bias_σ, r.bias_σ, m.rmse_σ, r.rmse_σ, m.mcse_σ, r.mcse_σ,
            m.cover_σ, r.cover_σ, m.bias_β0, r.bias_β0, m.cover_β0, r.cover_β0,
            m.bias_β1, r.bias_β1, m.cover_β1, r.cover_β1, sec,
        ), ",")
        open(out, "a") do io
            println(io, row)
        end
        println(row)
        flush(stdout)
    end
    println("wrote ", out, " elapsed_s ", round(time() - t_all; digits = 1))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
