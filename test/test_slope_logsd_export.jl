# Independent slope `(0 + x | g)` on the location–scale core (W16D-12-F1 / D6).
#
# The solver keeps a padded 5-packing so the unused latent axis stays fixed.
# The fitted object exports only the estimated log-SD and its covariance
# row and column. Downstream readers (`coef`, `vcov`, `stderror`, `vc`,
# `re_sd`, `summary`, `confint`, `predict`, `simulate`, `convergence_status`,
# `profile_targets`) see that one coefficient.

using DRModels
using Test, Random, LinearAlgebra, SparseArrays
import Distributions

const _build = DRModels._corr_build_drmfit
const _slope_re = DRModels._fit_slope_axis_re
const _fcloc = DRModels._fit_corr_locscale

function _fake_engine(; pμ::Int, pψ::Int, beta_mu, beta_psi, logL11, L21, logL22, vcov)
    θ = vcat(beta_mu, beta_psi, logL11, L21, logL22)
    return (θ = θ, beta_mu = beta_mu, beta_psi = beta_psi, vcov = vcov,
            nll = 3.5, converged = true)
end

@testset "slope export: builder drops pinned coordinates" begin
    # Mean-only (Poisson-shaped) packing: pψ = 0. Engine order
    # [βμ; logL11, L21, logL22].
    n = 4
    Xμ = [1.0 0.2; 1.0 -0.4; 1.0 0.7; 1.0 -0.1]
    Xψ = zeros(n, 0)
    y = [1.0, 2.0, 1.0, 3.0]
    logL11, L21, logL22 = log(0.5), 0.0, log(DRModels._SIGMA_RE_EPS)
    Veng = zeros(5, 5)
    Veng[1:3, 1:3] .= [0.4 0.01 0.02; 0.01 0.3 0.03; 0.02 0.03 0.2]
    fitres = _fake_engine(; pμ = 2, pψ = 0, beta_mu = [0.2, -0.1],
                          beta_psi = Float64[], logL11, L21, logL22, vcov = Veng)
    fit = _build(Val(:poisson), Poisson(), fitres, Xμ, Xψ,
                 ["(Intercept)", "x"], String[], "g", y, :log; rk = :slope)

    @test fit.coefnames[findfirst(p -> first(p) === :recov, fit.coefnames)].second == ["g:L11"]
    @test coef(fit, :recov) == [logL11]
    @test length(fit.theta) == 3
    @test !any(n -> occursin("L22", n) || occursin("L21", n),
               Iterators.flatten(last.(fit.coefnames)))
    @test !any(t -> isapprox(t, logL22; atol = 1e-12), fit.theta)
    @test size(vcov(fit)) == (3, 3)
    @test vcov(fit) ≈ Veng[1:3, 1:3]
    @test all(isfinite, vcov(fit))
    @test isposdef(Symmetric(vcov(fit)))
    se = stderror(fit)
    @test length(se) == length(fit.theta)
    @test all(s -> isfinite(s) && s > 0, se)

    # Scale formula present: the free block is [βμ; βψ; logL11].
    Xψ1 = ones(n, 1)
    V6 = zeros(6, 6)
    V6[1:4, 1:4] .= Matrix(0.2I, 4, 4)
    fitres1 = _fake_engine(; pμ = 2, pψ = 1, beta_mu = [0.2, -0.1],
                           beta_psi = [-0.4], logL11, L21, logL22, vcov = V6)
    fit1 = _build(Val(:gamma), Gamma(), fitres1, Xμ, Xψ1,
                  ["(Intercept)", "x"], ["(Intercept)"], "g", y, :log; rk = :slope)
    @test only(ns for (p, ns) in fit1.coefnames if p === :recov) == ["g:L11"]
    @test length(fit1.theta) == 4
    @test fit1.theta[end] ≈ logL11
    @test size(vcov(fit1)) == (4, 4)
    @test vcov(fit1) ≈ V6[1:4, 1:4]
    @test vc(fit1)[:g] ≈ fill(exp(logL11)^2, 1, 1)
    @test re_sd(fit1)[:g] ≈ exp(logL11)
    @test !haskey(re_sd(fit1), :g_intercept)
    @test !haskey(re_sd(fit1), :g_slope)

    # Correlated export is unchanged: [logL11, logL22, L21] and the same permutation.
    logL11c, L21c, logL22c = log(0.5), 0.3, log(0.4)
    Vcorr = Matrix{Float64}(I, 5, 5)
    Vcorr[4, 4] = 7.0   # engine L21
    Vcorr[5, 5] = 9.0   # engine logL22
    fitresc = _fake_engine(; pμ = 2, pψ = 0, beta_mu = [0.2, -0.1],
                           beta_psi = Float64[], logL11 = logL11c, L21 = L21c,
                           logL22 = logL22c, vcov = Vcorr)
    fitc = _build(Val(:poisson), Poisson(), fitresc, Xμ, Xψ,
                  ["(Intercept)", "x"], String[], "g", y, :log; rk = :corr)
    @test only(ns for (p, ns) in fitc.coefnames if p === :recov) ==
        ["g:L11", "g:L22", "g:L21"]
    @test coef(fitc, :recov) ≈ [logL11c, logL22c, L21c]
    @test size(vcov(fitc)) == (5, 5)
    @test vcov(fitc)[4, 4] ≈ 9.0
    @test vcov(fitc)[5, 5] ≈ 7.0
    @test size(vc(fitc)[:g]) == (2, 2)
end

@testset "slope export: bootstrap flags the one log-SD, not a Cholesky triple" begin
    n = 4
    Xμ = [1.0 0.2; 1.0 -0.4; 1.0 0.7; 1.0 -0.1]
    Xψ = zeros(n, 0)
    y = [1.0, 2.0, 1.0, 3.0]
    Veng = Matrix(0.2I, 5, 5)
    fitres = _fake_engine(; pμ = 2, pψ = 0, beta_mu = [0.2, -0.1],
                          beta_psi = Float64[], logL11 = log(0.5), L21 = 0.0,
                          logL22 = log(DRModels._SIGMA_RE_EPS), vcov = Veng)
    fit = _build(Val(:poisson), Poisson(), fitres, Xμ, Xψ,
                 ["(Intercept)", "x"], String[], "g", y, :log; rk = :slope)
    draws = repeat(fit.theta', 25)
    k = only(last(p) for p in fit.blocks if first(p) === :recov)
    draws[:, k] .= log(1e-8)
    flagged = DRModels._bootstrap_boundary_params(fit, draws)
    @test "recov:g:L11" in flagged
    @test !any(occursin("L22", n) || occursin("L21", n) for n in flagged)
end

@testset "slope export: fitted (0 + x | g) keeps solver padding and a 1-parameter recov" begin
    Random.seed!(20261217)
    G = 12
    m = 5
    n = G * m
    g = repeat(1:G, inner = m)
    x = randn(n)
    β = [0.4, 0.3]
    sd_slope = 0.45
    b = sd_slope .* randn(G)
    α = 8.0
    μ = exp.(β[1] .+ β[2] .* x .+ b[g] .* x)
    y = Float64[rand(Distributions.Gamma(α, μ[i] / α)) for i in 1:n]
    Xμ = hcat(ones(n), x)
    Xψ = ones(n, 1)
    xs = Float64.(x)

    # Solver contract: padded state, including zero vcov rows for the pins.
    fitres = _slope_re(Val(:gamma), y, Xμ, Xψ, xs, g, G, sparse(1.0 * I, G, G); se = true)
    pfree = 2 + 1 + 1   # βμ (2) + βψ (1) + logL11
    @test length(fitres.θ) == pfree + 2
    @test fitres.θ[pfree + 1] == 0.0
    @test fitres.θ[pfree + 2] ≈ log(DRModels._SIGMA_RE_EPS)
    @test size(fitres.vcov) == (pfree + 2, pfree + 2)
    @test all(iszero, fitres.vcov[(pfree + 1):(pfree + 2), :])
    @test all(iszero, fitres.vcov[:, (pfree + 1):(pfree + 2)])
    @test all(isfinite, fitres.vcov[1:pfree, 1:pfree])

    fit = _fcloc(Gamma(), Val(:gamma), :slope, y, Xμ, Xψ, xs, g, G,
                 ["(Intercept)", "x"], ["(Intercept)"], "g"; link = :log, se = true)
    @test only(ns for (p, ns) in fit.coefnames if p === :recov) == ["g:L11"]
    @test length(coef(fit, :recov)) == 1
    @test length(fit.theta) == pfree
    @test length(coef(fit)) == pfree
    @test !any(t -> isapprox(t, log(DRModels._SIGMA_RE_EPS); atol = 1e-8), fit.theta)
    @test fit.nll !== nothing
    @test fit.nll(fit.theta) ≈ -loglik(fit)

    Vhat = vcov(fit)
    @test size(Vhat) == (pfree, pfree)
    @test all(isfinite, Vhat)
    @test isposdef(Symmetric(Vhat))
    se = stderror(fit)
    @test length(se) == pfree
    @test all(s -> isfinite(s) && s > 0, se)

    logsd = only(coef(fit, :recov))
    @test vc(fit)[:g] ≈ fill(exp(2 * logsd), 1, 1)
    @test re_sd(fit)[:g] ≈ exp(logsd)
    @test keys(re_sd(fit)) == Set([:g])
    @test exp(logsd) ≈ sd_slope atol = 0.25
    @test exp(logsd) > 0.05

    rows = confint(fit)
    rec = only(r for r in rows if r.param === :recov)
    @test rec.coef == "g:L11"
    @test rec.lower < rec.estimate < rec.upper
    @test all(isfinite, (rec.lower, rec.estimate, rec.upper))
    @test count(r -> r.param === :recov, rows) == 1

    targets = profile_targets(fit)
    rec_t = only(t for t in targets if t.param === :recov)
    @test rec_t.parm == "g:L11"
    @test rec_t.profile_ready
    @test rec_t.scale === :log

    # An interior fit. Without the exported objective (`fit.nll`) this reads :not_converged.
    status = convergence_status(fit)
    @test status === :converged
    report = check_drm(fit)
    @test report.convergence_status === status

    txt = sprint(show, MIME"text/plain"(), fit)
    @test occursin("g:L11", txt)
    @test !occursin("L22", txt)
    @test !occursin("L21", txt)
    ct = sprint(show, summary(fit))
    @test occursin("g:L11", ct)
    @test !occursin("L22", ct)

    data = (; y, x, g)
    fml = bf(@formula(y ~ x + (0 + x | g)), @formula(sigma ~ 1))
    fitf = DRModels._withformula(fit, fml)
    pred = predict(fitf, data)
    @test length(pred) == n
    @test all(isfinite, pred)
    @test all(pred .> 0)
    y0 = simulate(fitf; re = :zero)
    @test length(y0) == n
    @test all(isfinite, y0)
    @test all(y0 .> 0)
    ym = simulate(fitf; data = data)
    @test length(ym) == n
    @test all(isfinite, ym)
    @test all(ym .> 0)
end
