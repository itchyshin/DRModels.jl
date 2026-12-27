# Gaussian REML `objective_at` must score the restricted likelihood at the GLS
# mean of the queried variance parameters (refs #1976). An assertion at the
# fitted point alone cannot see a stale mean left over from the original fit.
#
#   OPENBLAS_NUM_THREADS=1 julia --project=. -e 'using DRModels, Test; include("test/test_1976_reml_objective_at_gls.jl")'

using DRModels
using Test
using LinearAlgebra

# Independent Patterson–Thompson nll for y ~ Xβ + (1 | g), V = D + σ_b² ZZ′,
# with D = diag(σ_i²). If `β` is omitted the mean is the GLS estimate at that V.
function _direct_ri_reml_nll(y, X, gidx, G, sigma, sdg, β = nothing)
    n, p = size(X)
    invD = 1 ./ abs2.(sigma)
    S = zeros(G)
    ZtDinvX = zeros(G, p)
    XtDinvX = zeros(p, p)
    XtDinvy = zeros(p)
    logdetD = 0.0
    @inbounds for i in 1:n
        k = gidx[i]
        di = invD[i]
        S[k] += di
        logdetD += log(abs2(sigma[i]))
        for a in 1:p
            ZtDinvX[k, a] += di * X[i, a]
            XtDinvy[a] += di * X[i, a] * y[i]
            for b in a:p
                XtDinvX[a, b] += di * X[i, a] * X[i, b]
            end
        end
    end
    @inbounds for a in 1:p, b in 1:(a - 1)
        XtDinvX[a, b] = XtDinvX[b, a]
    end
    invσb2 = 1 / abs2(sdg)
    XtVinvX = copy(XtDinvX)
    XtVinvy = copy(XtDinvy)
    logdetCap = 0.0
    ZtDinvy = zeros(G)
    @inbounds for i in 1:n
        ZtDinvy[gidx[i]] += invD[i] * y[i]
    end
    @inbounds for k in 1:G
        Mk = invσb2 + S[k]
        logdetCap += log(Mk / invσb2)
        zk = ZtDinvX[k, :]
        XtVinvX .-= (zk * zk') ./ Mk
        XtVinvy .-= zk .* (ZtDinvy[k] / Mk)
    end
    F = cholesky(Symmetric(XtVinvX))
    β === nothing && (β = F \ XtVinvy)
    r = y .- X * β
    invDr = invD .* r
    quad = dot(r, invDr)
    @inbounds for k in 1:G
        Ck = 0.0
        for i in 1:n
            gidx[i] == k && (Ck += invDr[i])
        end
        quad -= Ck^2 / (invσb2 + S[k])
    end
    nll_ml = 0.5 * (logdetD + logdetCap + quad) + 0.5 * n * log(2π)
    return nll_ml + 0.5 * logdet(F) - 0.5 * p * log(2π), β
end

@testset "Gaussian REML objective_at recomputes the GLS mean (refs #1976)" begin
    i = 1:189
    g = mod.(i .- 1, 9) .+ 1
    h = mod.((i .- 1) .÷ 9, 7) .+ 1
    x = sin.(0.73 .* i)
    y = 1.2 .+ 0.47 .* x .+ 0.64 .* cos.(g) .+ 0.43 .* sin.(h) .+
        0.25 .* cos.(0.31 .* i) .+ 0.13 .* sin.(1.13 .* i)
    X = hcat(ones(length(y)), x)
    data = (; y, x, g)

    f = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1))
    fit = drm(f, Gaussian(); data = data, method = :REML)
    theta_before = copy(fit.theta)
    loglik_before = fit.loglik
    sdg = exp(fit.theta[4])
    @test sdg ≈ 0.45905363 atol = 5e-8

    queried_sigma = 0.66
    got = objective_at(fit; at = Dict("fixef:sigma:(Intercept)" => log(queried_sigma)))
    direct, β_gls = _direct_ri_reml_nll(y, X, g, 9, fill(queried_sigma, length(y)), sdg)
    stale_val, _ = _direct_ri_reml_nll(y, X, g, 9, fill(queried_sigma, length(y)), sdg, fit.theta[1:2])

    @test direct ≈ 142.3864050573 atol = 1e-8
    @test stale_val ≈ 142.3865164310 atol = 1e-8
    @test got ≈ direct atol = 1e-8
    @test abs(got - stale_val) > 1e-5
    @test !(β_gls ≈ fit.theta[1:2])
    @test fit.theta == theta_before
    @test fit.loglik == loglik_before
    @test_throws "restricted likelihood" objective_at(fit, Dict("fixef:mu:x" => 0.5))
    @test objective_at(fit, Dict("fixef:sigma:(Intercept)" => fit.theta[3])) ≈ -loglik(fit) atol = 1e-8

    sd_query = 0.30
    got_sd = objective_at(fit; at = Dict("fixef:resd:g" => log(sd_query)))
    direct_sd, _ = _direct_ri_reml_nll(y, X, g, 9, fill(exp(fit.theta[3]), length(y)), sd_query)
    @test got_sd ≈ direct_sd atol = 1e-8
    @test fit.theta == theta_before

    f_het = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ x))
    fit_het = drm(f_het, Gaussian(); data = data, method = :REML)
    theta_het = copy(fit_het.theta)
    got_het = objective_at(fit_het; at = Dict("fixef:sigma:(Intercept)" => log(queried_sigma)))
    ησ = log(queried_sigma) .+ coef(fit_het, :sigma)[2] .* x
    direct_het, _ = _direct_ri_reml_nll(y, X, g, 9, exp.(ησ), exp(fit_het.theta[5]))
    @test got_het ≈ direct_het atol = 1e-7
    @test fit_het.theta == theta_het

    fit_fe = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = data, method = :REML)
    fe_before = copy(fit_fe.theta)
    got_fe = objective_at(fit_fe; at = Dict("fixef:sigma:(Intercept)" => log(queried_sigma)))
    n_fe = length(y)
    β_ols = X \ y
    r_ols = y .- X * β_ols
    nll_fe = n_fe * log(queried_sigma) + 0.5 * sum(abs2, r_ols) / abs2(queried_sigma) +
             0.5 * n_fe * log(2π) + 0.5 * logdet(Symmetric((X' * X) ./ abs2(queried_sigma))) -
             0.5 * 2 * log(2π)
    @test got_fe ≈ nll_fe atol = 1e-8
    @test fit_fe.theta == fe_before
    @test_throws "restricted likelihood" objective_at(fit_fe, Dict("fixef:mu:(Intercept)" => 0.0))

    fit_ml = drm(f, Gaussian(); data = data)
    ml_before = copy(fit_ml.theta)
    θ_ml = copy(fit_ml.theta)
    θ_ml[3] = log(queried_sigma)
    ml_nll = fit_ml.nll
    ml_obj = ml_nll isa DRModels._FitObjectiveGradient ? ml_nll.objective : ml_nll
    @test objective_at(fit_ml; at = Dict("fixef:sigma:(Intercept)" => log(queried_sigma))) ≈
          ml_obj(θ_ml) atol = 1e-10
    mu_moved = coef(fit_ml, :mu)[1] + 0.1
    θ_mu = copy(fit_ml.theta)
    θ_mu[1] = mu_moved
    @test objective_at(fit_ml; at = Dict("fixef:mu:(Intercept)" => mu_moved)) ≈ ml_obj(θ_mu) atol = 1e-10
    @test fit_ml.theta == ml_before
end
