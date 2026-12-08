# #1706: REML fits on the structured (relmat / spatial) and meta_V routes keep the
# restricted objective in `fit.nll`'s convergence role, so `is_converged` agrees with
# the optimiser at the REML optimum. ML objective and logLik are unchanged.
using DRModels
using Test, Random, LinearAlgebra

@testset "#1706 REML structured / meta_V is_converged" begin
    Random.seed!(20261203)
    n = 60
    x = randn(n)

    # meta_V
    vi = 0.02 .+ 0.1 .* rand(n)
    yi = 0.3 .+ 0.2 .* x .+ sqrt.(vi .+ 0.3^2) .* randn(n)
    fm = drm(bf(@formula(yi ~ x + meta_V(vi)), @formula(sigma ~ 1)), Gaussian();
             data = (yi = yi, vi = vi, x = x), method = :REML)
    # relmat
    Kmat = [0.5^abs(i - j) for i in 1:n, j in 1:n]
    u = cholesky(Symmetric(Kmat)).L * randn(n) .* 0.5
    y = 0.3 .+ 0.4 .* x .+ u .+ 0.7 .* randn(n)
    fr = drm(bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ 1)), Gaussian();
             data = (y = y, x = x, id = string.("a", 1:n)), K = Kmat, method = :REML)
    # spatial
    co = rand(n, 2) .* 10
    Ks = [exp(-norm(co[i, :] - co[j, :]) / 3) for i in 1:n, j in 1:n]
    ys = 0.3 .+ 0.6 .* x .+ cholesky(Symmetric(Ks)).L * randn(n) .* 0.7 .+ 0.5 .* randn(n)
    fs = drm(bf(@formula(y ~ x + spatial(1 | site)), @formula(sigma ~ 1)), Gaussian();
             data = (y = ys, x = x, site = string.("s", 1:n)), coords = co, method = :REML)

    for (nm, f) in (("meta_V", fm), ("relmat", fr), ("spatial", fs))
        @testset "$nm" begin
            @test f.estim_method == :REML
            @test f.converged
            @test is_converged(f)
            @test convergence_status(f) === :converged
            # calling fit.nll stays the ML objective (profile / inference role)
            @test isapprox(f.nll(f.theta), -f.ml_loglik; rtol = 1e-10)
            @test isapprox(f.nll.objective(f.theta), -loglik(f); rtol = 1e-10)
        end
    end
end

# Gaps closed on top of the three-route block above: the second meta_V changed branch
# (`meta_V + (1 | g)`), the user-facing logLik being the REML value (and its ML companion
# unchanged by the `fit.nll` swap), and the ML route staying as it was.
@testset "#1706 REML: meta_V + (1 | g) route, logLik pinned, ML route unchanged" begin
    Random.seed!(20261204)
    n = 80
    x = randn(n)
    g = repeat(string.("g", 1:10), inner = 8)
    ug = 0.5 .* randn(10)
    vi = 0.02 .+ 0.1 .* rand(n)
    gi = repeat(1:10, inner = 8)
    yi = 0.3 .+ 0.2 .* x .+ ug[gi] .+ sqrt.(vi .+ 0.3^2) .* randn(n)
    d = (yi = yi, vi = vi, x = x, g = g)
    frm = bf(@formula(yi ~ x + (1 | g) + meta_V(vi)), @formula(sigma ~ 1))

    fre = drm(frm, Gaussian(); data = d, method = :REML)
    fml = drm(frm, Gaussian(); data = d)

    # the changed `_fit_meta_gaussian_re` branch
    @test fre.estim_method == :REML
    @test fre.converged
    @test is_converged(fre)
    @test convergence_status(fre) === :converged
    # ML role of `fit.nll` kept; restricted objective in the convergence role
    @test isapprox(fre.nll(fre.theta), -fre.ml_loglik; rtol = 1e-10)
    @test isapprox(fre.nll.objective(fre.theta), -loglik(fre); rtol = 1e-10)

    # logLik (user-facing) is the stored REML value, and ml_loglik is the ML value at theta-hat
    @test loglik(fre) == reml_loglik(fre) == fre.reml_loglik
    @test loglik(fre) != ml_loglik(fre)
    @test isapprox(ml_loglik(fre), -fre.nll(fre.theta); rtol = 1e-10)

    # ML route: untouched, still converged, and its nll is the ML objective of logLik
    @test fml.estim_method == :ML
    @test is_converged(fml)
    @test convergence_status(fml) === :converged
    @test isapprox(fml.nll(fml.theta), -loglik(fml); rtol = 1e-10)
    @test isnan(reml_loglik(fml))
    @test ml_loglik(fml) == loglik(fml)

    # structured + meta_V ML routes: same unchanged-ML guarantee
    Kmat = [0.5^abs(i - j) for i in 1:n, j in 1:n]
    y = 0.3 .+ 0.4 .* x .+ cholesky(Symmetric(Kmat)).L * randn(n) .* 0.5 .+ 0.7 .* randn(n)
    dr = (y = y, x = x, id = string.("a", 1:n))
    fr_ml = drm(bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ 1)), Gaussian(); data = dr, K = Kmat)
    fr_re = drm(bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ 1)), Gaussian(); data = dr, K = Kmat, method = :REML)
    @test is_converged(fr_ml)
    @test isapprox(fr_ml.nll(fr_ml.theta), -loglik(fr_ml); rtol = 1e-10)
    @test loglik(fr_re) == reml_loglik(fr_re)
    @test isapprox(ml_loglik(fr_re), -fr_re.nll(fr_re.theta); rtol = 1e-10)
    # the REML restricted likelihood differs from the ML one at the same data (REML is really used)
    @test loglik(fr_re) != loglik(fr_ml)
end
