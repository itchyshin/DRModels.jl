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
