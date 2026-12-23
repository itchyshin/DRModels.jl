# `profile_sigma_a` profiles the ML likelihood. On a REML fit the limits are therefore ML
# limits, and the function must say so. An ML fit must not warn about REML.
using DRModels, Test, Random, LinearAlgebra

@testset "profile_sigma_a warns that a REML fit gets ML limits" begin
    Random.seed!(20260613)
    p, m = 24, 5
    phy = random_balanced_tree(p; branch_length = 0.3)
    LC = cholesky(Symmetric(sigma_phy_dense(phy; σ²_phy = 1.0))).L
    Z = randn(p, 4)
    U = hcat(LC * Z[:, 1:2] * cholesky([0.64 0.30; 0.30 0.64]).L', LC * Z[:, 3:4] .* 0.5)
    species = repeat(1:p, inner = m)
    n = length(species)
    x = randn(n)
    e1 = randn(n)
    e2 = 0.3 .* e1 .+ sqrt(1 - 0.3^2) .* randn(n)
    dat = (; y1 = 0.5 .+ 0.3 .* x .+ U[species, 1] .+ exp.(-1.0 .+ U[species, 3]) .* e1,
             y2 = -0.2 .+ 0.4 .* x .+ U[species, 2] .+ exp.(-1.0 .+ U[species, 4]) .* e2, x, species)
    form = bf(mu1 = @formula(y1 ~ x + phylo(1 | species)),
              mu2 = @formula(y2 ~ x + phylo(1 | species)),
              sigma1 = @formula(sigma1 ~ 1 + phylo(1 | species)),
              sigma2 = @formula(sigma2 ~ 1 + phylo(1 | species)),
              rho12 = @formula(rho12 ~ 1))
    ml = drm(form, Gaussian(); data = dat, tree = phy)
    reml = drm(form, Gaussian(); data = dat, tree = phy, method = :REML)
    @test reml.estim_method === :REML

    logs_reml, pr_reml = Test.collect_test_logs() do
        profile_sigma_a(reml; level = 0.90, axes = [1])
    end
    logs_ml, pr_ml = Test.collect_test_logs() do
        profile_sigma_a(ml; level = 0.90, axes = [1])
    end
    said(logs) = any(l -> occursin("REML fit", string(l.message)), logs)
    @test said(logs_reml)
    @test !said(logs_ml)

    # What the warning says: the reference is the ML optimum, whichever fit is supplied.
    @test isapprox(pr_reml.nll_hat, pr_ml.nll_hat; atol = 0.01)
    @test isapprox(pr_reml.summary[1].lower, pr_ml.summary[1].lower; atol = 0.02)
    @test isapprox(pr_reml.summary[1].upper, pr_ml.summary[1].upper; atol = 0.02)
end
