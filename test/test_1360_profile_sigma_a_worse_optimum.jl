# refs #1360. When the supplied fit is not at the best optimum, `profile_sigma_a` read
# every limit against the wrong reference and returned finite, wrong ends. It now warns
# and reports the limits as unresolved.

using DRModels, Test, LinearAlgebra, StableRNGs

@testset "profile_sigma_a: a fit that is not at the best optimum (refs #1360)" begin
    # 9 species, 4 rows each; another start reaches 1.72 log-likelihood units higher.
    rng = StableRNG(9007)
    p, m = 9, 4
    phy = random_balanced_tree(p; branch_length = 0.2)
    LC = cholesky(Symmetric(sigma_phy_dense(phy; σ²_phy = 1.0))).L
    Z = randn(rng, p, 4)
    Lmu = cholesky([0.64 0.30; 0.30 0.64]).L
    U = hcat(0.7 .* (LC * Z[:, 1:2] * Lmu'), 1.0 .* (LC * Z[:, 3]), 0.3 .* (LC * Z[:, 4]))
    species = repeat(1:p, inner = m)
    n = length(species)
    x = randn(rng, n)
    μ1 = 0.3 .+ 0.3 .* x .+ U[species, 1]
    μ2 = -0.4 .+ 0.4 .* x .+ U[species, 2]
    σ1 = exp.(-0.8 .+ U[species, 3]); σ2 = exp.(-0.8 .+ U[species, 4])
    e1 = randn(rng, n); e2 = 0.3 .* e1 .+ sqrt(1 - 0.09) .* randn(rng, n)
    dat = (; y1 = μ1 .+ σ1 .* e1, y2 = μ2 .+ σ2 .* e2, x, species)
    form = bf(mu1 = @formula(y1 ~ x + phylo(1 | species)),
              mu2 = @formula(y2 ~ x + phylo(1 | species)),
              sigma1 = @formula(sigma1 ~ 1 + phylo(1 | species)),
              sigma2 = @formula(sigma2 ~ 1 + phylo(1 | species)),
              rho12 = @formula(rho12 ~ 1))
    fit = drm(form, Gaussian(); data = dat, tree = phy)

    logs, pr = Test.collect_test_logs() do
        profile_sigma_a(fit; level = 0.90, axes = [2])
    end
    said(text) = any(l -> occursin(text, string(l.message)), logs)
    @test said("did not converge")
    @test said("not at the best optimum")
    row = only(pr.summary)
    @test isnan(row.lower)
    @test isnan(row.upper)
    @test !row.bounded
end
