# test_zeroonebeta_phylo_se.jl -- default `se = true` regression test for
# ZeroOneBeta() phylo(1 | species) and relmat(1 | species) routes (#739).
# Prior tests passed `se = false`, missing `_dispersion_clamp(Val(:zeroonebeta_fixed))`.

using DRModels
using Test, Random, LinearAlgebra

@testset "ZeroOneBeta phylo and relmat default se=true (#739)" begin
    Random.seed!(20270101)
    p = 16
    m = 5
    phy = random_balanced_tree(p; branch_length = 0.25)
    species = repeat(1:p, inner = m)
    n = length(species)
    x = randn(n)
    C = sigma_phy_dense(phy; σ²_phy = 1.0)
    u = 0.35 .* (cholesky(Symmetric(C)).L * randn(p))
    eta = 0.20 .+ 0.45 .* x .+ u[species]
    mu = 1.0 ./ (1.0 .+ exp.(-eta))

    y = clamp.(mu .+ 0.06 .* randn(n), 1e-3, 1.0 - 1e-3)
    y[1:4] .= 0.0
    y[5:8] .= 1.0
    sp_labels = ["t$(s)" for s in species]

    # Default `se = true` on phylo(1 | species)
    fit_phy = drm(
        bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1),
           @formula(zoi ~ 1), @formula(coi ~ 1)),
        ZeroOneBeta();
        data = (; y, x, species),
        tree = phy,
    )
    @test isfinite(loglik(fit_phy))
    @test length(stderror(fit_phy)) == length(coef(fit_phy))
    @test all(isfinite, stderror(fit_phy)[1:2])

    # Default `se = true` on relmat(1 | species)
    K_mat = Matrix{Float64}(C)
    fit_rel = drm(
        bf(@formula(y ~ x + relmat(1 | species)), @formula(sigma ~ 1),
           @formula(zoi ~ 1), @formula(coi ~ 1)),
        ZeroOneBeta();
        data = (; y, x, species),
        K = K_mat,
    )
    @test isfinite(loglik(fit_rel))
    @test length(stderror(fit_rel)) == length(coef(fit_rel))
    @test all(isfinite, stderror(fit_rel)[1:2])
end
