# test/test_lss_sparse_multi_reml_collinear.jl
# A collinear mean design makes the REML correction's X'V^-1 X factor fail at every
# theta. The sparse multi-component route then returns `nll_ml + REML_NONPD_PENALTY`
# with an EMPTY gradient, which the optimiser callback writes as zeros. That plateau
# passed Optim's gradient test and the raw `fit.converged` field was true with a
# REML log-likelihood of about -1e8. A final point whose evaluation failed is not an
# optimum, so the raw field must be false.
using Test
using DRModels

@testset "sparse multi-component REML: collinear mean design is not converged" begin
    phy = random_balanced_tree(4; branch_length = 0.3)
    nm = String.(phy.leaf_names)
    x = [0.06, 0.28, -0.6, 0.05, 1.09, -1.58, 0.18, 0.87]
    y = [0.52, 0.74, -0.29, 0.71, 1.51, 0.35, 0.45, 0.9]
    dat = (; y, x, x2 = 2 .* x,
           species = nm[repeat(1:4, inner = 2)], site = ["s$(i)" for i in 1:8])
    sdf = (@formula(sigma ~ 1), @formula(sd(site) ~ 1), @formula(sd(species, phylogenetic) ~ 1))
    fcol = bf(@formula(y ~ x + x2 + (1 | site) + phylo(1 | species)), sdf...)
    fok = bf(@formula(y ~ x + (1 | site) + phylo(1 | species)), sdf...)

    fit = drm(fcol, Gaussian(); data = dat, tree = phy, algorithm = :sparse, method = :REML)
    @test !fit.converged
    @test !is_converged(fit)

    # A full-rank design still converges on the same route (the check does not over-fire).
    ok = drm(fok, Gaussian(); data = dat, tree = phy, algorithm = :sparse, method = :REML)
    @test ok.converged
    @test isfinite(loglik(ok)) && loglik(ok) > -1e6
end
