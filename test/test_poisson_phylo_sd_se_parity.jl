using DRModels, Test, LinearAlgebra
import DelimitedFiles

# Standard errors of the Poisson phylogenetic SD-regression route against R/drmTMB
# (scorecard row ph_poisson_sd_z, DRModels.jl#1689). Data: test/data/
# poisson_phylo_sd_r_parity (the scorecard's simulated phylo table, 78 tips, 120 rows).
# R reference (drmTMB 0.9.0, convergence 0):
#   drmTMB(bf(ypo ~ x + phylo(1 | species, tree = tree),
#             sd(species, level = "phylogenetic") ~ spz), family = poisson(), data = d)
# The old value-based finite-difference Hessian (h = 1e-4) put SE(mu intercept)
# 1.07e-4 (relative) from R; the gradient-difference Hessian matches to ~1e-7.
function _poisson_phylo_sd_parity_data()
    dir = joinpath(@__DIR__, "data", "poisson_phylo_sd_r_parity")
    d, hdr = DelimitedFiles.readdlm(joinpath(dir, "data.csv"), ','; header = true)
    col(name) = d[:, findfirst(==(name), vec(hdr))]
    data = (; species = String.(col("species")), x = Float64.(col("x")),
              ypo = Float64.(col("ypo")), spz = Float64.(col("spz")))
    tree = strip(read(joinpath(dir, "tree.nwk"), String))
    return data, tree
end

@testset "Poisson phylo SD regression: exact Laplace gradient" begin
    data, tree = _poisson_phylo_sd_parity_data()
    y = data.ypo
    Xmu = hcat(ones(length(y)), data.x)
    Zobs = hcat(ones(length(y)), data.spz)
    Q, leaf_node, _ = DRModels._poisson_phylo_setup(tree, data.species)
    logdetQ = logdet(cholesky(Symmetric(Q)))
    theta = [0.6, 0.15, -0.9, -0.1]          # away from the optimum: a non-zero gradient
    value, g, _, ok = DRModels._poisson_phylo_sd_laplace_fg(
        y, Xmu, Zobs, leaf_node, Q, logdetQ, theta)
    @test ok
    f(t) = first(DRModels._poisson_phylo_sd_laplace(
        y, Xmu, Zobs, leaf_node, Q, logdetQ, t; b0 = zeros(size(Q, 1))))
    @test value ≈ f(theta) atol = 1e-9
    h = 1e-5
    gfd = [(f(theta .+ h .* (1:4 .== j)) - f(theta .- h .* (1:4 .== j))) / (2h) for j in 1:4]
    @test maximum(abs.(g .- gfd)) < 1e-5 * max(1.0, maximum(abs.(g)))
end

@testset "Poisson phylo SD regression: SEs match R/drmTMB" begin
    data, tree = _poisson_phylo_sd_parity_data()
    fit = drm(bf(@formula(ypo ~ x + phylo(1 | species)),
                 @formula(sd(species, phylogenetic) ~ spz)), Poisson(); data, tree)
    @test fit.converged
    @test fit.loglik ≈ -179.502361420952 atol = 1e-6
    @test coef(fit, :mu) ≈ [0.276271177050617, 0.348124679452109] atol = 1e-6
    # Julia keeps raw branch lengths; R uses the unit-height tree, so the log-SD
    # intercept differs by log(sqrt(tree height)) and its slope and SE do not.
    lsd = coef(fit, :sd_phylo)
    @test lsd[1] + 0.5 * log(DRModels.phylo_tree_height(DRModels.augmented_phy(tree))) ≈ -0.679871338056097 atol = 1e-6
    @test lsd[2] ≈ -0.591879117907084 atol = 1e-6
    se_r = [0.2171642579919498, 0.0745863428545973, 0.4623343325983583, 0.3914139592931652]
    se = sqrt.(diag(vcov(fit)))
    @test maximum(abs.(se ./ se_r .- 1)) < 1e-5
end

# The shared structured-SD route (animal SD regression, covariance SD, animal random
# slope) also differences this gradient for its SEs, with row offsets, non-unit
# weights and a one-column SD design. The first testset above uses none of those.
@testset "Poisson structured SD: exact Laplace gradient with offset, weights, one-column SD design" begin
    data, tree = _poisson_phylo_sd_parity_data()
    y = data.ypo
    n = length(y)
    Xmu = hcat(ones(n), data.x)
    Q, leaf_node, _ = DRModels._poisson_phylo_setup(tree, data.species)
    logdetQ = logdet(cholesky(Symmetric(Q)))
    offset = 0.3 .* sin.(1:n)
    weight = 0.6 .+ 0.8 .* (mod.(1:n, 3) ./ 2)
    for (Zobs, theta) in ((hcat(ones(n), data.spz), [0.6, 0.15, -0.9, -0.1]),
                          (ones(n, 1), [0.6, 0.15, -0.9]))
        value, g, _, ok = DRModels._poisson_phylo_sd_laplace_fg(
            y, Xmu, Zobs, leaf_node, Q, logdetQ, theta; offset, weight)
        @test ok
        f(t) = first(DRModels._poisson_phylo_sd_laplace(
            y, Xmu, Zobs, leaf_node, Q, logdetQ, t; offset, weight, b0 = zeros(size(Q, 1))))
        @test value ≈ f(theta) atol = 1e-9
        h = 1e-5
        k = length(theta)
        gfd = [(f(theta .+ h .* (1:k .== j)) - f(theta .- h .* (1:k .== j))) / (2h) for j in 1:k]
        @test maximum(abs.(g .- gfd)) < 1e-5 * max(1.0, maximum(abs.(g)))
    end
end
