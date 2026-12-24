module TestGaussianSparseLssUnitfreeConverged1050

using Test
using DRModels
using Random: Xoshiro, randn

function balanced_newick(depth)
    function node(prefix, d)
        d == 0 && return "$(prefix):$(1 / depth)"
        left = node(prefix * "a", d - 1)
        right = node(prefix * "b", d - 1)
        return d == depth ? "($left,$right);" : "($left,$right):$(1 / depth)"
    end
    return node("t", depth)
end

function fixture()
    rng = Xoshiro(1050)
    phy = DRModels.augmented_phy(balanced_newick(3))
    G = phy.n_leaves
    species = repeat(1:G, inner = 8)
    subgroup = repeat(1:(2 * G), inner = 4)
    n = length(species)

    # Balanced within-subgroup predictor contrasts keep the slope identified
    # independently of both random-intercept variance components.
    x = repeat([-1.0, 1.0, -1.0, 1.0], 2 * G)
    a = repeat([-1.0, 1.0], G ÷ 2) .+ 0.20 .* randn(rng, G)
    b = repeat([-0.5, 0.5], G) .+ 0.08 .* randn(rng, 2 * G)
    y = 1.2 .+ 0.6 .* x .+ a[species] .+ b[subgroup] .+ 0.30 .* randn(rng, n)
    return (; phy, G, species, subgroup, n, x, y)
end

function fit_sparse(dat, Xμ; multi, reml, g_tol = 1e-8)
    Xσ = ones(dat.n, 1)
    Zg = ones(dat.G, 1)
    nmμ = ["(Intercept)", "x"]
    nmσ = ["(Intercept)"]
    if multi
        iid = DRModels._sparse_lss_iid_comp(dat.subgroup, 2 * dat.G, ones(2 * dat.G, 1))
        phy = DRModels._sparse_lss_phylo_comp(dat.species, dat.G, Zg, dat.phy)
        return DRModels._fit_gaussian_lss_sparse_multi(
            Gaussian(), dat.y, Xμ, Xσ, [iid, phy],
            [["(Intercept)"], ["(Intercept)"]], [false, true],
            ["subgroup", "species"], nmμ, nmσ, g_tol; reml = reml)
    end
    return DRModels._fit_phylo_gaussian_lss_sparse(
        Gaussian(), dat.y, Xμ, Xσ, Zg, dat.species, dat.G, dat.phy,
        nmμ, nmσ, ["(Intercept)"], "species", g_tol; reml = reml)
end

@testset "Sparse Gaussian LSS unit-free convergence (#1050)" begin
    dat = fixture()
    X = hcat(ones(dat.n), dat.x)
    Xscaled = hcat(ones(dat.n), 1000.0 .* dat.x)

    for multi in (false, true), reml in (false, true)
        @testset "multi=$multi, reml=$reml" begin
            fit = fit_sparse(dat, X; multi = multi, reml = reml)
            scaled = fit_sparse(dat, Xscaled; multi = multi, reml = reml)
            @test fit.converged === true
            @test scaled.converged === true
            @test all(isfinite, fit.theta)
            @test all(isfinite, scaled.theta)
            @test isapprox(fit.theta[2], 1000.0 * scaled.theta[2]; atol = 1e-5, rtol = 1e-5)
            @test isapprox(X * fit.theta[1:2], Xscaled * scaled.theta[1:2]; atol = 1e-4, rtol = 1e-4)

            # These engines expose neither an iteration limit nor an se flag.
            # A deliberately loose Optim tolerance accepts the initial variance
            # split, which is not stationary for the generated data.
            early = fit_sparse(dat, X; multi = multi, reml = reml, g_tol = 1e12)
            @test early.converged === false
        end
    end

    @testset "REML non-PD mean-design penalty is not convergence" begin
        # An exactly zero column makes X'V^-1 X singular for every parameter
        # vector, including the optimizer's starting point.
        Xsingular = hcat(ones(dat.n), zeros(dat.n))
        for multi in (false, true)
            failed = fit_sparse(dat, Xsingular; multi = multi, reml = true, g_tol = 1e12)
            @test failed.converged === false
        end
    end
end

end
