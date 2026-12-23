# #1797: prior and penalty conventions that follow drmTMB.

module Test1797PriorConventions

using DRModels
using Test, LinearAlgebra, Random

@testset "Fisher-z penalty: uncapped, and its gradient is the slope of its value" begin
    pen = drm_phylo_penalty(cor_sd = 1.0)
    sd_only = drm_phylo_penalty()
    f(p, θ) = DRModels._phylo_pen_apply_coupled!(nothing, p, θ, 1)
    # L21 = 1, L22 = 1e-6: |z| is about 14.51, past the former cap of 10.71.
    for θ in ([0.0, 1.0, log(1e-6)], [0.0, -1.0, log(1e-6)], [0.2, 0.4, -0.3])
        z = setprecision(BigFloat, 256) do
            a = big(θ[2]); b = exp(big(θ[3]))
            Float64(atanh(a / sqrt(a^2 + b^2)))
        end
        @test f(pen, θ) - f(sd_only, θ) ≈ z^2 / 2 + log(2π) / 2 rtol = 1e-12
        g = zeros(3)
        DRModels._phylo_pen_apply_coupled!(g, pen, θ, 1)
        h = 1e-5
        for k in 1:3
            e = [i == k ? h : 0.0 for i in 1:3]
            @test g[k] ≈ (f(pen, θ .+ e) - f(pen, θ .- e)) / (2h) atol = 1e-6 rtol = 1e-6
        end
    end
end

@testset "penalty sweep keeps one fit per entry" begin
    rng = MersenneTwister(1797)
    G = 16; m = 6
    phy = random_balanced_tree(G; branch_length = 0.3)
    C = sigma_phy_dense(phy; σ²_phy = 1.0); d = sqrt.(diag(C))
    L = cholesky(Symmetric(C ./ (d * d'))).L
    species = repeat(1:G, inner = m); x = randn(rng, G * m)
    u = 0.8 .* (L * randn(rng, G)); w = 0.4 .* u .+ 0.3 .* (L * randn(rng, G))
    y = 0.2 .+ 0.5 .* x .+ u[species] .+ exp.(-0.7 .+ w[species]) .* randn(rng, G * m)
    form = bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1 + phylo(1 | species)))
    sw = drm_phylo_penalty_sweep(form, Gaussian(); data = (; y, x, species), tree = phy,
                                 cor_sd = [0.5, 0.25, 0.5])
    @test [r.cor_sd for r in sw.summary] == [0.5, 0.25, 0.5]
    @test Set(keys(sw.fits)) == Set(["cor_sd=0.5", "cor_sd=0.25", "cor_sd=0.5 (2)"])
    @test loglik(sw.fits["cor_sd=0.5"]) == sw.summary[1].loglik
    @test loglik(sw.fits["cor_sd=0.5 (2)"]) == sw.summary[3].loglik
end

@testset "an exact prior must select one column" begin
    names = [:mu => ["x", "x", "z"]]; intercepts = Dict(:mu => nothing)
    resolve(coef; kw...) = DRModels._resolve_fixed_priors(
        drm_priors(drm_prior_normal(; dpar = :mu, coef, sd = 1.0, kw...)), names, intercepts)
    @test_throws "matches 2 columns with the same name" resolve("x")
    @test only(resolve("z")).index == 3
    @test length(resolve("all"; intercept = :exclude)) == 3
end

@testset "a rho12 LKJ prior is refused in a univariate model" begin
    f = bf(@formula(y ~ 1), @formula(sigma ~ 1))
    data = (; y = [0.1, -0.4, 0.9, 0.3, -1.2])
    @test_throws "needs a bivariate Gaussian model" resolve_priors(f, Gaussian(); data,
        priors = drm_priors(drm_prior_lkj(dpar = :rho12, eta = 2.0)))
    table = (prior = ["lkj(2)"], class = ["correlation"], coef = ["(Intercept)"],
             dpar = ["rho12"], group = [""], scale = ["natural_correlation"])
    @test_throws "needs a bivariate Gaussian model" resolve_priors(f, Gaussian(); data, priors = table)
end

end # module
