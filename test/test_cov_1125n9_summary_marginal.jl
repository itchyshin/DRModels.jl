# cov lane 1125n9 — summary printing helpers (src/summary.jl).
using DRModels
using Test, Random, LinearAlgebra

@testset "cov 1125n9: _block_title" begin
    @test occursin("Mean", DRModels._block_title(:mu))
    @test occursin("ρ12", DRModels._block_title(:rho12))
    @test occursin("log σ", DRModels._block_title(:sigma))
    @test occursin("Cholesky", DRModels._block_title(:recov))
    @test DRModels._block_title(:custom_block) == "custom_block"
end

@testset "cov 1125n9: _block_null_note" begin
    μn = DRModels._block_null_note(:mu)
    @test !isempty(μn) && occursin("coefficient", first(μn))
    σn = DRModels._block_null_note(:sigma)
    @test length(σn) == 2
    @test DRModels._block_null_note(:recov) == ("H0: Cholesky entry = 0 (no single interpretable null)",)
    @test isempty(DRModels._block_null_note(:zi))
end

@testset "cov 1125n9: _family_name and deviance sentinel" begin
    @test DRModels._family_name(DRModels.Gaussian()) == "Gaussian"
    @test DRModels._family_name(DRModels.Poisson()) == "Poisson"
    fit = DrmFit(DRModels.Gaussian(), [:mu => 1:1], [:mu => ["(Intercept)"]],
                 [0.0], [1.0;;], -1e18, 5, false,
                 Dict(:mu => ones(5)), Dict(:mu => ones(5)), Dict(:sigma => ones(5)))
    @test isnan(deviance(fit))
    ok = DrmFit(DRModels.Gaussian(), [:mu => 1:1], [:mu => ["(Intercept)"]],
                [0.0], [1.0;;], -4.0, 5, true,
                Dict(:mu => ones(5)), Dict(:mu => ones(5)), Dict(:sigma => ones(5)))
    @test deviance(ok) ≈ 8.0 rtol = 1e-12
    @test dof_residual(ok) == 4
end

@testset "cov 1125n9: _marginal_note" begin
    fe = DrmFit(DRModels.Gaussian(), [:mu => 1:1], [:mu => ["(Intercept)"]],
              [0.0], [1.0;;], -1.0, 3, true,
              Dict(:mu => ones(3)), Dict(:mu => ones(3)), Dict(:sigma => ones(3)),
              nothing, nothing, nothing, nothing, :ML, NaN, -1.0, :LA)
    @test DRModels._marginal_note(fe) === nothing
    re = DrmFit(DRModels.Poisson(), [:mu => 1:2, :resd => 3:3],
                [:mu => ["(Intercept)", "x"], :resd => ["g"]],
                [0.0, 0.0, -1.0], Matrix(0.01I, 3, 3), -2.0, 10, true,
                Dict(:mu => ones(10)), Dict(:mu => ones(10)), Dict(:sigma => ones(10)),
                nothing, nothing, nothing, (g = randn(4),), :ML, NaN, -2.0, :Laplace)
    note = DRModels._marginal_note(re)
    @test note !== nothing
    @test occursin("Laplace", note)
    va = DrmFit(DRModels.Poisson(), [:mu => 1:1], [:mu => ["(Intercept)"]],
                [0.0], [1.0;;], -1.0, 4, true,
                Dict(:mu => ones(4)), Dict(:mu => ones(4)), Dict(:sigma => ones(4)),
                nothing, nothing, nothing, (g = [1.0],), :ML, NaN, -1.0, :VA)
    @test occursin("variational", DRModels._marginal_note(va))
end

# #1850: `marginal = :Laplace` is refused for a structured random effect, so the note must not
# advise it there, nor say that drmTMB reports something else.
@testset "marginal note: structured random effects (#1850)" begin
    rng = Xoshiro(1850)
    G, m = 12, 8
    g = repeat(1:G, inner = m)
    x = randn(rng, G * m)
    phy = random_balanced_tree(G; branch_length = 0.3)
    K = Matrix(sigma_phy_dense(phy; σ²_phy = 1.0))
    η = 0.2 .+ 0.4 .* x .+ (0.6 .* (cholesky(Symmetric(K)).L * randn(rng, G)))[g]
    p = 1 ./ (1 .+ exp.(-η))
    ys = (binomial = Float64.(rand(rng, G * m) .< p),
          beta = clamp.(p .+ 0.05 .* randn(rng, G * m), 0.01, 0.99),
          count = Float64.(floor.(exp.(η) .+ rand(rng, G * m))),
          gamma = exp.(η) .* (0.5 .+ rand(rng, G * m)))
    for (fam, y) in ((DRModels.Binomial(), ys.binomial), (DRModels.Beta(), ys.beta), (DRModels.Poisson(), ys.count),
                     (DRModels.NegBinomial2(), ys.count), (DRModels.Gamma(), ys.gamma))
        data = (; y, x, g)
        fit = drm(bf(@formula(y ~ x + relmat(1 | g))), fam; data, K)
        note = DRModels._marginal_note(fit)
        @test occursin("marginal :LA", note)
        @test !occursin("marginal = :Laplace", note)
        @test !occursin("drmTMB", note)
        # The advice would have been wrong: the call is refused.
        @test_throws ArgumentError drm(bf(@formula(y ~ x + relmat(1 | g))), fam; data, K, marginal = :Laplace)
    end
    data = (; y = ys.count, x, g)
    phylo_note = DRModels._marginal_note(drm(bf(@formula(y ~ x + phylo(1 | g))), DRModels.Poisson(); data, tree = phy))
    @test !occursin("marginal = :Laplace", phylo_note)
    # An ordinary random intercept keeps the advice, and it works there.
    ordinary = drm(bf(@formula(y ~ x + (1 | g))), DRModels.Poisson(); data)
    @test occursin("marginal = :Laplace", DRModels._marginal_note(ordinary))
    @test drm(bf(@formula(y ~ x + (1 | g))), DRModels.Poisson(); data, marginal = :Laplace).marginal === :Laplace
end

@testset "cov 1125n9: rho12 accessor" begin
    Random.seed!(9)
    fit = drm(bf(mu1 = @formula(y1 ~ 1), mu2 = @formula(y2 ~ 1),
                 sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
                 rho12 = @formula(rho12 ~ 1)),
              DRModels.Gaussian(); data = (; y1 = randn(8), y2 = randn(8)))
    ρ = rho12(fit)
    @test length(ρ) == 8
    @test all(-1 .< ρ .< 1)
    uni = DrmFit(DRModels.Poisson(), [:mu => 1:1], [:mu => ["(Intercept)"]],
                 [0.0], [1.0;;], 0.0, 1, true,
                 Dict(:mu => [0.0]), Dict(:mu => [0.0]), Dict(:sigma => [1.0]))
    @test_throws ArgumentError rho12(uni)
end