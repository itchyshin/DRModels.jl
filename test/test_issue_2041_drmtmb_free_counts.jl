# refs #2041: explicit rule=:drmtmb likelihood metadata and AIC/BIC/AICc must
# count free parameters, excluding zero-pinned q=4 covariance coordinates.
# Native Julia defaults keep the storage-width count.
using DRModels
using Test, LinearAlgebra, Random, Logging

const _Q4_FULL_PHYLO = bf(
    mu1 = @formula(y1 ~ x + phylo(1 | species)),
    mu2 = @formula(y2 ~ x + phylo(1 | species)),
    sigma1 = @formula(sigma1 ~ 1 + phylo(1 | species)),
    sigma2 = @formula(sigma2 ~ 1 + phylo(1 | species)),
    rho12 = @formula(rho12 ~ 1),
)

const _Q4_SPLIT_PHYLO = bf(
    mu1 = @formula(y1 ~ x + phylo(1 | loc | species)),
    mu2 = @formula(y2 ~ x + phylo(1 | loc | species)),
    sigma1 = @formula(sigma1 ~ 1 + phylo(1 | sc | species)),
    sigma2 = @formula(sigma2 ~ 1 + phylo(1 | sc | species)),
    rho12 = @formula(rho12 ~ 1),
)

const _Q4_FULL_RELMAT = bf(
    mu1 = @formula(y1 ~ x + relmat(1 | id)),
    mu2 = @formula(y2 ~ x + relmat(1 | id)),
    sigma1 = @formula(sigma1 ~ 1 + relmat(1 | id)),
    sigma2 = @formula(sigma2 ~ 1 + relmat(1 | id)),
    rho12 = @formula(rho12 ~ 1),
)

const _Q4_SPLIT_RELMAT = bf(
    mu1 = @formula(y1 ~ x + relmat(1 | loc | id)),
    mu2 = @formula(y2 ~ x + relmat(1 | loc | id)),
    sigma1 = @formula(sigma1 ~ 1 + relmat(1 | sc | id)),
    sigma2 = @formula(sigma2 ~ 1 + relmat(1 | sc | id)),
    rho12 = @formula(rho12 ~ 1),
)

function _q4_phylo_fixture(; p::Int = 36, nrep::Int = 6, seed::Int = 2041)
    rng = MersenneTwister(seed)
    phy = random_balanced_tree(p; branch_length = 0.2)
    species = repeat(1:p, inner = nrep)
    n = length(species)
    x = randn(rng, n)
    C = Matrix(cholesky(Symmetric(sigma_phy_dense(phy; σ²_phy = 1.0))).L)
    U = C * randn(rng, p, 4) * Diagonal([1.0, 0.9, 0.55, 0.55])
    z = randn(rng, n, 2)
    y1 = 0.4 .+ 0.3 .* x .+ U[species, 1] .+ exp.(-0.4 .+ 0.4 .* U[species, 3]) .* z[:, 1]
    y2 = -0.1 .+ 0.25 .* x .+ U[species, 2] .+ exp.(-0.35 .+ 0.4 .* U[species, 4]) .*
         (0.25 .* z[:, 1] .+ sqrt(1 - 0.0625) .* z[:, 2])
    return (; data = (; y1, y2, x, species), phy, n)
end

function _q4_relmat_fixture(; G::Int = 36, nrep::Int = 6, seed::Int = 2041)
    rng = MersenneTwister(seed)
    Araw = randn(rng, G, G)
    K = Araw * Araw' + 0.5 * I
    K = Matrix(Symmetric(K ./ maximum(diag(K))))
    gidx = repeat(1:G, inner = nrep)
    n = length(gidx)
    x = randn(rng, n)
    U = randn(rng, G, 4) * Diagonal([0.7, 0.65, 0.4, 0.4])
    z = randn(rng, n, 2)
    y1 = 0.4 .+ 0.3 .* x .+ U[gidx, 1] .+ exp.(-0.4 .+ 0.3 .* U[gidx, 3]) .* z[:, 1]
    y2 = -0.1 .+ 0.25 .* x .+ U[gidx, 2] .+ exp.(-0.35 .+ 0.3 .* U[gidx, 4]) .*
         (0.25 .* z[:, 1] .+ sqrt(1 - 0.0625) .* z[:, 2])
    id = gidx
    return (; data = (; y1, y2, x, id), K, n)
end

function _fit_q4(form, data; tree = nothing, K = nothing)
    kw = (; data, q4_vcov = false, q4_iterations = 250, q4_n_newton = 30)
    tree !== nothing && (kw = merge(kw, (; tree)))
    K !== nothing && (kw = merge(kw, (; K)))
    return drm(form, Gaussian(); kw...)
end

function _assert_native_storage_counts(fit, storage::Int)
    ll = loglik(fit)
    n = nobs(fit)
    @test length(fit.theta) == storage
    @test dof(fit) == storage
    @test dof(fit; rule = :native) == storage
    @test dof_residual(fit) == n - storage
    @test dof_residual(fit; rule = :native) == n - storage
    @test loglikelihood(fit) ≈ ll
    @test loglik(fit; rule = :native) ≈ ll
    @test loglikelihood(fit; rule = :native) ≈ ll
    @test aic(fit) ≈ -2 * ll + 2 * storage
    @test aic(fit; rule = :native) ≈ aic(fit)
    @test bic(fit) ≈ -2 * ll + storage * log(n)
    @test bic(fit; rule = :native) ≈ bic(fit)
    k = storage
    @test aicc(fit) ≈ aic(fit) + 2 * k * (k + 1) / (n - k - 1)
    @test aicc(fit; rule = :native) ≈ aicc(fit)
end

function _assert_drmtmb_free_counts(fit, free::Int, storage::Int)
    ll = loglikelihood(fit; rule = :drmtmb)
    n = nobs(fit)
    @test ll ≈ loglik(fit)
    @test loglik(fit; rule = :drmtmb) ≈ loglik(fit)
    @test dof(fit; rule = :drmtmb) == free
    @test dof_residual(fit; rule = :drmtmb) == n - free
    @test aic(fit; rule = :drmtmb) ≈ -2 * ll + 2 * free
    @test bic(fit; rule = :drmtmb) ≈ -2 * ll + free * log(n)
    k = free
    @test aicc(fit; rule = :drmtmb) ≈ aic(fit; rule = :drmtmb) + 2 * k * (k + 1) / (n - k - 1)
    if free != storage
        @test aic(fit; rule = :drmtmb) != aic(fit)
        @test bic(fit; rule = :drmtmb) != bic(fit)
        @test aicc(fit; rule = :drmtmb) != aicc(fit)
    else
        @test aic(fit; rule = :drmtmb) ≈ aic(fit)
        @test bic(fit; rule = :drmtmb) ≈ bic(fit)
        @test aicc(fit; rule = :drmtmb) ≈ aicc(fit)
    end
end

@testset "native AIC/BIC stay on storage width for a univariate fit (#2041)" begin
    Random.seed!(2041)
    n = 80
    x = randn(n)
    y = 0.5 .+ 0.4 .* x .+ 0.3 .* randn(n)
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = (; y, x))
    _assert_native_storage_counts(fit, 3)
    @test dof(fit; rule = :drmtmb) == 3
    @test aic(fit; rule = :drmtmb) ≈ aic(fit)
    @test bic(fit; rule = :drmtmb) ≈ bic(fit)
    @test aicc(fit; rule = :drmtmb) ≈ aicc(fit)
    @test_throws ArgumentError dof(fit; rule = :other)
    @test_throws ArgumentError aic(fit; rule = :other)
end

@testset "split phylo q=4 drmTMB rule counts 13 free parameters (#2041)" begin
    fx = _q4_phylo_fixture()
    @test fx.n == 216
    fit = _fit_q4(_Q4_SPLIT_PHYLO, fx.data; tree = fx.phy)
    pins = DRModels._q4_block_lc_zero([:loc, :loc, :sc, :sc])
    @test pins == [3, 4, 6, 7]
    phylocov = fit.theta[last(only(filter(p -> first(p) === :phylocov, fit.blocks)))]
    @test all(abs.(phylocov[pins]) .< 1e-12)
    _assert_native_storage_counts(fit, 17)
    _assert_drmtmb_free_counts(fit, 13, 17)
end

@testset "full phylo q=4 drmTMB rule keeps 17 free parameters (#2041)" begin
    fx = _q4_phylo_fixture()
    fit = _fit_q4(_Q4_FULL_PHYLO, fx.data; tree = fx.phy)
    @test DRModels._q4_block_lc_zero([nothing, nothing, nothing, nothing]) == Int[]
    _assert_native_storage_counts(fit, 17)
    _assert_drmtmb_free_counts(fit, 17, 17)
end

@testset "split relmat q=4 drmTMB rule counts 13 free parameters (#2041)" begin
    fx = _q4_relmat_fixture()
    @test fx.n == 216
    fit = _fit_q4(_Q4_SPLIT_RELMAT, fx.data; K = fx.K)
    _assert_native_storage_counts(fit, 17)
    _assert_drmtmb_free_counts(fit, 13, 17)
end

@testset "full relmat q=4 drmTMB rule keeps 17 free parameters (#2041)" begin
    fx = _q4_relmat_fixture()
    fit = _fit_q4(_Q4_FULL_RELMAT, fx.data; K = fx.K)
    _assert_native_storage_counts(fit, 17)
    _assert_drmtmb_free_counts(fit, 17, 17)
end
