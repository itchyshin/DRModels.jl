# W7D-W16-F1: rescaling an orthogonal predictor must not make the intercept look aliased.
# The rank used to compare raw pivoted-QR diagonals to 1e-10 * the largest pivot, so a
# predictor of norm 2e12 next to an intercept of norm 2 dropped the intercept (R's
# qr(X, tol = 1e-8)$rank is 2 here). The rank is now taken on the column-normalised design.
using DRModels, Test, LinearAlgebra, Random

@testset "design rank is unit-free (W7D-W16-F1)" begin
    names = ["(Intercept)", "x"]
    X = hcat(ones(4), 1e12 .* [-1.0, 1, -1, 1])
    @test DRModels._design_rank(X, names) === nothing
    @test DRModels._design_rank(hcat(ones(4), 1e-12 .* [-1.0, 1, -1, 1]), names) === nothing

    # Exact aliases are still found, at any scale, and the later column is named.
    x = [0.1, 0.4, 0.2, 0.9, 0.5]
    for s in (1.0, 1e12, 1e-12)
        A = hcat(ones(5), s .* x, s .* (2 .* x .+ 1))
        r = DRModels._design_rank(A, ["(Intercept)", "x", "z"])
        @test r !== nothing
        @test r.rank == 2
        @test r.aliased == ["z"]
    end
    # A zero column is aliased.
    r0 = DRModels._design_rank(hcat(ones(5), x, zeros(5)), ["(Intercept)", "x", "z"])
    @test r0 !== nothing && r0.aliased == ["z"]
end

@testset "design rank: extreme but finite column scales (W7D-W16-F1 review)" begin
    names = ["(Intercept)", "x"]
    @test DRModels._design_rank(hcat(ones(4), 1e308 .* [-1.0, 1, -1, 1]), names) === nothing
    r = DRModels._design_rank(hcat(ones(5), fill(nextfloat(0.0), 5)), ["(Intercept)", "z"])
    @test r !== nothing && r.aliased == ["z"]
end

# Fit level: once the design is not called aliased, the standard errors must be the right numbers.
@testset "rescaled predictor keeps the standard errors (W7D-W16-F1)" begin
    rng = Xoshiro(1754)
    n = 300
    x = randn(rng, n)
    yg = 0.4 .+ 0.7 .* x .+ randn(rng, n)
    yb = Float64.(rand(rng, n) .< 1 ./ (1 .+ exp.(-(0.3 .+ 0.6 .* x))))
    yp = Float64.([count(<=(exp(0.5 + 0.3 * xi)), cumsum(randexp(rng, 60))) for xi in x])
    se(f, fam, y, s) = sqrt.(diag(vcov(drm(f, fam; data = (; y, x = s .* x)))))
    g = bf(@formula(y ~ x), @formula(sigma ~ 1))
    ref = se(g, Gaussian(), yg, 1.0)
    for s in (1e6, 1e12, 1e-12)
        v = se(g, Gaussian(), yg, s)
        @test v[1] ≈ ref[1] rtol = 1e-4
        @test v[2] * s ≈ ref[2] rtol = 1e-4
    end
    # Binomial is compared at 1e6 only: on these data its optimiser leaves the slope at 0 at
    # 1e12 and reports not converged, a separate start-value limitation.
    for (fam, y, s) in ((Binomial(), yb, 1e6), (Poisson(), yp, 1e12))
        f = bf(@formula(y ~ x))
        r = se(f, fam, y, 1.0)
        v = se(f, fam, y, s)
        @test v[1] ≈ r[1] rtol = 1e-4
        @test v[2] * s ≈ r[2] rtol = 1e-4
    end
end
