# W7D-W16-F1: rescaling an orthogonal predictor must not make the intercept look aliased.
# The rank used to compare raw pivoted-QR diagonals to 1e-10 * the largest pivot, so a
# predictor of norm 2e12 next to an intercept of norm 2 dropped the intercept (R's
# qr(X, tol = 1e-8)$rank is 2 here). The rank is now taken on the column-normalised design.
using DRModels, Test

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
