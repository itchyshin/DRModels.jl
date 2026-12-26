# W16X-1: the remaining (H + H') / 2 symmetrisation sites use the halve-first helper
# _sym_mid (#1778), so finite entries above floatmax / 2 no longer overflow.
using DRModels, Test, LinearAlgebra

@testset "W16X-1 symmetrisation sites do not overflow on finite large entries" begin
    big = 1.5e308
    H = [big 0.0; 0.0 big]
    V = DRModels._vcov_from_hessian(H; context = "w16x1")
    @test all(isfinite, V)
    @test V[1, 1] ≈ 1 / big rtol = 1e-12
    Vg = DRModels._vcov_from_gram(H; context = "w16x1")
    @test all(isfinite, Vg)
    @test Vg[1, 1] ≈ 1 / big rtol = 1e-12
    @test DRModels._unitfree_converged([big 0.0; 0.0 big], [0.0, 0.0])

    # tiny entries are not erased: the sum-first midpoint is kept when the sum is finite
    tiny = nextfloat(0.0)
    @test DRModels._sym_mid(tiny, tiny) == tiny
    @test DRModels._sym_mid(nextfloat(floatmin(Float64)), nextfloat(floatmin(Float64))) == nextfloat(floatmin(Float64))

    A = [2.0 0.3 -0.1; 0.5 1.5 0.2; 0.0 -0.4 3.0]
    @test DRModels._sym_mid.(A, A') == (A + A') / 2
    S = A' * A + I
    @test DRModels._vcov_from_hessian(S; context = "w16x1") ≈ inv(Symmetric((S + S') / 2))
end
