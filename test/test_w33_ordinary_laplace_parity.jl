using Test
import DRModels

@testset "Ordinary NB2 Laplace at the Poisson limit" begin
    y = [0.0, 1.0, 3.0]
    kind, make_aux, _, _ = DRModels._ordinary_laplace_scale_setup(
        DRModels.NegBinomial2(), y, ones(length(y), 1))
    η = log(2.0)
    # At -200 the old r*(r+y) overflowed in the score. At -400 even r overflowed.
    for ψ in (-200.0, -400.0), i in eachindex(y)
        aux = make_aux(ψ)
        v, d1, d2, d3, nv, nd1, nd2 = DRModels._laplace_v123_nuisance(kind, aux, i, η)
        logfac = log(factorial(Int(y[i])))
        @test v ≈ 2 - y[i] * η + logfac atol = 1e-12
        @test DRModels._laplace_value(kind, aux, i, η) == v
        @test DRModels._laplace_d12(kind, aux, i, η) == (d1, d2)
        @test d1 ≈ 2 - y[i] atol = 1e-12
        @test d2 ≈ 2 atol = 1e-12
        @test d3 ≈ 2 atol = 1e-12
        @test all(x -> abs(x) < 1e-12, (nv, nd1, nd2))
    end

    # When σ² equals the additive floor, dr/dψ = -r. Set μ = r and y = 0
    # so the three scale derivatives remain distinguishable from zero.
    ψ = log(1e-300) / 2
    r = 0.5e300
    v, _, _, _, nv, nd1, nd2 = DRModels._laplace_v123_nuisance(
        kind, make_aux(ψ), 1, log(r))
    @test v / r ≈ log(2.0)
    @test nv / r ≈ 0.5 - log(2.0)
    @test nd1 / r ≈ -0.25
    @test nd2 / r ≈ -0.25
end
