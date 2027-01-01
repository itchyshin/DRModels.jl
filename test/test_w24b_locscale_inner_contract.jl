module TestW24BLocscaleInnerContract

using Test, DRModels, LinearAlgebra, SparseArrays, Random
import ForwardDiff

@testset "Location-scale log-Cholesky inputs" begin
    rng = Random.Xoshiro(20261226)
    roundtrip(v) = DRModels._ls_Λ_to_lc(DRModels._ls_lc_to_Λ(v))
    for _ in 1:5
        v = 0.3 .* randn(rng, 3)
        @test roundtrip(v) ≈ v
        @test ForwardDiff.jacobian(roundtrip, v) ≈ Matrix{Float64}(I, 3, 3)
    end
    Λ = [2.0 -0.4; -0.4 1.0]
    @test DRModels._ls_lc_to_Λ(DRModels._ls_Λ_to_lc(Λ)) ≈ Λ

    for v in (zeros(2), zeros(4))
        @test_throws ArgumentError DRModels._ls_lc_to_Λ(v)
    end
    for M in (ones(2, 3), ones(3, 2), ones(2, 2), [1.0 2.0; 2.0 1.0],
              [1.0 0.0; 0.5 1.0], [NaN 0.0; 0.0 1.0], [Inf 0.0; 0.0 1.0])
        @test_throws ArgumentError DRModels._ls_Λ_to_lc(M)
    end
end

@testset "Location-scale inner mode inputs" begin
    kind = Val(:nb2)
    y = [1.0, 2.0, 0.0, 1.0, 1.0, 2.0]
    n = length(y)
    η0, ψ0 = zeros(n), zeros(n)
    G = 2
    gidx = repeat(1:G, inner = 3)
    P = spdiagm(0 => fill(10.0, 2G))
    args = (kind, y, η0, ψ0, gidx, G, P)
    solve = DRModels._ls_inner_mode
    a, ch, ok = solve(args...)
    @test ok
    @test issuccess(ch)
    @test length(a) == 2G
    @test all(isfinite, a)
    @test norm(DRModels._ls_joint_grad(kind, y, η0, ψ0, gidx, a, P)) < 1e-6

    Zη = hcat(ones(n), zeros(n))
    Zψ = hcat(zeros(n), ones(n))
    warm, _, converged = solve(args..., Zη, Zψ; a0 = copy(a), maxiter = 1)
    @test converged
    @test warm ≈ a
    @test_throws ArgumentError solve(args..., Zη[2:end, :])
    @test_throws ArgumentError solve(args..., Zη, Zψ[2:end, :])

    @test_throws ArgumentError solve(kind, y, η0, ψ0, gidx, 0, P)
    @test_throws ArgumentError solve(kind, y[2:end], η0, ψ0, gidx, G, P)
    @test_throws ArgumentError solve(kind, y, η0[2:end], ψ0, gidx, G, P)
    @test_throws ArgumentError solve(kind, y, η0, ψ0[2:end], gidx, G, P)
    @test_throws ArgumentError solve(kind, y, η0, ψ0, gidx[2:end], G, P)
    for bad in (0, G + 1)
        @test_throws ArgumentError solve(kind, y, η0, ψ0, [gidx[1:end-1]; bad], G, P)
    end
    for Q in (P[2:end, :], P[:, 2:end])
        @test_throws ArgumentError solve(kind, y, η0, ψ0, gidx, G, Q)
    end
    # The joint REML route scales `tol` with the size of `P`, so a failed optimiser
    # trial (non-finite `P`) arrives here with a non-finite `tol`. It must stay a
    # failed evaluation, not become an error.
    for tol in (NaN, Inf)
        @test !solve(args...; tol = tol)[3]
    end
    Pbad = spdiagm(0 => [Inf; fill(10.0, 2G - 1)])
    value = DRModels._glsp_joint_reml_nll(kind, y, ones(n, 1), ones(n, 1), gidx, G, Pbad,
        DRModels._ls_canonical_Zeta(n), DRModels._ls_canonical_Zpsi(n),
        zeros(2), zeros(2G); noise_floor = true)
    @test value[1] == Inf && !value[end]
    @test_throws ArgumentError solve(args...; maxiter = -1)
    for start in (zeros(2G - 1), zeros(2G + 1))
        @test_throws ArgumentError solve(args...; a0 = start)
    end
end

end
