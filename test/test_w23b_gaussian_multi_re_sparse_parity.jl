module TestW23BGaussianMultiRESparseParity

using Test, LinearAlgebra, SparseArrays
import DRModels as D

@testset "Wave 23B sparse Gaussian random effects" begin
    a = ([1., 0., -1.], [1, 2, 1], 2, "a")
    b = (ones(3), [1, 1, 1], 1, "b")
    des = D._multi_re_design([a, b], 3)
    Z = des.Z
    @test Matrix(Z) == [1 0 1; 0 0 1; -1 0 1]
    @test des.Mpat[2, 3] == 1  # zero weight still needs a structural entry
    for n in (0, -1)
        @test_throws ArgumentError D._multi_re_design([a], n)
    end
    @test_throws ArgumentError D._multi_re_design([], 3)
    @test_throws ArgumentError D._multi_re_design([(ones(3),)], 3)
    for k in (2, 4)
        @test_throws DimensionMismatch D._multi_re_design([(ones(k), a[2], 2, "a")], 3)
        @test_throws DimensionMismatch D._multi_re_design([(a[1], ones(Int, k), 2, "a")], 3)
    end
    for bad in ((a[1], a[2], 0, "a"), (a[1], [1, 3, 1], 2, "a"),
                (a[1], [0, 1, 1], 2, "a"), ([1., Inf, 0.], a[2], 2, "a"))
        @test_throws ArgumentError D._multi_re_design([bad, b], 3)
    end

    d = [0.5, 1., 2.]
    r = [1., -2., 3.]
    M = I + Matrix(Z)' * Diagonal(d .^ 2) * Matrix(Z)
    B = inv(M)
    for chol in (true, false)
        fac = D._multi_re_factor(Z, d, r; allow_chol=chol)
        @test fac.bhat ≈ B * Z' * (d .^ 2 .* r)
        @test fac.logdetM ≈ logdet(M)
        S = D._multi_re_selinv(fac, des.Mpat)
        @test D._selinv_diag(S, 3) ≈ diag(B)
        @test D._selinv_get(S, 1, 3) ≈ B[1, 3]
        @test D._selinv_get(S, 3, 1) ≈ B[3, 1]
        scaled = Matrix(Z) * Diagonal([2., 2., 0.5])
        @test D._multi_re_leverage(S, des, [2., 0.5]) ≈ diag(scaled * B * scaled')
        @test_throws DimensionMismatch D._multi_re_leverage(S, des, [1.])
        @test_throws DimensionMismatch D._selinv_diag(S, 2)
        @test_throws DimensionMismatch D._multi_re_selinv(fac, spzeros(4, 4))
        for x in (0., -1., Inf, NaN)
            @test_throws ArgumentError D._multi_re_leverage(S, des, [1., x])
        end
    end
    for f in (D._multi_re_sparse_qr, D._multi_re_factor)
        @test_throws ArgumentError f(spzeros(0, 1), Float64[], Float64[])
        @test_throws ArgumentError f(spzeros(3, 0), d, r)
        @test_throws DimensionMismatch f(Z, [1.], r)
        @test_throws DimensionMismatch f(Z, d, [1.])
        @test_throws ArgumentError f(Z, d, [1., NaN, 2.])
        badZ = copy(Z)
        nonzeros(badZ)[1] = Inf
        @test_throws ArgumentError f(badZ, d, r)
        for x in (0., -1., Inf, NaN)
            @test_throws ArgumentError f(Z, [1., x, 1.], r)
        end
    end
    @test_throws ArgumentError D._multi_re_sparse_qr(Z, fill(floatmax(Float64), 3), r)

    @testset "cache owns its key" begin
        cache = Ref{Any}(nothing)
        θ = [0.]
        z, w, y = copy(Z), copy(d), copy(r)
        cached() = D._multi_re_cached_factor!(cache, θ, z, w, y)
        firstfac = cached()
        @test cached() === firstfac
        @test D._multi_re_cached_factor!(cache, copy(θ), copy(z), copy(w), copy(y)) === firstfac
        @test_throws DimensionMismatch D._multi_re_cached_factor!(cache, θ, vcat(z, spzeros(1, 3)), w, y)
        for v in (y, w, nonzeros(z), θ)
            old = cached()
            v[1] += 1
            @test cached() !== old
            @test cached().bhat ≈ D._multi_re_factor(z, w, y).bhat
        end
        w[1] = 0
        @test_throws ArgumentError cached()
        @test_throws ArgumentError D._multi_re_cached_factor!(cache, [Inf], Z, d, r)
    end

    @testset "sparse prefix and dense tail" begin
        L = spdiagm(0 => [-2., 1., 4.])
        factor(p) = D._MultiREFactor(L, p, zeros(3), 0., :qr)
        S = D._multi_re_selinv(factor([3, 1, 2]), spzeros(3, 3))
        @test D._selinv_diag(S, 3) == [1., 1/16, 1/4]
        @test_throws DimensionMismatch D._multi_re_leverage(S, D._multi_re_design([a], 3), [1.])
        for i in (0, 4)
            @test_throws BoundsError D._selinv_get(S, i, 1)
            @test_throws BoundsError D._selinv_getp(S, 3, i)
            @test_throws BoundsError D._selinv_getp(S, i, 1)
        end
        @test_throws ErrorException D._selinv_getp(S, 2, 1)
        edge = sparse([1, 2], [2, 1], ones(2), 3, 3)
        T = D._multi_re_selinv(factor([1, 2, 3]), edge)
        @test D._selinv_getp(T, 1, 2) == D._selinv_getp(T, 2, 1) == 0.0
        @test_throws ArgumentError D._multi_re_selinv(factor([0, 2, 3]), L)
        @test_throws ArgumentError D._multi_re_selinv(factor([1, 1, 3]), L)
        @test_throws DimensionMismatch D._multi_re_selinv(factor([1, 2]), L)
        @test_throws DimensionMismatch D._closed_lower_factor(L, spzeros(2, 2))
        @test_throws DimensionMismatch D._closed_lower_factor(spzeros(3, 2), spzeros(2, 2))
        @test_throws ArgumentError D._closed_lower_factor(spzeros(0, 0), spzeros(0, 0))
        @test_throws ErrorException D._closed_lower_factor(spzeros(3, 3), L)
        for x in (0., Inf, NaN)
            bad = copy(L)
            nonzeros(bad)[1] = x
            @test_throws ArgumentError D._closed_lower_factor(bad, L)
        end
    end

    @testset "central differences" begin
        H = D._multi_re_fd_hessian
        θ = [0.1, 10.]
        A = [2. 3.; 3. -1.]
        g!(out, x) = mul!(out, A, x)
        h = H(g!, θ)
        @test h ≈ A
        @test issymmetric(h)
        @test θ == [0.1, 10.]
        for x in (Float64[], [Inf], [NaN], [floatmax(Float64)])
            @test_throws ArgumentError H(g!, x)
        end
        for x in (Inf, NaN)
            @test_throws ArgumentError H((out, v) -> fill!(out, x), θ)
        end
        @test_throws ArgumentError H((out, v) -> (out[1] = v[1]), θ)
        @test_throws ArgumentError H((out, v) -> fill!(out, copysign(floatmax(Float64), v[1])), [0.])
    end
end

end
