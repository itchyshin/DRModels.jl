module TestVcovInputValidationGuardsW12A

using Test, DRModels, Random
using LinearAlgebra
using SparseArrays

const D = DRModels

function error_message(f, T)
    try
        f()
    catch err
        err isa T || rethrow()
        return sprint(showerror, err)
    end
    return ""
end

@testset "Hessian and Gram shape guards" begin
    row = reshape([2.0, 3.0, 4.0], 1, 3)
    col = Matrix(row')
    rect = ones(2, 3)
    @test_throws DimensionMismatch D._vcov_from_hessian(row)
    @test_throws DimensionMismatch D._vcov_from_hessian(col)
    @test_throws DimensionMismatch D._vcov_from_hessian(rect)
    @test_throws DimensionMismatch D._vcov_from_hessian(zeros(0, 2))
    @test_throws DimensionMismatch D._vcov_from_hessian(zeros(2, 0))
    @test_throws DimensionMismatch D._vcov_from_gram(row)
    @test_throws DimensionMismatch D._vcov_from_gram(col)
    @test_throws DimensionMismatch D._vcov_from_gram(rect)
    @test_throws DimensionMismatch D._vcov_from_gram(zeros(0, 1))
    @test_throws DimensionMismatch D._vcov_from_hessian_checked(row, true)
    @test_throws DimensionMismatch D._vcov_from_hessian_checked(fill(NaN, 1, 2), true)
    @test_throws DimensionMismatch D._vcov_from_hessian_checked(fill(Inf, 2, 1), false)
    @test_throws DimensionMismatch D._vcov_from_fd_hessian(row)
    @test_throws DimensionMismatch D._vcov_from_fd_hessian(fill(NaN, 2, 3))
    msg = error_message(() -> D._vcov_from_hessian(row; context = "mean block"), DimensionMismatch)
    @test occursin("Hessian", msg)
    @test occursin("mean block", msg)
    @test occursin("1×3", msg)
    msg = error_message(() -> D._vcov_from_gram(col; context = "GLS"), DimensionMismatch)
    @test occursin("Gram", msg)
    @test occursin("GLS", msg)
    @test occursin("square", msg)
end

@testset "Valid covariance calculations and failure conventions" begin
    rng = Random.Xoshiro(1201)
    X = randn(rng, 12, 3)
    H = X' * X + I
    expected = inv(H)
    @test D._vcov_from_hessian(H) ≈ expected
    @test D._vcov_from_gram(H) ≈ expected
    @test D._vcov_from_fd_hessian(H) ≈ expected
    @test D._vcov_from_hessian(@view H[:, :]) ≈ expected
    @test D._vcov_from_gram(sparse(H)) ≈ expected
    @test D._vcov_from_fd_hessian(@view H[:, :]) ≈ expected
    @test D._vcov_from_hessian([4 0; 0 2]) ≈ [0.25 0.0; 0.0 0.5]
    @test_throws DimensionMismatch D._vcov_from_hessian(@view H[1:1, :])
    @test_throws DimensionMismatch D._vcov_from_gram(spzeros(3, 1))
    V, ok = D._vcov_from_hessian_checked(H, true)
    @test ok
    @test V ≈ expected
    @test issymmetric(V)
    @test D._vcov_from_hessian(fill(4.0, 1, 1)) ≈ fill(0.25, 1, 1)
    @test D._vcov_from_gram(fill(4.0, 1, 1)) ≈ fill(0.25, 1, 1)
    @test size(D._vcov_from_hessian(zeros(0, 0))) == (0, 0)
    @test size(D._vcov_from_gram(zeros(0, 0))) == (0, 0)
    @test size(D._vcov_from_fd_hessian(zeros(0, 0))) == (0, 0)
    empty_vcov, empty_ok = D._vcov_from_hessian_checked(zeros(0, 0), true)
    @test empty_ok
    @test size(empty_vcov) == (0, 0)
    @test_throws ArgumentError D._vcov_from_hessian([1.0 NaN; 0.0 1.0])
    @test_throws ArgumentError D._vcov_from_gram([1.0 0.0; Inf 1.0])
    @test_throws ArgumentError D._vcov_from_hessian_checked(fill(NaN, 2, 2), false)
    bad, finite = @test_logs (:warn,) D._vcov_from_hessian_checked(fill(Inf, 2, 2), true)
    @test !finite
    @test size(bad) == (2, 2)
    @test all(isnan, bad)
    @test all(isnan, D._vcov_from_fd_hessian([1.0 Inf; Inf 1.0]))
end

@testset "Joint covariance must match both Jacobian dimensions" begin
    B = [2.0 0.25; 0.25 3.0]
    J = [1.0 2.0; -1.0 0.5]
    T = [4.0 0.0; 0.0 2.0]
    singleton = fill(1.0, 1, 1)
    @test_throws DimensionMismatch D._joint_vcov(singleton, J, T)
    @test_throws DimensionMismatch D._joint_vcov(ones(3, 3), J, T)
    @test_throws DimensionMismatch D._joint_vcov(B, J, ones(3, 3))
    @test_throws DimensionMismatch D._joint_vcov(ones(1, 2), J, T)
    @test_throws DimensionMismatch D._joint_vcov(ones(2, 1), J, T)
    @test_throws DimensionMismatch D._joint_vcov(B, J, singleton)
    @test_throws DimensionMismatch D._joint_vcov(B, J, ones(2, 3))
    @test_throws DimensionMismatch D._joint_vcov(B, J, ones(3, 2))
    @test_throws DimensionMismatch D._joint_vcov(B, J, fill(NaN, 3, 3))
    @test_throws DimensionMismatch D._joint_vcov(B, zeros(2, 0), T)
    @test occursin("Vβ", error_message(() -> D._joint_vcov(singleton, J, T), DimensionMismatch))
    @test occursin("Vθ", error_message(() -> D._joint_vcov(B, J, singleton), DimensionMismatch))
    V = D._joint_vcov(B, J, T)
    @test size(V) == (4, 4)
    @test V[1:2, 1:2] ≈ B + J * T * J'
    @test V[1:2, 3:4] ≈ J * T
    @test V[3:4, 1:2] ≈ T * J'
    @test V[3:4, 3:4] == T
    @test issymmetric(V)
    flagged = D._joint_vcov(B, J, [4.0 NaN; NaN NaN])
    @test flagged[1:2, 1:2] ≈ B + 4.0 * J[:, 1] * J[:, 1]'
    @test flagged[1:2, 3] ≈ 4.0 * J[:, 1]
    @test all(isnan, flagged[4, :])
    @test all(isnan, flagged[:, 4])
    # A Jacobian need not be square. Exercise both orientations so swapping
    # its row and column dimensions cannot pass unnoticed.
    for (Br, Jr, Tr) in ((B, @view(J[:, 1:1]), @view(T[1:1, 1:1])),
                         (@view(B[1:1, 1:1]), @view(J[1:1, :]), T))
        expected = [Br + Jr * Tr * Jr'  Jr * Tr; Tr * Jr'  Tr]
        @test D._joint_vcov(Br, Jr, Tr) ≈ expected
    end
    @test D._joint_vcov(B, zeros(2, 0), zeros(0, 0)) == B
    @test D._joint_vcov(zeros(0, 0), zeros(0, 2), T) == T
    @test size(D._joint_vcov(zeros(0, 0), zeros(0, 0), zeros(0, 0))) == (0, 0)
end

@testset "Delta-method width checks precede flagged-coordinate filtering" begin
    X = [1.0 0.0; 2.0 1.0; 0.0 0.0]
    V = [3.0 0.5; 0.5 2.0]
    F = [3.0 NaN; NaN NaN]
    @test D._delta_variances(X, V) ≈ [3.0, 16.0, 0.0]
    @test D._delta_variances(sparse(X), V) ≈ [3.0, 16.0, 0.0]
    @test D._delta_variances(@view(X[:, :]), @view(V[:, :])) ≈ [3.0, 16.0, 0.0]
    @test D._delta_variances([1 0; 2 1; 0 0], V) ≈ [3.0, 16.0, 0.0]
    @test_throws DimensionMismatch D._delta_variances(spzeros(3, 0), V)
    @test_throws DimensionMismatch D._delta_variances(X, spzeros(2, 1))
    out = D._delta_variances(X, F)
    @test out[1] == 3.0
    @test isnan(out[2])
    @test out[3] == 0.0
    @test_throws DimensionMismatch D._delta_variances(ones(3, 3), F)
    @test_throws DimensionMismatch D._delta_variances(ones(3, 1), F)
    @test_throws DimensionMismatch D._delta_variances(ones(3, 3), V)
    @test_throws DimensionMismatch D._delta_variances(X, ones(2, 1))
    @test_throws DimensionMismatch D._delta_variances(X, ones(1, 2))
    @test_throws DimensionMismatch D._delta_variances(X, fill(NaN, 2, 3))
    @test_throws DimensionMismatch D._delta_variances(zeros(0, 3), F)
    @test isempty(D._delta_variances(zeros(0, 2), V))
    @test D._delta_variances(zeros(3, 0), zeros(0, 0)) == zeros(3)
end

@testset "User covariance validation before conversion and symmetry checks" begin
    check(C) = D._require_symmetric_finite_covariance(C, "animal A")
    @test_throws ArgumentError check(ones(1, 3))
    @test_throws ArgumentError check(ones(3, 1))
    @test_throws ArgumentError check(zeros(0, 2))
    @test_throws ArgumentError check(Any[1 missing; missing 1])
    @test_throws ArgumentError check(Any[1 "bad"; "bad" 1])
    @test_throws ArgumentError check(Any[1 nothing; nothing 1])
    @test_throws ArgumentError check(ComplexF64[1 im; -im 1])
    @test_throws ArgumentError check([1.0 Inf; Inf 1.0])
    @test_throws ArgumentError check([1.0 0.0; NaN 1.0])
    @test_throws ArgumentError check([1.0 0.3; 0.1 1.0])
    @test_throws ArgumentError check(fill(big"1e400", 1, 1))
    msg = error_message(() -> check(ones(2, 3)), ArgumentError)
    @test occursin("animal A", msg)
    @test occursin("square", msg)
    @test occursin("2×3", msg)
    msg = error_message(() -> check(Any[1 0; missing 1]), ArgumentError)
    @test occursin("row 2", msg)
    @test occursin("column 1", msg)
    @test occursin("missing", msg)
    @test check([2 1; 1 3]) == [2.0 1.0; 1.0 3.0]
    C = [2 1; 1 3]
    @test check(@view C[:, :]) == Float64.(C)
    @test check(sparse(C)) == Float64.(C)
    @test_throws ArgumentError check(@view C[1:1, :])
    @test_throws ArgumentError check(spzeros(1, 2))
    @test check(Any[2 0.5; 0.5 1]) isa Matrix{Float64}
    @test size(check(zeros(0, 0))) == (0, 0)
    huge = floatmax(Float64)
    @test check([huge 0.0; 0.0 huge]) == [huge 0.0; 0.0 huge]
    @test_throws ArgumentError check([huge huge; 0.0 huge])
end

@testset "meta_V accepts zero but requires representable real variances" begin
    check(v) = D._require_meta_V_variances(v, :sampling_var)
    @test check(Float64[]) === nothing
    @test check([0.0, -0.0, 0.25]) === nothing
    @test check([0, 1, 2]) === nothing
    @test check(0:2) === nothing
    vv = [0, 1, 2, -1]
    @test check(@view vv[1:3]) === nothing
    @test check(@view vv[1:0]) === nothing
    @test_throws ArgumentError check(@view vv[2:4])
    @test check(sparsevec([2], [0.25], 3)) === nothing
    @test check([0 // 1, 1 // 3]) === nothing
    @test check([nextfloat(0.0), floatmax(Float64)]) === nothing
    @test check(Any[0, 0.5, big"1e100"]) === nothing
    @test_throws ArgumentError check([0.0, -1.0])
    @test_throws ArgumentError check([-nextfloat(0.0)])
    @test_throws ArgumentError check([NaN])
    @test_throws ArgumentError check([Inf])
    @test_throws ArgumentError check([-Inf])
    @test_throws ArgumentError check([1.0, missing])
    @test_throws ArgumentError check(Any[0.5, nothing])
    @test_throws ArgumentError check(Any[1.0, "0.25"])
    @test_throws ArgumentError check([1.0 + 2.0im])
    @test_throws ArgumentError check([big"1e400"])
    @test_throws ArgumentError check([big(10)^400])
    msg = error_message(() -> check(Any[0.0, missing]), ArgumentError)
    @test occursin("meta_V(sampling_var)", msg)
    @test occursin("row 2", msg)
    @test occursin("missing", msg)
    msg = error_message(() -> check(Any[0.0, big"1e400"]), ArgumentError)
    @test occursin("Float64", msg)
    @test occursin("row 2", msg)
end

end # module TestVcovInputValidationGuardsW12A
