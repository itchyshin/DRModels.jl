module TestW22bTakahashiSelinvGuard

using Test, LinearAlgebra, SparseArrays, Random
using DRModels: _selinv_zvals, _selinv_zvals_per_pair!, _selinv_invdiag,
                takahashi_selinv, takahashi_diag

# Unit edge weights and a unit ridge give SPD graph precision matrices.
function graph_precision(parents)
    n = length(parents) + 1
    edges = sparse(2:n, parents, ones(n - 1), n, n)
    adjacency = edges + edges'
    return spdiagm(0 => vec(sum(adjacency; dims = 2)) .+ 1.0) - adjacency
end

@testset "Takahashi selected entries in original order" begin
    rng = Random.Xoshiro(2202)
    A = sprand(rng, 32, 32, 0.12)
    for (shape, Q) in (("scalar", spdiagm(0 => [4.0])),
                       ("banded", graph_precision(collect(1:15))),
                       ("binary tree", graph_precision(collect(2:31) .÷ 2)),
                       ("arrow", graph_precision(ones(Int, 19))),
                       ("random", A' * A + I))
        @testset "$shape" begin
            ch = cholesky(Q)
            ref = inv(Matrix(Q))
            L = sparse(ch.L)
            p = ch.p
            Z = takahashi_selinv(ch)
            d = takahashi_diag(ch)
            @test issymmetric(Z)
            @test nnz(Z) == 2 * nnz(L) - size(Q, 1)
            @test diag(Z) == d
            @test d ≈ diag(ref) rtol = 1e-12

            default = _selinv_zvals(ch)[1]
            strict = _selinv_zvals(ch; strict_order = true)[1]
            pair = _selinv_zvals(ch; per_pair = true)[1]
            @test reinterpret(UInt64, strict) == reinterpret(UInt64, pair)
            for j in axes(L, 2), k in nzrange(L, j)
                r, c = p[rowvals(L)[k]], p[j]
                @test Z[r, c] == default[k]
                for values in (default, strict, pair)
                    @test values[k] ≈ ref[r, c] atol = 1e-14 rtol = 1e-12
                end
            end
        end
    end
end

@testset "Empty and unsuccessful Cholesky factors" begin
    ch = try
        cholesky(spzeros(0, 0))
    catch err
        # Some CHOLMOD versions reject order zero at construction.
        err isa Union{ArgumentError, SparseArrays.CHOLMOD.CHOLMODException} || rethrow()
        nothing
    end
    if isnothing(ch)
        @test_skip ch !== nothing
    else
        Z = takahashi_selinv(ch)
        @test Z isa SparseMatrixCSC{Float64,Int}
        @test size(Z) == (0, 0)
        @test nnz(Z) == 0
        @test takahashi_diag(ch) isa Vector{Float64}
        @test isempty(takahashi_diag(ch))
        for opts in ((;), (; strict_order = true), (; per_pair = true))
            @test _selinv_zvals(ch; opts...) == (Float64[], [1], Int[], Int[], 0)
        end
    end

    failed = cholesky(sparse([1.0 2.0; 2.0 1.0]); check = false)
    @test !issuccess(failed)
    for f in (takahashi_selinv, takahashi_diag, _selinv_zvals)
        @test_throws ArgumentError f(failed)
    end
end

@testset "Malformed Cholesky columns" begin
    # Exercise the shared guard without modifying CHOLMOD-owned memory.
    for (rows, vals) in ((Int[], Float64[]), ([2], [1.0]))
        @test_throws ArgumentError _selinv_invdiag(rows, vals, 1, length(vals), 1)
        @test_throws ArgumentError _selinv_zvals_per_pair!(
            similar(vals), [1, length(vals) + 1], rows, vals, 1)
    end
    for d in (0.0, -0.0, -1.0, Inf, -Inf, NaN)
        @test_throws ArgumentError _selinv_invdiag([1], [d], 1, 1, 1)
        @test_throws ArgumentError _selinv_zvals_per_pair!(zeros(1), [1, 2], [1], [d], 1)
    end
end

end
