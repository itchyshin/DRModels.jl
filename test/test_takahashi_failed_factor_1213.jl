using DRModels
using Test, SparseArrays, LinearAlgebra

# A Cholesky factor that failed (`check = false`, matrix not positive definite)
# used to go through the Takahashi recursion and come back as Inf/-Inf entries,
# e.g. [Inf -Inf; -Inf Inf] for [1 2; 2 1], whose true inverse is finite.
@testset "takahashi_selinv / takahashi_diag refuse a failed factor" begin
    for A in (sparse([1.0 2.0; 2.0 1.0]), spzeros(2, 2), sparse([-1.0 0.0; 0.0 2.0]))
        ch = cholesky(A; check = false)
        @test !issuccess(ch)
        for f in (DRModels.takahashi_selinv, DRModels.takahashi_diag)
            err = try
                f(ch)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test err !== nothing && occursin("successful Cholesky factor", sprint(showerror, err))
        end
    end
    Q = sparse([4.0 1.0 0.5; 1.0 3.0 1.0; 0.5 1.0 2.0])   # dense pattern, so every entry is computed
    ch = cholesky(Q)
    @test Matrix(DRModels.takahashi_selinv(ch)) ≈ inv(Matrix(Q))
    @test DRModels.takahashi_diag(ch) ≈ diag(inv(Matrix(Q)))
end
