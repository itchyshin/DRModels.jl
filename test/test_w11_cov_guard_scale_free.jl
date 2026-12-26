using Test, DRModels, LinearAlgebra

# W10D-04-F3 / W10D-04-F5: _require_symmetric_finite_covariance must not let a
# norm overflow switch off the symmetry check, and must check the Float64 matrix
# it returns for finiteness.
@testset "W10D-04-F3: symmetry check survives entries near floatmax" begin
    @test_throws ArgumentError DRModels._require_symmetric_finite_covariance([1.5e308 1e307; 0.0 1.5e308], "K")
    # a symmetric large matrix is still accepted, unchanged
    C = [1.5e308 1e307; 1e307 1.5e308]
    @test DRModels._require_symmetric_finite_covariance(C, "K") == C
end

@testset "W10D-04-F5: entries outside the Float64 range are refused" begin
    err = try
        DRModels._require_symmetric_finite_covariance(Diagonal([big"1e400", big"2e400"]), "K"); nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("Float64 range", sprint(showerror, err))
end

@testset "ordinary covariances keep their verdicts" begin
    C = [2.0 0.5; 0.5 1.0]
    @test DRModels._require_symmetric_finite_covariance(C, "K") == C
    @test_throws ArgumentError DRModels._require_symmetric_finite_covariance([2.0 0.5; 0.4 1.0], "K")
    @test DRModels._require_symmetric_finite_covariance(zeros(2, 2), "K") == zeros(2, 2)
    @test DRModels._require_symmetric_finite_covariance([1e-300 1e-301; 1e-301 1e-300], "K") == [1e-300 1e-301; 1e-301 1e-300]
    # just outside the sqrt(eps) relative tolerance stays refused (exact scaling)
    b = 1 + 2.0^-28; x = b - 2.0^-52; d = 189812531 * 2.0^-53
    M = [b x; x-d b]
    @test isapprox(M, M'; rtol = sqrt(eps(Float64))) ==
          (try DRModels._require_symmetric_finite_covariance(M, "K"); true catch; false end)
end
