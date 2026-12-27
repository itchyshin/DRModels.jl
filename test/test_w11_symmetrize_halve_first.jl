using Test, DRModels, LinearAlgebra

# W10D-03-F2 / W10D-04-F2: symmetrizing by (A + A') / 2 overflows for finite
# entries above floatmax / 2. _sym_mid halves first only when the sum overflows.
function _w11_fit(nll, θ)
    fit = DRModels.DrmFit(DRModels.Gaussian(), [:mu => 1:length(θ)],
        [:mu => ["b$i" for i in eachindex(θ)]], copy(θ), fill(NaN, length(θ), length(θ)),
        -nll(θ), 1, true, Dict{Symbol,Vector{Float64}}(), Dict{Symbol,Vector{Float64}}(),
        Dict{Symbol,Vector{Float64}}())
    return DRModels._withnll(fit, nll)
end

@testset "W10D-03-F2: hessian(fit) keeps a finite curvature above floatmax / 2" begin
    H = DRModels.hessian(_w11_fit(v -> 6e307 * abs2(v[1]), [0.0]))
    @test isfinite(H[1, 1])
    @test H[1, 1] ≈ 1.2e308
    # ordinary and subnormal Hessians are unchanged
    A = [2.0 0.3; 0.3 1.5]
    @test DRModels.hessian(_w11_fit(v -> 0.5 * dot(v, A * v), [0.1, -0.2])) == A
    @test DRModels._sym_mid(nextfloat(0.0), nextfloat(0.0)) == nextfloat(0.0)
    @test DRModels._sym_mid(1.2e308, 1.2e308) == 1.2e308
end

@testset "W10D-04-F2: Ainv -> A keeps a representable covariance finite" begin
    f = bf(@formula(y ~ 1 + animal(1 | g)))
    data = (y = [1.0, 2.0], g = ["a", "b"])
    A, ids = DRModels._ainv_as_labelled_A(f, data, nothing, Matrix(Diagonal([1e-308, 1e-308])), nothing)
    @test all(isfinite, A)
    @test diag(A) ≈ [1e308, 1e308]
    @test ids == ["a", "b"]
    # a valid precision near floatmax is not refused as asymmetric (norm overflow)
    Abig, _ = DRModels._ainv_as_labelled_A(f, data, nothing, Matrix(Diagonal([1.5e308, 1.5e308])), nothing)
    @test diag(Abig) ≈ [1 / 1.5e308, 1 / 1.5e308]
    # a materially asymmetric precision is still refused
    @test_throws ArgumentError DRModels._ainv_as_labelled_A(f, data, nothing, [2.0 0.5; 0.4 1.0], nothing)
    # an ordinary precision gives its exact symmetric inverse
    P = [2.0 -0.5; -0.5 1.0]
    A2, _ = DRModels._ainv_as_labelled_A(f, data, nothing, P, nothing)
    @test A2 ≈ inv(P)
    @test A2 == A2'
end
