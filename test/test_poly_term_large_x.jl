# W7D-W04-F1: poly(x, d) columns keep their centring correction for large x.
# R's stats::poly builds the training columns in centred coordinates (QR of the
# centred Vandermonde matrix). Julia used to add the mean back into alpha before
# forming the columns, so at x = 2^52 + (0, 1, 2, 4) the centre 2^52 + 1.75 rounded
# to 2^52 + 2 and the degree-one column lost its zero sum and unit norm.
# Reference values: R 4.5.3, as.vector(poly(2^52 + c(0, 1, 2, 4), 1)).
using DRModels, Test, LinearAlgebra

@testset "poly: centring survives large x (W7D-W04-F1)" begin
    x = 2.0^52 .+ [0.0, 1, 2, 4]
    pt = DRModels._poly_fit(x, :x, 1)
    col = vec(DRModels.modelcols(pt, (x = x,)))
    ref = [-0.59160798, -0.25354628, 0.08451543, 0.76063883]   # R
    @test maximum(abs.(col .- ref)) < 1e-7
    @test abs(sum(col)) < 1e-12
    @test sum(abs2, col) ≈ 1 atol = 1e-12
    # R's absolute alpha is still what the term stores.
    @test pt.alpha[1] == 2.0^52 + 2

    # Realistic magnitude: time stamps near 1.7e9 with a small spread, degree 2.
    x2 = 1.7e9 .+ [0.0, 0.001, 0.002, 0.004]
    Z = DRModels.modelcols(DRModels._poly_fit(x2, :x, 2), (x = x2,))
    @test maximum(abs.(sum(Z, dims = 1))) < 1e-12
    @test maximum(abs.(vec(sum(abs2, Z, dims = 1)) .- 1)) < 1e-12
    @test abs(dot(Z[:, 1], Z[:, 2])) < 1e-12

    # The four-argument (uncentred) constructor still works as before.
    t = DRModels.PolyTerm(:x1, 1, [2.0], [1.0, 3.0, 2.0])
    @test vec(DRModels.modelcols(t, (x1 = [1.0, 2.0, 3.0],))) ≈ [-1, 0, 1] ./ sqrt(2)

    # Ordinary-scale data are unchanged: predict on the training rows reproduces them.
    xs = [0.3, 1.1, 2.7, 3.2, 4.8, 5.5]
    p2 = DRModels._poly_fit(xs, :x, 2)
    Zs = DRModels.modelcols(p2, (x = xs,))
    @test Zs' * Zs ≈ I(2) atol = 1e-12
end
