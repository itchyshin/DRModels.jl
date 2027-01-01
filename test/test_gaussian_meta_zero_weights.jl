using DRModels, DelimitedFiles, Test

@testset "zero-weight Gaussian meta_V rows do not enter the likelihood" begin
    fixture = joinpath(@__DIR__, "fixtures", "gaussian_meta_zero_weights")
    values = readdlm(joinpath(fixture, "data.csv"), ',', Float64; skipstart = 1)
    data = (; y = values[:, 1], z = values[:, 2], v = values[:, 3])
    w = values[:, 4]
    keep = w .> 0
    f = bf(@formula(y ~ meta_V(v)), @formula(sigma ~ z))
    weighted = drm(f, Gaussian(); data, weights = w)
    dropped = drm(f, Gaussian(); data = map(column -> column[keep], data))
    # The zero-weight row's heterogeneity variance would overflow at this point.
    theta = [0.0, 0.0, 0.5]
    r_reference = readdlm(joinpath(fixture, "r_reference.tsv"), '\t', Float64; skipstart = 1)
    candidate = weighted.nll(theta)

    @test nobs(weighted) == length(w)
    @test weights(weighted) == w
    @test dropped.nll(theta) ≈ r_reference[1, 2] atol = 1e-6
    @test isfinite(candidate)
    @test candidate ≈ dropped.nll(theta) atol = 1e-10
    @test candidate ≈ r_reference[1, 1] atol = 1e-6
end
