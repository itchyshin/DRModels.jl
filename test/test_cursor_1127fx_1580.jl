using DRModels, Random, StatsAPI, Test

@testset "#1580: StatsAPI coefnames on DrmFit" begin
    @test "coefnames" in string.(names(DRModels))
    @test hasmethod(coefnames, Tuple{DrmFit})

    Random.seed!(1001)
    x = randn(40)
    y = 1 .+ 0.5 .* x .+ 0.3 .* randn(40)
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ x)), Gaussian(); data = (; y, x))

    θ = coef(fit)
    nms = coefnames(fit)
    @test nms isa Vector{String}
    @test length(nms) == length(θ)
    @test nms == ["(Intercept)", "x", "(Intercept)", "x"]
    @test StatsAPI.coefnames(fit) == nms
    @test nms == reduce(vcat, last.(fit.coefnames))

    data = (y = randn(40) .+ 1, x = randn(40), g = repeat(1:8, inner = 5))
    fit_re = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data)
    @test coefnames(fit_re) == ["(Intercept)", "x", "(Intercept)", "g"]
    @test length(coefnames(fit_re)) == length(coef(fit_re))
end
