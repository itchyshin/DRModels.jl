# W16D-01-F1: corpairs_data used approximate equality to decide whether the
# residual correlations are constant, so correlations that differ but stay
# within the default relative tolerance were reported as constant.
using DRModels, Test, Random

@testset "W16D-01-F1 corpairs_data marks only exactly equal correlations constant" begin
    Random.seed!(20260603)
    n = 500
    x = randn(n)
    z1 = randn(n)
    z2 = randn(n)
    ρ = 0.4
    e1 = 0.6 .* z1
    e2 = 0.7 .* (ρ .* z1 .+ sqrt(1 - ρ^2) .* z2)
    y = 0.3 .+ 0.5 .* x .+ e1
    y2 = -0.1 .+ 0.2 .* x .+ e2
    bfit = drm(
        bf(; mu1=@formula(y ~ x), mu2=@formula(y2 ~ x), sigma1=@formula(sigma1 ~ 1),
           sigma2=@formula(sigma2 ~ 1), rho12=@formula(rho12 ~ 1)),
        Gaussian(); data=(; y, y2, x),
    )
    @test corpairs_data(bfit).constant
    near = copy(bfit.scales[:rho12])
    near[1] = 0.4
    near[2] = nextfloat(0.4)
    near[3:end] .= 0.4
    @test near[1] ≈ near[2]          # passes Julia's default approximate comparison
    @test near[1] != near[2]
    bfit.scales[:rho12] = near
    @test !corpairs_data(bfit).constant
    @test corpairs_data(bfit).rho == near
end
