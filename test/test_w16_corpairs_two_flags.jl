# W16D-06-F1 (decision D5): corpairs_data reports two flags, `modelled` (model
# structure) and `constant` (fitted values within a shared tolerance), as drmTMB's
# corpairs() does. A rho12 ~ x fit whose fitted correlations are almost equal is
# modelled = true and constant = true; the estimates are unaffected.
using DRModels, Test, Random

@testset "W16D-06-F1 corpairs_data: modelled vs constant" begin
    rng = Xoshiro(20260603)
    n = 500
    x = randn(rng, n)
    z1 = randn(rng, n); z2 = randn(rng, n)
    ρ = 0.4
    y = 0.3 .+ 0.5 .* x .+ 0.6 .* z1
    y2 = -0.1 .+ 0.2 .* x .+ 0.7 .* (ρ .* z1 .+ sqrt(1 - ρ^2) .* z2)
    mk(rf) = drm(bf(; mu1 = @formula(y ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ 1),
                    sigma2 = @formula(sigma2 ~ 1), rho12 = rf), Gaussian(); data = (; y, y2, x))
    cfit = mk(@formula(rho12 ~ 1))
    mfit = mk(@formula(rho12 ~ x))

    @test DRModels.CORPAIRS_CONSTANT_TOL == 1e-8
    cd = corpairs_data(cfit)
    @test cd.constant && !cd.modelled
    md = corpairs_data(mfit)
    @test md.modelled
    @test !md.constant                      # the fitted correlations vary with x
    @test length(md.rho) == n

    # modelled structure, almost-equal fitted values: both flags are true
    near = fill(0.4, n); near[2] = 0.4 + 1e-9
    mfit.scales[:rho12] = near
    nd = corpairs_data(mfit)
    @test nd.modelled && nd.constant
    @test nd.rho == near                    # estimates untouched

    # spread above the tolerance is not constant; the tolerance is explicit
    wide = fill(0.4, n); wide[2] = 0.4 + 1e-6
    mfit.scales[:rho12] = wide
    @test !corpairs_data(mfit).constant
    @test corpairs_data(mfit; tol = 1e-5).constant
    @test_throws ArgumentError corpairs_data(mfit; tol = -1.0)

    # a constant-formula fit stays modelled = false even if values were perturbed
    cfit.scales[:rho12] = wide
    @test !corpairs_data(cfit).modelled

    ufit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = (; y, x))
    ud = corpairs_data(ufit)
    @test isempty(ud.rho) && ud.constant && !ud.modelled
end
