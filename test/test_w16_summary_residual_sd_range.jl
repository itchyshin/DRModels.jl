# W16D-07-F1: the Gaussian summary printed a single residual SD whenever the
# fitted SDs agreed within a relative tolerance, which collapsed small but
# genuinely varying SDs to the first row.
using DRModels, Test, Random

@testset "W16D-07-F1 Gaussian summary keeps a range for distinct small residual SDs" begin
    rng = MersenneTwister(7)
    n = 200
    x = randn(rng, n)
    y = 0.2 .+ 0.5 .* x .+ 0.7 .* randn(rng, n)
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ x)), Gaussian(); data = (y = y, x = x))
    sg = fit.scales[:sigma]
    s0 = sprint(show, MIME"text/plain"(), fit)
    @test occursin("Residual SD", s0)

    fit.scales[:sigma] = fill(5e-5, length(sg))
    @test occursin("Residual SD (response scale) = ", sprint(show, MIME"text/plain"(), fit))

    v = fill(5e-5, length(sg)); v[1] = 4.9999e-5; v[end] = 5.0001e-5
    fit.scales[:sigma] = v
    sv = sprint(show, MIME"text/plain"(), fit)
    @test occursin("varies with the σ model", sv)

    vr = reverse(v)
    fit.scales[:sigma] = vr
    @test occursin("varies with the σ model", sprint(show, MIME"text/plain"(), fit))
end
