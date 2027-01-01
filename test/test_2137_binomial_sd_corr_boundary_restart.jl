# A correlated Binomial SD-formula fit must not stop in the flat rho -> +-1 tail while the same
# likelihood has a higher interior optimum (#2137).
using DRModels, Test, StableRNGs

@testset "correlated Binomial SD fit leaves a false boundary optimum (#2137)" begin
    # The generator of the last testset in test_binomial_sd_bootstrap_corr_refit_1334.jl.
    function draw(seed; G = 20, m = 10)
        g = repeat(1:G, inner = m)
        z = repeat([0.0, 1.0], inner = G ÷ 2)
        r = StableRNG(seed)
        x = randn(r, G * m); w = randn(r, G * m); u = randn(r, 3, G)
        eta = 0.2 .+ 0.3 .* x .+ 0.6 .* u[1, g] .+ x .* (0.5 .* u[2, g] .+ 0.2 .* u[1, g]) .+
              w .* (0.4 .* u[3, g])
        return (; y = Float64.(rand(r, G * m) .< 1 ./ (1 .+ exp.(-eta))), x, z = z[g], g)
    end
    form = bf(@formula(y ~ x + (1 + x | g)), @formula(sd(g, coef(x)) ~ z))
    fit(seed) = DRModels._drm_binomial_sd_regression(form, DRModels.Binomial(); data = draw(seed), nq = 9)

    # Interior optima, reached from four different starting correlations. The tail values are
    # -131.77681 (seed 4), -128.29540 (seed 6) and -129.33370 (seed 17). Which seeds stop in the
    # tail depends on rounding: seeds 4 and 6 do on x86-64 Linux, seed 17 does on the machine of #2137.
    for (seed, best) in ((4, -131.76750), (6, -128.29334), (17, -129.24286))
        f = fit(seed)
        @test loglik(f) ≈ best atol = 2e-5
        @test f.converged
        @test abs(coef(f, :recov)[end]) < 12
    end

    # The optimum of seed 2 really is at the boundary, so the restart must leave it there.
    f = fit(2)
    @test loglik(f) ≈ -136.76354 atol = 2e-5
    @test abs(only(f.scales[:corpars])) > 0.99999
end
