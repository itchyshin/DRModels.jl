# refs #1453. The random-effect SD cut and the inflated-SE rule read identity-link
# location terms relative to sd(y), as drmTMB does, so `convergence_status` does not
# change when y is measured in other units.

using DRModels, Test, Random

@testset "convergence_status does not depend on the units of y (refs #1453)" begin
    rng = MersenneTwister(1453)
    n = 200; x = randn(rng, n); g = repeat(1:20, inner = 10)
    b = randn(rng, 20); b2 = randn(rng, 20)
    y0 = 0.5 .+ 0.3 .* x .+ 0.7 .* b[g] .+ 0.5 .* b2[g] .* x .+ randn(rng, n)
    units = (1e-4, 1.0, 1e4)

    fe = bf(@formula(y ~ x), @formula(sigma ~ 1))
    ri = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1))
    rs = bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1))
    for (form, fam) in ((fe, Gaussian()), (ri, Gaussian()), (rs, Gaussian()),
                        (ri, Student()), (ri, SkewNormal()))
        for s in units
            fit = drm(form, fam; data = (; y = s .* y0, x, g))
            @test convergence_status(fit) === :converged
        end
    end

    # The skew-normal `(1 | g)` fit used to stop at slant 0 (the Gaussian fit) in some units
    # and reach the optimum, 1.05 log-likelihood units higher, in others.
    sn = [drm(ri, SkewNormal(); data = (; y = s .* y0, x, g)) for s in units]
    for (s, fit) in zip(units, sn)
        @test loglik(fit) + n * log(s) ≈ -314.4436 atol = 1e-3
        @test coef(fit, :nu)[1] ≈ -1.441 atol = 5e-3
    end

    y2 = -0.2 .+ 0.4 .* x .+ 0.5 .* y0 .+ randn(rng, n)
    biv = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ 1),
             sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    for s in units
        fit = drm(biv, Gaussian(); data = (; y1 = s .* y0, y2 = s .* y2, x))
        @test convergence_status(fit) === :converged
    end

    # The rules still fire: a collapsed group SD is a boundary in every unit.
    noise = randn(MersenneTwister(2), n)          # no spread between group means
    for k in 1:20
        noise[g .== k] .-= sum(noise[g .== k]) / 10
    end
    flat = 0.5 .+ noise
    for s in units
        fit = drm(bf(@formula(y ~ 1 + (1 | g)), @formula(sigma ~ 1)), Gaussian();
                  data = (; y = s .* flat, g))
        @test convergence_status(fit) === :boundary
    end
end
