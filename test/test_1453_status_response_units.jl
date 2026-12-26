# refs #1453. The random-effect SD cut and the inflated-SE rule read identity-link
# location terms relative to sd(y), as drmTMB does, so `convergence_status` does not
# change when y is measured in other units.

using DRModels, Test, DelimitedFiles

@testset "convergence_status does not depend on the units of y (refs #1453)" begin
    # The data are stored because a seed gives other random numbers on Julia 1.10 than on
    # 1.13, and the reference values below belong to these data. They were drawn as
    # y = 0.5 + 0.3x + 0.7b[g] + 0.5b2[g]x + e, y2 = -0.2 + 0.4x + 0.5y + e2, all standard normal.
    d = readdlm(joinpath(@__DIR__, "fixtures", "status_response_units_1453.csv"), ',', Float64;
                skipstart = 1)
    n = size(d, 1); g = Int.(d[:, 1]); x = d[:, 2]; y0 = d[:, 3]; y2 = d[:, 4]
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

    biv = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ 1),
             sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    for s in units
        fit = drm(biv, Gaussian(); data = (; y1 = s .* y0, y2 = s .* y2, x))
        @test convergence_status(fit) === :converged
    end

    # The rules still fire: a collapsed group SD is a boundary in every unit.
    noise = d[:, 5]                               # no spread between group means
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
