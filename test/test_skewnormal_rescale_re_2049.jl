# refs #2049. SkewNormal() with `(1 | g)`: the fit must not depend on the units of y. The start of the
# random-effect log SD was an absolute log(0.3), so y * 1e-4 ran to the -30 wall, 31.26 log-likelihood
# units below the maximum, and y * 1e6 never left the start.
#
# Data: test/fixtures/skewnormal_rescale_re_2049.csv, simulated in R (seed 20261573), y in units of 1e-4.
# Reference: drmTMB 01818d55 on the same data at scale 1 (numbers only).
using DRModels, Test, DelimitedFiles

@testset "SkewNormal (1 | g) does not depend on the units of y (refs #2049)" begin
    d = readdlm(joinpath(@__DIR__, "fixtures", "skewnormal_rescale_re_2049.csv"), ',', Any, '\n'; skipstart = 1)
    y0 = Float64.(d[:, 1]) .* 1e4; x = Float64.(d[:, 2]); g = String.(d[:, 3])
    n = length(y0)
    form = bf(@formula(y ~ 1 + x + (1 | g)), @formula(sigma ~ 1 + x), @formula(nu ~ 1))
    fits = Dict(s => drm(form, SkewNormal(); data = (; y = s .* y0, x, g)) for s in (1.0, 1e-6, 1e-4, 1e-2, 1e4, 1e6))
    μ1 = coef(fits[1.0], :mu)
    for (s, fit) in fits
        @testset "y * $s" begin
            @test convergence_status(fit) === :converged
            @test loglik(fit) + n * log(s) ≈ -228.227830 atol = 1e-5
            @test coef(fit, :mu) ./ s ≈ μ1 rtol = 1e-5
            @test coef(fit, :sigma) ≈ [-0.72297 + log(s), 0.30056] atol = 2e-5
            @test coef(fit, :nu) ≈ [1.72224] atol = 5e-5
            @test log(only(values(re_sd(fit)))) ≈ -1.19380 + log(s) atol = 5e-5
        end
    end
end
