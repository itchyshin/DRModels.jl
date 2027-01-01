# refs #2049. SkewNormal() with `(1 | g)`: the fit must not depend on the units of y. The start of the
# random-effect log SD was an absolute log(0.3), so y * 1e-4 ran to the -30 wall, 31.26 log-likelihood
# units below the maximum, and y * 1e6 never left the start.
#
# Data: test/fixtures/skewnormal_rescale_re_2049.csv, simulated in R (seed 20261573), y in units of 1e-4.
# Reference: drmTMB 01818d55 on the same data at scale 1 (numbers only).
using DRModels, Test, DelimitedFiles, StableRNGs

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

# A steep `sigma ~ x` makes the residual SD much larger than the random-effect SD, and the start at
# 0.3 times the residual SD then ends lower or at NaN. The start at log(0.3) must still be tried.
@testset "SkewNormal (1 | g) with a steep sigma slope keeps the better start (refs #2049)" begin
    function draw(seed)
        rng = StableRNG(seed); G = seed % 2 == 0 ? 8 : 20; m = seed % 3 == 0 ? 4 : 12; n = G * m
        g = repeat(["g$i" for i in 1:G], inner = m); x = randn(rng, n)
        sdg = (0.0, 0.1, 1.0, 5.0)[1+seed%4]; u = repeat(sdg .* randn(rng, G), inner = m)
        a = (-4.0, 0.0, 2.0, 8.0)[1+(seed÷4)%4]; δ = a / sqrt(1 + a^2)
        z = δ .* abs.(randn(rng, n)) .+ sqrt(1 - δ^2) .* randn(rng, n)
        y = 1 .+ 0.5x .+ u .+ exp.(0.3 .* x .* (seed % 5 == 0 ? 4 : 1)) .* z
        seed % 7 == 0 && (y[1:3] .+= 50)
        return (; y, x, g)
    end
    form = bf(@formula(y ~ 1 + x + (1 | g)), @formula(sigma ~ 1 + x), @formula(nu ~ 1))
    # log-likelihood at scale 1, and the factor on y that the residual-SD start alone got wrong
    for (seed, ll, s) in ((25, -343.07046, 100.0), (45, -105.03537, 100.0), (21, -247.58, 0.01))
        d = draw(seed)
        fit = drm(form, SkewNormal(); data = (; y = s .* d.y, x = d.x, g = d.g))
        @test loglik(fit) + length(d.y) * log(s) ≈ ll atol = 0.01
        @test is_converged(fit)
    end
end
