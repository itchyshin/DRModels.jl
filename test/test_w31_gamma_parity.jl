using DRModels, Test
import ForwardDiff
using SpecialFunctions: loggamma

@testset "Gamma density and log-sigma score at large shape (drmTMB #1504)" begin
    y = [1.0, 1.0000003, 0.9999996, 1.000001, 0.999999]
    fit = drm(bf(@formula(y ~ 1)), Gamma(); data = (; y), se = false)

    # Evaluate at known parameters, independently of the optimizer. At mu = 1
    # the textbook density is safe in BigFloat even for shape near 10^13.
    for logσ in (-14.9, -10.0, -1.0, 1.0)
        reference = function (s)
            a = exp(-2s)
            -sum((a - 1) * log(t) - a * t + a * log(a) - loggamma(a) for t in BigFloat.(y))
        end
        s = BigFloat(logσ)
        h = big"1e-20"
        score = (reference(s + h) - reference(s - h)) / (2h)
        objective = z -> fit.nll([zero(z), z])
        @test objective(logσ) ≈ Float64(reference(s)) atol = 1e-9
        @test ForwardDiff.derivative(objective, logσ) ≈ Float64(score) atol = 1e-9
    end
end

@testset "Gamma at a non-unit mean and shape 1e8" begin
    # Independent density check at the scale of drmTMB's large-argument tests.
    η = log(2.5)
    s = -log(1e4)
    a = exp(-2 * BigFloat(s))
    scale = exp(BigFloat(η)) / a
    for y in (2.49925, 2.5, 2.501)
        ref = (a - 1) * log(BigFloat(y)) - y / scale - a * log(scale) - loggamma(a)
        @test DRModels._gamma_row_logpdf(y, η, s) ≈ Float64(ref) atol = 1.5e-12
    end
end
