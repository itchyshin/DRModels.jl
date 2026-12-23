using DRModels
using Test, LinearAlgebra, StableRNGs

# #1768: the Binomial animal q2 likelihood caps the atanh correlation at +-10. The
# reported correlation, and the simulator that reads it, must use the capped value: past
# the cap tanh(theta) rounds towards 1 and the slope field loses its own innovation.
@testset "Binomial animal q2 reports and simulates the capped correlation (#1768)" begin
    G, m = 12, 30
    b = [sin(2.4 * g) for g in 1:G]
    gi = repeat(1:G, inner = m)
    x = repeat(collect(range(-1.5, 1.5; length = m)), outer = G)
    # The slope effect is proportional to the intercept effect, so rho runs to 1.
    p = 1 ./ (1 .+ exp.(-(0.2 .+ 1.5 .* b[gi] .+ 0.4 .* x .* b[gi])))
    y = Float64.([mod(0.618034 * i, 1.0) for i in eachindex(p)] .< p)
    data = (; y, x, group = string.(gi))
    f = bf(@formula(y ~ x + animal(1 + x | p | group)),
           @formula(sd(group, animal, coef(intercept)) ~ 1),
           @formula(sd(group, animal, coef(x)) ~ 1))
    A = Matrix(1.0I, G, G)
    fit = drm(f, DRModels.Binomial(); data, A, se = false)
    raw = only(coef(fit, :recov))
    cap = DRModels._BINOMIAL_Q2_GAMMA_CAP
    @test raw > cap + 0.1                               # the fit did end past the cap
    @test only(fit.scales[:correlation]) == tanh(cap)   # what the likelihood used
    @test only(fit.scales[:correlation]) < tanh(raw)

    # The likelihood does not change past the cap (up to its own rounding there).
    capped = copy(fit.theta); capped[end] = cap
    beyond = copy(fit.theta); beyond[end] = cap + 5
    @test fit.nll(capped) ≈ fit.nll(beyond) atol = 1e-4

    # The marginal simulator draws its fields with the capped value.
    rng = StableRNG(1768)
    z0, z1 = randn(rng, G), randn(rng, G)
    chol = cholesky(Symmetric(A))
    levels = unique(data.group)
    f0, f1 = DRModels._binomial_animal_q2_correlated_fields(chol, false, z0, z1, tanh(cap))
    names = [n for (n, _) in fit.blocks]
    sds = [only(unique(fit.scales[n])) for n in names[2:3]]
    eta = predict(fit, data; type = :link) .+ sds[1] .* f0[gi] .+ x .* sds[2] .* f1[gi]
    expected = DRModels._simulate_once(fit, rng; mu = 1 ./ (1 .+ exp.(-eta)))
    @test DRModels._marginal_simulator_build(fit, data; A)(StableRNG(1768)) == expected
end
