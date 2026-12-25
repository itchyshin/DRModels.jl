using DRModels
using Test, Logging, StableRNGs, LinearAlgebra
import Distributions

# #959: the Gamma and Beta SD-regression routes for structured terms and for two mean random
# effects keep log sigma in [-4, 4] (a clamp in the objective, and the box of the optimiser).
# A fit that ends there must say so, with and without standard errors.
@testset "Gamma and Beta SD-regression routes warn at the log sigma clamp (#959)" begin
    rng = StableRNG(959)
    G, m = 20, 10
    n = G * m
    g = repeat(1:G, inner = m)
    A = Matrix(1.0I, G, G)
    x = randn(rng, n)
    z0, z1 = randn(rng, G)[g], randn(rng, G)[g]
    u, v = 0.4 .* randn(rng, G), 0.25 .* randn(rng, G)
    eta1 = 0.3 .* x .+ u[g]                     # one random effect
    eta2 = eta1 .+ x .* v[g]                    # intercept and slope
    gam(eta, cv) = [rand(rng, Distributions.Gamma(1 / cv^2, exp(1 + e) * cv^2)) for e in eta]
    bet(eta, s) = [(p = 1 / (1 + exp(-e)); clamp(rand(rng, Distributions.Beta(p / s^2, (1 - p) / s^2)), 1e-9, 1 - 1e-9))
                   for e in eta]
    with_y(y) = (; y, x, z0, z1, g = string.(g))

    function clamp_messages(f, fam, data; kw...)
        logger = Test.TestLogger(min_level = Logging.Warn)
        fit = with_logger(() -> drm(f, fam; data, g_tol = 1e-5, kw...), logger)
        return fit, [String(r.message) for r in logger.logs if occursin("ended at a clamp", r.message)]
    end

    two = bf(@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(sigma ~ 1),
             @formula(sd(g, coef(intercept)) ~ z0), @formula(sd(g, coef(x)) ~ z1))
    animal1 = bf(@formula(y ~ x + animal(1 | g)), @formula(sigma ~ 1), @formula(sd(g, animal) ~ z0))
    animal2 = bf(@formula(y ~ x + animal(1 + x | g)), @formula(sigma ~ 1),
                 @formula(sd(g, animal, coef(intercept)) ~ z0), @formula(sd(g, animal, coef(x)) ~ z1))
    routes = (
        ("Gamma, two mean effects", two, Gamma(), eta2, gam, (0.005, 0.3), (;), "Gamma two-field SD regression"),
        ("Gamma, animal intercept", animal1, Gamma(), eta1, gam, (0.005, 0.3), (; A), "Gamma structured SD regression"),
        ("Gamma, animal intercept and slope", animal2, Gamma(), eta2, gam, (0.005, 0.3), (; A),
         "Gamma animal intercept-and-slope SD regression"),
        ("Beta, animal intercept and slope", animal2, Beta(), eta2, bet, (0.004, 0.3), (; A),
         "Beta two-field SD regression"),
        ("Beta, animal intercept", animal1, Beta(), eta1, bet, (0.004, 0.3), (; A), "Beta animal SD regression"))
    @testset "$label" for (label, f, fam, eta, draw, (tight, wide), kw, route) in routes
        data = with_y(draw(eta, tight))
        for se in (true, false)
            fit, msgs = clamp_messages(f, fam, data; se, kw...)
            @test only(coef(fit, :sigma)) <= -4 + 1e-3
            @test length(msgs) == 1
            @test occursin("drm ($route)", only(msgs))
            @test occursin("log sigma at its lower clamp -4", only(msgs))
        end
        # Ordinary spread: inside the clamp, no message.
        fit, msgs = clamp_messages(f, fam, with_y(draw(eta, wide)); se = false, kw...)
        @test abs(only(coef(fit, :sigma))) < 3.9
        @test isempty(msgs)
        # Quiet inside bootstrap and profile refits.
        quiet = DRModels._without_boundary_warnings(() -> last(clamp_messages(f, fam, data; se = false, kw...)))
        @test isempty(quiet)
    end
end
