# refs #1612, #1626: `sd(g) ~ 0` has nothing to estimate. Every `sd()` route indexed the
# empty design matrix (`BoundsError`); it now gives the error of the other empty formulas.
using DRModels, Random, Test

@testset "empty sd() formulas are refused by name (#1612)" begin
    rng = MersenneTwister(5)
    n = 96
    g = repeat(1:12, 8)
    x = randn(rng, n)
    real = randn(rng, n) .+ (0.6 .* randn(rng, 12))[g]
    d = (; g, x, real, pos = exp.(real), count = rand(rng, 0:4, n), k = rand(rng, 1:5, n),
         prop = 0.05 .+ 0.9 .* rand(rng, n), s = rand(rng, 0:5, n), f = rand(rng, 1:5, n))
    message(form, fam; kw...) = try
        drm(form, fam; data = d, kw...)
        "fitted"
    catch e
        e isa ArgumentError ? sprint(showerror, e) : string(typeof(e))
    end
    refused(form, fam, label; kw...) = occursin("`$label ~ 0`", message(form, fam; kw...))

    @test refused(bf(@formula(real ~ x + (1 | g)), @formula(sd(g) ~ 0)), Gaussian(), "sd(g)")
    @test refused(bf(@formula(real ~ x + (1 | g)), @formula(sd(g) ~ -1)), Gaussian(), "sd(g)")
    @test refused(bf(@formula(real ~ x), @formula(sigma ~ 1 + (1 | g)), @formula(sd(g, sigma) ~ 0)),
                  Gaussian(), "sd(g, sigma)")
    K = [i == j ? 1.0 : 0.3 for i in 1:12, j in 1:12]
    @test refused(bf(@formula(real ~ x + relmat(1 | g)), @formula(sd(g, relmat) ~ 0)),
                  Gaussian(), "sd(g, relmat)"; K)
    @test refused(bf(@formula(real ~ x + phylo(1 | g)), @formula(sd(g, phylogenetic) ~ 0)),
                  Gaussian(), "sd(g, phylogenetic)"; tree = random_balanced_tree(12; branch_length = 0.2))
    @test refused(bf(@formula(real ~ x + (1 + x | g)), @formula(sd(g, coef(x)) ~ 0)),
                  Gaussian(), "sd(g, coef(x))")
    for (form, fam) in ((bf(@formula(pos ~ x + (1 | g)), @formula(sd(g) ~ 0)), LogNormal()),
                        (bf(@formula(pos ~ x + (1 | g)), @formula(sd(g) ~ 0)), Gamma()),
                        (bf(@formula(prop ~ x + (1 | g)), @formula(sd(g) ~ 0)), Beta()),
                        (bf(@formula(count ~ x + (1 | g)), @formula(sd(g) ~ 0)), Poisson()),
                        (bf(@formula(count ~ x + (1 | g)), @formula(sd(g) ~ 0)), NegBinomial2()),
                        (bf(@formula(k ~ x + (1 | g)), @formula(sd(g) ~ 0)), TruncatedPoisson()),
                        (bf(@formula(cbind(s, f) ~ x + (1 | g)), @formula(sd(g) ~ 0)), Binomial()),
                        (bf(@formula(real ~ x + (1 | g)), @formula(sd(g) ~ 0)), Student()))
        @test refused(form, fam, "sd(g)")
    end

    # A constant SD, and one without an intercept, still fit.
    @test message(bf(@formula(real ~ x + (1 | g)), @formula(sd(g) ~ 1)), Gaussian()) == "fitted"
    @test message(bf(@formula(real ~ x + (1 | g)), @formula(sd(g) ~ 0 + g)), Gaussian()) == "fitted"
end
