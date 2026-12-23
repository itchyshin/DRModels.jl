using DRModels, Test, DelimitedFiles, TOML

@testset "Truncated NB2 random slope SD regression vs drmTMB Laplace" begin
    dir = joinpath(@__DIR__, "fixtures", "parity_trunc_nb2_slope_sd")
    rows = readdlm(joinpath(dir, "data.csv"), ',', Float64; skipstart = 1)
    new_rows = readdlm(joinpath(dir, "newdata.csv"), ',', Float64; skipstart = 1)
    data = (; y = rows[:, 1], x = rows[:, 2], z = rows[:, 3], g = Int.(rows[:, 4]))
    newdata = (; x = new_rows[:, 1], z = new_rows[:, 2], g = Int.(new_rows[:, 3]))
    reference = TOML.parsefile(joinpath(dir, "reference.toml"))
    formula = bf(@formula(y ~ x + (0 + x | g)), @formula(sigma ~ 1),
                 @formula(sd(g, coef(x)) ~ z))
    fit = drm(formula, TruncatedNegBinomial2(); data, nAGQ = 1, se = false)
    @test reference["max_grad"] < 1e-6
    @test is_converged(fit)
    @test -fit.nll(reference["theta"]) ≈ reference["loglik"] atol = 1e-3 rtol = 0
    @test loglik(fit) ≈ reference["loglik"] atol = 1e-3 rtol = 0
    for (block, indices) in ((:mu, 1:2), (:sigma, 3:3), (:sd, 4:5))
        @test all(isapprox.(coef(fit, block), reference["theta"][indices]; atol = 1e-5, rtol = 1e-5))
    end
    @test all(isapprox.(predict_parameters(fit, newdata)[:sd], reference["sd"];
                       atol = 1e-5, rtol = 1e-5))
end
