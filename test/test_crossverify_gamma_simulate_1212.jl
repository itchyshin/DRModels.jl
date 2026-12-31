using DRModels, Random, Statistics, Test, TOML

@testset "Gamma fresh-effect simulation with predictor-dependent CV" begin
    fixture = joinpath(@__DIR__, "fixtures", "crossverify_gamma_simulate_1212")
    ref = TOML.parsefile(joinpath(fixture, "reference.toml"))
    rows = split.(readlines(joinpath(fixture, "data.csv"))[2:end], ',')
    data = (
        y = [parse(Float64, row[1]) for row in rows],
        x = [parse(Float64, row[2]) for row in rows],
        z = [parse(Float64, row[3]) for row in rows],
        g = [String(row[4]) for row in rows],
    )
    form = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ z))
    fit = drm(form, DRModels.Gamma(); data, marginal = :Laplace)
    @test is_converged(fit)
    @test loglik(fit) ≈ ref["loglik"] atol = 1e-4 rtol = 0
    group_sd = re_sd(fit)[:g]
    @test group_sd ≈ ref["group_sd"] atol = 1e-6 rtol = 1e-4
    beta_mu, beta_cv = coef(fit, :mu), coef(fit, :sigma)

    # Each source has its own fixed seed. Compare moments at the scorecard's
    # simulation tolerance and use the closed-form moments as a second oracle.
    draws = simulate(fit; data, nsim = ref["draw_count"], rng = MersenneTwister(121203))
    @test size(draws) == (length(data.y), ref["draw_count"])
    @test all(y -> isfinite(y) && y > 0, draws)
    v = group_sd^2
    for row in ref["strata"]
        x, z = row["x"], row["z"]
        @testset "x=$x, z=$z" begin
            idx = findall((data.x .== x) .& (data.z .== z))
            first, second = idx[1:2:end], idx[2:2:end]
            @test data.g[first] == data.g[second]
            @test allunique(data.g[first])
            m = exp(beta_mu[1] + beta_mu[2] * x)
            cv = exp(beta_cv[1] + beta_cv[2] * z)
            # Given B ~ N(0,v), each Gamma row has mean m*exp(B) and
            # variance cv²*(m*exp(B))². Distinct rows share only B.
            expected = (
                mean = m * exp(v / 2),
                variance = m^2 * exp(v) * (expm1(v) + cv^2 * exp(v)),
                covariance = m^2 * exp(v) * expm1(v),
            )
            @test expected.covariance / expected.variance > 0.2
            # Compute covariance across draws for each fixed group. Pooling
            # groups first could mistake fixed fitted effects for fresh draws.
            empirical = (
                mean = mean(view(draws, idx, :)),
                variance = mean(var(view(draws, i, :)) for i in idx),
                covariance = mean(cov(view(draws, i, :), view(draws, j, :)) for (i, j) in zip(first, second)),
            )
            for moment in keys(expected)
                label = String(moment)
                @test expected[moment] ≈ row[label] atol = 1e-6 rtol = 1e-4
                @test empirical[moment] ≈ expected[moment] rtol = 0.15
                @test empirical[moment] ≈ row["sim_" * label] rtol = 0.15
            end
        end
    end
end
