using DRModels, Test, DelimitedFiles

@testset "bivariate lognormal prior weights" begin
    raw, header = readdlm(joinpath(@__DIR__, "fixtures", "weights_re", "data_weights.csv"),
                         ',', Any; header = true)
    column(name) = Float64.(raw[:, findfirst(==(name), vec(header))])
    weights = column("wz")
    data = (y1 = exp.(column("y1")), y2 = exp.(column("y2")),
            x1 = column("x1"), x2 = column("x2"))
    logged = merge(data, (y1 = log.(data.y1), y2 = log.(data.y2)))
    f = bf(mu1 = @formula(y1 ~ x1), mu2 = @formula(y2 ~ x2),
           sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
           rho12 = @formula(rho12 ~ 1))
    lognormal = drm(f, LogNormal(); data, weights)
    gaussian = drm(f, Gaussian(); data = logged, weights)
    jacobian = sum(weights .* (logged.y1 .+ logged.y2))

    @test is_converged(lognormal)
    @test coef(lognormal) ≈ coef(gaussian) atol = 1e-10
    @test vcov(lognormal) ≈ vcov(gaussian) atol = 1e-10
    @test loglik(gaussian) - loglik(lognormal) ≈ jacobian rtol = 1e-10
    @test gaussian.ml_loglik - lognormal.ml_loglik ≈ jacobian rtol = 1e-10
    @test aic(lognormal) - aic(gaussian) ≈ 2 * jacobian rtol = 1e-10
    theta_probe = coef(gaussian) .+ 0.02
    @test lognormal.nll(theta_probe) - gaussian.nll(theta_probe) ≈ jacobian rtol = 1e-10

    @testset "weights stay aligned after predictor and response drops" begin
        with_missing = merge(data, (x1 = Vector{Union{Missing,Float64}}(data.x1),
                                    y2 = Vector{Union{Missing,Float64}}(data.y2)))
        with_missing.x1[2] = missing
        with_missing.y2[5] = missing
        keep = setdiff(eachindex(weights), [2, 5])
        clean = map(values -> values[keep], data)
        fit = @test_logs (:warn, r"dropped 1 .* missing predictor") (:warn, r"dropped 1 .* missing `y1` or") begin
            drm(f, LogNormal(); data = with_missing, weights)
        end
        clean_fit = drm(f, LogNormal(); data = clean, weights = weights[keep])
        clean_logged = map(values -> values[keep], logged)
        clean_gaussian = drm(f, Gaussian(); data = clean_logged, weights = weights[keep])
        clean_jacobian = sum(weights[keep] .* (clean_logged.y1 .+ clean_logged.y2))
        @test nobs(fit) == length(keep)
        @test control_info(fit).weights == weights[keep]
        @test loglik(fit) ≈ loglik(clean_fit) atol = 1e-10
        @test loglik(clean_gaussian) - loglik(fit) ≈ clean_jacobian rtol = 1e-10
    end

    @testset "weighted fits require complete pairs" begin
        partial = merge(data, (y2 = Vector{Union{Missing,Float64}}(data.y2),))
        partial.y2[5] = missing
        include_partial = miss_control(response = "include")
        @test_throws r"weighted bivariate lognormal fits require complete response pairs" drm(
            f, LogNormal(); data = partial, weights, missing = include_partial)
    end

    @testset "drmTMB weighted likelihood and AIC" begin
        # The reference calls the native R/TMB kernel directly. See make_r.R.
        reference, _ = readdlm(joinpath(@__DIR__, "fixtures", "bivariate_lognormal_weights",
                                      "r_reference.tsv"), '\t', Float64; header = true)
        @test loglik(lognormal) ≈ reference[1, 1] atol = 1e-4
        @test aic(lognormal) ≈ reference[1, 2] atol = 2e-4
    end
end

@testset "bivariate lognormal forwards the missing-response setting" begin
    raw, header = readdlm(joinpath(@__DIR__, "fixtures", "weights_re", "data_weights.csv"),
                         ',', Any; header = true)
    column(name) = Float64.(raw[:, findfirst(==(name), vec(header))])
    y1 = exp.(column("y1"))
    y2 = exp.(column("y2"))
    y1m = Vector{Union{Missing,Float64}}(y1)
    y2m = Vector{Union{Missing,Float64}}(y2)
    y1m[3] = missing
    y2m[7] = missing
    data = (y1 = y1m, y2 = y2m, x1 = column("x1"), x2 = column("x2"))
    logged = (y1 = Vector{Union{Missing,Float64}}(log.(y1)),
              y2 = Vector{Union{Missing,Float64}}(log.(y2)),
              x1 = column("x1"), x2 = column("x2"))
    logged.y1[3] = missing
    logged.y2[7] = missing
    f = bf(mu1 = @formula(y1 ~ x1), mu2 = @formula(y2 ~ x2),
           sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
           rho12 = @formula(rho12 ~ 1))
    include_partial = miss_control(response = "include")

    # `include` must reach the delegated Gaussian fit on log(y), so the partly
    # observed rows enter the coefficients as well as the Jacobian.
    ln_inc = drm(f, LogNormal(); data, missing = include_partial)
    g_inc = drm(f, Gaussian(); data = logged, missing = include_partial)
    jac_inc = sum(skipmissing(logged.y1)) + sum(skipmissing(logged.y2))
    @test nobs(ln_inc) == length(y1)
    @test nobs(ln_inc) == nobs(g_inc)
    @test coef(ln_inc) ≈ coef(g_inc) atol = 1e-8
    @test loglik(g_inc) - loglik(ln_inc) ≈ jac_inc rtol = 1e-10

    # The default and an explicit "drop" keep complete cases, as before.
    keep = .!ismissing.(y1m) .& .!ismissing.(y2m)
    jac_drop = sum(log.(y1[keep])) + sum(log.(y2[keep]))
    ln_default = @test_logs (:warn, r"dropped 2 .* missing `y1` or") drm(f, LogNormal(); data)
    ln_drop = @test_logs (:warn, r"dropped 2 .* missing `y1` or") drm(
        f, LogNormal(); data, missing = miss_control(response = "drop"))
    g_drop = drm(f, Gaussian(); data = logged)
    @test nobs(ln_default) == count(keep)
    @test coef(ln_default) ≈ coef(g_drop) atol = 1e-8
    @test loglik(g_drop) - loglik(ln_default) ≈ jac_drop rtol = 1e-10
    @test coef(ln_drop) == coef(ln_default)
    @test loglik(ln_drop) == loglik(ln_default)
    @test !(coef(ln_inc) ≈ coef(ln_default))
end
