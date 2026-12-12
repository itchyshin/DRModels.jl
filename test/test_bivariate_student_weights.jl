using DRModels, Test, DelimitedFiles

@testset "bivariate Student prior weights" begin
    fixture = joinpath(@__DIR__, "fixtures", "bivariate_student_weights")
    values = readdlm(joinpath(fixture, "data.csv"), ',', Float64; skipstart = 1)
    data = (; y1 = values[:, 1], y2 = values[:, 2], x = values[:, 3])
    w = values[:, 4]
    f = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
           sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
           nu = @formula(nu ~ 1), rho12 = @formula(rho12 ~ 1))
    subset(d, rows) = map(column -> column[rows], d)

    @testset "fractional and zero weights agree with the compiled drmTMB likelihood" begin
        fit = drm(f, Student(); data, weights = w)
        reference = readdlm(joinpath(fixture, "r_reference.tsv"), '\t', Any; skipstart = 1)
        names = [string(axis, "_", name) for (axis, labels) in fit.coefnames for name in labels]
        @test reference[:, 1] == ["logLik"; names]
        @test is_converged(fit)
        # Existing biv_student twin bounds for coefficients, likelihood and SEs.
        @test abs(loglikelihood(fit) - reference[1, 2]) < 1e-4
        @test maximum(abs.(coef(fit) .- reference[2:end, 2])) < 1e-4
        reference_se = reference[2:end, 3]
        @test maximum(abs.(stderror(fit) .- reference_se) ./ reference_se) < 1e-3
    end

    @testset "positive weights scale the objective and its Hessian" begin
        plain = drm(f, Student(); data)
        doubled = drm(f, Student(); data, weights = fill(2.0, length(w)))
        @test coef(doubled) ≈ coef(plain) rtol = 1e-6
        @test loglikelihood(doubled) ≈ 2 * loglikelihood(plain) atol = 1e-8
        @test vcov(doubled) ≈ vcov(plain) / 2 rtol = 1e-6
    end

    @testset "zero weights and alignment after omitted rows" begin
        keep = w .> 0
        y1 = copy(data.y1)
        y1[.!keep] .= 1e155
        fit = drm(f, Student(); data = merge(data, (; y1)), weights = w)
        reference = drm(f, Student(); data = subset(data, keep), weights = w[keep])
        @test coef(fit) ≈ coef(reference) rtol = 1e-6
        @test vcov(fit) ≈ vcov(reference) rtol = 1e-6
        @test loglikelihood(fit) ≈ loglikelihood(reference) atol = 1e-8
        @test weights(fit) == w
        @test nobs(fit) == length(w)

        y2_missing = Vector{Union{Missing,Float64}}(data.y2)
        x_missing = Vector{Union{Missing,Float64}}(data.x)
        y2_missing[2] = missing
        x_missing[4] = missing
        retained = setdiff(eachindex(w), [2, 4])
        omitted = @test_logs (:warn, r"missing predictor") (:warn, r"missing `y1` or `y2`") begin
            drm(f, Student(); data = (; y1 = data.y1, y2 = y2_missing, x = x_missing), weights = w)
        end
        explicit = drm(f, Student(); data = subset(data, retained), weights = w[retained])
        @test weights(omitted) == w[retained]
        @test coef(omitted) == coef(explicit)
        @test loglikelihood(omitted) == loglikelihood(explicit)
    end

    @testset "partial rows weight the observed Student margin" begin
        y1 = copy(data.y1)
        y2 = copy(data.y2)
        y1[3:5] .= NaN
        y2[9:11] .= NaN
        partial = merge(data, (; y1, y2))
        keep = miss_control(response = "include")
        wi = mod.(eachindex(w), 3)
        replicated_rows = vcat([fill(i, wi[i]) for i in eachindex(wi)]...)
        fit = drm(f, Student(); data = partial, weights = wi, missing = keep)
        replicated = drm(f, Student(); data = subset(partial, replicated_rows), missing = keep)
        @test coef(fit) ≈ coef(replicated) rtol = 1e-6
        @test vcov(fit) ≈ vcov(replicated) rtol = 1e-6
        @test loglikelihood(fit) ≈ loglikelihood(replicated) atol = 1e-8
    end
end
