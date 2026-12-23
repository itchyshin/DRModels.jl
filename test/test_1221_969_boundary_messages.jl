# #1221: CumulativeLogit (quasi-)complete separation: warning and :degenerate status.
# #969: Student ν Gaussian-limit boundary flag (warn + `show` note; SE unchanged).
using DRModels
using Test, Random, Logging

@testset "#1221 CumulativeLogit separation message" begin
    n = 40
    x = collect(range(-2, 2, length = n))
    yo = Float64.(1 .+ (x .> 0) .+ (x .> 1))          # 3 levels, perfectly separated by x
    f = @test_logs (:warn, r"\(quasi-\)complete separation") match_mode = :any begin
        drm(bf(@formula(y ~ x)), CumulativeLogit(); data = (; y = yo, x))
    end
    # the message names the coefficient (structured key/value on the log record)
    logs = Test.collect_test_logs() do
        drm(bf(@formula(y ~ x)), CumulativeLogit(); data = (; y = yo, x))
    end |> first
    rec = only(filter(r -> occursin("separation", r.message), logs))
    @test Dict(rec.kwargs)[:flagged_coefficients] == ["x"]
    # the status is :degenerate; estimates and standard errors are left as fitted
    @test f.geometry === :ordinal_separation
    @test convergence_status(f) === :degenerate
    @test !is_converged(f)
    @test !check_drm(f).ok
    @test all(isfinite, coef(f))
    @test all(isfinite, stderror(f))
    # the verdict does not depend on standard errors being computed
    f0 = drm(bf(@formula(y ~ x)), CumulativeLogit(); data = (; y = yo, x), se = false)
    @test convergence_status(f0) === :degenerate
    # zero-weight rows add nothing to the likelihood, so they cannot hide separation
    fw = drm(bf(@formula(y ~ x)), CumulativeLogit(); se = false,
             data = (; y = vcat(yo, [1.0, 3.0]), x = vcat(x, [1.5, -1.5])),
             weights = vcat(ones(n), zeros(2)))
    @test fw.geometry === :ordinal_separation

    # a well-identified ordinal fit does not warn
    Random.seed!(11)
    xs = randn(300); ys = Float64.(clamp.(round.(2 .+ 0.8 .* xs .+ randn(300)), 1, 4))
    logs2 = Test.collect_test_logs() do
        drm(bf(@formula(y ~ x)), CumulativeLogit(); data = (; y = ys, x = xs))
    end |> first
    @test !any(r -> occursin("separation", r.message), logs2)
    fok = drm(bf(@formula(y ~ x)), CumulativeLogit(); data = (; y = ys, x = xs))
    @test fok.geometry === :ok
    @test convergence_status(fok) === :converged
end

@testset "#969 Student nu at the Gaussian limit is flagged" begin
    # seed 1: Gaussian data, Student with nu ~ 1 runs to the nu -> Inf limit (eta ≈ 46)
    Random.seed!(1); xg = randn(300); yg = 1 .+ 0.5 .* xg .+ exp(-0.4) .* randn(300)
    fm = bf(@formula(y ~ 1 + x), @formula(sigma ~ 1), @formula(nu ~ 1))
    d = (; y = yg, x = xg)
    fit = @test_logs (:warn, r"Gaussian limit") match_mode = :any drm(fm, Student(); data = d)
    @test DRModels._student_nu_boundary(fit) !== nothing
    txt = sprint(show, MIME"text/plain"(), fit)
    @test occursin("boundary (limit)", txt)

    # finite-nu fit (seed 2, eta ≈ 3.25): no warning, no note
    Random.seed!(2); x2 = randn(300); y2 = 1 .+ 0.5 .* x2 .+ exp(-0.4) .* randn(300)
    logs = Test.collect_test_logs() do
        drm(fm, Student(); data = (; y = y2, x = x2))
    end |> first
    @test !any(r -> occursin("Gaussian limit", r.message), logs)
    f2 = with_logger(NullLogger()) do
        drm(fm, Student(); data = (; y = y2, x = x2))
    end
    @test DRModels._student_nu_boundary(f2) === nothing
    @test !occursin("boundary (limit)", sprint(show, MIME"text/plain"(), f2))
end

@testset "#969 Student nu Gaussian limit is :boundary, never converged" begin
    fm = bf(@formula(y ~ 1 + x), @formula(sigma ~ 1), @formula(nu ~ 1))
    Random.seed!(1); xg = randn(300); yg = 1 .+ 0.5 .* xg .+ exp(-0.4) .* randn(300)
    fit = with_logger(NullLogger()) do
        drm(fm, Student(); data = (; y = yg, x = xg))
    end
    @test DRModels._student_nu_boundary(fit) !== nothing
    @test convergence_status(fit) === :boundary
    @test !is_converged(fit)

    # The earlier rules come first: a large gradient is :not_converged, and a failed
    # geometry is :degenerate.
    steep = DRModels._withnll(fit, θ -> -loglik(fit) + 10.0 * 300 * (θ[1] - fit.theta[1]))
    @test convergence_status(steep) === :not_converged
    @test convergence_status(DRModels._withgeometry(fit, :test_failure)) === :degenerate

    Random.seed!(2); x2 = randn(300); y2 = 1 .+ 0.5 .* x2 .+ exp(-0.4) .* randn(300)
    f2 = with_logger(NullLogger()) do
        drm(fm, Student(); data = (; y = y2, x = x2))
    end
    @test convergence_status(f2) === :converged
end
