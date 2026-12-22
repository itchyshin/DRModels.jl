# refs #946. A non-finite finite-difference probe on the q=2 REML gradient is
# stored as 0 so the line search stays finite, and that fit is reported as
# :boundary. The 0 is not a score and must not read as an interior optimum.

using Test, LinearAlgebra, Random
using DRModels

@testset "q=2 REML finite-difference zero-fill is :boundary (refs #946)" begin
    G = zeros(2)
    # The plus probe of coordinate 1 is non-finite; coordinate 2 is an ordinary slope.
    f = x -> x[1] > 0 ? Inf : x[2]
    zeroed = DRModels._fd_central_zero_filled!(G, f, [0.0, 1.0], 1e-4)
    @test zeroed
    @test G[1] == 0.0
    @test G[2] ≈ 1.0
    @test DRModels._reml_fd_status(true, true) === :boundary
    @test DRModels._reml_fd_status(false, true) === :boundary

    H = zeros(1)
    finite = DRModels._fd_central_zero_filled!(H, x -> sum(abs2, x), [0.3], 1e-4)
    @test !finite
    @test H[1] ≈ 0.6 atol = 1e-8
    @test DRModels._reml_fd_status(true, false) === :converged
    @test DRModels._reml_fd_status(false, false) === :not_converged

    y = [0.2, -0.1, 0.4, 0.0, -0.3]
    blocks = [:mu => 1:1]
    names = [:mu => ["(Intercept)"]]
    V = reshape([1.0], 1, 1)
    means = Dict(:mu => y)
    obs = Dict(:mu => y)
    objective = theta -> 4.0 + sum(abs2, theta .- 0.2) / 2
    gradient! = (g, theta) -> (g .= theta .- 0.2)
    plain = DrmFit(Gaussian(), blocks, names, [0.2], V, -4.0, length(y), true,
                   means, obs, Dict(:sigma => ones(length(y))))
    plain = DRModels._withnll(plain, objective, gradient!)
    @test convergence_status(plain) === :converged

    flagged_scales = Dict(:sigma => ones(length(y)), :reml_fd_zero_fill => [1.0])
    flagged = DrmFit(Gaussian(), blocks, names, [0.2], V, -4.0, length(y), true,
                     means, obs, flagged_scales)
    flagged = DRModels._withnll(flagged, objective, gradient!)
    @test flagged.converged
    @test convergence_status(flagged) === :boundary
    @test !is_converged(flagged)
end

@testset "q=2 REML fits carry the zero-fill status (refs #946)" begin
    # Fixed data: 10 groups of 4 rows, clear group effects on both responses.
    rng = MersenneTwister(946)
    G = 10
    group = repeat(1:G, inner = 4)
    n = length(group)
    x = randn(rng, n)
    b = 0.6 .* randn(rng, G, 2)
    y1 = 0.2 .+ 0.3 .* x .+ b[group, 1] .+ 0.4 .* randn(rng, n)
    y2 = -0.1 .+ 0.2 .* x .+ b[group, 2] .+ 0.4 .* randn(rng, n)
    K = Matrix(1.0I, G, G)
    prob, Q = DRModels.make_coevo_problem_from_covariance(K, hcat(y1, y2), hcat(ones(n), x); group)

    ok = DRModels.fit_coevolution_q2_reml(prob, Q; iterations = 300, g_tol = 1e-5)
    @test ok.converged
    @test ok.status === :converged

    # A step of 40 on a log-Cholesky diagonal makes the covariance inadmissible, so
    # those probes of the reported point are non-finite and are stored as 0.
    walled = DRModels.fit_coevolution_q2_reml(prob, Q; iterations = 0, fd_h = 40.0)
    @test isfinite(walled.loglik)
    @test walled.status === :boundary

    # The `drm` route builds its scales with this helper.
    @test haskey(DRModels._q2_structured_scales(walled, n, :REML), :reml_fd_zero_fill)
    @test !haskey(DRModels._q2_structured_scales(ok, n, :REML), :reml_fd_zero_fill)

    form = bf(mu1 = @formula(y1 ~ x + relmat(1 | g)), mu2 = @formula(y2 ~ x + relmat(1 | g)),
              sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    fit = drm(form, Gaussian(); data = (; y1, y2, x, g = group), K, g_tol = 1e-4, method = :REML)
    @test !haskey(fit.scales, :reml_fd_zero_fill)
    @test sort!(collect(keys(sigma(fit)))) == [:rho12, :sigma1, :sigma2]
end
