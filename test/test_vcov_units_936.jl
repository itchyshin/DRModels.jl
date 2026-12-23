# #936: the Hessian singularity test must not depend on the units of y or X.
# An uncentred predictor (year about 2000) is identified, so it must not be
# reported as a variance boundary.

using DRModels
using Test, Random, LinearAlgebra, Logging

_warnings_936(f) = (lg = Test.TestLogger(min_level = Logging.Warn);
                    (Logging.with_logger(f, lg), [string(r.message) for r in lg.logs]))

@testset "#936 an uncentred year predictor is not a singular Hessian" begin
    Random.seed!(936)
    n = 100
    year = 2000 .+ 10 .* randn(n)
    y = 1 .+ 0.05 .* (year .- 2000) .+ randn(n)
    fit, warns = _warnings_936(() ->
        drm(bf(@formula(y ~ year), @formula(sigma ~ 1)), Gaussian(); data = (; y, year)))
    @test is_converged(fit)
    @test !any(w -> occursin("numerically singular", w), warns)
    # Centring the predictor does not change the slope or its standard error.
    yc = year .- 2000
    ref = drm(bf(@formula(y ~ yc), @formula(sigma ~ 1)), Gaussian(); data = (; y, yc))
    @test stderror(fit)[2] ≈ stderror(ref)[2] rtol = 1e-4

    # The same Hessian handed to the guard directly: inverted, silently.
    X = [ones(n) year]
    H = [X' * X zeros(2); zeros(1, 2) 2n]
    V, w = _warnings_936(() -> DRModels._vcov_from_hessian(H))
    @test isempty(w)
    @test V ≈ inv(H) rtol = 1e-6
end

@testset "#936 the flat and saddle verdicts are kept" begin
    # A vanished diagonal is still flagged (it must not be rescaled to 1).
    H = [100.0 0.0 0.0; 0.0 50.0 0.0; 0.0 0.0 1e-12]
    V, w = _warnings_936(() -> DRModels._vcov_from_hessian(H))
    @test any(m -> occursin("numerically singular", m), w)
    @test isnan(V[3, 3])
    # A collinear pair is singular in any units.
    H = [1.0 1e2; 1e2 1e4]
    _, w = _warnings_936(() -> DRModels._vcov_from_hessian(H))
    @test any(m -> occursin("numerically singular", m), w)
    # A saddle that is only clear after rescaling: no covariance.
    c = 1e2 * (1 + 1e-6)
    H = [1.0 c; c 1e4]
    V, w = _warnings_936(() -> DRModels._vcov_from_hessian(H))
    @test any(m -> occursin("not positive definite", m), w)
    @test all(isnan, V)
end
