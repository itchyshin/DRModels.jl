using DRModels, Test, LinearAlgebra, Logging, StableRNGs
import Distributions

# #1470: a zero-inflated Poisson fit with `(1 | g)` whose only fault is a zero-inflation
# linear predictor at 15 or beyond in some row reads `:boundary`. The optimiser finished,
# the covariance is finite and positive definite, and the log-likelihood is reproduced.
# It was `:not_converged` (the restart step cleared the optimiser flag).
@testset "#1470 ZIP (1 | g): zero-inflation predictor at 15 or beyond is :boundary" begin
    function zip_data(seed; wbig = nothing, zi = true)
        rng = StableRNG(seed)
        G = 10; m = 10; n = G * m
        g = repeat(1:G, inner = m); x = randn(rng, n); w = randn(rng, n)
        wbig === nothing || (w[1:3] .= wbig)
        b = 0.3 .* randn(rng, G)
        y = Float64[zi && rand(rng) < 1 / (1 + exp(1.0 - 2.0 * w[i])) ? 0.0 :
                    rand(rng, Distributions.Poisson(exp(1.5 + 0.2 * x[i] + b[g[i]]))) for i in 1:n]
        return (; y, x, w, g = string.("g", g))
    end
    quiet(f) = with_logger(f, NullLogger())
    pd(V) = all(isfinite, V) && isposdef(Symmetric(V))
    eta_zi(f, d) = f.theta[3] .+ f.theta[4] .* d.w

    # Three rows at w = 10: the fitted slope is about 1.7, so their predictor is about 16.5.
    d = zip_data(3; wbig = 10.0)
    f = quiet(() -> drm(bf(@formula(y ~ x + (1 | g)), @formula(zi ~ w)), Poisson(); data = d))
    @test maximum(abs, eta_zi(f, d)) >= 15
    @test pd(f.vcov)
    @test isfinite(f.loglik)
    @test f.converged                         # raw optimiser flag
    @test convergence_status(f) === :boundary
    @test !is_converged(f)
    @test f.scales[:zi_eta_boundary] ≈ [maximum(abs, eta_zi(f, d))]
    @test !haskey(sigma(f), :zi_eta_boundary) # bookkeeping, not a fitted scale

    # Control: the same design without the three rows is an interior fit.
    d0 = zip_data(3)
    f0 = quiet(() -> drm(bf(@formula(y ~ x + (1 | g)), @formula(zi ~ w)), Poisson(); data = d0))
    @test maximum(abs, eta_zi(f0, d0)) < 15
    @test convergence_status(f0) === :converged
    @test !haskey(f0.scales, :zi_eta_boundary)

    # Not the only fault: with no excess zeros the zero-inflation intercept runs to about
    # -30, the covariance is not positive definite, and the fit stays `:not_converged`.
    d1 = zip_data(1; zi = false)
    f1 = quiet(() -> drm(bf(@formula(y ~ x + (1 | g)), @formula(zi ~ 1)), Poisson(); data = d1))
    @test abs(f1.theta[3]) >= 15
    @test !pd(f1.vcov)
    @test convergence_status(f1) === :not_converged
    @test !haskey(f1.scales, :zi_eta_boundary)
end
