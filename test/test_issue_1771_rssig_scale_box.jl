# Issue #1771: Gaussian `(1 + x | g)` mean + `sigma ~ (1 | g)`. The objective returned the failure
# value 1e18 as soon as a log-Cholesky diagonal or the sigma random-intercept log SD left [-30, 30],
# although the likelihood there is finite (the SD -> 0 limit). With the whitened form of #1845 the
# value is finite however small the SD, so the fixed box is gone and only a value that is really
# not finite is rejected. A fit that ends at a near-zero SD is still a boundary fit.
using DRModels, Test, Random, Logging

@testset "Gaussian (1 + x | g) + sigma (1 | g): no fixed +-30 box on the scales (#1771)" begin
    Random.seed!(11); G = 12; m = 8
    g = repeat(1:G, inner = m); x = randn(G * m); y = 0.3 .+ 0.4 .* x .+ randn(G * m)
    d = (; y, x, g = string.(g))
    fit = with_logger(NullLogger()) do
        drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1 + (1 | g))), Gaussian(); data = d)
    end
    nθ = length(fit.theta)
    # theta ends with log L11, log L22, L21, log tau (the sigma random-intercept log SD)
    for j in (nθ - 3, nθ - 2, nθ)
        at(v) = (t = copy(fit.theta); t[j] = v; fit.nll(t))
        ref = at(-25.0)
        @test isfinite(ref) && ref < 1e17
        for v in (-29.9, -30.1, -40.0, -400.0, -800.0)
            @test at(v) ≈ ref rtol = 1e-9
        end
    end
    # The issue's numbers: the sigma log SD -> 0 limit on this data.
    t = copy(fit.theta); t[end] = -40.0
    @test fit.nll(t) ≈ 123.19284879823 atol = 1e-6
    # Above +30 the mean random-effect scales are finite too.
    for j in (nθ - 3, nθ - 2)
        t = copy(fit.theta); t[j] = 30.1
        @test isfinite(fit.nll(t)) && fit.nll(t) < 1e17
    end
    # A value that is really not finite is still rejected.
    t = copy(fit.theta); t[nθ - 3] = 800.0
    @test fit.nll(t) == 1e18
    # This fit ends at a near-zero sigma random-intercept SD: a boundary fit, as before.
    @test fit.theta[end] < log(1e-4)
    @test DRModels.convergence_status(fit) === :boundary
    @test !DRModels.is_converged(fit)
end
