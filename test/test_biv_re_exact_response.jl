# Bivariate Gaussian with an ordinary `(1 | p | g)` pair: a response that its mean model fits exactly
# (a constant, or an exact linear function of the predictors) has no finite optimum. It is refused
# by name, not reported as a fit. Third check of 23 December 2026.
#
# The internal unit of a response is the root mean square of its seed-regression residuals. For an
# exactly fitted response those residuals are rounding error (about 1e-16 of the response), and
# dividing by them made the change of units lose every digit: a constant response under REML
# returned the rejection value -1e18 as its log-likelihood, and an exactly linear one read
# `converged = true` with status `:boundary`.
using DRModels
using Test, LinearAlgebra, Logging, Random

const _BXR_F = bf(mu1 = @formula(y1 ~ x1 + (1 | p | g)), mu2 = @formula(y2 ~ x2 + (1 | p | g)),
                  sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))

function _bxr_sim(seed)
    r = MersenneTwister(seed)
    gi = reduce(vcat, [fill(k, rand(r, 2:7)) for k in 1:40]); n = length(gi)
    u = randn(r, 40); x1 = randn(r, n); x2 = randn(r, n)
    return (g = string.("k", gi), x1 = x1, x2 = x2, y1 = 0.4 .* x1 .+ 0.9 .* u[gi] .+ randn(r, n),
            y2 = -0.7 .* x2 .+ 0.6 .* randn(r, 40)[gi] .+ 0.8 .* randn(r, n))
end

@testset "bivariate ordinary (1 | p | g): an exactly fitted response is refused by name" begin
    for seed in 1:2, method in (:ML, :REML), kind in (:constant, :zero, :linear, :linear_far)
        d = _bxr_sim(seed); n = length(d.g)
        for (col, other, x) in ((:y1, :y2, d.x1), (:y2, :y1, d.x2))
            y = kind === :constant ? fill(5.3, n) : kind === :zero ? zeros(n) :
                kind === :linear ? 0.1 .+ 0.3 .* x : 1000.1 .+ 0.3 .* x
            err = try
                with_logger(() -> drm(_BXR_F, Gaussian(); data = merge(d, NamedTuple{(col,)}((y,))), method = method), NullLogger())
                nothing
            catch e
                e
            end
            @test err isa ArgumentError && occursin("`$col`", err.msg) && occursin("exactly", err.msg) &&
                  !occursin("`$other`", err.msg)
        end
    end
    # A response with a real spread far below its mean (1e-9) is not such a case: it is only a
    # change of units and shift, and the fit is the same.
    for method in (:ML, :REML)
        d = _bxr_sim(1); n = length(d.g)
        ref = with_logger(() -> drm(_BXR_F, Gaussian(); data = d, method = method), NullLogger())
        fit = with_logger(() -> drm(_BXR_F, Gaussian(); data = merge(d, (y1 = 5.3 .+ 1e-9 .* d.y1,)), method = method), NullLogger())
        p = method === :REML ? 2 : 0
        @test DRModels.convergence_status(ref) === :converged
        @test DRModels.convergence_status(fit) === :converged
        @test fit.loglik + (n - p) * log(1e-9) ≈ ref.loglik atol = 1e-4
        @test sqrt(fit.ranef.Sigma_g[1, 1]) ≈ 1e-9 * sqrt(ref.ranef.Sigma_g[1, 1]) rtol = 1e-4
    end
end
