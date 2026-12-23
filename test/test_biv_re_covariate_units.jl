# Bivariate Gaussian with an ordinary `(1 | p | g)` pair: a covariate in ordinary large units (body
# mass in g, elevation in m) must not cost standard errors. Third check of 23 December 2026.
#
# The route fits in internal units and turns the covariance back with `dT * V * dT`. That step was
# not registered with the Hessian guard. The guard flags, provisionally, coordinates whose curvature
# is small next to that of a covariate with values of a few thousand, and removes a false flag once
# the fit exists, but it finds the record by the stored covariance. After the unregistered rescaling
# nothing matched, so the false flags stayed: NaN standard errors, the remaining ones slightly too
# small, and status `:degenerate` on good fits (x1 = 4000 +- 1000, ML: 6 of 6 fits).
using DRModels
using Test, LinearAlgebra, Logging, Random

_bcu_quiet(f) = with_logger(f, NullLogger())
_bcu_form(; s1 = @formula(sigma1 ~ 1), s2 = @formula(sigma2 ~ 1), r = @formula(rho12 ~ 1)) =
    bf(mu1 = @formula(y1 ~ x1 + (1 | p | g)), mu2 = @formula(y2 ~ x2 + (1 | p | g)), sigma1 = s1, sigma2 = s2, rho12 = r)
const _BCU_F0 = _bcu_form()
const _BCU_FC = _bcu_form(s1 = @formula(sigma1 ~ x1), s2 = @formula(sigma2 ~ x2), r = @formula(rho12 ~ x1))

# 60 groups of 2 to 7 rows, group SDs 0.9 and 0.6 (correlation 0.3), residual SDs 1 and 0.8
# (correlation -0.4); `z1` is the standard-normal covariate behind `x1`.
function _bcu_sim(seed)
    r = MersenneTwister(seed)
    gi = reduce(vcat, [fill(k, rand(r, 2:7)) for k in 1:60]); n = length(gi)
    u = randn(r, 60); v = 0.3 .* u .+ sqrt(1 - 0.3^2) .* randn(r, 60)
    z1 = randn(r, n); x2 = randn(r, n) .+ 0.5 .* z1; z = randn(r, n)
    return (g = string.("k", gi), z1 = z1, x2 = x2, y1 = 0.4 .* z1 .+ 0.9 .* u[gi] .+ z,
            y2 = -0.7 .* x2 .+ 0.6 .* v[gi] .+ 0.8 .* (-0.4 .* z .+ sqrt(1 - 0.4^2) .* randn(r, n)))
end

@testset "bivariate ordinary (1 | p | g): a covariate in large units keeps its standard errors" begin
    for seed in 1:2, (centre, spread) in ((4000.0, 1000.0), (20000.0, 5000.0)), method in (:ML, :REML),
        F in (_BCU_F0, _BCU_FC)
        d = _bcu_sim(seed)
        big = merge(d, (x1 = centre .+ spread .* d.z1,))
        fit = _bcu_quiet(() -> drm(F, Gaussian(); data = big, method = method))
        @test all(isfinite, fit.vcov)
        @test all(>(0), diag(fit.vcov))
        @test DRModels.convergence_status(fit) !== :degenerate
        # The same model with x1 in units 1000 times larger (kg for g): every coefficient of x1 and
        # its standard error are 1000 times larger, the others are the same. Compared where both
        # fits reached the optimum (with covariates on sigma and rho12 a few ML fits stop early in
        # either unit, as before this route worked in internal units).
        c = 1000.0
        small = _bcu_quiet(() -> drm(F, Gaussian(); data = merge(d, (x1 = big.x1 ./ c,)), method = method))
        @test all(isfinite, small.vcov)
        F === _BCU_F0 && @test DRModels.convergence_status(fit) === :converged
        if DRModels.convergence_status(fit) === :converged && DRModels.convergence_status(small) === :converged
            ix = findall(nm -> occursin("x1", nm), reduce(vcat, [string.(last(b)) for b in fit.coefnames]))
            @test !isempty(ix)
            D = ones(length(fit.theta)); D[ix] .= c
            se_big = sqrt.(diag(fit.vcov)); se_small = sqrt.(diag(small.vcov))
            # The restricted log-likelihood holds 0.5 logdet(X'V^-1 X), which moves by log(c) for the
            # one mean coefficient of x1; the ML log-likelihood does not depend on the unit of x1.
            @test fit.loglik + (method === :REML ? log(c) : 0.0) ≈ small.loglik atol = 1e-5
            @test se_big .* D ≈ se_small rtol = 1e-3
            if F === _BCU_F0
                # Only the mean slope carries x1 here, so the intercept moves with the unit of x1 in
                # an exactly linear way and everything else is unchanged.
                @test fit.theta[ix] .* c ≈ small.theta[ix] rtol = 1e-5
                @test maximum(abs.(fit.theta[3:end] .- small.theta[3:end]) ./ se_small[3:end]) <= 1e-3
            end
        end
    end
end
