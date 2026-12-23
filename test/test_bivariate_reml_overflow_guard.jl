# Bivariate Gaussian REML (residual-only route, `method = :REML`, `sigma1 ~ z`,
# `sigma2 ~ z`) must survive a line-search trial whose log-sigma overflows the S^-1
# weights. On this heteroscedastic dataset (n = 300, generated with Random.seed!(1001);
# fixture in test/fixtures) the first L-BFGS trial made H = sum_i Z_i' S_i^-1 Z_i
# non-finite and `H \ rhs` threw `ArgumentError: matrix contains Infs or NaNs`, the same
# failure fixed for the univariate Gaussian REML route.
# drmTMB 0.9.0 (engine = "tmb", REML = TRUE) fits the same model: logLik -630.858337328916.
using Test
using DRModels

const _BRO_CSV = joinpath(@__DIR__, "fixtures", "biv_reml_overflow_seed1001.csv")

function _bro_read(path)
    L = readlines(path)
    rows = [parse.(Float64, split(l, ',')) for l in L[2:end]]
    (y1 = getindex.(rows, 1), y2 = getindex.(rows, 2),
     x = getindex.(rows, 3), z = getindex.(rows, 4))
end

@testset "bivariate Gaussian REML survives an overflowing line-search trial" begin
    d = _bro_read(_BRO_CSV)
    @test length(d.y1) == 300
    fo = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
            sigma1 = @formula(sigma1 ~ z), sigma2 = @formula(sigma2 ~ z),
            rho12 = @formula(rho12 ~ 1))
    fit = drm(fo, Gaussian(); data = d, method = :REML)
    @test fit.converged
    @test isfinite(loglik(fit))
    @test isapprox(loglik(fit), -630.858337328916; rtol = 1e-6)
    # drmTMB REML coefficients: mu1 (Int, x), mu2 (Int, x), sigma1 (Int, z), sigma2 (Int, z), rho12.
    @test isapprox(fit.theta, [0.433150980199247, 0.644200663331198, -0.227205591876937,
                               0.293426834211693, -0.474892722660829, 0.510370210334082,
                               -0.259811412268241, 0.532772814704764, 0.365508775474603];
                   atol = 1e-4)
    # The objective itself reports Inf (not a throw) at an overflowing log-sigma.
    θ = copy(fit.theta); θ[5] = -400.0
    @test fit.nll.objective(θ) == Inf
end

# Datasets (n = 300, `sigma1 ~ z`, `sigma2 ~ z`) on which an overflowing line-search trial
# keeps the value finite but overflows its ForwardDiff partials; HagerZhang then asserts.
# Without `_safe_objective` around `nll_reml` these throw (found by a 240-fit sweep: 7 threw,
# none with the wrapper).
@testset "bivariate REML: _safe_objective keeps the line search from asserting" begin
    for s in (39, 90)
        L = readlines(joinpath(@__DIR__, "fixtures", "biv_reml_safeobj_s$(s).csv"))
        rows = [parse.(Float64, split(l, ',')) for l in L[2:end]]
        d = (y1 = getindex.(rows, 1), y2 = getindex.(rows, 2),
             x = getindex.(rows, 3), z = getindex.(rows, 4))
        fo = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
                sigma1 = @formula(sigma1 ~ z), sigma2 = @formula(sigma2 ~ z),
                rho12 = @formula(rho12 ~ 1))
        fit = drm(fo, Gaussian(); data = d, method = :REML)
        @test isfinite(loglik(fit))
        @test isapprox(fit.theta[2], 0.6; atol = 0.25)             # mu1 slope, generated at 0.6
    end
end
