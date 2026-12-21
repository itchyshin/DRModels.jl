# Gaussian REML (`method = :REML`, fixed effects, `sigma ~ z`) must survive a line-search
# trial whose huge β_σ overflows the WLS weights w = exp(-2 ησ) to Inf. On the parity
# scorecard dataset for data seed 20261221 the first L-BFGS trial reached β_σ ≈ (2.0, 118.6),
# min ησ ≈ -439, and `Xμ' W Xμ \ Xμ' W y` threw `ArgumentError: matrix contains Infs or NaNs`.
# drmTMB fits the same model: REML logLik -417.603255013709.
using Test
using DRModels

const _FGR_CSV = joinpath(@__DIR__, "fixtures", "fe_gaussian_reml_seed_20261221.csv")

function _fgr_read(path)
    L = readlines(path)
    rows = [split(l, ',') for l in L[2:end]]
    (y = [parse(Float64, r[1]) for r in rows],
     x = [parse(Float64, r[2]) for r in rows],
     z = [parse(Float64, r[3]) for r in rows],
     f = [String(r[4]) for r in rows])
end

@testset "Gaussian REML survives an overflowing line-search trial (seed 20261221)" begin
    d = _fgr_read(_FGR_CSV)
    @test length(d.y) == 300
    fit = drm(bf(@formula(y ~ x + f), @formula(sigma ~ z)), Gaussian(); data = d, method = :REML)
    @test isfinite(loglik(fit))
    @test isapprox(loglik(fit), -417.603255013709; rtol = 1e-4)
    # drmTMB REML estimates (same scorecard row): mu (Intercept), x, fb; sigma (Intercept), z.
    @test isapprox(coef(fit), [0.124675520191693, 0.574407666182786, 0.337530399015824,
                               -0.0381431687394315, 0.203962076061107]; atol = 1e-4)
end
