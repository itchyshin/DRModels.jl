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

# Two more heteroscedastic datasets (y ~ x, sigma ~ z, n = 300) on which the first fix still
# failed: a line-search trial made X' W X numerically singular (SingularException, seed 1104)
# or gave HagerZhang a non-finite value or slope (AssertionError, seed 1158). The reference
# values are drmTMB 0.9.0 REML on the same CSV files.
function _fgr_het(path)
    rows = [split(l, ',') for l in readlines(path)[2:end]]
    (y = [parse(Float64, r[1]) for r in rows],
     x = [parse(Float64, r[2]) for r in rows],
     z = [parse(Float64, r[3]) for r in rows])
end

@testset "Gaussian REML heteroscedastic seeds that broke the first guard" begin
    cases = [
        ("fe_gaussian_reml_het_seed1104.csv", -273.333368003623,
         [0.382864389139877, 0.589136268162225, -0.529391269286146, 0.499241967418164]),
        ("fe_gaussian_reml_het_seed1158.csv", -271.396141813431,
         [0.398849897230782, 0.591740683838233, -0.535817643049022, 0.338964291735294]),
    ]
    for (f, ll, cf) in cases
        d = _fgr_het(joinpath(@__DIR__, "fixtures", f))
        @test length(d.y) == 300
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ z)), Gaussian(); data = d, method = :REML)
        @test isapprox(loglik(fit), ll; rtol = 1e-7)
        @test isapprox(coef(fit), cf; atol = 1e-5)
    end
end

@testset "a rank-deficient mean design is an error, not a NaN fit" begin
    d = _fgr_read(_FGR_CSV)
    d2 = (y = d.y, x = d.x, x2 = copy(d.x), z = d.z)             # x2 duplicates x
    @test_throws Exception drm(bf(@formula(y ~ x + x2), @formula(sigma ~ z)), Gaussian();
                               data = d2, method = :REML)
    # a full-rank design is unaffected
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ z)), Gaussian(); data = d2, method = :REML)
    @test isfinite(loglik(fit))
end

# Datasets (n = 300, `sigma ~ z`, steep scale slope) on which the objective returns a finite
# value but an overflowing ForwardDiff partial inside the line search; HagerZhang then
# asserts. Without `_safe_objective` around `nll_reml` these two throw an AssertionError
# (found by a 630-fit sweep: 13 threw, none with the wrapper).
@testset "Gaussian REML: _safe_objective keeps the line search from asserting" begin
    for s in (78, 112)
        L = readlines(joinpath(@__DIR__, "fixtures", "fe_gaussian_reml_safeobj_s$(s).csv"))
        rows = [parse.(Float64, split(l, ',')) for l in L[2:end]]
        d = (y = getindex.(rows, 1), x = getindex.(rows, 2), z = getindex.(rows, 3))
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ z)), Gaussian(); data = d, method = :REML)
        @test isfinite(loglik(fit))
        # coefficients near the generating values (mu: 0.4, 0.6; log sigma slope: 1.0)
        @test isapprox(fit.theta[2], 0.6; atol = 0.2)
        @test isapprox(fit.theta[4], 1.0; atol = 0.2)
    end
end
