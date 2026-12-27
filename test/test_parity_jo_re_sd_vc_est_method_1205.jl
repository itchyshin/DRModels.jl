# Scorecard rows jo_re_sd_vc and jo_estimation_method (parity scorecard
# 2026-12-03, both MISSING_IN_R). Pins Julia `re_sd(; scale = :native)` and
# `vc` to drmTMB's random-effect SDs and the covariance those SDs and the
# correlation imply, and pins `estimation_method` to drmTMB's `fit$estimator`
# / `fit$REML`, on the scorecard main data (seed 20261203).
#
# Two Gaussian ML fits: `(1 | g)` and correlated `(1 + x | g)`. One Gaussian
# REML fit of the intercept model. The slope fit on this seed is interior
# (see the fixture PROVENANCE); slope.csv is not used.
#
# Tolerance is the scorecard's `exact` rule:
#   |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|).
# `converged` is not asserted. `ml_loglik` and `reml_loglik` are not called;
# `loglik` is the reported likelihood (restricted, under REML).
using DRModels
using Test, DelimitedFiles

const _RESD_DIR = joinpath(@__DIR__, "fixtures", "parity_1205_resdvc")

function _resd_load_data()
    raw, hdr = readdlm(joinpath(_RESD_DIR, "data.csv"), ','; header = true)
    hdr = vec(hdr)
    col(name) = raw[:, findfirst(==(name), hdr)]
    (; y = Float64.(col("y")), x = Float64.(col("x")),
       f = String.(col("f")), g = String.(col("g")))
end

function _resd_load_ref()
    out = Dict{Tuple{String,String},String}()
    lines = readlines(joinpath(_RESD_DIR, "reference.csv"))
    for line in lines[2:end]
        isempty(strip(line)) && continue
        model, key, value = split(line, ","; limit = 3)
        out[(model, key)] = value
    end
    out
end

# Scorecard compare.py `close`: atol 1e-6, rtol 1e-4.
# `Inf <= Inf` is true, so a non-finite value must fail the compare.
_resd_close(a, b) = isfinite(a) && isfinite(b) &&
    abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_resd_rel(a, b) = abs(a - b) / max(abs(a), abs(b), 1e-6)

function _resd_check(diffs, a, b)
    @test isfinite(a)
    push!(diffs, _resd_rel(a, b))
    @test _resd_close(a, b)
end

# `zip` drops unpaired coefficients. Every reference `coef:<param>:*` key
# for this case has to be one of the Julia names.
function _resd_ref_coefs_covered(ref, model, param, names)
    prefix = "coef:" * param * ":"
    found = false
    for (m, k) in keys(ref)
        m == model || continue
        startswith(k, prefix) || continue
        found = true
        @test k[length(prefix)+1:end] in names
    end
    @test found
end

@testset "_resd_close rejects non-finite" begin
    @test !_resd_close(Inf, 1.0)
    @test !_resd_close(1.0, Inf)
    @test !_resd_close(NaN, 1.0)
    @test _resd_close(1.0, 1.0 + 1e-9)
end

@testset "jo_re_sd_vc / jo_estimation_method vs drmTMB 0.9.0" begin
    data = _resd_load_data()
    ref = _resd_load_ref()
    num(model, key) = parse(Float64, ref[(model, key)])
    diffs = Float64[]

    f_int = @formula(y ~ x + f + (1 | g))
    f_slope = @formula(y ~ x + (1 + x | g))
    f_sigma = @formula(sigma ~ 1)

    @testset "ML random intercept: re_sd, vc, estimator" begin
        fit = drm(bf(f_int, f_sigma), Gaussian(); data)
        @test estimation_method(fit) === :ML
        @test String(estimation_method(fit)) == ref[("int_ml", "label:estimator")]
        @test ref[("int_ml", "label:REML")] == "FALSE"
        @test re_sd(fit) == re_sd(fit; scale = :native)
        _resd_check(diffs, loglik(fit), num("int_ml", "loglik"))
        mu_names = first(ns for (p, ns) in fit.coefnames if p === :mu)
        @test length(mu_names) == length(coef(fit, :mu))
        _resd_ref_coefs_covered(ref, "int_ml", "mu", mu_names)
        for (nm, est) in zip(mu_names, coef(fit, :mu))
            _resd_check(diffs, est, num("int_ml", "coef:mu:" * nm))
        end
        sg_names = first(ns for (p, ns) in fit.coefnames if p === :sigma)
        @test length(sg_names) == length(coef(fit, :sigma))
        _resd_ref_coefs_covered(ref, "int_ml", "sigma", sg_names)
        for (nm, est) in zip(sg_names, coef(fit, :sigma))
            _resd_check(diffs, est, num("int_ml", "coef:sigma:" * nm))
        end
        rs = re_sd(fit; scale = :native)
        @test haskey(rs, :g)
        _resd_check(diffs, rs[:g], num("int_ml", "sd:g"))
        @test size(vc(fit)[:g]) == (1, 1)
        _resd_check(diffs, vc(fit)[:g][1, 1], num("int_ml", "vc:g:1:1"))
        @test vc(fit)[:g][1, 1] ≈ rs[:g]^2 atol = 1e-12
    end

    @testset "ML correlated slope: SDs, correlation, 2x2 vc" begin
        fit = drm(bf(f_slope, f_sigma), Gaussian(); data)
        @test estimation_method(fit) === :ML
        @test re_sd(fit) == re_sd(fit; scale = :native)
        _resd_check(diffs, loglik(fit), num("slope_ml", "loglik"))
        rs = re_sd(fit; scale = :native)
        Σ = vc(fit)[:g]
        @test size(Σ) == (2, 2)
        _resd_check(diffs, rs[:g_intercept], num("slope_ml", "sd:g_intercept"))
        _resd_check(diffs, rs[:g_slope], num("slope_ml", "sd:g_slope"))
        cor_j = Σ[1, 2] / (rs[:g_intercept] * rs[:g_slope])
        _resd_check(diffs, cor_j, num("slope_ml", "cor:g"))
        _resd_check(diffs, Σ[1, 1], num("slope_ml", "vc:g:1:1"))
        _resd_check(diffs, Σ[1, 2], num("slope_ml", "vc:g:1:2"))
        _resd_check(diffs, Σ[2, 1], num("slope_ml", "vc:g:2:1"))
        _resd_check(diffs, Σ[2, 2], num("slope_ml", "vc:g:2:2"))
        @test rs[:g_intercept] ≈ sqrt(Σ[1, 1]) atol = 1e-12
        @test rs[:g_slope] ≈ sqrt(Σ[2, 2]) atol = 1e-12
    end

    @testset "REML random intercept: estimator, loglik, fixed effects" begin
        fit = drm(bf(f_int, f_sigma), Gaussian(); data, method = :REML)
        @test estimation_method(fit) === :REML
        @test String(estimation_method(fit)) == ref[("int_reml", "label:estimator")]
        @test ref[("int_reml", "label:REML")] == "TRUE"
        _resd_check(diffs, loglik(fit), num("int_reml", "loglik"))
        mu_names = first(ns for (p, ns) in fit.coefnames if p === :mu)
        @test length(mu_names) == length(coef(fit, :mu))
        _resd_ref_coefs_covered(ref, "int_reml", "mu", mu_names)
        for (nm, est) in zip(mu_names, coef(fit, :mu))
            _resd_check(diffs, est, num("int_reml", "coef:mu:" * nm))
        end
        sg_names = first(ns for (p, ns) in fit.coefnames if p === :sigma)
        @test length(sg_names) == length(coef(fit, :sigma))
        _resd_ref_coefs_covered(ref, "int_reml", "sigma", sg_names)
        for (nm, est) in zip(sg_names, coef(fit, :sigma))
            _resd_check(diffs, est, num("int_reml", "coef:sigma:" * nm))
        end
    end

    println("parity_1205_resdvc max_rel_diff=", maximum(diffs))
end
