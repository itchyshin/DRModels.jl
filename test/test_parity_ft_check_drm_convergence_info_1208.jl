# Scorecard rows ft_check_drm and ft_convergence_info (parity scorecard
# 2026-12-03, both EXISTS_ONLY). Pins the deterministic parts of Julia
# `check_drm(fit)` and of the convergence accessors to drmTMB's `check_drm(fit)`
# and `convergence_info(fit)`.
#
# Which Julia function is the twin of `convergence_info(fit)`:
#   `control_info(fit)` is NOT. It returns the `DRMControlReport` of the
#   `control =` / `weights =` keywords (multi-start logliks, `se = false`) and is
#   `nothing` for an ordinary fit; drmTMB has no such object. `convergence_info(fit)`
#   is (#1432), with the same field names. The test pins its status, code, boundary count
#   and step cut, the accessors `convergence_status(fit)` / `is_converged(fit)` /
#   `fit.converged`, and the `check_drm(fit)` fields of the same names. It asserts only
#   that `control_info` is `nothing` here.
#
# Where the R values live: the R flag is `attr(check_drm(fit), "ok")`, not
# `$ok`; each named check is a row of the `check_drm` data frame
# (`check`, `status`, `value`, `message`).
#
# Models (Gaussian, shared scorecard data, seed 20261203, n = 300):
#   main:  y ~ x + f,       sigma ~ z   (the scorecard model)
#   ri:    y ~ x + (1 | g), sigma ~ 1   (interior random intercept)
#   bnd:   y ~ x + (1 | g), sigma ~ 1   on data_boundary.csv (n = 100, no group
#          effect; the (1 | g) SD collapses to ~1e-8). Both languages classify it
#          "boundary", ok = false, converged = false.
#
# Tolerance for real numbers is the scorecard's rule
#   |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|);
# flags, labels and counts are exact.
#
# Left out, on purpose:
#   - iteration / function / gradient counts and optimizer messages
#     (`optimizer_budget`, `optimizer_message`): optimizer-specific.
#   - `max_gradient` / `max_abs_grad` as a number: R reports its post-Newton-polish
#     TMB gradient, Julia an exact ForwardDiff gradient; only "below 1e-3"
#     (R's documented tolerance) is pinned.
#   - `min_eigval`: Julia reports the smallest eigenvalue of the covariance, R the
#     smallest eigenvalue of its inverse (the Hessian). The Hessian eigenvalue is
#     pinned as 1 / largest eigenvalue of the Julia covariance; `cond` is the
#     same number on both sides and is pinned directly.
#   - Hessian-scale numbers on the boundary fit (ill-conditioned, ~1e10).
#   - `hessian_positive_definite` / `pd_hessian` on the boundary fit: R says TRUE,
#     Julia `vcov_posdef` says false (see the PROVENANCE note). Not asserted.
#   - R-only checks with no Julia field: `logsigma_clamp_active`, `mle_existence`,
#     `standard_errors_inflated`, `fixed_effect_collinearity`,
#     `residual_outliers`, `fixed_effect_design_size`,
#     `interval_reliability_scope`, `mu_random_effect_replication`.
#   - The R random-effect boundary ratio (`min=0.3949`) vs Julia
#     `structured_ratios[:g]` (0.4021): different reference scales; only the
#     boundary / no-boundary verdict is pinned.
#   - Number of rows of `check_drm` (R 18 / 20): R-specific table layout.
using DRModels
using Test, DelimitedFiles, LinearAlgebra

const _CKD_DIR = joinpath(@__DIR__, "fixtures", "parity_1208_checkdrm")

function _ckd_load(file, names)
    raw, hdr = readdlm(joinpath(_CKD_DIR, file), ','; header = true)
    hdr = vec(hdr)
    col(name) = raw[:, findfirst(==(name), hdr)]
    NamedTuple{Tuple(Symbol.(names))}(Tuple(
        n in ("f", "g") ? String.(col(n)) : Float64.(col(n)) for n in names))
end

function _ckd_load_ref()
    out = Dict{Tuple{String,String},String}()
    lines = readlines(joinpath(_CKD_DIR, "reference.csv"))
    for line in lines[2:end]
        isempty(strip(line)) && continue
        model, key, value = split(line, ","; limit = 3)
        out[(model, key)] = value
    end
    out
end

# Scorecard compare.py `close`: atol 1e-6, rtol 1e-4. Both sides must be finite:
# `Inf <= 1e-6 + 1e-4 * Inf` holds, so without the check an infinite Julia value
# (an infinite Hessian condition number, say) passed against a finite R reference.
_ckd_close(a, b) = isfinite(a) && isfinite(b) &&
                   abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_ckd_rel(a, b) = abs(a - b) / max(abs(a), abs(b), 1e-6)

function _ckd_check(diffs, a, b)
    push!(diffs, _ckd_rel(a, b))
    @test _ckd_close(a, b)
end

@testset "ft_check_drm / ft_convergence_info: the comparison refuses non-finite values" begin
    @test _ckd_close(1.0, 1.0 + 5e-5)
    @test !_ckd_close(1.0, 1.0 + 5e-4)
    for bad in (Inf, -Inf, NaN)
        @test !_ckd_close(bad, 1.0)
        @test !_ckd_close(1.0, bad)
        @test !_ckd_close(bad, bad)
    end
end

@testset "ft_check_drm / ft_convergence_info vs drmTMB 0.9.0" begin
    ref = _ckd_load_ref()
    num(m, k) = parse(Float64, ref[(m, k)])
    flag(m, k) = ref[(m, k)] == "TRUE"
    diffs = Float64[]

    d_main = _ckd_load("data.csv", ["y", "x", "z", "f", "g"])
    d_bnd = _ckd_load("data_boundary.csv", ["y", "x", "g"])

    cases = (
        ("main", bf(@formula(y ~ x + f), @formula(sigma ~ z)), d_main, false),
        ("ri", bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), d_main, true),
        ("bnd", bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), d_bnd, true),
    )

    for (m, spec, data, has_re) in cases
        @testset "$m" begin
            fit = drm(spec, Gaussian(); data)
            ck = check_drm(fit)
            V = Matrix(vcov(fit))
            se = sqrt.(diag(V))
            interior = m != "bnd"
            ref_ok = flag(m, "check_drm:ok")
            st(chk) = ref[(m, "check_drm:status:" * chk)]
            nbnd = has_re ? length(ck.variance_boundary.structured_at_boundary) : 0

            # ---- check_drm: overall flag and the checks that have a Julia twin
            @test ck.ok === ref_ok
            @test ck.ok === (interior)
            @test (st("optimizer_convergence") == "ok") === fit.converged
            @test (st("convergence_status") == "ok") === (ck.convergence_status === :converged)
            @test String(ck.convergence_status) == ref[(m, "check_drm:value:convergence_status")]
            @test (st("finite_objective") == "ok") === isfinite(loglik(fit))
            @test (st("fixed_gradient") == "ok") === (isfinite(ck.max_abs_grad) && ck.max_abs_grad <= 1e-3)
            if interior
                @test (st("sdreport_status") == "ok") === ck.vcov_complete
                @test (st("standard_errors_finite") == "ok") === all(isfinite, se)
            else
                # Intended difference (#1408): the group SD is estimated at zero, so DRModels.jl
                # reports NaN for its standard error where drmTMB reports about 9855. The other
                # standard errors stay finite and agree.
                at_zero = only(last(only(filter(b -> first(b) === :resd, fit.blocks))))
                @test findall(!isfinite, se) == [at_zero]
                @test isnan(se[at_zero])
                @test !ck.vcov_complete
                @test st("sdreport_status") == "ok" && num(m, "se_max") > 1e3
                _ckd_check(diffs, minimum(se[isfinite.(se)]), num(m, "se_min"))
            end
            @test (st("dropped_rows") == "ok") === (nobs(fit) == length(data.y))
            sigma_hat = predict_parameters(fit, data)[:sigma]
            @test (st("positive_scale") == "ok") === all(s -> isfinite(s) && s > 0, sigma_hat)
            if has_re
                @test (st("random_effect_sd_boundary") == "ok") === (nbnd == 0)
            else
                @test ck.variance_boundary === nothing
            end
            interior && @test (st("hessian_positive_definite") == "ok") === ck.vcov_posdef

            # ---- convergence_info fields vs convergence_status / is_converged
            @test ck.converged === flag(m, "convergence_info:converged")
            @test ck.converged === is_converged(fit)
            @test is_converged(fit) === flag(m, "is_converged")
            @test String(convergence_status(fit)) == ref[(m, "convergence_info:status")]
            @test ck.convergence_status === convergence_status(fit)
            @test (parse(Int, ref[(m, "convergence_info:optimizer_code")]) == 0) === fit.converged
            @test parse(Int, ref[(m, "convergence_info:n_boundary_params")]) == nbnd
            @test flag(m, "convergence_info:max_gradient_below_1e-3") ===
                  (isfinite(ck.max_abs_grad) && ck.max_abs_grad <= 1e-3)
            interior && @test ck.vcov_posdef === flag(m, "convergence_info:pd_hessian")
            info = convergence_info(fit)
            @test String(info.convergence_status) == ref[(m, "convergence_info:status")]
            @test info.converged === flag(m, "convergence_info:converged")
            @test info.optimizer_code == parse(Int, ref[(m, "convergence_info:optimizer_code")])
            @test length(info.boundary_params) == parse(Int, ref[(m, "convergence_info:n_boundary_params")])
            @test (info.max_gradient <= 1e-3) === flag(m, "convergence_info:max_gradient_below_1e-3")
            interior && @test info.pd_hessian === flag(m, "convergence_info:pd_hessian")
            @test control_info(fit) === nothing   # not the twin; see header

            # ---- counts, exact
            @test nobs(fit) == parse(Int, ref[(m, "nobs")])
            @test size(V, 1) == parse(Int, ref[(m, "n_par")])

            # ---- numbers at the scorecard tolerance
            _ckd_check(diffs, loglik(fit), num(m, "loglik"))
            if interior
                _ckd_check(diffs, ck.cond, num(m, "hess_cond"))
                _ckd_check(diffs, 1 / maximum(eigvals(Symmetric(V))), num(m, "hess_min_eig"))
                _ckd_check(diffs, maximum(se), num(m, "se_max"))
                _ckd_check(diffs, minimum(se), num(m, "se_min"))
            end
        end
    end

    @test all(isfinite, diffs)
    println("parity_1208_checkdrm max_rel_diff=", maximum(diffs))
end
