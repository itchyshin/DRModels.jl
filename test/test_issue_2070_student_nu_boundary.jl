# Regression tests for Student degrees of freedom rounding to the finite-variance
# lower boundary nu = 2 (Refs #2070).
module TestIssue2070StudentNuBoundary

using DRModels
using Test, Logging, StableRNGs
using Distributions: TDist, quantile

function _repro_univariate_data()
    i = 1:120
    x = sin.(i)
    p = (mod.(49 .* i, 120) .+ 0.5) ./ 120
    y = 0.3 .* x .+ quantile.(TDist(2.01), p)
    y[[7, 79]] .= [80.0, -80.0]
    return (; x, y)
end

function _repro_bivariate_data()
    d = _repro_univariate_data()
    i = 1:120
    p2 = (mod.(73 .* i, 120) .+ 0.5) ./ 120
    y2 = -0.2 .* d.x .+ quantile.(TDist(2.01), p2)
    y2[[7, 79]] .= [-80.0, 80.0]
    return (; y1 = d.y, y2, x = d.x)
end

# The optimiser can stop before 2 + exp(eta) rounds to 2, depending on the Julia version.
# Build a consistent underflow state and publish it through the prediction path.
function _student_underflow_fit(original, data; eta = -42.0)
    base = deepcopy(original)
    rebuild = function (changes)
        values = Any[haskey(changes, name) ? changes[name] : getfield(base, name)
                     for name in fieldnames(typeof(base))]
        return DRModels.DrmFit(values...)
    end
    theta = copy(base.theta)
    idx = only([r for (p, r) in base.blocks if p === :nu])
    theta[only(idx)] = eta
    ll = -Float64(base.nll(theta))
    changed = rebuild(Dict{Symbol,Any}(:theta => theta, :loglik => ll))
    scales = deepcopy(base.scales)
    scales[:eta_nu] = Float64.(predict_parameters(changed, data; type = :link)[:nu])
    scales[:nu] = Float64.(predict_parameters(changed, data)[:nu])
    return rebuild(Dict{Symbol,Any}(:theta => theta, :loglik => ll, :scales => scales))
end

@testset "Student nu response-scale boundary helper (Refs #2070)" begin
    # Interior values match `2.0 + exp(eta)` bit-for-bit.
    for η in (-36.04, -35.0, -10.0, -2.0, 0.0, log(3.0), 5.0)
        @test DRModels._student_nu_response(η) === 2.0 + exp(η)
        @test DRModels._student_nu_response(η) > 2.0
    end
    # Finite working coordinates where `2.0 + exp(eta)` rounds to exact 2.0 floor at nextfloat(2.0).
    for η in (-36.05, -41.39220556512495, -100.0, -800.0, -1e4)
        @test 2.0 + exp(η) == 2.0
        ν = DRModels._student_nu_response(η)
        @test ν === nextfloat(2.0)
        @test ν > 2.0
        @test isfinite(ν)
    end
    # Non-finite and overflowing working coordinates keep plain `2.0 + exp(eta)`.
    @test DRModels._student_nu_response(-Inf) === 2.0
    @test DRModels._student_nu_response(Inf) === Inf
    @test DRModels._student_nu_response(800.0) === Inf
    @test isnan(DRModels._student_nu_response(NaN))
end

@testset "Univariate Student near lower nu boundary (Refs #2070)" begin
    data = _repro_univariate_data()
    form = bf(@formula(y ~ x))

    fit_nose = @test_logs (:warn, r"finite-variance lower boundary") match_mode = :any begin
        drm(form, Student(); data = data, control = DRMControl(se = false))
    end
    fit_se = with_logger(NullLogger()) do
        drm(form, Student(); data = data)
    end

    for (label, fitted) in (("se=false", fit_nose), ("se=true", fit_se))
        @testset "$label" begin
            # drm() itself must publish a boundary fit with nu strictly above 2.
            η_opt = only(coef(fitted, :nu))
            @test isfinite(η_opt)
            for nu in (
                fitted.scales[:nu],
                sigma(fitted)[:nu],
                marginal_parameters(fitted)[:nu],
                predict_parameters(fitted)[:nu],
                predict_parameters(fitted, data)[:nu],
                DRModels._bridge_dpars(fitted)["nu"],
                DRModels._bridge_dpars_newdata(fitted, data)["nu"],
            )
                @test all(>(2.0), nu)
                @test nu == fill(DRModels._student_nu_response(η_opt), length(data.y))
            end
            @test convergence_status(fitted) === :boundary

            fit = _student_underflow_fit(fitted, data)
            η̂ = only(coef(fit, :nu))
            @test isfinite(η̂)
            @test 2.0 + exp(η̂) == 2.0

            # Published fitted scales and predictions stay strictly above 2.
            nu_stored = fit.scales[:nu]
            nu_sigma = sigma(fit)[:nu]
            nu_marg = marginal_parameters(fit)[:nu]
            nu_pred = predict_parameters(fit)[:nu]
            nu_nd = predict_parameters(fit, data)[:nu]
            nu_bridge = DRModels._bridge_dpars(fit)["nu"]
            nu_bridge_nd = DRModels._bridge_dpars_newdata(fit, data)["nu"]

            for nu in (nu_stored, nu_sigma, nu_marg, nu_pred, nu_nd, nu_bridge, nu_bridge_nd)
                @test length(nu) == length(data.y)
                @test all(>(2.0), nu)
                @test extrema(nu) == (nextfloat(2.0), nextfloat(2.0))
            end

            # Internal working-coordinate bookkeeping key is never leaked to public/bridge scale dicts.
            @test !haskey(sigma(fit), :eta_nu)
            @test !haskey(DRModels._bridge_dpars(fit), "eta_nu")

            # Working coordinate is preserved separately from the floored response-scale value.
            @test predict_parameters(fit; type = :link)[:nu] == fill(η̂, length(data.y))
            @test predict_parameters(fit, data; type = :link)[:nu] == fill(η̂, length(data.y))
            @test DRModels._student_nu_excess(fit) == fill(exp(η̂), length(data.y))
            @test DRModels._student_nu_response_valid(fit)
            @test DRModels._student_nu_lower_boundary(fit) == exp(η̂)
            @test DRModels._student_all_lower_boundary(fit)

            # Diagnostics report :boundary consistently whether se=true or se=false.
            @test convergence_status(fit) === :boundary
            @test !is_converged(fit)
            info = convergence_info(fit)
            @test info.convergence_status === :boundary
            @test (name = "nu", kind = :finite_variance_boundary) in info.boundary_params
            chk = with_logger(NullLogger()) do
                check_drm(fit)
            end
            @test chk.convergence_status === :boundary
            @test !chk.converged
            @test !chk.ok

            # Plain-text show reports the lower boundary and variance caveat under :nu.
            txt = sprint(show, MIME"text/plain"(), fit)
            @test occursin("finite-variance boundary", txt)
            @test occursin("variance", txt)

            # Likelihood evaluation is preserved at the fitted working coordinate.
            @test -fit.nll(fit.theta) ≈ loglik(fit) rtol = 1e-12
            at = Dict("fixef:nu:(Intercept)" => η̂)
            @test objective_at(fit, at) ≈ -loglik(fit) rtol = 1e-12
            μ̂ = predict_parameters(fit, data)[:mu]
            σ̂ = predict_parameters(fit, data)[:sigma]
            direct_nll = -sum(
                DRModels._student_logpdf_std((data.y[i] - μ̂[i]) / σ̂[i], η̂) - log(σ̂[i])
                for i in eachindex(data.y)
            )
            @test fit.nll(fit.theta) ≈ direct_nll rtol = 1e-12

            # Downstream response-distribution consumers stay finite.
            @test all(isfinite, residuals(fit; type = :quantile))
            @test all(isfinite, simulate(fit; rng = StableRNG(2070)))
            @test all(isfinite, centile_data(fit, data; covariate = :x).value)
        end
    end

    # Quiet boundary guard silences the lower-boundary warning.
    @test_logs min_level = Logging.Warn DRModels._without_boundary_warnings() do
        DRModels._warn_student_nu_boundary(fit_nose)
    end
end

@testset "Bivariate Student near lower nu boundary (Refs #2070)" begin
    bdata = _repro_bivariate_data()
    bform = bf(
        mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
        sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
        nu = @formula(nu ~ 1), rho12 = @formula(rho12 ~ 1),
    )

    bfit = @test_logs (:warn, r"finite-variance lower boundary") match_mode = :any begin
        drm(bform, Student(); data = bdata)
    end
    η_opt = only(coef(bfit, :nu))
    @test isfinite(η_opt)
    for nu in (
        bfit.scales[:nu],
        sigma(bfit)[:nu],
        marginal_parameters(bfit)[:nu],
        predict_parameters(bfit, bdata)[:nu],
        DRModels._bridge_dpars(bfit)["nu"],
        DRModels._bridge_dpars_newdata(bfit, bdata)["nu"],
    )
        @test all(>(2.0), nu)
        @test nu == fill(DRModels._student_nu_response(η_opt), length(bdata.y1))
    end
    @test convergence_status(bfit) === :boundary

    bfit = _student_underflow_fit(bfit, bdata)
    η̂ = only(coef(bfit, :nu))
    @test isfinite(η̂)
    @test 2.0 + exp(η̂) == 2.0

    for nu in (
        bfit.scales[:nu],
        sigma(bfit)[:nu],
        marginal_parameters(bfit)[:nu],
        predict_parameters(bfit, bdata)[:nu],
        DRModels._bridge_dpars(bfit)["nu"],
        DRModels._bridge_dpars_newdata(bfit, bdata)["nu"],
    )
        @test length(nu) == length(bdata.y1)
        @test all(>(2.0), nu)
        @test extrema(nu) == (nextfloat(2.0), nextfloat(2.0))
    end
    @test !haskey(sigma(bfit), :eta_nu)
    @test !haskey(DRModels._bridge_dpars(bfit), "eta_nu")
    @test predict_parameters(bfit, bdata; type = :link)[:nu] == fill(η̂, length(bdata.y1))

    @test convergence_status(bfit) === :boundary
    @test !is_converged(bfit)
    @test (name = "nu", kind = :finite_variance_boundary) in convergence_info(bfit).boundary_params
    @test occursin("finite-variance boundary", sprint(show, MIME"text/plain"(), bfit))

    @test -bfit.nll(bfit.theta) ≈ loglik(bfit) rtol = 1e-12
    @test objective_at(bfit, Dict("fixef:nu:(Intercept)" => η̂)) ≈ -loglik(bfit) rtol = 1e-12
end

@testset "Diagnostics distinguish near-boundary fits from invalid response-scale nu (Refs #2070)" begin
    data = _repro_univariate_data()
    fit_bnd = with_logger(NullLogger()) do
        drm(bf(@formula(y ~ x)), Student(); data = data, control = DRMControl(se = false))
    end
    fit_bnd = _student_underflow_fit(fit_bnd, data)

    # Invalid response-scale values (<= 2 or NaN) must be :degenerate, never :boundary.
    for bad in (2.0, 1.5, 0.0, -3.0, NaN)
        bad_fit = deepcopy(fit_bnd)
        bad_fit.scales[:nu] .= bad
        @test !DRModels._student_nu_response_valid(bad_fit)
        @test DRModels._student_nu_lower_boundary(bad_fit) === nothing
        @test !DRModels._student_all_lower_boundary(bad_fit)
        @test convergence_status(bad_fit) === :degenerate
        @test !is_converged(bad_fit)
        @test !any(p -> p.kind === :finite_variance_boundary, convergence_info(bad_fit).boundary_params)
    end

    # Earlier rules keep priority over :boundary (non-stationary -> :not_converged; failed geometry -> :degenerate).
    steep = DRModels._withnll(fit_bnd, θ -> -loglik(fit_bnd) + 10.0 * length(data.y) * (θ[1] - fit_bnd.theta[1]))
    @test convergence_status(steep) === :not_converged
    @test convergence_status(DRModels._withgeometry(fit_bnd, :test_failure)) === :degenerate

    # Interior fit: verify threshold behavior and single-row vs all-row lower boundary.
    rng = StableRNG(20701)
    n = 300
    x = randn(rng, n)
    y = 0.5 .+ 0.4 .* x .+ 0.8 .* rand(rng, TDist(5.0), n)
    fit_ok = drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1)), Student(); data = (; y, x))
    @test is_converged(fit_ok)
    @test convergence_status(fit_ok) === :converged
    @test isempty(convergence_info(fit_ok).boundary_params)
    @test DRModels._student_nu_lower_boundary(fit_ok) === nothing
    @test !occursin("finite-variance boundary", sprint(show, MIME"text/plain"(), fit_ok))

    # One extreme row only (as in `nu ~ x`) leaves the fit identified (:converged).
    one_row = deepcopy(fit_ok)
    one_row.scales[:nu][1] = nextfloat(2.0)
    one_row.scales[:eta_nu][1] = -42.0
    @test DRModels._student_nu_response_valid(one_row)
    @test DRModels._student_nu_lower_boundary(one_row) !== nothing
    @test !DRModels._student_all_lower_boundary(one_row)
    @test convergence_status(one_row) === :converged

    # All rows at nextfloat(2.0) with consistent working coordinate -> :boundary.
    all_rows = deepcopy(fit_ok)
    all_rows.scales[:nu] .= nextfloat(2.0)
    all_rows.scales[:eta_nu] .= -42.0
    @test DRModels._student_nu_response_valid(all_rows)
    @test DRModels._student_all_lower_boundary(all_rows)
    @test convergence_status(all_rows) === :boundary
    @test (name = "nu", kind = :finite_variance_boundary) in convergence_info(all_rows).boundary_params

    # All rows set to exact 2.0 (invalid response scale) -> :degenerate even on an interior fit.
    bad_interior = deepcopy(fit_ok)
    bad_interior.scales[:nu] .= 2.0
    @test !DRModels._student_nu_response_valid(bad_interior)
    @test convergence_status(bad_interior) === :degenerate
end

@testset "Rescaled and missing-response Student fits preserve :nu and :eta_nu (Refs #2070)" begin
    rng = StableRNG(20702)
    n = 250
    x = randn(rng, n)
    y_big = 1e4 .* (0.5 .+ 0.4 .* x .+ 0.8 .* rand(rng, TDist(5.0), n))
    fit_big = drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1)), Student(); data = (; y = y_big, x))
    @test is_converged(fit_big)
    @test haskey(fit_big.scales, :eta_nu)
    @test fit_big.scales[:eta_nu] == fill(only(coef(fit_big, :nu)), n)
    @test all(>(2.0), fit_big.scales[:nu])

    y_miss = Vector{Union{Missing,Float64}}(0.5 .+ 0.4 .* x .+ 0.8 .* rand(rng, TDist(5.0), n))
    y_miss[1] = missing
    fit_miss = with_logger(NullLogger()) do
        drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1)), Student(); data = (; y = y_miss, x))
    end
    @test is_converged(fit_miss)
    @test haskey(fit_miss.scales, :eta_nu)
    @test all(>(2.0), predict_parameters(fit_miss)[:nu])
    @test predict_parameters(fit_miss; type = :link)[:nu] == fill(only(coef(fit_miss, :nu)), n - 1)
end

end # module
