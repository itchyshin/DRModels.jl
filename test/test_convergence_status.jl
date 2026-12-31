# FX3b twin contract: `convergence_status` is :converged, :boundary or
# :degenerate by the numeric rules of drmTMB `R/check.R`
# (`drm_twin_convergence_status_from_parts`, drmTMB PR #1564) and
# `docs/design/278-twin-convergence-status.md`, extended by the current
# optimizer, Newton-step, boundary and positive-definite-Hessian contract.
# `is_converged` / `converged` are true only for :converged.
using DRModels
using Test, Logging, Random, LinearAlgebra
import Distributions

using DRModels: _twin_inflated_se, _twin_vcov_positive_definite,
    _twin_standard_errors, _withuncertainty, _withgeometry, _converged_nondegenerate

# A hand-built fit, so each rule can be pinned at its exact cut. Poisson, so the
# Gaussian scale-collapse screen (`_nondegenerate_fit`) stays out of the way
# unless a test asks for it.
function _cs_fit(; V = Matrix(0.01I, 2, 2), loglik = -10.0, converged = true,
                 resd = nothing, rho12 = nothing, family = Poisson(),
                 scales = Dict{Symbol,Vector{Float64}}())
    blocks = Pair{Symbol,UnitRange{Int}}[:mu => 1:2]
    names = Pair{Symbol,Vector{String}}[:mu => ["(Intercept)", "x"]]
    theta = [0.1, 0.2]
    if resd !== nothing
        push!(blocks, :resd => 3:3); push!(names, :resd => ["g"]); push!(theta, log(resd))
        Vfull = fill(0.0, 3, 3); Vfull[1:2, 1:2] .= V[1:2, 1:2]
        Vfull[3, 3] = all(isfinite, V) ? 0.04 : NaN
        V = Vfull
    end
    sc = copy(scales)
    rho12 === nothing || (sc[:rho12] = Float64.(rho12))
    fit = DrmFit(family, blocks, names, theta, Matrix{Float64}(V), loglik, 10, converged,
                 Dict(:mu => fill(1.0, 10)), Dict(:mu => Float64.(0:9)), sc)
    objective = θ -> -Float64(loglik) + sum(abs2, θ .- theta) / 2
    objective_gradient = (g, θ) -> (g .= θ .- theta)
    return DRModels._withnll(fit, objective, objective_gradient)
end

@testset "twin numeric constants (drmTMB R/check.R)" begin
    @test DRModels._TWIN_INFLATED_SE_FLOOR == 50
    @test DRModels._TWIN_INFLATED_SE_RATIO == 1000
    @test DRModels._TWIN_RE_SD_BOUNDARY == 1e-4
    @test DRModels._TWIN_RHO12_BOUNDARY == 0.98
end

@testset "standard errors from vcov" begin
    se = _twin_standard_errors([4.0 0 0; 0 -1.0 0; 0 0 NaN])
    @test se[1] == 2.0
    @test isnan(se[2]) && isnan(se[3])   # negative or non-finite variance -> NaN
    @test isempty(_twin_standard_errors(zeros(0, 0)))
end

@testset "positive-definite covariance" begin
    @test _twin_vcov_positive_definite([1.0 0.2; 0.2 1.0])
    @test !_twin_vcov_positive_definite(zeros(0, 0))
    @test !_twin_vcov_positive_definite(ones(2, 3))
    @test !_twin_vcov_positive_definite([1.0 NaN; NaN 1.0])
    @test !_twin_vcov_positive_definite([1.0 1.0; 1.0 1.0])   # singular: min eigenvalue 0
    # R's eigen(symmetric = TRUE) reads the LOWER triangle: [1 5; 5 1] is
    # indefinite, although the upper triangle alone would give the identity.
    @test !_twin_vcov_positive_definite([1.0 0.0; 5.0 1.0])
end

@testset "inflated SE: SE >= 50 and SE >= 1000 x median(SEs < 50)" begin
    @test !_twin_inflated_se([0.1, 0.2, 0.15])
    @test _twin_inflated_se([0.1, 100.0])        # both cuts met exactly (>=)
    @test !_twin_inflated_se([0.1, 99.9])        # ratio cut missed
    @test !_twin_inflated_se([0.01, 49.9])       # floor cut missed
    @test _twin_inflated_se([0.1, 0.3, 200.0])   # median of the sub-50 SEs is 0.2
    # every finite SE >= 50: the reference falls back to the smallest SE
    @test _twin_inflated_se([80.0, 90.0, 8.0e4])
    @test !_twin_inflated_se([80.0, 90.0, 7.9e4])
    @test !_twin_inflated_se([NaN, Inf])         # no finite SE: not this rule
    @test _twin_inflated_se([NaN, 0.1, 500.0])   # non-finite entries are ignored
end

@testset "rule order and cuts on hand-built fits" begin
    base = _cs_fit()
    @test convergence_status(base) === :converged
    @test is_converged(base) && converged(base)

    # 1. optimiser gate and the -1e18 failure marker (a large value alone is no failure, #1769)
    @test convergence_status(_cs_fit(converged = false)) === :not_converged
    @test convergence_status(_cs_fit(loglik = -1e18)) === :not_converged
    @test convergence_status(_cs_fit(loglik = -1e15)) === :converged
    @test convergence_status(_cs_fit(loglik = -9.99e14)) === :converged
    @test convergence_status(_cs_fit(loglik = NaN)) === :not_converged
    @test convergence_status(_cs_fit(loglik = Inf)) === :not_converged

    # 2. geometry: a Poisson / NB2 MLE that does not exist
    @test convergence_status(_withgeometry(base, :count_mle_nonexistent)) === :degenerate

    # 3-5. covariance, finite SEs, inflated SE
    @test convergence_status(_cs_fit(V = fill(NaN, 2, 2))) === :degenerate
    @test convergence_status(_cs_fit(V = [1.0 1.0; 1.0 1.0])) === :degenerate
    @test convergence_status(_cs_fit(V = [0.01 0.0; 0.0 1.0e6])) === :degenerate   # SE 1000 vs 0.1
    @test convergence_status(_cs_fit(V = [0.01 0.0; 0.0 9.0e3])) === :converged    # SE 94.9 < 1000 x 0.1

    # 6. boundary: random-effect SD strictly below 1e-4, |rho12| strictly above 0.98
    @test convergence_status(_cs_fit(resd = 5e-5)) === :boundary
    # A direct `:resd` log-SD below -8 is already at the optimizer clamp, so
    # use the scale helper to test the separate strict 1e-4 cut without
    # confusing it with the more restrictive optimizer boundary.
    @test !DRModels._twin_re_sd_below_boundary(_cs_fit(resd = 1e-4))
    @test DRModels._twin_re_sd_below_boundary(_cs_fit(resd = prevfloat(1e-4)))
    @test !DRModels._twin_re_sd_below_boundary(_cs_fit(resd = nextfloat(1e-4)))
    # D3: a hand-built fit records no sparse-Laplace wall, so log(1e-4) < -8
    # is not an optimizer boundary. SD = 1e-4 is not strictly below the
    # separate small-SD cut either, so the status is :converged.
    @test convergence_status(_cs_fit(resd = 1e-4)) === :converged
    @test convergence_status(_cs_fit(resd = 1e-4, scales = Dict(:optimizer_logsd_bound => [-8.0]))) === :boundary
    @test convergence_status(_cs_fit(resd = 0.5)) === :converged
    @test convergence_status(_cs_fit(rho12 = [0.5, 0.981])) === :boundary
    @test convergence_status(_cs_fit(rho12 = [-0.99, 0.0])) === :boundary
    @test convergence_status(_cs_fit(rho12 = [0.98, -0.98])) === :converged
    @test convergence_status(_cs_fit(rho12 = [NaN, 0.5])) === :converged       # non-finite ignored

    # An explicitly detected boundary retains its status even when the
    # covariance is unavailable; it is never classified as converged.
    @test convergence_status(_cs_fit(V = fill(NaN, 2, 2), resd = 5e-5)) === :boundary
    # An unmapped inner conditional-mode clamp cannot be certified with an
    # outer-coordinate KKT score, so it fails closed even when `se = false`.
    clamped = _withuncertainty(
        _cs_fit(V = fill(NaN, 2, 2), resd = exp(-8),
                scales = Dict(:cond_logsd_wall => [-8.0])), false)
    @test convergence_status(clamped) === :degenerate
    @test convergence_status(_cs_fit(scales = Dict(:cond_logsd_wall => [3.0]))) === :degenerate

    # is_converged / converged are `status === :converged`; the internal
    # optimiser-and-degeneracy gate keeps boundary fits
    b = _cs_fit(resd = 5e-5)
    @test !is_converged(b) && !converged(b)
    @test _converged_nondegenerate(b)
    @test b.converged
end

@testset "unverified uncertainty cannot pass the Hessian convergence gate" begin
    nan_fit = _cs_fit(V = fill(NaN, 2, 2))
    @test nan_fit.uncertainty === :ok
    @test convergence_status(nan_fit) === :degenerate          # a FAILED covariance
    skipped = _withuncertainty(nan_fit, false)
    @test skipped.uncertainty === :skipped
    @test convergence_status(skipped) === :degenerate           # Hessian was not verified
    @test !is_converged(skipped)
    @test _withuncertainty(nan_fit, true) === nan_fit           # se = true leaves the fit alone
    # A skipped covariance still cannot pass the positive-definite Hessian gate.
    @test convergence_status(_withuncertainty(_cs_fit(V = [0.01 0.0; 0.0 1.0e6]), false)) === :degenerate
    @test convergence_status(_withuncertainty(_cs_fit(V = fill(NaN, 2, 2), resd = 5e-5), false)) === :boundary
    @test convergence_status(_withuncertainty(_cs_fit(V = fill(NaN, 2, 2), converged = false), false)) === :not_converged
    @test convergence_status(_withgeometry(skipped, :count_mle_nonexistent)) === :degenerate
    # the record survives the copy helpers the fitters chain
    @test DRModels._withiterations(skipped, 7).uncertainty === :skipped
    g = _withgeometry(_cs_fit(), :count_mle_nonexistent)
    @test DRModels._withformula(_withuncertainty(g, false), nothing).geometry === :count_mle_nonexistent
end

@testset "Gaussian scale collapse is degenerate (geometry rule)" begin
    collapsed = _cs_fit(family = Gaussian(),
                        scales = Dict(:sigma => fill(1e-12, 10)))
    @test convergence_status(collapsed) === :degenerate
    @test convergence_status(_withuncertainty(collapsed, false)) === :degenerate
end

@testset "real fits" begin
    rng = MersenneTwister(20261018)
    n = 60
    x = randn(rng, n)
    y = 0.2 .+ 0.5 .* x .+ 0.4 .* randn(rng, n)
    fit = drm(bf(@formula(y ~ 1 + x), @formula(sigma ~ 1)), Gaussian(); data = (; y, x))
    @test convergence_status(fit) === :converged
    @test is_converged(fit) && converged(fit)
    @test occursin("convergence_status = converged",
                   sprint(show, MIME("text/plain"), fit))
    chk = with_logger(NullLogger()) do
        check_drm(fit)
    end
    @test chk.convergence_status === :converged && chk.converged && chk.ok

    # `se = false` keeps covariance unavailable. The analytic score can still
    # establish positive-definite curvature without reporting standard errors.
    G = 20
    C = [0.5^abs(i - j) for i in 1:G, j in 1:G]
    id = repeat(1:G, inner = 5)
    xc = randn(rng, length(id))
    u = 0.8 .* (cholesky(C).L * randn(rng, G))
    yc = Float64.(rand.(rng, Distributions.Poisson.(exp.(0.3 .+ 0.3 .* xc .+ u[id]))))
    form = bf(@formula(y ~ x + relmat(1 | id)))
    off = drm(form, Poisson(); data = (; y = yc, x = xc, id), K = C, se = false)
    @test off.uncertainty === :skipped
    @test all(isnan, off.vcov)
    @test off.converged
    @test DRModels._twin_objective_curvature(off).positive_definite
    @test convergence_status(off) === :converged
    @test is_converged(off)
    on = drm(form, Poisson(); data = (; y = yc, x = xc, id), K = C)
    @test on.uncertainty === :ok
    @test convergence_status(on) === :converged
    # the same fit with its covariance thrown away AFTER the fact, uncertainty
    # still `:ok`, is a failed covariance
    failed = DrmFit(on.family, on.blocks, on.coefnames, on.theta, fill(NaN, size(on.vcov)),
                    on.loglik, on.nobs, on.converged, on.means, on.obs, on.scales)
    failed = DRModels._withnll(failed, on.nll, on.nllgrad)
    @test convergence_status(failed) === :degenerate
end

# #1186: binomial (quasi-)complete separation is a geometry flag, as drmTMB's
# `binomial_separation` reason in `drm_mle_nonexistent()` (R/mle-existence.R), so
# it is `:degenerate` even when the SE steps are skipped (`se = false`). The
# non-separated control can pass after its objective curvature is checked.
@testset "binomial separation is a geometry flag, with or without SEs (#1186)" begin
    x = collect(range(-2, 2; length = 40))
    ysep = Float64.(x .> 0)                       # completely separated by x
    yctl = [0,0,1,0,0,0,1,0,1,0,0,1,0,1,0,1,1,0,1,0, 0,1,1,0,1,1,0,1,1,1,0,1,1,1,1,0,1,1,1,1]
    fit_binom(y; kw...) = with_logger(NullLogger()) do
        drm(bf(@formula(y ~ 1 + x)), Binomial(); data = (; y = Float64.(y), x = x), kw...)
    end
    off = fit_binom(ysep; se = false)
    @test off.uncertainty === :skipped
    @test off.geometry === :binomial_separation
    @test convergence_status(off) === :degenerate
    @test !is_converged(off)
    on = fit_binom(ysep)
    @test on.geometry === :binomial_separation
    @test convergence_status(on) === :degenerate
    # a non-separated control is untouched
    ctl_off = fit_binom(yctl; se = false)
    @test ctl_off.uncertainty === :skipped
    @test ctl_off.geometry === :ok
    @test convergence_status(ctl_off) === :converged
    ctl_on = fit_binom(yctl)
    @test ctl_on.geometry === :ok
    @test convergence_status(ctl_on) === :converged
    # the guard still sets the Inf SE that it set before
    @test any(isinf, diag(on.vcov))
end

# refs #1798 (W14D-04-F5): a REML fit stores two objectives, the restricted one it minimised and the
# ML one that profile intervals call. Every status check reads the first.
@testset "status checks read the fitting objective, not the profile callback" begin
    base = _cs_fit()
    fitting = θ -> 10 + sum(abs2, θ .- base.theta) / 2
    score! = (g, θ) -> (g .= θ .- base.theta)
    with_profile(profile) =
        DRModels._withnll(base, DRModels._FitObjectiveGradient(fitting, score!, profile))
    @test convergence_status(with_profile(fitting)) === :converged
    @test convergence_status(with_profile(θ -> Inf)) === :converged
    @test convergence_status(with_profile(θ -> error("not evaluated"))) === :converged
    # The reverse: a usable profile callback does not rescue an unusable fitting objective.
    broken = DRModels._FitObjectiveGradient(θ -> Inf, score!, fitting)
    @test convergence_status(DRModels._withnll(base, broken)) === :not_converged
    # Curvature, used when standard errors were skipped, comes from the fitting objective too.
    saddle = θ -> 10 - sum(abs2, θ .- base.theta) / 2
    @test DRModels._twin_objective_curvature(with_profile(saddle)).positive_definite
    flipped = DRModels._FitObjectiveGradient(saddle, (g, θ) -> (g .= base.theta .- θ), fitting)
    @test !DRModels._twin_objective_curvature(
        DRModels._withnll(base, flipped)).positive_definite
end

@testset "REML with skipped standard errors keeps the status it has with them (#1798)" begin
    rng = MersenneTwister(1798)
    n = 80
    x = randn(rng, n); g = repeat(1:16, inner = 5)
    y1 = 0.2 .+ 0.5 .* x .+ 0.7 .* randn(rng, 16)[g] .+ 0.4 .* randn(rng, n)
    y2 = -0.1 .+ 0.3 .* x .+ 0.5 .* randn(rng, n)
    data = (; y1, y2, x, g)
    for form in (bf(@formula(y1 ~ x), @formula(sigma ~ x)),         # mean profiled out
                 bf(@formula(y1 ~ x + (1 | g)), @formula(sigma ~ 1)))  # mean kept in theta
        on = drm(form, Gaussian(); data, method = :REML)
        off = drm(form, Gaussian(); data, method = :REML, control = DRMControl(se = false))
        @test on.nll isa DRModels._FitObjectiveGradient
        @test convergence_status(on) === :converged
        @test all(isnan, off.vcov)
        @test convergence_status(off) === :converged
    end
end

# refs #1798, #1432: stationary means that one more Newton step moves no parameter by more than
# 0.001 of its standard error, the rule drmTMB uses.
@testset "Newton step in standard errors" begin
    step = DRModels._newton_step_se
    H = [40.0 6.0 1.0; 6.0 30.0 2.0; 1.0 2.0 5.0]
    V = inv(H)
    g = [0.3, -0.2, 0.1]
    expected = maximum(abs.(H \ g) ./ sqrt.([V[i, i] for i in 1:3]))
    @test step(g, V).step ≈ expected rtol = 1e-12
    @test isempty(step(g, V).unscored)
    # Unit-free: a parameter in other units has its gradient and covariance rescaled with it.
    s = [1e6, 1.0, 1e-5]
    @test step(g ./ s, V .* (s * s')).step ≈ expected rtol = 1e-8
    # A held coordinate is fixed: the others use the inverse of their own Hessian block.
    Vf = inv(H[1:2, 1:2])
    held = maximum(abs.(Vf * g[1:2]) ./ sqrt.([Vf[1, 1], Vf[2, 2]]))
    @test step(g, V, [3]).step ≈ held rtol = 1e-10
    @test step([0.0, 0.0, 9.0], V, [3]).step == 0.0
    # A coordinate the Hessian guard removed (NaN row) is not scored, and is named.
    Vnan = fill(NaN, 3, 3); Vnan[1:2, 1:2] = Vf
    r = step(g, Vnan)
    @test r.step ≈ held rtol = 1e-10
    @test r.unscored == [3]
    # No usable covariance: nothing is scored.
    for bad in (nothing, fill(NaN, 3, 3), ones(3, 3), Matrix(Diagonal([1.0, -1.0, 1.0])), V[1:2, 1:2])
        @test isnan(step(g, bad).step) && step(g, bad).unscored == [1, 2, 3]
    end
end

@testset "the status uses the Newton step, not the relative gradient" begin
    # Standard errors 0.1, so the step is 0.1 |g|: 1e-3 is reached at |g| = 0.01.
    at(g; kw...) = (b = _cs_fit(; kw...);
        DRModels._withnll(b, θ -> 10.0 + sum(g .* (θ .- b.theta)), (G, θ) -> (G .= g)))
    @test convergence_status(at([0.0099, 0.0])) === :converged
    @test convergence_status(at([0.0101, 0.0])) === :not_converged
    # The size of the log-likelihood plays no part: at |loglik| = 1e6 the relative gradient of
    # this fit is 1e-6, and the step is still 0.1 standard errors.
    big = _cs_fit(loglik = -1e6)
    big = DRModels._withnll(big, θ -> 1e6 + (θ[1] - big.theta[1]), (G, θ) -> (G .= [1.0, 0.0]))
    @test DRModels._relative_objective_gradient(big) <= 1e-4
    @test convergence_status(big) === :not_converged
    # A small-likelihood fit: relative gradient 5e-4, step 5e-4 standard errors.
    @test DRModels._relative_objective_gradient(at([0.005, 0.0])) > 1e-4
    @test convergence_status(at([0.005, 0.0])) === :converged
    # A coordinate without a standard error keeps the relative-gradient check.
    nose = (; V = [0.01 0.0; 0.0 NaN], resd = 5e-5)
    @test convergence_status(at([0.0, 0.0, 0.0]; nose...)) === :boundary
    @test convergence_status(at([0.0, 0.5, 0.0]; nose...)) === :not_converged
end

@testset "convergence_info" begin
    ok = convergence_info(_cs_fit())
    @test keys(ok) == (:converged, :convergence_status, :boundary_params, :pd_hessian,
                       :max_gradient, :optimizer_code, :optimizer_message)
    @test ok.converged && ok.convergence_status === :converged
    @test isempty(ok.boundary_params)
    @test ok.pd_hessian === true && ok.max_gradient == 0.0 && ok.optimizer_code == 0
    edge = convergence_info(_cs_fit(resd = 5e-5, rho12 = [0.2, 0.99]))
    @test edge.convergence_status === :boundary && !edge.converged
    @test edge.boundary_params == [(name = "g", kind = :re_sd), (name = "rho12", kind = :rho12)]
    stopped = convergence_info(_cs_fit(converged = false))
    @test stopped.convergence_status === :not_converged && stopped.optimizer_code == 1
    @test occursin("did not finish", stopped.optimizer_message)
    skipped = convergence_info(_withuncertainty(_cs_fit(V = fill(NaN, 2, 2)), false))
    @test skipped.pd_hessian === missing && isnan(skipped.max_gradient)
    nograd = DRModels._withnll(_cs_fit(), θ -> θ isa Vector{Float64} && θ == [0.1, 0.2] ? 10.0 : NaN * sum(θ), nothing)
    @test convergence_info(nograd).max_gradient == Inf
    @test convergence_status(nograd) === :not_converged

    # A real fit, and the same fit in other units of the response.
    rng = MersenneTwister(1432)
    x = randn(rng, 80); y = 1 .+ 0.5 .* x .+ 0.4 .* randn(rng, 80)
    for c in (1.0, 1e4, 1e-4)
        info = convergence_info(drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian();
                                    data = (; y = c .* y, x)))
        @test info.converged && info.max_gradient <= 1e-3 && info.pd_hessian === true
    end
end

# refs #1453: drmTMB reads a missing or non-finite gradient as `not_converged` before the
# boundary rule. At a boundary it used to read `:degenerate`.
@testset "a missing or non-finite gradient is :not_converged, also at a boundary (#1453)" begin
    # The objective can be read at the estimate and nowhere else, so no gradient can be had:
    # the callback gives NaN, and ForwardDiff and the central difference both fail.
    function nan_gradient(fit)
        at_estimate(θ) = θ == fit.theta ? -fit.loglik : error("no objective here")
        return DRModels._withnll(fit, at_estimate, (g, θ) -> fill!(g, NaN))
    end
    ok = _cs_fit(resd = 5e-5)
    @test convergence_status(ok) === :boundary
    for fit in (_cs_fit(resd = 5e-5), _cs_fit(resd = 0.5))
        bad = nan_gradient(fit)
        @test DRModels._fit_objective_gradient(bad) === nothing
        @test convergence_status(bad) === :not_converged
        @test !is_converged(bad)
        @test convergence_info(bad).max_gradient == Inf
    end
    @test !isempty(convergence_info(nan_gradient(ok)).boundary_params)
end
