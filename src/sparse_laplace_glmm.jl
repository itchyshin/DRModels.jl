# sparse_laplace_glmm.jl — reusable sparse-Laplace spine for non-Gaussian GLMMs.
#
# First proving slice: Poisson crossed random intercepts. The latent state is one
# scalar effect per level of each component, with a block-diagonal Gaussian prior.
# For fixed θ = [β; log σ_1, …, log σ_K], the inner Newton solve finds b̂ and the
# Laplace marginal is
#   data_nll(b̂) + 0.5 b̂'Pb̂ + Σ_k G_k log σ_k + 0.5 logdet(Z'WZ + P).

using LinearAlgebra: Symmetric, cholesky, logdet, I, diag, norm, isposdef
using SparseArrays: sparse, spdiagm, rowvals, nonzeros, nzrange
using SpecialFunctions: digamma, loggamma, polygamma, trigamma

function _laplace_re_design(comps, n::Int)
    Gks = [c[3] for c in comps]
    offs = cumsum([0; Gks])
    q = sum(Gks)
    rows = Int[]
    cols = Int[]
    vals = Float64[]
    compid = Vector{Int}(undef, q)
    for (k, (w, gidx, Gk, _)) in enumerate(comps)
        for c in 1:Gk
            compid[offs[k] + c] = k
        end
        @inbounds for i in 1:n
            wi = w[i]
            iszero(wi) && continue
            push!(rows, i)
            push!(cols, offs[k] + gidx[i])
            push!(vals, wi)
        end
    end
    return sparse(rows, cols, vals, n, q), compid, Gks
end

function _poisson_laplace_mode(y, η0, Z, compid, logσ; b0 = nothing,
                               maxiter::Int = 60, tol::Real = 1e-8)
    q = size(Z, 2)
    b = b0 === nothing ? zeros(q) : copy(b0)
    invvar = exp.(-2 .* logσ[compid])
    Pdiag = invvar

    function joint_no_const(bb)
        η = clamp.(η0 .+ Z * bb, -30.0, 30.0)
        s = zero(eltype(bb))
        @inbounds for i in eachindex(y)
            s += exp(η[i]) - y[i] * η[i]
        end
        return s + 0.5 * sum(Pdiag .* bb .* bb)
    end

    ch = nothing
    iters = 0
    for iter in 1:maxiter
        iters = iter
        η = clamp.(η0 .+ Z * b, -30.0, 30.0)
        μ = exp.(η)
        grad = Vector(Z' * (μ .- y)) .+ Pdiag .* b
        # Keep H sparse so the factor is a CHOLMOD.Factor and the K-component
        # gradient can use the O(nnz) Takahashi selected inverse (#326) instead of
        # a dense q×q inverse. H = Z'diag(μ)Z + diag(Pdiag) is sparse for crossed
        # random intercepts (each row of Z has one nonzero per component).
        H = Z' * (spdiagm(0 => μ) * Z) + spdiagm(0 => Pdiag)
        ch = cholesky(Symmetric(H); check = false)
        issuccess(ch) || return b, ch, iters, false
        step = ch \ grad
        norm(step) <= tol * (1 + norm(b)) && return b, ch, iters, true

        f0 = joint_no_const(b)
        α = 1.0
        accepted = false
        while α >= 1e-4
            trial = b .- α .* step
            if joint_no_const(trial) <= f0
                b = trial
                accepted = true
                break
            end
            α *= 0.5
        end
        accepted || return b, ch, iters, false
    end
    # Cap exhausted without the step meeting `tol` (#1024): `b` is not the mode
    # and `ch` factors the Hessian at the previous iterate, so report failure
    # and let the caller take its non-finite-objective sentinel path.
    return b, ch, iters, false
end

# The FD step for the outer vcov Hessian must GROW with n. The objective under
# the stencil is the summed Laplace marginal, evaluated through an inner Newton
# solve, so its evaluation noise scales with n while the /h^2 amplification is
# fixed -- at the old constant h = 1e-4 the noise floor overtakes the truncation
# error somewhere below n = 4000, and the reported SEs drift off the true
# curvature in exactly the coordinate whose marginal curvature is smallest (the
# intercept, correlated with the phylo-SD axis). Measured against native TMB on
# identical data (2026-08-27, phylo Poisson, seed 20260824): at n = 4000
# (p = 1000) h = 1e-4 gives 1.5e-3 relative SE error vs 2.5e-5 at h = 1e-3; at
# n = 12000 (p = 3000) it gives 3.6e-3 vs 6.6e-6 at h = 3e-3; at n = 1200
# (p = 300) h in [1e-4, 1e-3] is uniformly <= 1.2e-6, so the larger step costs
# nothing at small n. The three optima fit h ~ 2.5e-7 * n; clamped below at the
# old default (small fixtures) and above at 1e-2. NOTE (audit 2026-08-27): the
# clamp bounds the BASE step only — _finite_hessian then scales it per
# coordinate by (1 + |θ_i|), so the step actually evaluated on a
# large-magnitude coordinate exceeds the base bound by that factor. The
# measured optima above were measured through that same scaling, so the
# calibration stands; the ceiling is a guard on the base step, not a hard cap
# on every stencil.
_fd_hessian_step(n::Integer) = clamp(2.5e-7 * n, 1e-4, 1e-2)

# A failed-fit objective value: non-finite, or at/above the 1e18 failed-evaluation
# sentinel the Laplace/location-only routes return (threshold matches
# `_fd_hessian_from_values`). Differencing a sentinel gives a huge but finite
# garbage Hessian that would pass the eigenvalue guard.
_hessian_probe_failed(v) = !isfinite(v) || v >= 1e16

# Returns the finite-difference Hessian, or an all-NaN matrix of the same shape
# (with a warning) when the objective at `x` or any stencil probe is non-finite or
# the failed-fit sentinel. `_vcov_from_fd_hessian` passes a non-finite H through as an
# all-NaN vcov, i.e. the NaN-vcov convention of the other vcov_guard helpers; no
# ridge is added, so no fabricated SE is ever reported.
function _finite_hessian(f, x; h::Real = 1e-4)
    n = length(x)
    H = zeros(n, n)
    fail() = (@warn("sparse-Laplace vcov: finite-difference Hessian is non-finite " *
                    "or the objective hit the failed-fit sentinel (a step likely " *
                    "straddled a clamp); reporting a NaN vcov (standard errors " *
                    "unavailable)."); fill(NaN, n, n))
    fx = f(x)
    _hessian_probe_failed(fx) && return fail()
    # A single absolute step is scale-blind: θ mixes link-scale β with
    # log-dispersion / RE-logσ, so a step fine for one axis is coarse for another
    # and can straddle a clamp boundary. Scale the step to each coordinate's
    # magnitude so the stencil resolves the local curvature on every axis.
    hs = [max(h, h * (1 + abs(x[i]))) for i in 1:n]
    for i in 1:n
        ei = zeros(n); ei[i] = hs[i]
        fp, fm = f(x .+ ei), f(x .- ei)
        (_hessian_probe_failed(fp) || _hessian_probe_failed(fm)) && return fail()
        H[i, i] = (fp - 2fx + fm) / hs[i]^2
        for j in (i+1):n
            ej = zeros(n); ej[j] = hs[j]
            fpp, fpm = f(x .+ ei .+ ej), f(x .+ ei .- ej)
            fmp, fmm = f(x .- ei .+ ej), f(x .- ei .- ej)
            (_hessian_probe_failed(fpp) || _hessian_probe_failed(fpm) ||
             _hessian_probe_failed(fmp) || _hessian_probe_failed(fmm)) && return fail()
            H[i, j] = (fpp - fpm - fmp + fmm) / (4 * hs[i] * hs[j])
            H[j, i] = H[i, j]
        end
    end
    # A finite H that is not positive definite is still returned (the caller's
    # `_vcov_from_hessian` handles singular/indefinite curvature); warn so the
    # user knows the reported SEs are not trustworthy.
    if !all(isfinite, H)
        return fail()
    elseif !isposdef(Symmetric(H))
        @warn "sparse-Laplace vcov: finite-difference Hessian is not positive " *
              "definite at the optimum; reported SEs are not trustworthy."
    end
    return H
end

# Wald Hessian by central differences of an EXACT gradient (issue #1073).
#
# `_finite_hessian` second-differences the objective VALUE, whose error is
# ~ eps_f / h^2. On a Laplace objective eps_f is the noise of the inner mode
# solve (warm-started, solved to a tolerance), and at the old n-scaled step the
# noise swamps the curvature in the between-cluster directions (grouseticks NB2
# crossed: intercept/YEAR SEs 4-10% too small). Differencing the gradient gives
# error ~ eps_g / h, and the step is cbrt(eps) * max(1, |x_i|), independent of n.
#
# The gradient must be the exact implicit derivative through the inner mode, and
# the caller should evaluate it with the inner solve tightened and cold-started
# (`_SE_MODE_TOL`), so a stencil point is not contaminated by a warm start.
# Failure convention matches `_finite_hessian`: an all-NaN matrix plus a warning,
# never a made-up SE. `require_pd` (default) also returns NaN when the
# symmetrised Hessian is not positive definite.
const _SE_MODE_TOL = 1e-12
# If the cold solve cannot reach 1e-12 (rounding floor of the step norm), retry cold at looser
# tolerances before giving up: a NaN vcov is worse than a 1e-8-converged mode, whose gradient is
# still accurate to ~1e-8 -- far below the old stencil noise.
const _SE_MODE_TOLS = (1e-12, 1e-10, 1e-8)
const _SE_MODE_MAXITER = 100
# Loosest inner-mode tolerance a `_se_grad` Hessian build actually used (NaN until a
# stencil point succeeds). Tests read it; `_warn_se_mode_fallback` warns at 1e-8.
const _SE_MODE_TOL_USED = Ref(NaN)
# Attempts of `_crossed_nuisance_box_refit`. Tests reset this and assert it is
# nonzero on a known run-off, so a family whose inner fits use `se = false`
# cannot pass by construction (the Tweedie crossed route).
const _CROSSED_NUISANCE_BOX_REFITS = Ref(0)
# Attempts of the lower-side re-fit (log-dispersion left past its lower clamp by a
# first pass that did not converge). Kept apart from the upper-side counter so
# the tests that assert "no box re-fit" on fits that stay inside the box are unaffected.
const _CROSSED_NUISANCE_LOWER_REFITS = Ref(0)

function _finite_hessian_from_gradient(grad!, x; require_pd::Bool = true,
                                       context::AbstractString = "Laplace",
                                       coords = eachindex(x))
    n = length(x)
    # `coords` (#1190): the coordinates to difference. The result is the Hessian block of those
    # coordinates, with every other coordinate held fixed at `x`; the default is all of them.
    m = length(coords)
    fail(msg) = (@warn("$context vcov: $msg; reporting a NaN vcov (standard errors unavailable)");
                 fill(NaN, m, m))
    H = zeros(n, m)
    gp = zeros(n); gm = zeros(n)
    for (c, i) in enumerate(coords)
        hi = cbrt(eps(Float64)) * max(1.0, abs(x[i]))
        e = zeros(n); e[i] = hi
        grad!(gp, x .+ e); grad!(gm, x .- e)
        (all(isfinite, gp) && all(isfinite, gm)) ||
            return fail("gradient is non-finite at a Hessian stencil point")
        H[:, c] .= (gp .- gm) ./ (2hi)
    end
    H = H[collect(coords), :]
    H = (H .+ H') ./ 2
    all(isfinite, H) || return fail("gradient-difference Hessian is non-finite")
    if require_pd && !isposdef(Symmetric(H))
        return fail("gradient-difference Hessian is not positive definite at the optimum")
    end
    return H
end

# True when a log-SD / log-dispersion coordinate sits at (or within a stencil of)
# its clamp, where the objective is flat in that coordinate but the analytic
# gradient is not; the gradient-difference Hessian is then not defined and the
# caller keeps the value-based path with its clamp handling.
_clamp_active(θ, ks; lo::Real = -8.0, hi::Real = 3.0, tol::Real = 1e-3) =
    any(k -> θ[k] <= lo + tol || θ[k] >= hi - tol, ks)

# Which Hessian a route's SE build uses (#1073). `sd` are log-SD coordinates, clamped to
# [-8, 3] by the objective. `disp` are log-dispersion coordinates, whose REAL bound is the
# family's: NB2 / Gamma / Beta `aux_from` clamp `-2 log sigma` to [-8, 8], i.e. log sigma to
# [-4, 4] (`_dispersion_clamp`), narrower than the [-8, 8] box `_crossed_mean_laplace_nuisance_fg`
# applies first. `eta` is an optional per-observation log-sigma linear predictor
# (`ησ = Xσ·βσ` on the hetero phylo-mean route): the clamp lives on those fitted
# values, not on the βσ coordinates, so a slope can be interior while some
# observations sit on the family's bound. A coordinate (or observation) at its
# clamp makes the objective flat there while the gradient is not, so the
# gradient-difference Hessian is undefined and the route falls back to the
# value-based (known-noisy) `_finite_hessian`.
function _se_hessian_path(θ̂; sd = (), disp = (), disp_bound::Real = 4.0, sd_lo::Real = -8.0,
                          eta = nothing)
    eta_hit = eta !== nothing &&
        _clamp_active(eta, eachindex(eta); lo = -disp_bound, hi = disp_bound)
    (_clamp_active(θ̂, sd; lo = sd_lo, hi = 3.0) ||
     _clamp_active(θ̂, disp; lo = -disp_bound, hi = disp_bound) ||
     eta_hit) ? :value : :gradient
end

# Real bound of log sigma for each family routed through `_crossed_mean_laplace_nuisance_fg`,
# listed explicitly: a new family has no entry and errors here rather than inheriting a bound
# it was never checked against. Tweedie uses logsigma raw (only the fg's own [-8, 8] clamp
# applies); the others build their aux through `clamp(-2 * logsigma, -8, 8)`, i.e. [-4, 4].
_dispersion_clamp(::Val{:nb2_fixed}) = 4.0
_dispersion_clamp(::Val{:gamma_fixed}) = 4.0
_dispersion_clamp(::Val{:beta_fixed}) = 4.0
_dispersion_clamp(::Val{:betabinomial_fixed}) = 4.0
_dispersion_clamp(::Val{:tweedie_fixed}) = 8.0
# Hetero phylo-mean kinds: same family bounds as the `_fixed` twins. `aux_from`
# still clamps `-2 ησ` to [-8, 8], i.e. ησ to [-4, 4]. Listed explicitly so a
# new hetero kind errors here rather than inheriting a catch-all (J3a review).
_dispersion_clamp(::Val{:nb2_hetero}) = 4.0
_dispersion_clamp(::Val{:gamma_hetero}) = 4.0
_dispersion_clamp(::Val{:beta_hetero}) = 4.0
# The same band as a `(lo, hi)` record for `_record_clamps!` (#1796).
_kind_sigma_clamp(k::Val) = (-_dispersion_clamp(k), _dispersion_clamp(k))
_kind_sigma_clamp(::Val{:zeroonebeta_fixed}) = (-4.0, 4.0)
_dispersion_clamp(k::Val) = throw(ArgumentError(
    "_dispersion_clamp: no log-dispersion bound registered for family kind $(typeof(k).parameters[1]); " *
    "add one before routing it through a Laplace SE path"))

# The fallback must not be silent: the reported SEs of such a fit come from the noisy stencil.
_warn_value_hessian(context::AbstractString) =
    @warn("$context vcov: a variance or dispersion coordinate sits at its clamp, so the " *
          "gradient-difference Hessian is not defined; falling back to the value-based " *
          "finite-difference Hessian. Its standard errors are known to be noisy (inner-solve " *
          "noise / h^2); treat them with caution.")

# A log-SD this small (sd < ~1e-3 of the residual scale) is a variance collapse:
# the marginal is flat in that coordinate, the gradient-difference Hessian is
# singular, and the value-based path plus the singular-vcov guard owns that case.
const _SE_LOGSD_LO = -7.0

# Single `_se_grad`: the #1099 / J3e tolerance ladder. #1099 lands first; this
# PR keeps that one definition and does not add a second copy. Callers pass
# `fgtight(θ, tol)`.
# Adapt a route's tight, cold-started `fg(θ, tol) -> (val, grad, b, ok)` into the
# in-place `grad!(Gout, θ)` that `_finite_hessian_from_gradient` differences.
# Walks `_SE_MODE_TOLS`. A failed inner solve at every rung becomes NaN, which
# the helper turns into an all-NaN vcov.
_se_grad(fgtight) = function (Gout, θ)
    for tol in _SE_MODE_TOLS
        _, g, _, ok = fgtight(θ, tol)
        if ok
            Gout .= g
            prev = _SE_MODE_TOL_USED[]
            _SE_MODE_TOL_USED[] = isnan(prev) ? Float64(tol) : max(prev, Float64(tol))
            return Gout
        end
    end
    Gout .= NaN
    return Gout
end

# The 1e-8 rung of `_SE_MODE_TOLS` is a last resort: a NaN vcov is worse, but the
# inner solve is looser than the usual SE path. Warn once per Hessian (the
# caller reads `_SE_MODE_TOL_USED`). Silent inside bootstrap / profile refits.
function _warn_se_mode_fallback(context::AbstractString, tol::Real)
    (isfinite(tol) && tol == last(_SE_MODE_TOLS)) || return nothing
    get(task_local_storage(), :drm_quiet_boundary, false) === true && return nothing
    @warn("$context vcov: the SE inner mode solve could not reach $(first(_SE_MODE_TOLS)) and fell back to $tol. Standard errors still use the exact gradient, but the inner solve is looser than the usual SE path.")
    return nothing
end

# Run-off guard for `_fit_crossed_mean_laplace_nuisance` (issue #1088).
#
# θ = [β; log-dispersion; log SD₁; log SD₂]. Past its clamp a coordinate no longer changes
# the objective, but the analytic gradient there is evaluated at the clamped value and is
# NOT zero. On the #1088 NB2 sets (size ≈ 0.002) the MoM start is capped at size 0.5 and the
# start gradient is ~3e3, so LBFGS's first, unscaled step lands at log sigma ≈ 3021 and log
# SDs ≈ 616 / 687. The objective there (1034) is below the start's (2980), so the line search
# accepts it; the next line search fails on the flat objective with a non-zero gradient.
# drmTMB's optimum (426.1) is reached inside the box (its log SDs, -64 and -8.3, sit on the
# flat lower side, where the clamped objective equals its value at -8).
#
# Only the UPPER side counts as a run-off: there the family degenerates (NB2 size, Gamma
# shape, Beta precision -> 0, Tweedie dispersion -> inf, or a random-effect SD > e^3 on the
# link scale). With at least one non-degenerate observation (NB2 / Tweedie y > 0, Gamma / Beta
# any y, BetaBinomial 0 < y < n) the likelihood falls to -inf there, so an end point past the
# upper clamp is a run-off. On degenerate data (all-or-none BetaBinomial, all-zero Tweedie)
# the supremum itself lies past the clamp; the reported value is then the clamp, not an
# estimate, and is flagged the same way. The lower side (Poisson / no-dispersion limit,
# variance collapse) is a legitimate boundary, handled as before (#422, #959). Returns the
# descriptions of the coordinates past an upper clamp, or `nothing`.
function _nuisance_runoff(θ, pμ::Int, disp_bound::Real; sd_hi::Real = 3.0, tol::Real = 1e-6)
    all(isfinite, θ) || return ["a non-finite estimate"]
    hits = String[]
    θ[pμ+1] > disp_bound + tol &&
        push!(hits, "log-dispersion (log sigma) = $(round(θ[pμ+1]; sigdigits = 5)) past its upper clamp $(disp_bound)")
    for k in (pμ + 2):length(θ)
        θ[k] > sd_hi + tol &&
            push!(hits, "random-effect log SD = $(round(θ[k]; sigdigits = 5)) past its upper clamp $(sd_hi)")
    end
    return isempty(hits) ? nothing : hits
end

# Re-fit inside the box where the objective depends on every coordinate and the analytic
# gradient is its derivative: log-dispersion in [-disp_bound, disp_bound], log SDs in
# [-8, 3] (the clamps of `_crossed_mean_laplace_nuisance_fg` / `aux_from`). Bounding only the
# upper side is not enough: the collapsed log SDs then run off downwards (to ~ -1e9 on the
# #1088 sets) and the search misses an interior SD. Returns the Optim result, or `nothing`.
function _crossed_nuisance_box_refit(nll, grad!, θ0, pμ::Int, disp_bound::Real, g_tol;
                                     counter = _CROSSED_NUISANCE_BOX_REFITS)
    counter[] += 1
    np = length(θ0)
    lo = fill(-Inf, np); hi = fill(Inf, np)
    lo[pμ+1] = -disp_bound; hi[pμ+1] = disp_bound
    lo[(pμ + 2):np] .= -8.0; hi[(pμ + 2):np] .= 3.0
    θs = clamp.(θ0, lo .+ 0.1, hi .- 0.1)          # Fminbox needs an interior start
    # A failed inner solve reports a NaN gradient (#1093) so a fit is never called converged
    # on it. Fminbox's Hager-Zhang line search asserts a finite slope and would throw, losing
    # the whole re-fit, so inside this search only a non-finite gradient is zeroed (the value
    # there is the 1e18 sentinel, so no step is taken towards it). The caller still reads
    # convergence from the unwrapped `grad!` at the adopted point.
    grad_finite!(Gout, θ) = (grad!(Gout, θ); all(isfinite, Gout) || fill!(Gout, 0.0); Gout)
    return try
        od = Optim.OnceDifferentiable(nll, grad_finite!, θs)
        Optim.optimize(od, lo, hi, θs, Optim.Fminbox(Optim.LBFGS()),
                       Optim.Options(g_tol = g_tol, outer_iterations = 20, iterations = 250))
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
end

# A fit that still ends past an upper clamp has no usable estimate there; say so (silent
# inside bootstrap / profile refits, like the other boundary warnings).
function _warn_nuisance_runoff(context::AbstractString, hits; refit_tried::Bool = true)
    get(task_local_storage(), :drm_quiet_boundary, false) === true && return nothing
    @warn "drm ($context): the fit ended past an upper clamp (" * join(hits, "; ") *
          "). The objective is flat there, so these values are not estimates: either the " *
          "optimiser ran off, or the data are degenerate (e.g. all-or-none BetaBinomial " *
          "counts) and the supremum lies past the clamp. The fit is marked converged = " *
          "false; do not use its estimates or standard errors (DRModels.jl #1088). " *
          (refit_tried ? "A re-fit inside the clamp box did not do better. " : "") *
          "Consider rescaling the response or a simpler random-effect structure."
    return nothing
end

# A crossed nuisance fit that ends on the failed-inner-solve sentinel (objective >= 1e17, the
# value the inner-solve failure branches return as 1e18) has no estimate at all: the optimiser
# never left a point where the Laplace mode solve fails, so nothing ran past a clamp and
# `_warn_nuisance_runoff` stays silent (#1142). This is a separate message from the NaN-vcov one
# and does not touch the optimiser, the estimates or the converged flag (which
# `_laplace_outer_converged` already sets to false at nll >= 1e17).
function _warn_crossed_nuisance_failed(context::AbstractString, nllhat::Real)
    get(task_local_storage(), :drm_quiet_boundary, false) === true && return nothing
    @warn "drm ($context): the fit failed. The objective ended on the failed-inner-solve " *
          "sentinel (" * string(nllhat) * "), so the Laplace mode solve failed at the " *
          "point the optimiser stopped and there is no usable estimate. The fit is marked " *
          "converged = false; do not use its estimates or standard errors (DRModels.jl #1142). " *
          "Consider rescaling the response or a simpler random-effect structure."
    return nothing
end

# ---------------------------------------------------------------------------
# Boundary polish for a collapsed variance component (issue #422).
#
# When the structured SD collapses, the outer objective goes FLAT in `log_sd`:
# measured on the issue's fixture, nll at log_sd = -12.3 and at -81.6 are
# identical to TWELVE DIGITS. LBFGS chases that flat direction to -81 and stops
# there on the gradient norm, leaving the REMAINING coordinates (chiefly the
# scale intercept) short of their conditional optimum -- ~7e-05 of nll on the
# recorded case, which is what a parity harness sees as a near-tolerance failure
# against native drmTMB.
#
# The fix is to stop chasing the flat direction: freeze `log_sd` at a floor where
# the objective is already indistinguishable, then re-optimise the rest
# conditionally. Adopted ONLY if it strictly lowers the objective, so it can
# never make a fit worse; ties keep the original so behaviour stays stable.
#
# PRECONDITION: `log_sd` is the LAST coordinate. Only applied at the routes whose
# trailing `:resd` block is a single coordinate -- several routes in this file
# carry q>=2 variance blocks where that is false, and they are deliberately left
# alone.
const _LAPLACE_LOG_SD_FLOOR = log(1e-6)

function _laplace_boundary_polish(nll, grad!, θ̂, nllhat; iterations::Int = 100)
    length(θ̂) >= 2 || return (θ̂, nllhat)
    θ̂[end] < _LAPLACE_LOG_SD_FLOOR || return (θ̂, nllhat)
    k = length(θ̂) - 1
    floor_sd = _LAPLACE_LOG_SD_FLOOR
    sub_nll(v) = nll(vcat(v, floor_sd))
    function sub_grad!(Gout, v)
        gfull = zeros(eltype(Gout), k + 1)
        grad!(gfull, vcat(v, floor_sd))
        Gout .= @view gfull[1:k]
        return Gout
    end
    return try
        v0 = θ̂[1:k]
        odv = Optim.OnceDifferentiable(sub_nll, sub_grad!, v0)
        resv = Optim.optimize(odv, v0, Optim.LBFGS(),
                              Optim.Options(iterations = iterations))
        θnew = vcat(Optim.minimizer(resv), floor_sd)
        nnew = nll(θnew)
        (isfinite(nnew) && nnew < nllhat) ? (θnew, nnew) : (θ̂, nllhat)
    catch err
        err isa InterruptException && rethrow()   # a Ctrl-C must stop the fit (#1705)
        (θ̂, nllhat)
    end
end

# The reported `converged` flag answers a FIXED, scale-invariant question --
# is the mean per-observation gradient small at the optimum -- rather than "did
# the optimiser meet whatever tolerance it was asked for". Two prior designs
# failed here (#491): an n-independent absolute limit got HARDER to pass as n
# grew (gfinal is the gradient of the SUMMED penalized marginal NLL, so its
# norm scales with n while the limit did not), and short-circuiting on
# `Optim.converged(res)` made the flag ANTI-correlated with care -- a loose
# g_tol makes Optim's own criterion trivially satisfiable, so g_tol = 10.0
# reported converged at relative gradient 1.18e-03 while the default g_tol =
# 1e-8 reported NOT converged at 1.39e-07. Measured separation on this path:
# careful fits sit at 1.2e-07..1.5e-07, deliberately sloppy ones at ~1e-03, so
# 1e-6 has orders of magnitude of margin on both sides (owner decision
# 2026-08-27, D-179 #1). A fit that genuinely met a tight optimiser tolerance
# passes this check a fortiori, so no short-circuit is needed; `res` and
# `g_tol` stay in the signature so the eight call sites and their tests do not
# churn on a reporting-policy change.
const _LAPLACE_OUTER_RELTOL = 1e-6

function _laplace_outer_converged(res, nllhat, gfinal, θ, n::Int, g_tol)
    isfinite(nllhat) && nllhat < 1e17 || return false
    return norm(gfinal, Inf) / max(n, 1) <= _LAPLACE_OUTER_RELTOL
end

# Boundary restarts for the structured intercept-and-slope (q2) Laplace fitters.
#
# When a coefficient SD is weakly identified the Laplace likelihood in its SD
# coefficients has a flat ridge running to the boundary (SD -> 0) and more than
# one stationary point. L-BFGS from the single default start slides down the ridge
# and stops at the boundary point, which is a genuine stationary point and so
# reports convergence, although a better interior point exists. Examples (drmTMB
# reaches the interior point from its own start, and the objective at its estimate
# evaluated by Julia equals its log-likelihood to 1e-8): NB2 phylo seed 55 of the
# scale-extension study, -1637.42187 against -1637.42077; Binomial phylo seed 5 and
# spatial seed 28 of the weak-probe family, 0.015 and 0.008 below. The interior
# optima have a slope SD that varies strongly across groups (|z1 coefficient| near
# 2); every start with a constant slope SD (z1 coefficient 0) ends on the ridge.
# Remedy: only when the first fit ends near the boundary (a fitted group SD below
# `_Q2_BOUNDARY_SD`) or has not met the outer gradient test, run L-BFGS again from
# the alternative starts in `_Q2_ALT_STARTS` (constant SDs, and slope SDs that rise
# or fall by a factor e^2 across the range of each slope-SD predictor) and keep an
# alternative only if (same convergence status) its objective is lower by more than
# 1e-5; (alternative converged, incumbent not) its objective is no more than 1e-5
# higher, the objective being noisy at that level near rho = +-1; (alternative
# unconverged, incumbent converged) its objective is lower by more than `big_gain` (default 1e-3;
# the Binomial independent-term route passes 1.0, see `_BINOMIAL_INDEP_BIG_GAIN`), so a
# converged fit is not exchanged for a marginally lower unconverged point. A fit
# whose first optimum is kept is returned with the warm-start buffer `last_b`
# exactly as the first run left it: THIS helper never alters a fit it keeps. That is
# not a claim about a whole route versus an earlier release: the separate noise-floor
# acceptance in `_binomial_animal_q2_mode` changes the inner solve itself, and moved
# Binomial "weak" coefficients by up to 0.28 on fits that never restart.
# With `info = Ref{Any}()` the helper records what it did (`ran`, `winner`: 0 = the
# default start, k = k-th entry of `_Q2_ALT_STARTS`, `gain` = objective decrease over
# the first run, `flipped` = convergence status changed); it never affects the choice.
#   run_from(theta0) -> Optim result      start_from(sd0, sd1, het) -> theta0
#   sd_min(theta)    -> smallest fitted group SD      converged(result) -> Bool
const _Q2_BOUNDARY_SD = 0.05
const _Q2_ALT_STARTS = ((0.2, 0.1, 0), (0.7, 0.7, 0),
                        (0.4, 0.22, -1), (0.4, 0.22, 1), (0.4, 0.05, -1), (0.4, 0.05, 1))
# NB2 spatial `sd-z`: the second interior mode differs from the default one by the sign of
# the z coefficient of the INTERCEPT SD, so these starts tilt both SD blocks (sd0, sd1, het1, het0).
const _NB2_SPATIAL_ALT_STARTS = Tuple((0.4, 0.22, h1, h0) for h1 in (-1, 1) for h0 in (-1, 1))
const _Q2_RESTART_GAIN = 1e-5
const _Q2_RESTART_BIG_GAIN = 1e-3   # what an unconverged alternative must gain over a converged fit

# Alternative start: constant SDs `sd0`, `sd1` (log scale intercepts of the two SD
# blocks); with `het = +-1` the non-intercept coefficients of the slope-SD block are
# set to het * 2 / max|column|, so the slope SD varies by e^4 over the predictor range.
# `Zs` are the group-level SD designs, `ranges` the theta ranges of the two blocks.
function _q2_alt_theta(theta0, ranges, Zs, sd0, sd1, het, het0 = 0)
    th = copy(theta0)
    th[ranges[1]] .= Zs[1] \ fill(log(sd0), size(Zs[1], 1))
    th[ranges[2]] .= Zs[2] \ fill(log(sd1), size(Zs[2], 1))
    if het0 != 0   # the same tilt for the INTERCEPT-SD block (opt-in: NB2 spatial `sd-z`)
        for j in 2:size(Zs[1], 2)
            th[ranges[1][j]] = het0 * 2 / max(maximum(abs, view(Zs[1], :, j)), eps())
        end
    end
    if het != 0
        for j in 2:size(Zs[2], 2)
            th[ranges[2][j]] = het * 2 / max(maximum(abs, view(Zs[2], :, j)), eps())
        end
    end
    return th
end

function _q2_boundary_restarts(run_from, last_b, result, start_from, sd_min, converged; info = nothing,
                               force::Bool = false, big_gain::Real = _Q2_RESTART_BIG_GAIN,
                               starts = _Q2_ALT_STARTS)
    snapshot = copy(last_b)
    first_ok = converged(result)
    if !force && first_ok && sd_min(Optim.minimizer(result)) >= _Q2_BOUNDARY_SD
        last_b .= snapshot
        info === nothing || (info[] = (ran = false, winner = 0, gain = 0.0, flipped = false))
        return result
    end
    best, best_f, best_ok, best_b = result, Optim.minimum(result), first_ok, snapshot
    first_f, winner = best_f, 0
    for (k, st) in enumerate(starts)
        last_b .= 0
        r = run_from(start_from(st...))
        f = Optim.minimum(r)
        ok = converged(r)
        gain = best_f - f
        accept = ok == best_ok ? gain > _Q2_RESTART_GAIN :
                 ok ? gain > -_Q2_RESTART_GAIN : gain > big_gain
        if accept
            best, best_f, best_ok, best_b = r, f, ok, copy(last_b)
            winner = k
        end
    end
    last_b .= best_b
    info === nothing || (info[] = (ran = true, winner = winner, gain = first_f - best_f,
                                   flipped = best_ok != first_ok))
    return best
end

function _poisson_fixed_start(y, X)
    p = size(X, 2)
    β = zeros(p)
    β[1] = log(sum(y) / length(y) + eps())
    for _ in 1:25
        η = clamp.(X * β, -30.0, 30.0)
        μ = exp.(η)
        g = Vector(X' * (μ .- y))
        H = Matrix(X' * (μ .* X))
        ch = cholesky(Symmetric(H); check = false)
        issuccess(ch) || return β
        step = ch \ g
        β .-= step
        norm(step) <= 1e-8 * (1 + norm(β)) && break
    end
    return β
end

# Fitted-row modes for `fitted(fit)` on the single-`phylo(1 | g)` Laplace routes. `mode_at(θ, b0)`
# is the SAME inner-mode evaluation the Laplace objective uses (the family `*_fg` function with its
# default settings, `grad = false`), called once at the final θ̂ and warm-started from the objective's
# last mode `last_b`. It returns `(val, b, ok)`. The record never touches `last_b`, the fit's values
# or its closures. Row i loads latent `b[leaf_node[i]]` (identity loading on the link scale).
function _record_laplace_modes!(scales::AbstractDict, mode_at, θ̂, last_b, leaf_node)
    delete!(scales, :cond_fit_failed); delete!(scales, :cond_fit_eta_re)
    _, b, ok = mode_at(θ̂, copy(last_b))
    if !ok
        _, b, ok = mode_at(θ̂, zeros(length(last_b)))
    end
    ok || (scales[:cond_fit_failed] = [1.0]; return scales)
    return _record_cond_fit!(scales, b[leaf_node])
end

function _poisson_phylo_setup(tree, labels)
    phy = tree isa AugmentedPhy ? tree : augmented_phy(tree)
    # #996: these routes keep raw branch lengths too, so `sd_phylo` is on the
    # tree-height-dependent scale exactly as on the Gaussian routes; give the
    # same one-time warning they give (it was missing on every non-Gaussian
    # phylo route).
    _warn_if_tree_not_unit_height(phy)
    keep = setdiff(1:phy.n_total, [phy.root_index])
    q = length(keep)
    Q = phy.Q_topology[keep, keep]
    pos = Dict(node => i for (i, node) in enumerate(keep))
    leaf_pos = [pos[phy.leaf_indices[i]] for i in 1:phy.n_leaves]
    by_name = Dict(phy.leaf_names[i] => leaf_pos[i] for i in 1:phy.n_leaves)

    leaf_node = Vector{Int}(undef, length(labels))
    matched_names = true
    @inbounds for i in eachindex(labels)
        key = string(labels[i])
        if haskey(by_name, key)
            leaf_node[i] = by_name[key]
        else
            matched_names = false
            break
        end
    end
    matched_names && return Q, leaf_node, phy

    numeric_labels = true
    @inbounds for i in eachindex(labels)
        li = labels[i]
        if li isa Real && isinteger(li) && 1 <= Int(li) <= phy.n_leaves   # Float64 codes from R too (#1026)
            leaf_node[i] = leaf_pos[Int(li)]
        else
            numeric_labels = false
            break
        end
    end
    numeric_labels && return Q, leaf_node, phy

    # #1026: labels that carry names but do not all match tip names are refused;
    # only purely numeric codes fall through to the positional match below.
    _refuse_unmatched_tip_labels(labels, phy.leaf_names)
    gidx, G = _group_index(labels)
    G == phy.n_leaves ||
        error("phylo labels must match tree tip names, integer tip indices, or have one level per tree tip")
    @inbounds for i in eachindex(labels)
        leaf_node[i] = leaf_pos[gidx[i]]
    end
    return Q, leaf_node, phy
end

# #996: the non-Gaussian phylo(1 | g) Laplace routes fit `b ~ N(0, σ_b² Q⁻¹)` on the
# raw branch-length tree, so tip i has prior variance σ_b² · C_ii with
# C_ii = (Q⁻¹)_ii, not σ_b². `fit.means` on these routes is the population-level
# mean `g⁻¹(Xβ̂)` (no BLUPs), so the quantile residual needs only this diagonal.
# `DrmFit` has no slot for it, so it rides on `fit.ranef` as this carrier (as the
# Gaussian routes' `LocOnlyRanef` does). It holds no conditional modes: `ranef(fit)`
# treats it like `nothing`.
struct PhyloTipVariance
    tipvar::Vector{Float64}     # C_ii for each data row, raw branch-length scale
end

# The diagonal lies in the Cholesky pattern, so the Takahashi selected inverse
# gives it exactly in O(nnz(L)) (the idiom of `_loconly_row_tip_variance`).
function _with_phylo_tipvar(fit::DrmFit, Q, leaf_node)
    d = takahashi_diag(cholesky(Symmetric(Q)))
    return _withranef(fit, PhyloTipVariance(d[leaf_node]))
end

function _sparse_trace_product(A, B)
    rows = rowvals(B)
    vals = nonzeros(B)
    s = 0.0
    @inbounds for col in 1:size(B, 2)
        for ptr in nzrange(B, col)
            s += vals[ptr] * A[rows[ptr], col]
        end
    end
    return s
end

function _poisson_phylo_mode(y, η0, leaf_node, Q, logσ; b0 = nothing,
                             maxiter::Int = 60, tol::Real = 1e-8, weights = nothing)
    q = size(Q, 1)
    b = b0 === nothing ? zeros(q) : copy(b0)
    invσ2 = exp(-2 * logσ)

    function joint_no_const(bb)
        s = zero(eltype(bb))
        @inbounds for i in eachindex(y)
            η = clamp(η0[i] + bb[leaf_node[i]], -30.0, 30.0)
            s += (weights === nothing ? 1.0 : weights[i]) * (exp(η) - y[i] * η)
        end
        return s + 0.5 * invσ2 * dot(bb, Q * bb)
    end

    ch = nothing
    iters = 0
    for iter in 1:maxiter
        iters = iter
        T = eltype(b)
        grad = zeros(T, q)
        diagH = zeros(Float64, q)
        @inbounds for i in eachindex(y)
            li = leaf_node[i]
            η = clamp(η0[i] + b[li], -30.0, 30.0)
            μ = exp(η)
            wi = weights === nothing ? 1.0 : weights[i]      # prior weight: row log-lik multiplier
            grad[li] += wi * (μ - y[i])
            diagH[li] += wi * μ
        end
        grad .+= invσ2 .* (Q * b)
        Hmat = invσ2 .* Q + spdiagm(0 => diagH)
        ch = cholesky(Symmetric(Hmat); check = false)
        issuccess(ch) || return b, ch, iters, false
        step = ch \ grad
        sn = norm(step)
        sn <= tol * (1 + norm(b)) && return b, ch, iters, true

        # The Poisson phylo joint is strictly convex in b (convex data term + PD
        # prior). Once inside the quadratic-convergence basin (small step) the
        # full Newton step is contractive, but a backtracking line search there
        # STALLS on rounding-level decreases — it cannot verify the tiny strict
        # improvement, so it would exhaust and leave the mode only loosely
        # converged (~1e-6), which then shows up as finite-difference noise in the
        # marginal gradient. So in the basin take the FULL Newton step (driving
        # the mode to ~`tol`); use the safeguarded line search only far from the
        # mode, where for a convex objective it is guaranteed to find a decrease.
        if sn <= 1e-3 * (1 + norm(b))
            b = b .- step
        else
            f0 = joint_no_const(b)
            α = 1.0
            accepted = false
            while α >= 1e-4
                trial = b .- α .* step
                if joint_no_const(trial) <= f0
                    b = trial
                    accepted = true
                    break
                end
                α *= 0.5
            end
            accepted || return b, ch, iters, false
        end
    end
    # Cap exhausted without the step meeting `tol` (#1024): `b` is not the mode
    # and `ch` factors the Hessian at the previous iterate, so report failure
    # and let the caller take its non-finite-objective sentinel path.
    return b, ch, iters, false
end

"""
    _poisson_phylo_laplace_fg(y, Xμ, leaf_node, Q, logdetQ, lf, θ; grad, b0, newton_tol, newton_maxiter)

Module-level f/g evaluation of the Poisson phylogenetic-Laplace marginal NLL at a
single θ, used both by `_fit_poisson_phylo_laplace` and by the standing
FD-vs-analytic gradient gate (#165). Hoisting it out of the fit closure lets the
gate drive a *controlled, tightly-converged, warm-started* inner mode (the same
recipe `marginal_and_exact_grad` / the q4 Q-gate use to reach ≤ 1e-6).

The marginal is

    L(θ) = data(b̂) + ½ σ⁻² b̂'Q b̂ + q logσ − ½ logdet Q + ½ logdet H,
    H = σ⁻² Q + diag(Σ_{i∈leaf} μ_i).

Because b̂ solves ∂(data+prior)/∂b = 0, the total θ-gradient is the explicit part
(b̂ frozen) plus the implicit logdet correction through
db̂/dθ = −H⁻¹ ∂²(data+prior)/∂b∂θ. For Poisson the data Hessian weight and its
η-derivative coincide (d²ℓ = d³ℓ = μ), so a single μ drives both the logdet trace
and the cross term — this is the family-specific third-derivative term the IFT
introduces. Returns `(val[, grad], b, ok)`; on a non-PD inner solve `ok = false`.
"""
function _poisson_phylo_laplace_fg(y, Xμ, leaf_node, Q, logdetQ, lf, θ;
                                   grad::Bool = false, b0 = nothing,
                                   newton_tol::Real = 1e-10, newton_maxiter::Int = 60,
                                   raw_scales::Bool = false, offset = nothing, weights = nothing)
    # newton_tol was 1e-8 until 2026-08-26. That is tight enough for coefficients
    # and logLik (parity ~1e-8) but NOT for the SECOND-derivative quantity: the
    # inner mode's residual error propagates into the Hessian, and therefore into
    # every reported SE. Measured on the Poisson relmat cell against native TMB:
    #     newton_tol   SE(beta0) gap vs TMB
    #        1e-6           5.6 %
    #        1e-8           1.29 %      <- the old default
    #        1e-10          1.1e-05
    # Two to three orders, at NO extra iteration cost (newton_maxiter unchanged at
    # 60; the solve simply stops later). The control that rules out a "different
    # information convention" explanation: Gaussian shares the identical
    # downstream _finite_hessian/_vcov_from_hessian pipeline and shows NO gap
    # (3.4e-07), so the divergence is the inner solve, not the outer machinery.
    n = length(y)
    pμ = length(θ) - 1
    q = size(Q, 1)
    βμ = θ[1:pμ]
    # `raw_scales = true` (the ordinary `marginal = :Laplace` route) evaluates
    # the objective at the raw log-SD, so value and analytic gradient describe
    # the same function everywhere, as TMB's does. Default: unchanged clamp.
    logσ = raw_scales ? θ[pμ+1] : clamp(θ[pμ+1], -8.0, 3.0)
    invσ2 = exp(-2 * logσ)
    η0 = Xμ * βμ
    # #941: a known offset (coefficient fixed at 1) shifts η only; it is constant
    # in θ and b, so every derivative below is unchanged.
    offset === nothing || (η0 = η0 .+ offset)
    b, ch, _, ok = _poisson_phylo_mode(y, η0, leaf_node, Q, logσ;
                                       b0 = b0, tol = newton_tol, maxiter = newton_maxiter,
                                       weights = weights)
    if !ok
        return grad ? (1e18, fill(NaN, length(θ)), b, false) : (1e18, b, false)
    end

    data = zero(eltype(θ))
    gradβ_raw = zeros(eltype(θ), pμ)
    μstore = Vector{eltype(θ)}(undef, n)
    @inbounds for i in eachindex(y)
        η = clamp(η0[i] + b[leaf_node[i]], -30.0, 30.0)
        μ = exp(η)
        wi = weights === nothing ? 1.0 : weights[i]          # prior weight (drmTMB `weights`)
        μstore[i] = wi * μ                                   # weighted data curvature (d²ℓ = d³ℓ = w·μ)
        data += wi * (μ - y[i] * η + lf[i])
        r = wi * (μ - y[i])
        for k in 1:pμ
            gradβ_raw[k] += Xμ[i, k] * r
        end
    end
    Qb = Q * b
    prior = 0.5 * invσ2 * dot(b, Qb)
    val = data + prior + q * logσ - 0.5 * logdetQ + 0.5 * logdet(ch)
    grad || return val, b, true

    S = takahashi_selinv(ch)
    hd = diag(S)
    traceSQ = _sparse_trace_product(S, Q)
    tlogdet = zeros(eltype(θ), q)
    crossβ = zeros(eltype(θ), q, pμ)
    gβ = gradβ_raw
    @inbounds for i in eachindex(y)
        li = leaf_node[i]
        μi = μstore[i]
        lever = hd[li]
        μlever = μi * lever
        tlogdet[li] += μlever
        adj = 0.5 * μlever
        for k in 1:pμ
            xik = Xμ[i, k]
            gβ[k] += xik * adj
            crossβ[li, k] += μi * xik
        end
    end
    implicit = ch \ tlogdet
    @inbounds for k in 1:pμ
        gβ[k] -= 0.5 * dot(@view(crossβ[:, k]), implicit)
    end
    Pu = invσ2 .* Qb
    gσ = q - invσ2 * (dot(b, Qb) + traceSQ) + dot(implicit, Pu)
    return val, vcat(gβ, [gσ]), b, true
end

"""
    _fit_poisson_phylo_laplace(fam, y, Xμ, labels, tree, nmμ, grp, g_tol)

Internal sparse-Laplace fitter for `Poisson()` with a phylogenetic random
intercept `phylo(1 | grp)` on the mean. The tree is represented by the
root-conditioned augmented precision, so the latent state has one effect per
non-root tree node and the mode/logdet computations stay sparse.
"""
function _fit_poisson_phylo_laplace(fam::Poisson, y, Xμ, labels, tree, nmμ, grp,
                                    g_tol; se::Bool = true,
                                    polish_iterations::Int = 15,
                                    reml::Bool = false)
    Q, leaf_node, _ = _poisson_phylo_setup(tree, labels)
    fit = _fit_poisson_general_laplace(fam, y, Xμ, Q, leaf_node, nmμ, grp, g_tol;
                                       se = se, polish_iterations = polish_iterations,
                                       reml = reml, record_modes = true)
    return _with_phylo_tipvar(fit, Q, leaf_node)
end

"""
    _general_cov_setup(C, labels) -> (Q, leaf_node)

Resolve a user-supplied per-group covariance/relatedness matrix `C` (G×G, SPD)
to the `(precision Q, leaf_node)` pair the sparse-Laplace spine consumes. `C` is
checked as a positive-definite covariance matrix. This helper's own default
rescales it to a unit-diagonal correlation `R` (prior `b ~ N(0, σ_b² R)`); the
Poisson, NB2 and Gamma relmat/animal routes pass `normalize = false` so `C` enters
as supplied, giving prior covariance `σ_b² C` as in native drmTMB. The helper returns
the matching precision `Q` in either case. `leaf_node` maps each observation to
its group level via [`_group_index`](@ref). Mathematically identical to the phylo
path with the tree precision swapped for an arbitrary PD precision.
"""
function _general_cov_setup(C::AbstractMatrix, labels; normalize::Bool = true)
    gidx, G = _group_index(labels)
    size(C, 1) == size(C, 2) == G ||
        error("covariance matrix must be $(G)×$(G) (the number of `$(length(labels))`-row group levels = $G)")
    Cf = Matrix{Float64}(C)
    d = sqrt.(diag(Cf))
    all(>(0), d) || error("covariance matrix must have a strictly positive diagonal")
    covariance = normalize ? Symmetric(Cf ./ (d * d')) : Symmetric(Cf)
    Rchol = cholesky(covariance; check = false)
    issuccess(Rchol) || error("covariance matrix is not positive definite (identical rows and columns, " *
        "e.g. duplicated individuals, make it singular); merge or remove the duplicated individuals, " *
        "or supply a positive-definite matrix")
    Q = sparse(Symmetric(inv(Rchol)))                   # dense precision, sparse-wrapped
    return Q, gidx
end

"""
    _fit_poisson_relmat_laplace(fam, y, Xμ, C, labels, nmμ, grp, g_tol; se)

Poisson sparse-Laplace fit with a general user-supplied PD covariance `C` on the
mean random intercept (`relmat`/`animal`/`spatial(1 | grp)`). Reuses the verified
phylo Laplace spine via [`_general_cov_setup`](@ref): the only difference from the
phylo route is that the prior precision comes from `C⁻¹` instead of the tree
topology. Exact O(p) gradient and Takahashi log-det derivatives carry over
unchanged.
"""
function _fit_poisson_relmat_laplace(fam::Poisson, y, Xμ, C, labels, nmμ, grp,
                                     g_tol; se::Bool = true,
                                     normalize::Bool = false,
                                     polish_iterations::Int = 15,
                                     reml::Bool = false)
    Q, leaf_node = _general_cov_setup(C, labels; normalize)
    return _fit_poisson_general_laplace(fam, y, Xμ, Q, leaf_node, nmμ, grp, g_tol;
                                        se = se, polish_iterations = polish_iterations,
                                        reml = reml)
end

# Second L-BFGS pass of the structured Poisson sparse-Laplace fit, from the first stop `res_fast`.
# Polish with the analytic gradient: a finite-difference gradient of this flat objective can
# fall under g_tol at the BackTracking stop and end the polish at iteration 0 (sp_poisson_s2:
# analytic |g| 6e-5 there, intercept 2.5e-4 off). Keep it only if it does not raise the
# objective. On a zero-SD boundary fixture (test_bootstrap_*_structured, branch_length = 0.2)
# its first L-BFGS step runs log SD far into the flat region and ends at a higher nll; there,
# fall back to the earlier finite-difference polish, so boundary fits behave as before.
# The same fallback runs when the analytic polish throws (a failed inner solve returns a NaN
# gradient, which the default line search rejects with an error). `res_fast` is returned only
# when the finite-difference polish throws as well.
function _poisson_laplace_polish(nll, grad!, res_fast, g_tol, polish_iterations)
    θp = Optim.minimizer(res_fast)
    opts = Optim.Options(g_tol = g_tol, iterations = polish_iterations)
    rp = try
        Optim.optimize(Optim.OnceDifferentiable(nll, grad!, θp), θp, Optim.LBFGS(), opts)
    catch err
        err isa InterruptException && rethrow(err)
        nothing
    end
    rp !== nothing && Optim.minimum(rp) <= Optim.minimum(res_fast) && return rp
    return try
        Optim.optimize(nll, θp, Optim.LBFGS(), opts)
    catch err
        err isa InterruptException && rethrow(err)
        res_fast
    end
end

# Shared body: Poisson sparse-Laplace fit for an arbitrary precision `Q` and
# observation→latent map `leaf_node`. Driven by the tree route
# (`_fit_poisson_phylo_laplace`) and the general-covariance route
# (`_fit_poisson_relmat_laplace`); see those for the two front ends.
function _fit_poisson_general_laplace(fam::Poisson, y, Xμ, Q, leaf_node, nmμ, grp,
                                      g_tol; se::Bool = true,
                                      polish_iterations::Int = 15,
                                      reml::Bool = false,
                                      record_modes::Bool = false)
    n = length(y)
    pμ = size(Xμ, 2)
    q = size(Q, 1)
    lf = [_logfactorial(round(Int, yi)) for yi in y]
    qchol = cholesky(Symmetric(Q); check = false)
    issuccess(qchol) || error("phylo(1 | $grp) tree precision is not positive definite after root conditioning")
    logdetQ = logdet(qchol)
    last_b = zeros(q)

    function eval_laplace(θ; grad::Bool = false)
        if grad
            val, g, b, ok = _poisson_phylo_laplace_fg(
                y, Xμ, leaf_node, Q, logdetQ, lf, θ; grad = true, b0 = last_b
            )
            if !ok
                val, g, b, ok = _poisson_phylo_laplace_fg(
                    y, Xμ, leaf_node, Q, logdetQ, lf, θ; grad = true, b0 = zeros(q)
                )
            end
            ok || return 1e18, fill(NaN, length(θ))
            last_b .= b
            return val, g
        else
            val, b, ok = _poisson_phylo_laplace_fg(
                y, Xμ, leaf_node, Q, logdetQ, lf, θ; grad = false, b0 = last_b
            )
            if !ok
                val, b, ok = _poisson_phylo_laplace_fg(
                    y, Xμ, leaf_node, Q, logdetQ, lf, θ; grad = false, b0 = zeros(q)
                )
            end
            ok || return 1e18
            last_b .= b
            return val
        end
    end

    nll(θ) = eval_laplace(θ; grad = false)
    function grad!(Gout, θ)
        _, g = eval_laplace(θ; grad = true)
        Gout .= g
        return Gout
    end

    θ0 = zeros(pμ + 1)
    θ0[1:pμ] .= _poisson_fixed_start(y, Xμ)
    θ0[pμ+1] = log(0.4)
    od = Optim.OnceDifferentiable(nll, grad!, θ0)
    method = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking())
    res_fast = Optim.optimize(od, θ0, method, Optim.Options(g_tol = g_tol, iterations = 250))
    res = polish_iterations > 0 ?
        _poisson_laplace_polish(nll, grad!, res_fast, g_tol, polish_iterations) : res_fast
    θ̂ = Optim.minimizer(res)
    nllhat = nll(θ̂)
    θ̂, nllhat = _laplace_boundary_polish(nll, grad!, θ̂, nllhat)   # issue #422
    gfinal = zeros(length(θ̂))
    grad!(gfinal, θ̂)
    converged = _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol)
    V = if se
        Hθ = if _se_hessian_path(θ̂; sd = (pμ + 1):(pμ + 1), sd_lo = _SE_LOGSD_LO) === :value
            _warn_value_hessian("sparse-Laplace Poisson (general covariance)")
            _finite_hessian(nll, θ̂; h = _fd_hessian_step(n))
        else
            _finite_hessian_from_gradient(
                _se_grad((θ, tol) -> _poisson_phylo_laplace_fg(
                    y, Xμ, leaf_node, Q, logdetQ, lf, θ; grad = true, b0 = zeros(q),
                    newton_tol = tol, newton_maxiter = _SE_MODE_MAXITER)),
                θ̂; context = "sparse-Laplace Poisson (general covariance)")
        end
        _vcov_from_fd_hessian(Hθ; context = "sparse-Laplace Poisson (general covariance)")
    else
        fill(NaN, length(θ̂), length(θ̂))
    end
    blocks = [:mu => 1:pμ, :resd => (pμ+1):(pμ+1)]
    names = [:mu => nmμ, :resd => [String(grp)]]
    means = Dict(:mu => exp.(Xμ * θ̂[1:pμ]))
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict{Symbol,Vector{Float64}}()
    mode_at = (θ, b0) -> _poisson_phylo_laplace_fg(y, Xμ, leaf_node, Q, logdetQ, lf, θ; grad = false, b0 = b0)
    record_modes && _record_laplace_modes!(scales, mode_at, θ̂, last_b, leaf_node)   # for `fitted(fit)`
    fit = DrmFit(fam, blocks, names, θ̂, Matrix(V), -nllhat, n, converged, means, obs, scales)
    _warn_laplace_clamp(fit)   # #959: say when a clamp is active
    fit = _withnll(fit, nll, grad!)
    reml || return fit
    # Opt-in Cox–Reid (#450): same helpers as the Poisson GHQ cell (#443 / #444).
    # This spine already has an analytic `grad!`; wrap it as `grad_fn(θ)`.
    grad_fn = θ -> (g = zeros(length(θ)); grad!(g, θ); g)
    θ̂, conv, ml_nll, reml_nll, _ =
        _glsp_reml_refit_clean(nll, grad_fn, θ̂, pμ; ml_converged = converged)
    reml_obj, reml_grad! = _glsp_reml_objective_and_gradient(nll, grad_fn, pμ)
    V = _glsp_reml_vcov(grad_fn, θ̂, pμ)
    means = Dict(:mu => exp.(Xμ * θ̂[1:pμ]))
    record_modes && _record_laplace_modes!(scales, mode_at, θ̂, last_b, leaf_node)   # at the REML θ̂
    fit = DrmFit(fam, blocks, names, θ̂, Matrix(V), -ml_nll, n, conv, means, obs, scales)
    return _withreml(_withnll(fit, reml_obj, reml_grad!), -reml_nll, -ml_nll)
end

function _phylo_mean_mode(kind, aux, η0, leaf_node, Q, logσ; b0 = nothing,
                          maxiter::Int = 60, tol::Real = 1e-8)
    q = size(Q, 1)
    b = b0 === nothing ? zeros(q) : copy(b0)
    invσ2 = exp(-2 * logσ)

    function joint(bb)
        s = zero(eltype(bb))
        @inbounds for i in eachindex(η0)
            η = η0[i] + bb[leaf_node[i]]
            s += _laplace_value(kind, aux, i, η)
        end
        return s + 0.5 * invσ2 * dot(bb, Q * bb)
    end

    ch = nothing
    iters = 0
    for iter in 1:maxiter
        iters = iter
        T = eltype(b)
        grad = zeros(T, q)
        diagH = zeros(Float64, q)
        all_w_nonneg = true
        @inbounds for i in eachindex(η0)
            li = leaf_node[i]
            η = η0[i] + b[li]
            r, w = _laplace_d12(kind, aux, i, η)
            grad[li] += r
            diagH[li] += w
            w < 0 && (all_w_nonneg = false)
        end
        grad .+= invσ2 .* (Q * b)
        Hmat = invσ2 .* Q + spdiagm(0 => diagH)
        ch = cholesky(Symmetric(Hmat); check = false)
        issuccess(ch) || return b, ch, iters, false
        step = ch \ grad
        sn = norm(step)
        sn <= tol * (1 + norm(b)) && return b, ch, iters, true

        # Mirror the `_poisson_phylo_mode` basin fix: once inside the
        # quadratic-convergence basin (small step) the backtracking line search
        # STALLS on rounding-level decreases, leaving the mode only loosely
        # converged (~1e-6) and polluting the marginal FD gradient. Where the
        # data-term Hessian weights are all nonnegative the joint is locally
        # convex (binomial/nb2/gamma data terms have w ≥ 0 everywhere), so the
        # full Newton step in the basin is safe and drives the mode to ~`tol`.
        # For a family whose data weight can go negative (e.g. beta's d² is not
        # sign-definite) we fall back to the safeguarded line search — never an
        # unsafe full step.
        if all_w_nonneg && sn <= 1e-3 * (1 + norm(b))
            b = b .- step
        else
            f0 = joint(b)
            α = 1.0
            accepted = false
            # Rounding slack (#1093): near the mode the true decrease is below
            # the floating-point resolution of a joint worth hundreds of nats,
            # so a strict `<=` rejects every step and the search reports failure
            # at a point that is already the mode to ~1e-9.
            slack = 8 * eps(Float64) * (1 + abs(f0))
            while α >= 1e-4
                trial = b .- α .* step
                if joint(trial) <= f0 + slack
                    b = trial
                    accepted = true
                    break
                end
                α *= 0.5
            end
            if !accepted
                # `ch` succeeded, so the Hessian is positive definite and the
                # Newton step is a descent direction. Once that step is tiny we
                # are inside the quadratic basin and the objective cannot resolve
                # it: take it in full rather than fail closed.
                sn <= 1e-6 * (1 + norm(b)) || return b, ch, iters, false
                b = b .- step
            end
        end
    end
    # Cap exhausted without the step meeting `tol` (#1024): `b` is not the mode
    # and `ch` factors the Hessian at the previous iterate, so report failure
    # and let the caller take its non-finite-objective sentinel path.
    return b, ch, iters, false
end

function _phylo_mean_laplace_nuisance_fg(kind, aux_from, n::Int, Xμ, leaf_node,
                                         Q, logdetQ, θ; grad::Bool = false,
                                         b0 = nothing, newton_tol::Real = 1e-10,
                                         newton_maxiter::Int = 60,
                                         raw_scales::Bool = false, offset = nothing)
    pμ = length(θ) - 2
    βμ = θ[1:pμ]
    # `raw_scales = true`: no clamp on the dispersion or the RE log-SD (see
    # `_poisson_phylo_laplace_fg`); the caller's `aux_from` must be raw too.
    θσ = raw_scales ? θ[pμ+1] : clamp(θ[pμ+1], -8.0, 8.0)
    logσ = raw_scales ? θ[pμ+2] : clamp(θ[pμ+2], -8.0, 3.0)
    aux = aux_from(θσ)
    η0 = _eta_with_offset(Xμ, βμ, offset)       # #938: a known offset shifts η only
    b, ch, _, ok = _phylo_mean_mode(kind, aux, η0, leaf_node, Q, logσ; b0 = b0,
                                    tol = newton_tol, maxiter = newton_maxiter)
    if !ok
        return grad ? (1e18, fill(NaN, length(θ)), b, false) : (1e18, b, false)
    end

    q = size(Q, 1)
    invσ2 = exp(-2 * logσ)
    data = zero(eltype(θ))
    prior = 0.5 * invσ2 * dot(b, Q * b)
    gradβ_raw = zeros(eltype(θ), pμ)
    dataν = zero(eltype(θ))
    wstore = Vector{eltype(θ)}(undef, n)
    tstore = Vector{eltype(θ)}(undef, n)
    rνstore = Vector{eltype(θ)}(undef, n)
    wνstore = Vector{eltype(θ)}(undef, n)
    @inbounds for i in 1:n
        η = η0[i] + b[leaf_node[i]]
        v, r, w, t, nval, nr, nw = _laplace_v123_nuisance(kind, aux, i, η)
        data += v
        wstore[i] = w
        tstore[i] = t
        dataν += nval
        rνstore[i] = nr
        wνstore[i] = nw
        for k in 1:pμ
            gradβ_raw[k] += Xμ[i, k] * r
        end
    end
    val = data + prior + q * logσ - 0.5 * logdetQ + 0.5 * logdet(ch)
    grad || return val, b, true

    S = takahashi_selinv(ch)
    hd = diag(S)
    traceSQ = _sparse_trace_product(S, Q)
    tlogdet = zeros(eltype(θ), q)
    crossβ = zeros(eltype(θ), q, pμ)
    crossν = zeros(eltype(θ), q)
    gβ = gradβ_raw
    gnuis = dataν
    @inbounds for i in 1:n
        li = leaf_node[i]
        lever = hd[li]
        tlever = tstore[i] * lever
        tlogdet[li] += tlever
        adj = 0.5 * tlever
        gnuis += 0.5 * wνstore[i] * lever
        crossν[li] += rνstore[i]
        for k in 1:pμ
            xik = Xμ[i, k]
            gβ[k] += xik * adj
            crossβ[li, k] += wstore[i] * xik
        end
    end
    implicit = ch \ tlogdet
    @inbounds for k in 1:pμ
        gβ[k] -= 0.5 * dot(@view(crossβ[:, k]), implicit)
    end
    gnuis -= 0.5 * dot(crossν, implicit)
    Qb = Q * b
    Pu = invσ2 .* Qb
    gσ = q - invσ2 * (dot(b, Qb) + traceSQ) + dot(implicit, Pu)
    return val, vcat(gβ, [gnuis, gσ]), b, true
end

# Tree front end for the nuisance Laplace spine: resolve the tree to its
# root-conditioned augmented precision and delegate to the Q-generic core. The
# general-covariance front end (`_fit_*_relmat_laplace`) calls the same core with
# `_general_cov_setup` instead — the spine is identical once Q is in hand.
function _fit_phylo_mean_laplace_nuisance(fam, kind, aux_from, n::Int, Xμ, labels,
                                          tree, nmμ, nmσ, grp, g_tol; θβ0,
                                          θσ0::Real, sigma_scale,
                                          se::Bool = false,
                                          polish_iterations::Int = 0,
                                          extra_scales = Dict{Symbol,Vector{Float64}}(),
                                          record_modes::Bool = false)
    Q, leaf_node, _ = _poisson_phylo_setup(tree, labels)
    fit = _fit_general_mean_laplace_nuisance(
        fam, kind, aux_from, n, Xμ, Q, leaf_node, nmμ, nmσ, grp, g_tol;
        θβ0 = θβ0, θσ0 = θσ0, sigma_scale = sigma_scale, se = se,
        polish_iterations = polish_iterations, extra_scales = extra_scales,
        prec_error = "phylo(1 | $grp) tree precision is not positive definite after root conditioning",
        record_modes = record_modes
    )
    return _with_phylo_tipvar(fit, Q, leaf_node)
end

# Q-generic core for a nuisance-parameter family (NB2/Gamma/Beta) with a single
# structured random intercept of arbitrary PD precision `Q` and observation→latent
# map `leaf_node`. Driven by the tree route (`_fit_phylo_mean_laplace_nuisance`)
# and the general-covariance route (`_fit_nb2_relmat_laplace` /
# `_fit_gamma_relmat_laplace`); the only difference is where `(Q, leaf_node)` come
# from. Exact O(p) implicit-logdet gradient and Takahashi log-det derivatives
# carry over unchanged from the phylo path.
function _fit_general_mean_laplace_nuisance(fam, kind, aux_from, n::Int, Xμ, Q,
                                            leaf_node, nmμ, nmσ, grp, g_tol; θβ0,
                                            θσ0::Real, sigma_scale,
                                            se::Bool = false,
                                            polish_iterations::Int = 0,
                                            extra_scales = Dict{Symbol,Vector{Float64}}(),
                                            prec_error::AbstractString = "structured(1 | $grp) precision is not positive definite",
                                            record_modes::Bool = false)
    q = size(Q, 1)
    pμ = size(Xμ, 2)
    qchol = cholesky(Symmetric(Q); check = false)
    issuccess(qchol) || error(prec_error)
    logdetQ = logdet(qchol)
    last_b = zeros(q)

    function eval_laplace(θ; grad::Bool = false)
        if grad
            val, g, b, ok = _phylo_mean_laplace_nuisance_fg(
                kind, aux_from, n, Xμ, leaf_node, Q, logdetQ, θ; grad = true, b0 = last_b
            )
            if !ok
                val, g, b, ok = _phylo_mean_laplace_nuisance_fg(
                    kind, aux_from, n, Xμ, leaf_node, Q, logdetQ, θ;
                    grad = true, b0 = zeros(q)
                )
            end
            ok || return 1e18, fill(NaN, length(θ))
            last_b .= b
            return val, g
        else
            val, b, ok = _phylo_mean_laplace_nuisance_fg(
                kind, aux_from, n, Xμ, leaf_node, Q, logdetQ, θ; grad = false, b0 = last_b
            )
            if !ok
                val, b, ok = _phylo_mean_laplace_nuisance_fg(
                    kind, aux_from, n, Xμ, leaf_node, Q, logdetQ, θ;
                    grad = false, b0 = zeros(q)
                )
            end
            ok || return 1e18
            last_b .= b
            return val
        end
    end

    nll(θ) = eval_laplace(θ; grad = false)
    function grad!(Gout, θ)
        _, g = eval_laplace(θ; grad = true)
        Gout .= g
        return Gout
    end

    θ0 = zeros(pμ + 2)
    θ0[1:pμ] .= θβ0
    θ0[pμ+1] = θσ0
    θ0[pμ+2] = log(0.4)
    od = Optim.OnceDifferentiable(nll, grad!, θ0)
    method = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking())
    res_fast = Optim.optimize(od, θ0, method, Optim.Options(g_tol = g_tol, iterations = 250))
    # #1069: an NB2 fit that ended at the lower dispersion clamp is re-run once from an
    # interior start (a no-op for every other kernel)
    res_fast = _nb2_laplace_refit(kind, res_fast, nll, θ0, (pμ+1):(pμ+1), nothing; warm = last_b) do θs
        Optim.optimize(Optim.OnceDifferentiable(nll, grad!, θs), θs, method,
                       Optim.Options(g_tol = g_tol, iterations = 250))
    end
    res = if polish_iterations > 0
        try
            θp = Optim.minimizer(res_fast)
            odp = Optim.OnceDifferentiable(nll, grad!, θp)
            Optim.optimize(odp, θp, Optim.LBFGS(),
                           Optim.Options(g_tol = g_tol, iterations = polish_iterations))
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the fit (#1705)
            res_fast
        end
    else
        res_fast
    end
    θ̂ = Optim.minimizer(res)
    nllhat = nll(θ̂)
    θ̂, nllhat = _laplace_boundary_polish(nll, grad!, θ̂, nllhat)   # issue #422
    gfinal = zeros(length(θ̂))
    grad!(gfinal, θ̂)
    converged = _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol)
    V = if se
        # log-dispersion: the fg clamps it to [-8, 8] but `aux_from` to the family's [-4, 4]
        Hθ = if _se_hessian_path(θ̂; disp = (pμ + 1,), sd = (pμ + 2):(pμ + 2),
                                 disp_bound = _dispersion_clamp(kind), sd_lo = _SE_LOGSD_LO) === :value
            _warn_value_hessian("sparse-Laplace GLMM (general-mean nuisance)")
            _finite_hessian(nll, θ̂; h = _fd_hessian_step(n))
        else
            _finite_hessian_from_gradient(
                _se_grad((θ, tol) -> _phylo_mean_laplace_nuisance_fg(
                    kind, aux_from, n, Xμ, leaf_node, Q, logdetQ, θ; grad = true, b0 = zeros(q),
                    newton_tol = tol, newton_maxiter = _SE_MODE_MAXITER)),
                θ̂; context = "sparse-Laplace GLMM (general-mean nuisance)")
        end
        _vcov_from_fd_hessian(Hθ; context = "sparse-Laplace GLMM (general-mean nuisance)")
    else
        fill(NaN, length(θ̂), length(θ̂))
    end
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+1), :resd => (pμ+2):(pμ+2)]
    names = [:mu => nmμ, :sigma => nmσ, :resd => [String(grp)]]
    auxhat = aux_from(clamp(θ̂[pμ+1], -8.0, 8.0))
    means = Dict(:mu => [_laplace_mean(kind, dot(@view(Xμ[i, :]), θ̂[1:pμ])) for i in 1:n])
    obs = Dict(:mu => [_laplace_obs(kind, auxhat, i) for i in 1:n])
    scales = merge(Dict(:sigma => fill(sigma_scale(θ̂[pμ+1]), n)), extra_scales)
    _record_clamps!(scales; sigma = _kind_sigma_clamp(kind))
    record_modes && _record_laplace_modes!(scales, (θ, b0) -> _phylo_mean_laplace_nuisance_fg(
        kind, aux_from, n, Xμ, leaf_node, Q, logdetQ, θ; grad = false, b0 = b0), θ̂, last_b, leaf_node)   # for `fitted(fit)`
    fit = DrmFit(fam, blocks, names, θ̂, Matrix(V), -nllhat, n, converged, means, obs, scales)
    _warn_laplace_clamp(fit; logsigma = θ̂[pμ+1:pμ+1])   # #959: say when a clamp is active
    return _withnll(fit, nll, grad!)
end

"""
    _phylo_mean_laplace_hetero_fg(kind, aux_from, n, Xμ, Xσ, leaf_node, Q, logdetQ, θ; …)

Heteroscedastic generalisation of `_phylo_mean_laplace_nuisance_fg` (#164): the
single scalar dispersion nuisance θσ is replaced by a per-observation
log-dispersion linear predictor `ησ = Xσ·βσ`, so θ = `[βμ(pμ); βσ(pσ); logσ]`.
`aux_from(ησ::Vector)` returns a per-observation aux whose dispersion is
`exp.(ησ)` (a vector kind, e.g. `Val(:nb2_hetero)`).

The σ-axis kernel derivatives (`nval, nr, nw`) are taken w.r.t. each
observation's `log r_i`, so the βσ gradient is the Xσ-chained version of the
scalar nuisance gradient: where the scalar code accumulates one `gnuis`, this
accumulates a `pσ`-vector `gν` with each per-observation contribution weighted
by `Xσ[i, k]`, and the implicit cross-term `crossν` becomes a `q × pσ` matrix —
structurally identical to how the mean axis already chains `r/w` through `Xμ`.
A one-column constant `Xσ` reproduces `_phylo_mean_laplace_nuisance_fg` exactly.
"""
function _phylo_mean_laplace_hetero_fg(kind, aux_from, n::Int, Xμ, Xσ, leaf_node,
                                       Q, logdetQ, θ; grad::Bool = false,
                                       b0 = nothing, newton_tol::Real = 1e-10,
                                       newton_maxiter::Int = 60)
    pσ = size(Xσ, 2)
    pμ = length(θ) - pσ - 1
    βμ = θ[1:pμ]
    βσ = θ[pμ+1:pμ+pσ]
    logσ = clamp(θ[pμ+pσ+1], -8.0, 3.0)
    ησ = clamp.(Xσ * βσ, -8.0, 8.0)
    aux = aux_from(ησ)
    η0 = Xμ * βμ
    b, ch, _, ok = _phylo_mean_mode(kind, aux, η0, leaf_node, Q, logσ; b0 = b0,
                                    tol = newton_tol, maxiter = newton_maxiter)
    if !ok
        return grad ? (1e18, fill(NaN, length(θ)), b, false) : (1e18, b, false)
    end

    q = size(Q, 1)
    invσ2 = exp(-2 * logσ)
    data = zero(eltype(θ))
    prior = 0.5 * invσ2 * dot(b, Q * b)
    gradβ_raw = zeros(eltype(θ), pμ)
    gν = zeros(eltype(θ), pσ)
    wstore = Vector{eltype(θ)}(undef, n)
    tstore = Vector{eltype(θ)}(undef, n)
    rνstore = Vector{eltype(θ)}(undef, n)
    wνstore = Vector{eltype(θ)}(undef, n)
    @inbounds for i in 1:n
        η = η0[i] + b[leaf_node[i]]
        v, r, w, t, nval, nr, nw = _laplace_v123_nuisance(kind, aux, i, η)
        data += v
        wstore[i] = w
        tstore[i] = t
        rνstore[i] = nr
        wνstore[i] = nw
        for k in 1:pμ
            gradβ_raw[k] += Xμ[i, k] * r
        end
        for k in 1:pσ
            gν[k] += Xσ[i, k] * nval
        end
    end
    val = data + prior + q * logσ - 0.5 * logdetQ + 0.5 * logdet(ch)
    grad || return val, b, true

    S = takahashi_selinv(ch)
    hd = diag(S)
    traceSQ = _sparse_trace_product(S, Q)
    tlogdet = zeros(eltype(θ), q)
    crossβ = zeros(eltype(θ), q, pμ)
    crossν = zeros(eltype(θ), q, pσ)
    gβ = gradβ_raw
    @inbounds for i in 1:n
        li = leaf_node[i]
        lever = hd[li]
        tlever = tstore[i] * lever
        tlogdet[li] += tlever
        adj = 0.5 * tlever
        nadj = 0.5 * wνstore[i] * lever
        for k in 1:pμ
            xik = Xμ[i, k]
            gβ[k] += xik * adj
            crossβ[li, k] += wstore[i] * xik
        end
        for k in 1:pσ
            zik = Xσ[i, k]
            gν[k] += zik * nadj
            crossν[li, k] += zik * rνstore[i]
        end
    end
    implicit = ch \ tlogdet
    @inbounds for k in 1:pμ
        gβ[k] -= 0.5 * dot(@view(crossβ[:, k]), implicit)
    end
    @inbounds for k in 1:pσ
        gν[k] -= 0.5 * dot(@view(crossν[:, k]), implicit)
    end
    Qb = Q * b
    Pu = invσ2 .* Qb
    gσ = q - invσ2 * (dot(b, Qb) + traceSQ) + dot(implicit, Pu)
    return val, vcat(gβ, gν, [gσ]), b, true
end

function _fit_phylo_mean_laplace_hetero(fam, kind, aux_from, n::Int, Xμ, Xσ,
                                        labels, tree, nmμ, nmσ, grp, g_tol; θβ0,
                                        θσ0, sigma_scale, se::Bool = false,
                                        polish_iterations::Int = 0,
                                        record_modes::Bool = false)
    Q, leaf_node, _ = _poisson_phylo_setup(tree, labels)
    q = size(Q, 1)
    pμ = size(Xμ, 2)
    pσ = size(Xσ, 2)
    qchol = cholesky(Symmetric(Q); check = false)
    issuccess(qchol) || error("phylo(1 | $grp) tree precision is not positive definite after root conditioning")
    logdetQ = logdet(qchol)
    last_b = zeros(q)

    function eval_laplace(θ; grad::Bool = false)
        if grad
            val, g, b, ok = _phylo_mean_laplace_hetero_fg(
                kind, aux_from, n, Xμ, Xσ, leaf_node, Q, logdetQ, θ; grad = true, b0 = last_b
            )
            if !ok
                val, g, b, ok = _phylo_mean_laplace_hetero_fg(
                    kind, aux_from, n, Xμ, Xσ, leaf_node, Q, logdetQ, θ;
                    grad = true, b0 = zeros(q)
                )
            end
            ok || return 1e18, fill(NaN, length(θ))
            last_b .= b
            return val, g
        else
            val, b, ok = _phylo_mean_laplace_hetero_fg(
                kind, aux_from, n, Xμ, Xσ, leaf_node, Q, logdetQ, θ; grad = false, b0 = last_b
            )
            if !ok
                val, b, ok = _phylo_mean_laplace_hetero_fg(
                    kind, aux_from, n, Xμ, Xσ, leaf_node, Q, logdetQ, θ;
                    grad = false, b0 = zeros(q)
                )
            end
            ok || return 1e18
            last_b .= b
            return val
        end
    end

    nll(θ) = eval_laplace(θ; grad = false)
    function grad!(Gout, θ)
        _, g = eval_laplace(θ; grad = true)
        Gout .= g
        return Gout
    end

    θ0 = zeros(pμ + pσ + 1)
    θ0[1:pμ] .= θβ0
    θ0[pμ+1:pμ+pσ] .= θσ0
    θ0[pμ+pσ+1] = log(0.4)
    od = Optim.OnceDifferentiable(nll, grad!, θ0)
    method = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking())
    res_fast = Optim.optimize(od, θ0, method, Optim.Options(g_tol = g_tol, iterations = 250))
    # #1069: an NB2 fit whose every row ended at the lower dispersion clamp is re-run
    # once from an interior start (a no-op for every other kernel)
    res_fast = _nb2_laplace_refit(kind, res_fast, nll, θ0, (pμ+1):(pμ+pσ), Xσ; warm = last_b) do θs
        Optim.optimize(Optim.OnceDifferentiable(nll, grad!, θs), θs, method,
                       Optim.Options(g_tol = g_tol, iterations = 250))
    end
    res = if polish_iterations > 0
        try
            θp = Optim.minimizer(res_fast)
            odp = Optim.OnceDifferentiable(nll, grad!, θp)
            Optim.optimize(odp, θp, Optim.LBFGS(),
                           Optim.Options(g_tol = g_tol, iterations = polish_iterations))
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the fit (#1705)
            res_fast
        end
    else
        res_fast
    end
    θ̂ = Optim.minimizer(res)
    nllhat = nll(θ̂)
    θ̂, nllhat = _laplace_boundary_polish(nll, grad!, θ̂, nllhat)   # issue #422
    gfinal = zeros(length(θ̂))
    grad!(gfinal, θ̂)
    converged = _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol)
    V = if se
        # log-SD collapse *or* a per-observation ησ = Xσ·βσ sitting at the
        # family's dispersion clamp (fg :1047, then aux_from to ±`_dispersion_clamp`).
        # Checking βσ coordinates themselves would miss a slope that is interior
        # while some observations are already flat.
        Hθ = if _se_hessian_path(θ̂; sd = (pμ + pσ + 1):(pμ + pσ + 1), sd_lo = _SE_LOGSD_LO,
                                 eta = Xσ * θ̂[pμ+1:pμ+pσ],
                                 disp_bound = _dispersion_clamp(kind)) === :value
            _warn_value_hessian("sparse-Laplace GLMM (phylo-mean, covariate dispersion)")
            _finite_hessian(nll, θ̂; h = _fd_hessian_step(n))
        else
            _finite_hessian_from_gradient(
                _se_grad((θ, tol) -> _phylo_mean_laplace_hetero_fg(
                    kind, aux_from, n, Xμ, Xσ, leaf_node, Q, logdetQ, θ; grad = true, b0 = zeros(q),
                    newton_tol = tol, newton_maxiter = _SE_MODE_MAXITER)),
                θ̂; context = "sparse-Laplace GLMM (phylo-mean, covariate dispersion)")
        end
        _vcov_from_fd_hessian(Hθ; context = "sparse-Laplace GLMM (phylo-mean, covariate dispersion)")
    else
        fill(NaN, length(θ̂), length(θ̂))
    end
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ), :resd => (pμ+pσ+1):(pμ+pσ+1)]
    names = [:mu => nmμ, :sigma => nmσ, :resd => [String(grp)]]
    ησ̂ = clamp.(Xσ * θ̂[pμ+1:pμ+pσ], -8.0, 8.0)
    auxhat = aux_from(ησ̂)
    means = Dict(:mu => [_laplace_mean(kind, dot(@view(Xμ[i, :]), θ̂[1:pμ])) for i in 1:n])
    obs = Dict(:mu => [_laplace_obs(kind, auxhat, i) for i in 1:n])
    scales = Dict(:sigma => [sigma_scale(ησ̂[i]) for i in 1:n])
    _record_clamps!(scales; sigma = _kind_sigma_clamp(kind))
    record_modes && _record_laplace_modes!(scales, (θ, b0) -> _phylo_mean_laplace_hetero_fg(
        kind, aux_from, n, Xμ, Xσ, leaf_node, Q, logdetQ, θ; grad = false, b0 = b0), θ̂, last_b, leaf_node)   # for `fitted(fit)`
    fit = DrmFit(fam, blocks, names, θ̂, Matrix(V), -nllhat, n, converged, means, obs, scales)
    _warn_laplace_clamp(fit; logsigma = Xσ * θ̂[pμ+1:pμ+pσ])   # #959: say when a clamp is active
    return _with_phylo_tipvar(_withnll(fit, nll, grad!), Q, leaf_node)
end

function _phylo_mean_laplace_fg(kind, aux, n::Int, Xμ, leaf_node, Q, logdetQ, θ;
                                grad::Bool = false, b0 = nothing,
                                newton_tol::Real = 1e-10, newton_maxiter::Int = 60,
                                raw_scales::Bool = false, offset = nothing)
    pμ = length(θ) - 1
    βμ = θ[1:pμ]
    logσ = raw_scales ? θ[pμ+1] : clamp(θ[pμ+1], -8.0, 3.0)   # see `_poisson_phylo_laplace_fg`
    η0 = _eta_with_offset(Xμ, βμ, offset)       # #1337: offset at coefficient 1
    b, ch, _, ok = _phylo_mean_mode(kind, aux, η0, leaf_node, Q, logσ; b0 = b0,
                                    tol = newton_tol, maxiter = newton_maxiter)
    if !ok
        return grad ? (1e18, fill(NaN, length(θ)), b, false) : (1e18, b, false)
    end

    q = size(Q, 1)
    invσ2 = exp(-2 * logσ)
    data = zero(eltype(θ))
    prior = 0.5 * invσ2 * dot(b, Q * b)
    gradβ_raw = zeros(eltype(θ), pμ)
    wstore = Vector{eltype(θ)}(undef, n)
    tstore = Vector{eltype(θ)}(undef, n)
    @inbounds for i in 1:n
        η = η0[i] + b[leaf_node[i]]
        v, r, w, t = _laplace_v123(kind, aux, i, η)
        data += v
        wstore[i] = w
        tstore[i] = t
        for k in 1:pμ
            gradβ_raw[k] += Xμ[i, k] * r
        end
    end
    val = data + prior + q * logσ - 0.5 * logdetQ + 0.5 * logdet(ch)
    grad || return val, b, true

    S = takahashi_selinv(ch)
    hd = diag(S)
    traceSQ = _sparse_trace_product(S, Q)
    tlogdet = zeros(eltype(θ), q)
    crossβ = zeros(eltype(θ), q, pμ)
    gβ = gradβ_raw
    @inbounds for i in 1:n
        li = leaf_node[i]
        lever = hd[li]
        tlever = tstore[i] * lever
        tlogdet[li] += tlever
        adj = 0.5 * tlever
        for k in 1:pμ
            xik = Xμ[i, k]
            gβ[k] += xik * adj
            crossβ[li, k] += wstore[i] * xik
        end
    end
    implicit = ch \ tlogdet
    @inbounds for k in 1:pμ
        gβ[k] -= 0.5 * dot(@view(crossβ[:, k]), implicit)
    end
    Qb = Q * b
    Pu = invσ2 .* Qb
    gσ = q - invσ2 * (dot(b, Qb) + traceSQ) + dot(implicit, Pu)
    return val, vcat(gβ, [gσ]), b, true
end

function _fit_phylo_mean_laplace(fam, kind, aux, n::Int, Xμ, labels, tree, nmμ,
                                 grp, g_tol; θβ0, se::Bool = false,
                                 polish_iterations::Int = 0,
                                 scales = Dict{Symbol,Vector{Float64}}(),
                                 record_modes::Bool = false)
    Q, leaf_node, _ = _poisson_phylo_setup(tree, labels)
    q = size(Q, 1)
    pμ = size(Xμ, 2)
    qchol = cholesky(Symmetric(Q); check = false)
    issuccess(qchol) || error("phylo(1 | $grp) tree precision is not positive definite after root conditioning")
    logdetQ = logdet(qchol)
    last_b = zeros(q)

    function eval_laplace(θ; grad::Bool = false)
        if grad
            val, g, b, ok = _phylo_mean_laplace_fg(
                kind, aux, n, Xμ, leaf_node, Q, logdetQ, θ; grad = true, b0 = last_b
            )
            if !ok
                val, g, b, ok = _phylo_mean_laplace_fg(
                    kind, aux, n, Xμ, leaf_node, Q, logdetQ, θ;
                    grad = true, b0 = zeros(q)
                )
            end
            ok || return 1e18, fill(NaN, length(θ))
            last_b .= b
            return val, g
        else
            val, b, ok = _phylo_mean_laplace_fg(
                kind, aux, n, Xμ, leaf_node, Q, logdetQ, θ; grad = false, b0 = last_b
            )
            if !ok
                val, b, ok = _phylo_mean_laplace_fg(
                    kind, aux, n, Xμ, leaf_node, Q, logdetQ, θ;
                    grad = false, b0 = zeros(q)
                )
            end
            ok || return 1e18
            last_b .= b
            return val
        end
    end

    nll(θ) = eval_laplace(θ; grad = false)
    function grad!(Gout, θ)
        _, g = eval_laplace(θ; grad = true)
        Gout .= g
        return Gout
    end

    θ0 = zeros(pμ + 1)
    θ0[1:pμ] .= θβ0
    θ0[pμ+1] = log(0.4)
    od = Optim.OnceDifferentiable(nll, grad!, θ0)
    method = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking())
    res_fast = Optim.optimize(od, θ0, method, Optim.Options(g_tol = g_tol, iterations = 250))
    res = if polish_iterations > 0
        try
            θp = Optim.minimizer(res_fast)
            odp = Optim.OnceDifferentiable(nll, grad!, θp)
            Optim.optimize(odp, θp, Optim.LBFGS(),
                           Optim.Options(g_tol = g_tol, iterations = polish_iterations))
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the fit (#1705)
            res_fast
        end
    else
        res_fast
    end
    θ̂ = Optim.minimizer(res)
    nllhat = nll(θ̂)
    θ̂, nllhat = _laplace_boundary_polish(nll, grad!, θ̂, nllhat)   # issue #422
    gfinal = zeros(length(θ̂))
    grad!(gfinal, θ̂)
    converged = _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol)
    V = if se
        Hθ = if _se_hessian_path(θ̂; sd = (pμ + 1):(pμ + 1), sd_lo = _SE_LOGSD_LO) === :value
            _warn_value_hessian("sparse-Laplace GLMM (phylo-mean)")
            _finite_hessian(nll, θ̂; h = _fd_hessian_step(n))
        else
            _finite_hessian_from_gradient(
                _se_grad((θ, tol) -> _phylo_mean_laplace_fg(
                    kind, aux, n, Xμ, leaf_node, Q, logdetQ, θ; grad = true, b0 = zeros(q),
                    newton_tol = tol, newton_maxiter = _SE_MODE_MAXITER)),
                θ̂; context = "sparse-Laplace GLMM (phylo-mean)")
        end
        _vcov_from_fd_hessian(Hθ; context = "sparse-Laplace GLMM (phylo-mean)")
    else
        fill(NaN, length(θ̂), length(θ̂))
    end
    blocks = [:mu => 1:pμ, :resd => (pμ+1):(pμ+1)]
    names = [:mu => nmμ, :resd => [String(grp)]]
    means = Dict(:mu => [_laplace_mean(kind, dot(@view(Xμ[i, :]), θ̂[1:pμ])) for i in 1:n])
    obs = Dict(:mu => [_laplace_obs(kind, aux, i) for i in 1:n])
    record_modes && _record_laplace_modes!(scales, (θ, b0) -> _phylo_mean_laplace_fg(
        kind, aux, n, Xμ, leaf_node, Q, logdetQ, θ; grad = false, b0 = b0), θ̂, last_b, leaf_node)   # for `fitted(fit)`
    fit = DrmFit(fam, blocks, names, θ̂, Matrix(V), -nllhat, n, converged, means, obs, scales)
    _warn_laplace_clamp(fit)   # #959: say when a clamp is active
    return _with_phylo_tipvar(_withnll(fit, nll, grad!), Q, leaf_node)
end

# Shared NB2 setup for the sparse-Laplace nuisance routes (phylo + general-cov):
# build the dispersion-dependent `aux_from`, the fixed-effect start and the
# method-of-moments dispersion start. Used so the tree and relmat fitters are
# numerically identical given the same precision Q. (Constant-σ path only; the
# covariate-dispersion #164 path builds its own per-observation aux in-place.)
function _nb2_laplace_setup(y, Xμ)
    yint = round.(Int, y)
    function aux_from(logσ)
        r = exp(clamp(-2 * logσ, -8.0, 8.0))      # ψ = log σ; size r = 1/σ² = exp(−2ψ) (drmTMB)
        lconst = [loggamma(yint[i] + r) - loggamma(r) - _logfactorial(yint[i]) for i in eachindex(yint)]
        return (y = Float64.(yint), size = r, lconst = lconst)
    end
    m = sum(y) / length(y)
    v = sum(abs2, y .- m) / max(length(y) - 1, 1)
    # θσ start is in log σ now (size r = exp(−2ψ)): MoM gives a size, so logσ = −0.5·log(size)
    θσ0 = -0.5 * log(max(m^2 / max(v - m, 0.1 * m + eps()), 0.5))
    return aux_from, _poisson_fixed_start(y, Xμ), θσ0
end

function _fit_nb2_phylo_laplace(fam, y, Xμ, Xσ, labels, tree, nmμ, nmσ, grp,
                                g_tol; se::Bool = true,
                                polish_iterations::Int = 0)
    if size(Xσ, 2) == 1 && all(x -> x == 1.0, @view Xσ[:, 1])
        # constant-σ (sigma ~ 1): shared setup with the relmat route (#271)
        aux_from, θβ0, θσ0 = _nb2_laplace_setup(y, Xμ)
        return _fit_phylo_mean_laplace_nuisance(
            fam, Val(:nb2_fixed), aux_from, length(y), Xμ, labels, tree, nmμ, nmσ,
            grp, g_tol; θβ0 = θβ0, θσ0 = θσ0,
            sigma_scale = exp, se = se, polish_iterations = polish_iterations,
            record_modes = true
        )
    end
    # Covariate dispersion (#164): log-size is a per-observation linear predictor
    # ησ = Xσ·βσ. The hetero aux turns ησ into the per-observation size vector.
    yint = round.(Int, y)
    yf = Float64.(yint)
    m = sum(y) / length(y)
    v = sum(abs2, y .- m) / max(length(y) - 1, 1)
    function aux_from_hetero(ησ)
        r = exp.(clamp.(-2 .* ησ, -8.0, 8.0))      # ψ = log σ; size r = 1/σ² = exp(−2ψ) (drmTMB)
        lconst = [loggamma(yf[i] + r[i]) - loggamma(r[i]) - _logfactorial(yint[i]) for i in eachindex(yint)]
        return (y = yf, size = r, lconst = lconst)
    end
    θσ0 = zeros(size(Xσ, 2))
    θσ0[1] = -0.5 * log(max(m^2 / max(v - m, 0.1 * m + eps()), 0.5))   # intercept (log σ); slopes 0
    return _fit_phylo_mean_laplace_hetero(
        fam, Val(:nb2_hetero), aux_from_hetero, length(y), Xμ, Xσ, labels, tree,
        nmμ, nmσ, grp, g_tol; θβ0 = _poisson_fixed_start(y, Xμ), θσ0 = θσ0,
        sigma_scale = exp, se = se, polish_iterations = polish_iterations,
        record_modes = true
    )
end

"""
    _fit_nb2_relmat_laplace(fam, y, Xμ, Xσ, C, labels, nmμ, nmσ, grp, g_tol; se)

NB2 sparse-Laplace fit with a general user-supplied PD covariance `C` on the mean
random intercept (`relmat`/`animal`/`spatial(1 | grp)`), with the dispersion `θ`
(the `sigma` slot) a fixed nuisance parameter. Reuses the verified phylo nuisance
spine via [`_general_cov_setup`](@ref): the only difference from the phylo route
is that the prior precision comes from `C⁻¹` instead of the tree topology. Exact
O(p) gradient and Takahashi log-det derivatives carry over unchanged (#167).
"""
function _fit_nb2_relmat_laplace(fam, y, Xμ, Xσ, C, labels, nmμ, nmσ, grp,
                                 g_tol; se::Bool = true,
                                 polish_iterations::Int = 0,
                                 normalize::Bool = false)
    size(Xσ, 2) == 1 || error("drm(NegBinomial2()): a `relmat`/`animal`/`spatial` random effect requires `sigma ~ 1`; a covariate `sigma` formula is not implemented on this route. Refit with `sigma ~ 1` (#945).")
    all(x -> x == 1.0, @view Xσ[:, 1]) ||
        error("drm(NegBinomial2()): a `relmat`/`animal`/`spatial` random effect requires `sigma ~ 1`; a covariate `sigma` formula is not implemented on this route. Refit with `sigma ~ 1` (#945).")
    Q, leaf_node = _general_cov_setup(C, labels; normalize)
    aux_from, θβ0, θσ0 = _nb2_laplace_setup(y, Xμ)
    return _fit_general_mean_laplace_nuisance(
        fam, Val(:nb2_fixed), aux_from, length(y), Xμ, Q, leaf_node, nmμ, nmσ,
        grp, g_tol; θβ0 = θβ0, θσ0 = θσ0,
        sigma_scale = exp, se = se, polish_iterations = polish_iterations
    )
end

# With latent tree state u ~ N(0, Q⁻¹), the observed phylogenetic effect is
# _binomial_sd_scale(Z_i α) * u_leaf(i), giving tip covariance D K D without
# changing the tree's existing branch-length scaling. The scale coefficients are few, but
# the sparse factorization is not dual-number generic, so the outer score below
# uses central differences of the converged Laplace objective.
function _binomial_phylo_sd_mode(aux, n::Int, Xμ, Zobs, leaf_node, Q,
                                 beta, alpha; b0 = nothing,
                                 re_design = ones(Float64, n),
                                 maxiter::Int = 60, tol::Real = 1e-10)
    q = size(Q, 1)
    b = b0 === nothing ? zeros(q) : copy(b0)
    eta0 = Xμ * beta
    length(re_design) == n || throw(ArgumentError(
        "structured Binomial random-effect design must have one value per response"))
    loading = re_design .* _binomial_sd_scale(Zobs * alpha)
    all(isfinite, loading) || return b, nothing, false
    function joint(bb)
        total = 0.5 * dot(bb, Q * bb)
        @inbounds for i in eachindex(eta0)
            total += _laplace_value(Val(:binomial), aux, i,
                                    eta0[i] + loading[i] * bb[leaf_node[i]])
        end
        total
    end
    for _ in 1:maxiter
        grad = Q * b
        diagH = zeros(Float64, q)
        all_w_nonneg = true
        @inbounds for i in eachindex(eta0)
            li = leaf_node[i]
            _, r, w, _ = _laplace_v123(Val(:binomial), aux, i,
                                        eta0[i] + loading[i] * b[li])
            grad[li] += loading[i] * r
            diagH[li] += loading[i]^2 * w
            w < 0 && (all_w_nonneg = false)
        end
        H = Q + spdiagm(0 => diagH)
        ch = cholesky(Symmetric(H); check = false)
        issuccess(ch) || return b, ch, false
        step = ch \ grad
        norm(step) <= tol * (1 + norm(b)) && return b, ch, true
        if all_w_nonneg && norm(step) <= 1e-3 * (1 + norm(b))
            b .-= step
            continue
        end
        f0 = joint(b)
        a = 1.0
        accepted = false
        while a >= 1e-5
            trial = b .- a .* step
            if joint(trial) <= f0
                b = trial
                accepted = true
                break
            end
            a *= 0.5
        end
        accepted || return b, ch, false
    end
    return b, nothing, false
end

function _binomial_phylo_sd_laplace(aux, n::Int, Xμ, Zobs, leaf_node, Q,
                                    logdetQ, θ; b0 = nothing,
                                    re_design = ones(Float64, n))
    pμ = size(Xμ, 2)
    beta = @view θ[1:pμ]
    alpha = @view θ[pμ+1:end]
    b, ch, ok = _binomial_phylo_sd_mode(aux, n, Xμ, Zobs, leaf_node, Q,
                                        beta, alpha; b0 = b0,
                                        re_design = re_design)
    ok || return 1e18, b, false
    loading = re_design .* _binomial_sd_scale(Zobs * alpha)
    eta0 = Xμ * beta
    total = 0.5 * dot(b, Q * b)
    @inbounds for i in 1:n
        total += _laplace_value(Val(:binomial), aux, i,
                                eta0[i] + loading[i] * b[leaf_node[i]])
    end
    return total - 0.5 * logdetQ + 0.5 * logdet(ch), b, true
end

function _fit_binomial_phylo_sd_laplace(fam, s, ntr, Xμ, Zobs, labels, tree,
                                        nmμ, nmsd, grp, g_tol;
                                        se::Bool = true, maxiter::Int = 250,
                                        re_design = ones(Float64, length(s)))
    n = length(s)
    sint, nint = round.(Int, s), round.(Int, ntr)
    logchoose = [_logfactorial(nint[i]) - _logfactorial(sint[i]) -
                 _logfactorial(nint[i] - sint[i]) for i in eachindex(sint)]
    aux = if fam.link in (:probit, :cloglog)
        (s = sint, ntr = nint, logchoose = logchoose, link = fam.link)
    else
        (s = sint, ntr = nint, logchoose = logchoose)
    end
    Q, leaf_node, phy = _poisson_phylo_setup(tree, labels)
    size(Zobs, 1) == n || throw(ArgumentError("phylogenetic SD design must have one row per response"))
    size(Zobs, 2) == length(nmsd) || throw(ArgumentError("phylogenetic SD names do not match its design"))
    qchol = cholesky(Symmetric(Q); check = false)
    issuccess(qchol) || error("phylo(1 | $grp) tree precision is not positive definite after root conditioning")
    logdetQ = logdet(qchol)
    pμ, psd = size(Xμ, 2), size(Zobs, 2)
    last_b = zeros(size(Q, 1))
    function nll(θ)
        value, b, ok = _binomial_phylo_sd_laplace(aux, n, Xμ, Zobs,
            leaf_node, Q, logdetQ, θ; b0 = last_b, re_design)
        if !ok
            value, b, ok = _binomial_phylo_sd_laplace(aux, n, Xμ, Zobs,
                leaf_node, Q, logdetQ, θ; b0 = zeros(length(last_b)),
                re_design)
        end
        ok || return 1e18
        last_b .= b
        return value
    end
    function grad!(g, θ)
        for j in eachindex(θ)
            h = 2e-4 * (1 + abs(θ[j]))
            e = zeros(length(θ)); e[j] = h
            g[j] = (nll(θ .+ e) - nll(θ .- e)) / (2h)
        end
        return g
    end
    pbar = clamp(sum(s) / max(sum(ntr), 1), 1e-4, 1 - 1e-4)
    θ0 = zeros(pμ + psd)
    θ0[1] = _binomial_start(fam, pbar)
    θ0[pμ+1] = log(0.4)
    od = Optim.OnceDifferentiable(nll, grad!, θ0)
    res0 = Optim.optimize(od, θ0,
        Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking()),
        Optim.Options(g_tol = g_tol, iterations = maxiter))
    θhat = Optim.minimizer(res0)
    nll_hat = nll(θhat)
    gfinal = zeros(length(θhat)); grad!(gfinal, θhat)
    converged = _laplace_outer_converged(res0, nll_hat, gfinal, θhat, n, g_tol)
    V = se ? _vcov_from_fd_hessian(
        _finite_hessian(nll, θhat; h = _fd_hessian_step(n));
        context = "sparse-Laplace Binomial phylogenetic SD regression") :
        fill(NaN, length(θhat), length(θhat))
    blocks = Pair{Symbol,UnitRange{Int}}[:mu => (1:pμ), :sd_phylo => (pμ+1:pμ+psd)]
    names = Pair{Symbol,Vector{String}}[:mu => nmμ, :sd_phylo => nmsd]
    means = Dict(:mu => _binomial_mean.(Ref(fam), Xμ * θhat[1:pμ]))
    obs = Dict(:mu => s ./ ntr)
    sdobs = _binomial_sd_scale(Zobs * θhat[pμ+1:end])
    scales = Dict(:trials => Float64.(nint), :sd_phylo => sdobs,
                  :tree_tip_index => Float64.(_lss_phylo_group_index(tree, labels, grp)[2]))
    fit = DrmFit(fam, blocks, names, θhat, Matrix(V), -nll_hat, n,
                 converged, means, obs, scales)
    return _withiterations(_withnll(fit, _nll_pinned(nll, θhat, nll_hat)), Optim.iterations(res0))
end

# Validate and align the observation-to-mesh projection. The projection rows
# are keyed by `alignment_ids`; when `data.row_id` is present, reorder them to
# match the retained response rows instead of relying on incidental row order.
function _binomial_mesh_inputs(mesh, data, response)
    all(k -> hasproperty(mesh, k), (:projection, :precision)) ||
        throw(ArgumentError("Binomial `mesh` must provide `projection` and `precision` matrices."))
    projection = sparse(Float64.(getproperty(mesh, :projection)))
    precision = sparse(Float64.(getproperty(mesh, :precision)))
    size(projection, 1) > 0 && size(projection, 2) > 0 || throw(ArgumentError(
        "Binomial mesh projection must have at least one row and one mesh vertex."))
    size(precision) == (size(projection, 2), size(projection, 2)) ||
        throw(ArgumentError("Binomial mesh precision must be square with one row per projection column."))
    all(isfinite, nonzeros(projection)) || throw(ArgumentError(
        "Binomial mesh projection must contain only finite values."))
    all(isfinite, nonzeros(precision)) || throw(ArgumentError(
        "Binomial mesh precision must contain only finite values."))
    asymmetry = norm(precision - transpose(precision), Inf)
    asymmetry <= 1e-10 * max(norm(precision, Inf), 1.0) || throw(ArgumentError(
        "Binomial mesh precision must be symmetric."))
    precision = sparse(Symmetric((precision + transpose(precision)) / 2))
    qchol = cholesky(Symmetric(precision); check = false)
    issuccess(qchol) || throw(ArgumentError(
        "Binomial mesh precision must be positive definite."))
    rowsums = vec(sum(projection; dims = 2))
    all(x -> isfinite(x) && x > 0 && abs(x - 1) <= 1e-8, rowsums) ||
        throw(ArgumentError("Each Binomial mesh projection row must sum to one."))
    all(x -> x >= -1e-12, nonzeros(projection)) || throw(ArgumentError(
        "Binomial mesh projection weights must be non-negative."))

    n = length(getproperty(data, response))
    source_ids = if hasproperty(mesh, :alignment_ids)
        collect(getproperty(mesh, :alignment_ids))
    else
        collect(1:size(projection, 1))
    end
    length(source_ids) == size(projection, 1) && length(unique(source_ids)) == length(source_ids) ||
        throw(ArgumentError("Binomial mesh `alignment_ids` must be unique and have one value per projection row."))
    target_ids = hasproperty(data, :row_id) ? collect(getproperty(data, :row_id)) : collect(1:n)
    length(target_ids) == n && length(unique(target_ids)) == n &&
        all(!ismissing, target_ids) || throw(ArgumentError(
        "Binomial mesh alignment requires one unique `row_id` per response."))
    all(!ismissing, source_ids) && length(source_ids) == n &&
        Set(source_ids) == Set(target_ids) || throw(ArgumentError(
        "Binomial mesh alignment IDs must match the response rows; provide `data.row_id` to align reordered rows."))
    source_index = Dict(id => i for (i, id) in enumerate(source_ids))
    projection = projection[[source_index[id] for id in target_ids], :]
    return projection, precision, target_ids
end

function _binomial_mesh_sd_mode(aux, n::Int, Xμ, Zobs, projection, Q,
                                beta, alpha; b0 = nothing,
                                maxiter::Int = 60, tol::Real = 1e-10)
    q = size(Q, 1)
    b = b0 === nothing ? zeros(q) : copy(b0)
    eta0 = Xμ * beta
    loading = _binomial_sd_scale(Zobs * alpha)
    all(isfinite, loading) || return b, nothing, false
    function joint(bb)
        eta = eta0 + loading .* (projection * bb)
        return 0.5 * dot(bb, Q * bb) +
               sum(_laplace_value(Val(:binomial), aux, i, eta[i]) for i in 1:n)
    end
    for _ in 1:maxiter
        eta = eta0 + loading .* (projection * b)
        grad = Q * b
        curvature = zeros(Float64, n)
        score = zeros(Float64, n)
        @inbounds for i in 1:n
            _, r, w, _ = _laplace_v123(Val(:binomial), aux, i, eta[i])
            score[i] = loading[i] * r
            curvature[i] = loading[i]^2 * w
        end
        grad .+= transpose(projection) * score
        H = Q + transpose(projection) * spdiagm(0 => curvature) * projection
        H = sparse(Symmetric((H + transpose(H)) / 2))
        ch = cholesky(Symmetric(H); check = false)
        issuccess(ch) || return b, ch, false
        step = ch \ grad
        norm(step) <= tol * (1 + norm(b)) && return b, ch, true
        f0 = joint(b)
        a, accepted = 1.0, false
        while a >= 1e-5
            trial = b .- a .* step
            if joint(trial) <= f0
                b = trial
                accepted = true
                break
            end
            a *= 0.5
        end
        accepted || return b, ch, false
    end
    return b, nothing, false
end

function _binomial_mesh_sd_laplace(aux, n::Int, Xμ, Zobs, projection, Q,
                                   logdetQ, theta; b0 = nothing)
    pμ = size(Xμ, 2)
    beta, alpha = @view(theta[1:pμ]), @view(theta[pμ+1:end])
    b, ch, ok = _binomial_mesh_sd_mode(aux, n, Xμ, Zobs, projection, Q,
                                       beta, alpha; b0)
    ok || return 1e18, b, false
    loading = _binomial_sd_scale(Zobs * alpha)
    eta = Xμ * beta + loading .* (projection * b)
    total = 0.5 * dot(b, Q * b)
    @inbounds for i in 1:n
        total += _laplace_value(Val(:binomial), aux, i, eta[i])
    end
    return total - 0.5 * logdetQ + 0.5 * logdet(ch), b, true
end

function _fit_binomial_mesh_sd_laplace(fam, s, ntr, Xμ, Zobs, Zg,
        projection, Q, group_index, nmμ, nmsd, grp, alignment_ids, g_tol;
        se::Bool = true, maxiter::Int = 250)
    n = length(s)
    size(projection, 1) == n || throw(ArgumentError(
        "Binomial mesh projection must have one row per response."))
    size(Q) == (size(projection, 2), size(projection, 2)) || throw(ArgumentError(
        "Binomial mesh precision and projection dimensions do not agree."))
    sint, nint = round.(Int, s), round.(Int, ntr)
    logchoose = [_logfactorial(nint[i]) - _logfactorial(sint[i]) -
                 _logfactorial(nint[i] - sint[i]) for i in eachindex(sint)]
    aux = fam.link in (:probit, :cloglog) ?
        (s = sint, ntr = nint, logchoose = logchoose, link = fam.link) :
        (s = sint, ntr = nint, logchoose = logchoose)
    qchol = cholesky(Symmetric(Q); check = false)
    issuccess(qchol) || throw(ArgumentError("Binomial mesh precision must be positive definite."))
    logdetQ = logdet(qchol)
    pμ, psd = size(Xμ, 2), size(Zobs, 2)
    last_b = zeros(size(Q, 1))
    function nll(theta)
        value, b, ok = _binomial_mesh_sd_laplace(aux, n, Xμ, Zobs,
            projection, Q, logdetQ, theta; b0 = last_b)
        if !ok
            value, b, ok = _binomial_mesh_sd_laplace(aux, n, Xμ, Zobs,
                projection, Q, logdetQ, theta; b0 = zeros(length(last_b)))
        end
        ok || return 1e18
        last_b .= b
        return value
    end
    function grad!(gradient, theta)
        for j in eachindex(theta)
            h = 1e-5 * (1 + abs(theta[j]))
            e = zeros(length(theta)); e[j] = h
            gradient[j] = (nll(theta .+ e) - nll(theta .- e)) / (2h)
        end
        return gradient
    end
    pbar = clamp(sum(s) / max(sum(ntr), 1), 1e-4, 1 - 1e-4)
    theta0 = zeros(pμ + psd)
    theta0[1] = _binomial_start(fam, pbar)
    theta0[pμ+1] = log(0.4)
    od = Optim.OnceDifferentiable(nll, grad!, theta0)
    result = Optim.optimize(od, theta0,
        Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking()),
        Optim.Options(g_tol = g_tol, iterations = maxiter))
    theta_hat = Optim.minimizer(result)
    nll_hat = nll(theta_hat)
    grad_final = zeros(length(theta_hat)); grad!(grad_final, theta_hat)
    converged = _laplace_outer_converged(result, nll_hat, grad_final, theta_hat, n, g_tol)
    V = se ? _vcov_from_fd_hessian(
        _finite_hessian(nll, theta_hat; h = _fd_hessian_step(n));
        context = "sparse-Laplace Binomial mesh SD regression") :
        fill(NaN, length(theta_hat), length(theta_hat))
    blocks = Pair{Symbol,UnitRange{Int}}[:mu => (1:pμ), :sd => (pμ+1:pμ+psd)]
    names = Pair{Symbol,Vector{String}}[:mu => nmμ, :sd => nmsd]
    means = Dict(:mu => _binomial_mean.(Ref(fam), Xμ * theta_hat[1:pμ]))
    obs = Dict(:mu => s ./ ntr)
    sd_group = _binomial_sd_scale(Zg * theta_hat[pμ+1:end])
    scales = Dict(:trials => Float64.(nint),
        :sd_group_index => Float64.(group_index), :sd_group => sd_group,
        :sd => sd_group[group_index])
    fit = DrmFit(fam, blocks, names, theta_hat, Matrix(V), -nll_hat, n,
        converged, means, obs, scales)
    mesh_metadata = (; projection, precision = Q, alignment_ids,
                     group_index, group = grp)
    return _withranef(_withiterations(_withnll(fit, _nll_pinned(nll, theta_hat, nll_hat)), Optim.iterations(result)),
                      (; effects = Dict{Symbol,Vector{Float64}}(), mesh = mesh_metadata))
end

# Binomial animal and related-matrix SD regression share sparse-Laplace mode
# equations. Preserve the supplied covariance scale, giving latent covariance
# D*C*D for either an intercept or slope.
function _fit_binomial_related_sd_laplace(fam, s, ntr, Xμ, Zobs, Zg, labels,
                                         C, group_index, nmμ, nmsd, grp, level,
                                         g_tol; se::Bool = true,
                                         re_design = ones(Float64, length(s)),
                                         Ainv = nothing,
                                         maxiter::Int = 250)
    n = length(s)
    G = Ainv === nothing ? size(C, 1) : size(Ainv, 1)
    length(group_index) == n || throw(ArgumentError(
        "$level group index must have one value per response"))
    size(Zobs, 1) == n || throw(ArgumentError(
        "$level SD design must have one row per response"))
    size(Zg, 1) == G || throw(ArgumentError(
        "$level SD group design must have one row per relatedness-matrix level"))
    size(Zobs, 2) == length(nmsd) || throw(ArgumentError(
        "$level SD names do not match its design"))
    if Ainv === nothing
        C_chol = _checked_relmat_chol(C, grp)
        Q = sparse(Symmetric(inv(C_chol)))
        logdetQ = -logdet(C_chol)
    else
        Q = sparse(Float64.(Ainv))
        all(isfinite, nonzeros(Q)) || throw(ArgumentError(
            "animal `Ainv` must contain only finite values."))
        asymmetry = norm(Q - transpose(Q), Inf)
        scale = max(norm(Q, Inf), 1.0)
        asymmetry <= 1e-10 * scale || throw(ArgumentError(
            "animal `Ainv` must be symmetric."))
        Q = sparse(Symmetric((Q + transpose(Q)) / 2))
        qchol = cholesky(Symmetric(Q); check = false)
        issuccess(qchol) || throw(ArgumentError(
            "animal `Ainv` must be positive definite."))
        logdetQ = logdet(qchol)
    end

    sint, nint = round.(Int, s), round.(Int, ntr)
    logchoose = [_logfactorial(nint[i]) - _logfactorial(sint[i]) -
                 _logfactorial(nint[i] - sint[i]) for i in eachindex(sint)]
    aux = fam.link === :logit ?
        (s = sint, ntr = nint, logchoose = logchoose) :
        (s = sint, ntr = nint, logchoose = logchoose, link = fam.link)
    pμ, psd = size(Xμ, 2), size(Zobs, 2)
    last_b = zeros(G)
    function nll(θ)
        value, b, ok = _binomial_phylo_sd_laplace(aux, n, Xμ, Zobs,
            group_index, Q, logdetQ, θ; b0 = last_b,
            re_design = re_design)
        if !ok
            value, b, ok = _binomial_phylo_sd_laplace(aux, n, Xμ, Zobs,
                group_index, Q, logdetQ, θ; b0 = zeros(G),
                re_design = re_design)
        end
        ok || return 1e18
        last_b .= b
        return value
    end
    function grad!(g, θ)
        for j in eachindex(θ)
            h = 2e-4 * (1 + abs(θ[j]))
            e = zeros(length(θ)); e[j] = h
            g[j] = (nll(θ .+ e) - nll(θ .- e)) / (2h)
        end
        return g
    end
    pbar = clamp(sum(s) / max(sum(ntr), 1), 1e-4, 1 - 1e-4)
    θ0 = zeros(pμ + psd)
    θ0[1] = _binomial_start(fam, pbar)
    θ0[pμ+1] = log(0.4)
    od = Optim.OnceDifferentiable(nll, grad!, θ0)
    res0 = Optim.optimize(od, θ0,
        Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking()),
        Optim.Options(g_tol = g_tol, iterations = maxiter))
    θhat = Optim.minimizer(res0)
    nll_hat = nll(θhat)
    gfinal = zeros(length(θhat)); grad!(gfinal, θhat)
    converged = _laplace_outer_converged(res0, nll_hat, gfinal, θhat, n, g_tol)
    V = se ? _vcov_from_fd_hessian(
        _finite_hessian(nll, θhat; h = _fd_hessian_step(n));
        context = "sparse-Laplace Binomial $level SD regression") :
        fill(NaN, length(θhat), length(θhat))
    blocks = Pair{Symbol,UnitRange{Int}}[:mu => (1:pμ), :sd => (pμ+1:pμ+psd)]
    names = Pair{Symbol,Vector{String}}[:mu => nmμ, :sd => nmsd]
    means = Dict(:mu => _binomial_mean.(Ref(fam), Xμ * θhat[1:pμ]))
    obs = Dict(:mu => s ./ ntr)
    sd_group = _binomial_structured_sd_group_scale(Zg, θhat[pμ+1:end])
    sd_obs = sd_group[group_index]
    scales = Dict(:trials => Float64.(nint), :sd_group_index => Float64.(group_index),
                  :sd_group => sd_group, :sd => sd_obs)
    # b34: record the conditional field at theta_hat (fresh inner solve; `last_b`
    # was moved by the finite-difference stencils above).
    _, b_hat, ok_hat = _binomial_phylo_sd_laplace(aux, n, Xμ, Zobs,
        group_index, Q, logdetQ, θhat; b0 = zeros(G), re_design = re_design)
    if ok_hat
        loading_hat = re_design .* _binomial_sd_scale(Zobs * θhat[pμ+1:end])
        _attach_conditional_structured!(
            scales, loading_hat .* b_hat[group_index], b_hat)
    else
        _mark_cond_failed!(scales)
    end
    fit = DrmFit(fam, blocks, names, θhat, Matrix(V), -nll_hat, n,
                 converged, means, obs, scales)
    return _withiterations(_withnll(fit, _nll_pinned(nll, θhat, nll_hat)), Optim.iterations(res0))
end

function _fit_binomial_phylo_laplace(fam, s, ntr, Xμ, labels, tree, nmμ, grp,
                                     g_tol; se::Bool = true,
                                     polish_iterations::Int = 0)
    sint = round.(Int, s)
    nint = round.(Int, ntr)
    logchoose = [_logfactorial(nint[i]) - _logfactorial(sint[i]) - _logfactorial(nint[i] - sint[i]) for i in eachindex(sint)]
    aux = (s = sint, ntr = nint, logchoose = logchoose)
    p̄ = clamp(sum(s) / max(sum(ntr), 1), 1e-4, 1 - 1e-4)
    θβ0 = zeros(size(Xμ, 2))
    θβ0[1] = log(p̄ / (1 - p̄))
    return _fit_phylo_mean_laplace(
        fam, Val(:binomial), aux, length(s), Xμ, labels, tree, nmμ, grp, g_tol;
        θβ0 = θβ0, se = se, polish_iterations = polish_iterations,
        scales = Dict(:trials => Float64.(nint)), record_modes = true
    )
end

# Shared Gamma setup for the sparse-Laplace nuisance routes (phylo + general-cov):
# the shape-dependent `aux_from`, the fixed-effect start and the method-of-moments
# log-σ start (σ = 1/√α). Keeps the tree and relmat fitters identical given Q.
# (Constant-σ path only; the covariate-dispersion #164 path builds its own
# per-observation aux in-place.)
function _gamma_laplace_setup(y, Xμ; raw_scales::Bool = false)
    yv = Float64.(y)
    function aux_from(logsigma)
        α = exp(raw_scales ? -2 * logsigma : clamp(-2 * logsigma, -8.0, 8.0))
        lconst = [α * log(α) - loggamma(α) + (α - 1) * log(yv[i]) for i in eachindex(yv)]
        return (y = yv, shape = α, lconst = lconst)
    end
    ȳ = sum(yv) / length(yv)
    v = sum(abs2, yv .- ȳ) / max(length(yv) - 1, 1)
    α0 = max(ȳ^2 / max(v, eps()), 3.0)
    θβ0 = zeros(size(Xμ, 2))
    θβ0[1] = log(ȳ + eps())
    return aux_from, θβ0, -0.5 * log(α0)
end

function _fit_gamma_phylo_laplace(fam, y, Xμ, Xσ, labels, tree, nmμ, nmσ, grp,
                                  g_tol; se::Bool = true,
                                  polish_iterations::Int = 5)
    if size(Xσ, 2) == 1 && all(x -> x == 1.0, @view Xσ[:, 1])
        # constant-σ (sigma ~ 1): shared setup with the relmat route (#271)
        aux_from, θβ0, θσ0 = _gamma_laplace_setup(y, Xμ)
        return _fit_phylo_mean_laplace_nuisance(
            fam, Val(:gamma_fixed), aux_from, length(y), Xμ, labels, tree, nmμ, nmσ,
            grp, g_tol; θβ0 = θβ0, θσ0 = θσ0, sigma_scale = exp,
            se = se, polish_iterations = polish_iterations, record_modes = true
        )
    end
    # Covariate dispersion (#164): the σ-axis is a per-observation linear
    # predictor ησ = Xσ·βσ; the hetero aux turns ησ into the per-observation
    # shape vector α = exp(-2·ησ).
    yv = Float64.(y)
    ȳ = sum(yv) / length(yv)
    v = sum(abs2, yv .- ȳ) / max(length(yv) - 1, 1)
    α0 = max(ȳ^2 / max(v, eps()), 3.0)
    θβ0 = zeros(size(Xμ, 2))
    θβ0[1] = log(ȳ + eps())
    function aux_from_hetero(ησ)
        α = exp.(clamp.(-2 .* ησ, -8.0, 8.0))
        lconst = [α[i] * log(α[i]) - loggamma(α[i]) + (α[i] - 1) * log(yv[i]) for i in eachindex(yv)]
        return (y = yv, shape = α, lconst = lconst)
    end
    θσ0 = zeros(size(Xσ, 2))
    θσ0[1] = -0.5 * log(α0)                   # intercept; slopes 0
    return _fit_phylo_mean_laplace_hetero(
        fam, Val(:gamma_hetero), aux_from_hetero, length(yv), Xμ, Xσ, labels, tree,
        nmμ, nmσ, grp, g_tol; θβ0 = θβ0, θσ0 = θσ0, sigma_scale = exp,
        se = se, polish_iterations = polish_iterations, record_modes = true
    )
end

"""
    _fit_gamma_relmat_laplace(fam, y, Xμ, Xσ, C, labels, nmμ, nmσ, grp, g_tol; se, normalize)

Gamma sparse-Laplace fit with a general user-supplied PD covariance `C` on the
mean random intercept (`relmat`/`animal`/`spatial(1 | grp)`), with the shape `α`
(via the `sigma` slot, σ = 1/√α) a fixed nuisance parameter. Reuses the verified
phylo nuisance spine via [`_general_cov_setup`](@ref); only the prior precision
differs (`C⁻¹` vs the tree topology). By default `C` is used as supplied
(raw, as native drmTMB does); `normalize = true` rescales it to a correlation
matrix (used only for the precomputed spatial route). Exact O(p) gradient carries over (#167).
"""
function _fit_gamma_relmat_laplace(fam, y, Xμ, Xσ, C, labels, nmμ, nmσ, grp,
                                   g_tol; se::Bool = true, normalize::Bool = false,
                                   polish_iterations::Int = 5)
    size(Xσ, 2) == 1 || error("drm(Gamma()): a `relmat`/`animal`/`spatial` random effect requires `sigma ~ 1`; a covariate `sigma` formula is not implemented on this route. Refit with `sigma ~ 1` (#945).")
    all(x -> x == 1.0, @view Xσ[:, 1]) ||
        error("drm(Gamma()): a `relmat`/`animal`/`spatial` random effect requires `sigma ~ 1`; a covariate `sigma` formula is not implemented on this route. Refit with `sigma ~ 1` (#945).")
    Q, leaf_node = _general_cov_setup(C, labels; normalize)
    aux_from, θβ0, θσ0 = _gamma_laplace_setup(y, Xμ)
    return _fit_general_mean_laplace_nuisance(
        fam, Val(:gamma_fixed), aux_from, length(y), Xμ, Q, leaf_node, nmμ, nmσ,
        grp, g_tol; θβ0 = θβ0, θσ0 = θσ0, sigma_scale = exp,
        se = se, polish_iterations = polish_iterations
    )
end

# Shared Beta setup for the sparse-Laplace nuisance routes (phylo + general-cov):
# the precision-dependent `aux_from` (φ = 1/σ², logit-transformed responses cached),
# the fixed-effect start and the method-of-moments log-σ start. Keeps the tree and
# relmat fitters numerically identical given the same precision Q. (Constant-σ path
# only; the covariate-dispersion #164 path builds its own per-observation aux.)
function _beta_laplace_setup(y, Xμ; raw_scales::Bool = false)
    yv = Float64.(y)
    ylogit = log.(yv) .- log1p.(-yv)
    function aux_from(logsigma)
        φ = exp(raw_scales ? -2 * logsigma : clamp(-2 * logsigma, -8.0, 8.0))
        return (y = yv, precision = φ, ylogit = ylogit,
                lgammaφ = loggamma(φ), digammaφ = digamma(φ))
    end
    ȳ = clamp(sum(yv) / length(yv), 1e-4, 1 - 1e-4)
    v = sum(abs2, yv .- ȳ) / max(length(yv) - 1, 1)
    φ0 = max(ȳ * (1 - ȳ) / max(v, eps()) - 1, 0.5)
    θβ0 = zeros(size(Xμ, 2))
    θβ0[1] = log(ȳ / (1 - ȳ))
    return aux_from, θβ0, -0.5 * log(φ0)
end

function _fit_beta_phylo_laplace(fam, y, Xμ, Xσ, labels, tree, nmμ, nmσ, grp,
                                 g_tol; se::Bool = true,
                                 polish_iterations::Int = 0)
    if size(Xσ, 2) == 1 && all(x -> x == 1.0, @view Xσ[:, 1])
        # constant-σ (sigma ~ 1): shared setup with the relmat route (#271)
        aux_from, θβ0, θσ0 = _beta_laplace_setup(y, Xμ)
        return _fit_phylo_mean_laplace_nuisance(
            fam, Val(:beta_fixed), aux_from, length(y), Xμ, labels, tree, nmμ, nmσ,
            grp, g_tol; θβ0 = θβ0, θσ0 = θσ0, sigma_scale = exp,
            se = se, polish_iterations = polish_iterations, record_modes = true
        )
    end
    # Covariate dispersion (#164): the σ-axis is a per-observation linear
    # predictor ησ = Xσ·βσ; the hetero aux turns ησ into the per-observation
    # precision vector φ = exp(-2·ησ).
    yv = Float64.(y)
    ylogit = log.(yv) .- log1p.(-yv)
    ȳ = clamp(sum(yv) / length(yv), 1e-4, 1 - 1e-4)
    v = sum(abs2, yv .- ȳ) / max(length(yv) - 1, 1)
    φ0 = max(ȳ * (1 - ȳ) / max(v, eps()) - 1, 0.5)
    θβ0 = zeros(size(Xμ, 2))
    θβ0[1] = log(ȳ / (1 - ȳ))
    function aux_from_hetero(ησ)
        φ = exp.(clamp.(-2 .* ησ, -8.0, 8.0))
        return (y = yv, precision = φ, ylogit = ylogit,
                lgammaφ = loggamma.(φ), digammaφ = digamma.(φ))
    end
    θσ0 = zeros(size(Xσ, 2))
    θσ0[1] = -0.5 * log(φ0)                   # intercept; slopes 0
    return _fit_phylo_mean_laplace_hetero(
        fam, Val(:beta_hetero), aux_from_hetero, length(yv), Xμ, Xσ, labels, tree,
        nmμ, nmσ, grp, g_tol; θβ0 = θβ0, θσ0 = θσ0, sigma_scale = exp,
        se = se, polish_iterations = polish_iterations, record_modes = true
    )
end

"""
    _fit_beta_relmat_laplace(fam, y, Xμ, Xσ, C, labels, nmμ, nmσ, grp, g_tol; se)

Beta sparse-Laplace fit with a general user-supplied PD covariance `C` on the mean
(logit) random intercept (`relmat`/`animal`/`spatial(1 | grp)`), with the precision
`φ` (via the `sigma` slot, σ = 1/√φ) a fixed nuisance parameter. Reuses the verified
phylo nuisance spine via [`_general_cov_setup`](@ref); only the prior precision
differs (`C⁻¹` vs the tree topology). `C` is used as supplied (raw, as native
drmTMB does); `normalize = true` rescales it to a correlation matrix (used only for
the precomputed spatial route). Exact O(p) gradient carries over (#167).
"""
function _fit_beta_relmat_laplace(fam, y, Xμ, Xσ, C, labels, nmμ, nmσ, grp,
                                  g_tol; se::Bool = true,
                                  polish_iterations::Int = 0,
                                  normalize::Bool = false)
    size(Xσ, 2) == 1 || error("drm(Beta()): a `relmat`/`animal`/`spatial` random effect requires `sigma ~ 1`; a covariate `sigma` formula is not implemented on this route. Refit with `sigma ~ 1` (#945).")
    all(x -> x == 1.0, @view Xσ[:, 1]) ||
        error("drm(Beta()): a `relmat`/`animal`/`spatial` random effect requires `sigma ~ 1`; a covariate `sigma` formula is not implemented on this route. Refit with `sigma ~ 1` (#945).")
    Q, leaf_node = _general_cov_setup(C, labels; normalize)
    aux_from, θβ0, θσ0 = _beta_laplace_setup(y, Xμ)
    return _fit_general_mean_laplace_nuisance(
        fam, Val(:beta_fixed), aux_from, length(y), Xμ, Q, leaf_node, nmμ, nmσ,
        grp, g_tol; θβ0 = θβ0, θσ0 = θσ0, sigma_scale = exp,
        se = se, polish_iterations = polish_iterations
    )
end

# Shared beta-binomial setup for the sparse-Laplace nuisance routes (phylo +
# crossed; #166): the precision-dependent `aux_from` (φ = 1/σ², the
# per-observation `lgamma_nphi[i] = loggamma(ntr[i]+φ)` rebuilt each outer
# iterate since it depends on φ, mirroring `_beta_laplace_setup`), the
# fixed-effect start, and a moderate-precision log-σ start (matches
# `_fit_betabinomial_ranef`'s φ ≈ 10 init). Constant-σ (overdispersion) only;
# nonconstant-sigma beta-binomial is out of scope for #166.
function _betabinomial_laplace_setup(s, ntr, Xμ)
    sint = round.(Int, s)
    nint = round.(Int, ntr)
    logchoose = [_logfactorial(nint[i]) - _logfactorial(sint[i]) - _logfactorial(nint[i] - sint[i]) for i in eachindex(sint)]
    function aux_from(logsigma)
        φ = exp(clamp(-2 * logsigma, -8.0, 8.0))
        lgamma_nphi = [loggamma(nint[i] + φ) for i in eachindex(nint)]
        return (s = sint, ntr = nint, logchoose = logchoose, precision = φ,
                lgamma_nphi = lgamma_nphi, lgammaφ = loggamma(φ), digammaφ = digamma(φ))
    end
    p̄ = clamp(sum(s) / max(sum(ntr), 1), 1e-4, 1 - 1e-4)
    θβ0 = zeros(size(Xμ, 2))
    θβ0[1] = log(p̄ / (1 - p̄))
    return aux_from, θβ0, -0.5 * log(10.0)   # moderate precision init (φ ≈ 10)
end

"""
    _fit_betabinomial_phylo_laplace(fam, s, ntr, Xμ, labels, tree, nmμ, nmσ, grp, g_tol; se)

Beta-binomial sparse-Laplace fit with a phylogenetic random intercept
`phylo(1 | grp)` on the logit mean, constant-σ (overdispersion) only. Reuses
the verified Beta-family nuisance Laplace spine
([`_fit_phylo_mean_laplace_nuisance`](@ref)) with the `:betabinomial_fixed`
kernel — shifted digamma/trigamma/polygamma arguments (`s+a`, `n-s+b`, `n+a+b`)
replace the Beta kernel's `(a, b)` arguments.
"""
function _fit_betabinomial_phylo_laplace(fam, s, ntr, Xμ, labels, tree, nmμ, nmσ,
                                         grp, g_tol; se::Bool = true,
                                         polish_iterations::Int = 0)
    aux_from, θβ0, θσ0 = _betabinomial_laplace_setup(s, ntr, Xμ)
    nint = round.(Int, ntr)
    return _fit_phylo_mean_laplace_nuisance(
        fam, Val(:betabinomial_fixed), aux_from, length(s), Xμ, labels, tree, nmμ, nmσ,
        grp, g_tol; θβ0 = θβ0, θσ0 = θσ0, sigma_scale = exp,
        se = se, polish_iterations = polish_iterations,
        extra_scales = Dict(:trials => Float64.(nint)), record_modes = true
    )
end

const CROSSED_SPARSE_Q_THRESHOLD = 512

function _crossed_dense_hessian(diagH, weights, gidx, G, hidx, Hh)
    q = G + Hh
    Hmat = zeros(Float64, q, q)
    @inbounds for j in 1:q
        Hmat[j, j] = diagH[j]
    end
    @inbounds for i in eachindex(weights)
        gi = gidx[i]
        hi = G + hidx[i]
        w = weights[i]
        Hmat[gi, hi] += w
        Hmat[hi, gi] += w
    end
    return Hmat
end

function _crossed_sparse_hessian(diagH, weights, gidx, G, hidx, Hh)
    n = length(weights)
    q = G + Hh
    rows = Vector{Int}(undef, q + 2n)
    cols = Vector{Int}(undef, q + 2n)
    vals = Vector{Float64}(undef, q + 2n)
    @inbounds for j in 1:q
        rows[j] = j
        cols[j] = j
        vals[j] = diagH[j]
    end
    offset = q
    @inbounds for i in 1:n
        gi = gidx[i]
        hi = G + hidx[i]
        w = weights[i]
        rows[offset + 2i - 1] = gi
        cols[offset + 2i - 1] = hi
        vals[offset + 2i - 1] = w
        rows[offset + 2i] = hi
        cols[offset + 2i] = gi
        vals[offset + 2i] = w
    end
    return sparse(rows, cols, vals, q, q)
end

function _crossed_hessian(diagH, weights, gidx, G, hidx, Hh)
    q = G + Hh
    q > CROSSED_SPARSE_Q_THRESHOLD ?
        _crossed_sparse_hessian(diagH, weights, gidx, G, hidx, Hh) :
        _crossed_dense_hessian(diagH, weights, gidx, G, hidx, Hh)
end

function _crossed_selected_inverse_entries(ch, gidx, G, hidx, Hh)
    q = G + Hh
    if !(ch isa SparseArrays.CHOLMOD.Factor)
        Hinv = ch \ Matrix{Float64}(I, q, q)
        hd = diag(Hinv)
        cross = Vector{Float64}(undef, length(gidx))
        @inbounds for i in eachindex(gidx)
            cross[i] = Hinv[gidx[i], G + hidx[i]]
        end
        return hd, cross
    end
    S = takahashi_selinv(ch)
    hd = diag(S)
    cross = Vector{Float64}(undef, length(gidx))
    @inbounds for i in eachindex(gidx)
        cross[i] = S[gidx[i], G + hidx[i]]
    end
    return hd, cross
end

function _poisson_crossed_mode(y, η0, gidx, G, hidx, Hh, logσ; b0 = nothing,
                               maxiter::Int = 60, tol::Real = 1e-8)
    q = G + Hh
    b = b0 === nothing ? zeros(q) : copy(b0)
    invg = exp(-2 * logσ[1])
    invh = exp(-2 * logσ[2])

    function joint_no_const(bb)
        s = zero(eltype(bb))
        @inbounds for i in eachindex(y)
            η = clamp(η0[i] + bb[gidx[i]] + bb[G+hidx[i]], -30.0, 30.0)
            s += exp(η) - y[i] * η
        end
        return s + 0.5 * invg * sum(abs2, @view bb[1:G]) +
                   0.5 * invh * sum(abs2, @view bb[G+1:G+Hh])
    end

    ch = nothing
    iters = 0
    for iter in 1:maxiter
        iters = iter
        T = eltype(b)
        grad = zeros(T, q)
        diagH = zeros(Float64, q)
        weights = Vector{Float64}(undef, length(y))
        @inbounds for i in eachindex(y)
            gi = gidx[i]
            hi = G + hidx[i]
            η = clamp(η0[i] + b[gi] + b[hi], -30.0, 30.0)
            μ = exp(η)
            r = μ - y[i]
            grad[gi] += r
            grad[hi] += r
            diagH[gi] += μ
            diagH[hi] += μ
            weights[i] = μ
        end
        @inbounds for j in 1:G
            grad[j] += invg * b[j]
            diagH[j] += invg
        end
        @inbounds for j in (G+1):q
            grad[j] += invh * b[j]
            diagH[j] += invh
        end
        Hmat = _crossed_hessian(diagH, weights, gidx, G, hidx, Hh)
        ch = cholesky(Symmetric(Hmat); check = false)
        issuccess(ch) || return b, ch, iters, false
        step = ch \ grad
        sn = norm(step)
        sn <= tol * (1 + norm(b)) && return b, ch, iters, true

        # The crossed-Poisson joint is strictly convex in b (convex Poisson data
        # term + diagonal Gaussian prior), so the same fix as `_poisson_phylo_mode`
        # applies: inside the quadratic-convergence basin (small step) the full
        # Newton step is contractive, but the backtracking line search there STALLS
        # on rounding-level decreases and would exhaust, leaving the mode only
        # loosely converged (~1e-6) — which then shows up as finite-difference noise
        # in the marginal gradient. So in the basin take the FULL Newton step;
        # keep the safeguarded line search only far from the mode.
        if sn <= 1e-3 * (1 + norm(b))
            b = b .- step
        else
            f0 = joint_no_const(b)
            α = 1.0
            accepted = false
            while α >= 1e-4
                trial = b .- α .* step
                if joint_no_const(trial) <= f0
                    b = trial
                    accepted = true
                    break
                end
                α *= 0.5
            end
            accepted || return b, ch, iters, false
        end
    end
    # Cap exhausted without the step meeting `tol` (#1024): `b` is not the mode
    # and `ch` factors the Hessian at the previous iterate, so report failure
    # and let the caller take its non-finite-objective sentinel path.
    return b, ch, iters, false
end

"""
    _poisson_crossed_laplace_fg(y, Xμ, gidx, G, hidx, Hh, lf, θ; grad, b0, newton_tol, newton_maxiter)

Module-level f/g evaluation of the Poisson crossed-random-intercepts Laplace
marginal NLL at a single θ, used both by `_fit_poisson_crossed_intercepts_laplace`
and by the standing FD-vs-analytic gradient gate (#165). Hoisting it out of the
fit closure lets the gate drive a *controlled, tightly-converged, warm-started*
inner mode (the same recipe the q4 Q-gate / the Poisson-phylo gate use to reach
≤ 1e-6). Returns `(val[, grad], b, ok)`; on a non-PD inner solve `ok = false`.
"""
function _poisson_crossed_laplace_fg(y, Xμ, gidx, G, hidx, Hh, lf, θ;
                                     grad::Bool = false, b0 = nothing,
                                     newton_tol::Real = 1e-10, newton_maxiter::Int = 60)
    n = length(y)
    pμ = length(θ) - 2
    logσ = clamp.(θ[pμ+1:pμ+2], -8.0, 3.0)
    η0 = Xμ * θ[1:pμ]
    b, ch, _, ok = _poisson_crossed_mode(y, η0, gidx, G, hidx, Hh, logσ;
                                         b0 = b0, tol = newton_tol, maxiter = newton_maxiter)
    if !ok
        return grad ? (1e18, fill(NaN, length(θ)), b, false) : (1e18, b, false)
    end
    data = zero(eltype(θ))
    invg = exp(-2 * logσ[1])
    invh = exp(-2 * logσ[2])
    prior = 0.5 * invg * sum(abs2, @view b[1:G]) +
            0.5 * invh * sum(abs2, @view b[G+1:G+Hh])
    gradβ_raw = zeros(eltype(θ), pμ)
    μstore = Vector{eltype(θ)}(undef, n)
    @inbounds for i in eachindex(y)
        η = clamp(η0[i] + b[gidx[i]] + b[G+hidx[i]], -30.0, 30.0)
        μ = exp(η)
        μstore[i] = μ
        data += μ - y[i] * η + lf[i]
        r = μ - y[i]
        for k in 1:pμ
            gradβ_raw[k] += Xμ[i, k] * r
        end
    end
    val = data + prior + G * logσ[1] + Hh * logσ[2] + 0.5 * logdet(ch)
    grad || return val, b, true

    hd, crossinv = _crossed_selected_inverse_entries(ch, gidx, G, hidx, Hh)
    tlogdet = zeros(eltype(θ), G + Hh)             # Z' * (μ .* leverage)
    crossβ = zeros(eltype(θ), G + Hh, pμ)          # Z' * (μ .* Xβ_col)
    gβ = gradβ_raw
    @inbounds for i in eachindex(y)
        gi = gidx[i]
        hi = G + hidx[i]
        lever = hd[gi] + hd[hi] + 2 * crossinv[i]
        μi = μstore[i]
        μlever = μi * lever
        tlogdet[gi] += μlever
        tlogdet[hi] += μlever
        adj = 0.5 * μlever
        for k in 1:pμ
            xik = Xμ[i, k]
            gβ[k] += xik * adj
            crossβ[gi, k] += μi * xik
            crossβ[hi, k] += μi * xik
        end
    end
    implicit = ch \ tlogdet
    @inbounds for k in 1:pμ
        gβ[k] -= 0.5 * dot(@view(crossβ[:, k]), implicit)
    end
    gσ1 = G - invg * (sum(abs2, @view b[1:G]) + sum(@view hd[1:G]))
    gσ2 = Hh - invh * (sum(abs2, @view b[G+1:G+Hh]) + sum(@view hd[G+1:G+Hh]))
    gσ1 += dot(@view(implicit[1:G]), invg .* @view(b[1:G]))
    gσ2 += dot(@view(implicit[G+1:G+Hh]), invh .* @view(b[G+1:G+Hh]))
    return val, vcat(gβ, [gσ1, gσ2]), b, true
end

function _fit_poisson_crossed_intercepts_laplace(fam::Poisson, y, Xμ, gidx, G, hidx, Hh,
                                                 nmμ, labels, g_tol; se::Bool = true,
                                                 polish_iterations::Int = 35)
    n = length(y)
    pμ = size(Xμ, 2)
    lf = [_logfactorial(round(Int, yi)) for yi in y]
    last_b = zeros(G + Hh)

    function eval_laplace(θ; grad::Bool = false)
        if grad
            val, g, b, ok = _poisson_crossed_laplace_fg(
                y, Xμ, gidx, G, hidx, Hh, lf, θ; grad = true, b0 = last_b
            )
            if !ok
                val, g, b, ok = _poisson_crossed_laplace_fg(
                    y, Xμ, gidx, G, hidx, Hh, lf, θ; grad = true, b0 = zeros(G + Hh)
                )
            end
            ok || return 1e18, fill(NaN, length(θ))
            last_b .= b
            return val, g
        else
            val, b, ok = _poisson_crossed_laplace_fg(
                y, Xμ, gidx, G, hidx, Hh, lf, θ; grad = false, b0 = last_b
            )
            if !ok
                val, b, ok = _poisson_crossed_laplace_fg(
                    y, Xμ, gidx, G, hidx, Hh, lf, θ; grad = false, b0 = zeros(G + Hh)
                )
            end
            ok || return 1e18
            last_b .= b
            return val
        end
    end

    nll(θ) = eval_laplace(θ; grad = false)
    function grad!(Gout, θ)
        _, g = eval_laplace(θ; grad = true)
        Gout .= g
        return Gout
    end

    θ0 = zeros(pμ + 2)
    θ0[1:pμ] .= _poisson_fixed_start(y, Xμ)
    θ0[pμ+1] = log(0.4)
    θ0[pμ+2] = log(0.4)
    od = Optim.OnceDifferentiable(nll, grad!, θ0)
    method = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking())
    res_fast = Optim.optimize(od, θ0, method, Optim.Options(g_tol = g_tol, iterations = 250))
    res = if polish_iterations > 0
        try
            Optim.optimize(nll, Optim.minimizer(res_fast), Optim.LBFGS(),
                           Optim.Options(g_tol = g_tol, iterations = polish_iterations))
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the fit (#1705)
            res_fast
        end
    else
        res_fast
    end
    θ̂ = Optim.minimizer(res)
    gfinal = zeros(length(θ̂))
    grad!(gfinal, θ̂)
    nllhat = nll(θ̂)
    converged = _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol)
    V = if se
        Hθ = if _se_hessian_path(θ̂; sd = (pμ + 1):(pμ + 2), sd_lo = _SE_LOGSD_LO) === :value
            _warn_value_hessian("sparse-Laplace Poisson (crossed intercepts)")
            _finite_hessian(nll, θ̂; h = _fd_hessian_step(n))
        else
            _finite_hessian_from_gradient(
                _se_grad((θ, tol) -> _poisson_crossed_laplace_fg(
                    y, Xμ, gidx, G, hidx, Hh, lf, θ; grad = true, b0 = zeros(G + Hh),
                    newton_tol = tol, newton_maxiter = _SE_MODE_MAXITER)),
                θ̂; context = "sparse-Laplace Poisson (crossed intercepts)")
        end
        _vcov_from_fd_hessian(Hθ; context = "sparse-Laplace Poisson (crossed intercepts)")
    else
        fill(NaN, length(θ̂), length(θ̂))
    end
    blocks = [:mu => 1:pμ, :resd => (pμ+1):(pμ+2)]
    names = [:mu => nmμ, :resd => labels]
    means = Dict(:mu => exp.(Xμ * θ̂[1:pμ]))
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict{Symbol,Vector{Float64}}()
    # fitted-row modes for `fitted(fit)` (conditional default): fresh mode solve at θ̂ (step tolerance 1e-8)
    let (bm, _, _, okm) = _poisson_crossed_mode(y, Xμ * θ̂[1:pμ], gidx, G, hidx, Hh,
                                                clamp.(θ̂[pμ+1:pμ+2], -8.0, 3.0);
                                                b0 = zeros(G + Hh), tol = 1e-8)
        okm ? _record_cond_fit!(scales, bm[gidx] .+ bm[G .+ hidx]) : (scales[:cond_fit_failed] = [1.0])
    end
    fit = DrmFit(fam, blocks, names, θ̂, Matrix(V), -nllhat, n, converged, means, obs, scales)
    _warn_laplace_clamp(fit)   # #959: say when a clamp is active
    return _withnll(fit, nll, grad!)
end

"""
    _fit_poisson_crossed_laplace(fam, y, Xμ, comps, nmμ, g_tol)

Internal engine-lane fitter for Poisson random-intercept GLMMs with one or more
independent scalar random-effect components. `comps` is a vector of
`(w, gidx, G, label)` tuples, matching the Gaussian multi-RE fitter.
"""
function _fit_poisson_crossed_laplace(fam::Poisson, y, Xμ, comps, nmμ, g_tol; se::Bool = true,
                                      polish_iterations::Int = 35)
    length(comps) == 1 && begin
        w, gidx, G, label = comps[1]
        all(==(1.0), w) && return _fit_poisson_ranef(fam, y, Xμ, gidx, G, nmμ, Symbol(label), g_tol)
    end
    if length(comps) == 2 && all(==(1.0), comps[1][1]) && all(==(1.0), comps[2][1])
        return _fit_poisson_crossed_intercepts_laplace(
            fam, y, Xμ, comps[1][2], comps[1][3], comps[2][2], comps[2][3],
            nmμ, [comps[1][4], comps[2][4]], g_tol; se = se,
            polish_iterations = polish_iterations
        )
    end

    n = length(y)
    pμ = size(Xμ, 2)
    Z, compid, Gks = _laplace_re_design(comps, n)
    K = length(comps)
    labels = [c[4] for c in comps]
    lf = [_logfactorial(round(Int, yi)) for yi in y]

    # Per-observation loaded RE columns: obscol[i,k] = column of Z that
    # observation i loads for component k (offs[k] + gidx_k[i]). Used to read the
    # selected-inverse entries zᵢ' H⁻¹ zᵢ = Σ_{k,l} S[obscol[i,k], obscol[i,l]]
    # from the O(nnz) Takahashi selected inverse (#326) instead of a dense Hinv.
    offs = cumsum([0; Gks])
    obscol = Matrix{Int}(undef, n, K)
    obsw = Matrix{Float64}(undef, n, K)   # zᵢₖ, the loading of row i on its column for k
    @inbounds for k in 1:K
        w_k = comps[k][1]; gidx_k = comps[k][2]
        for i in 1:n
            obscol[i, k] = offs[k] + gidx_k[i]
            obsw[i, k] = w_k[i]
        end
    end

    last_b = zeros(size(Z, 2))
    last_iters = Ref(0)
    function eval_laplace(θ; grad::Bool = false, tight::Bool = false, mode_tol::Real = _SE_MODE_TOL)
        βμ = θ[1:pμ]
        logσ = clamp.(θ[pμ+1:pμ+K], -8.0, 3.0)
        η0 = Xμ * βμ
        if tight
            # SE build (#1073): cold start + tightened inner solve; touches no warm state.
            b, ch, iters, ok = _poisson_laplace_mode(y, η0, Z, compid, logσ;
                b0 = zeros(size(Z, 2)), tol = mode_tol, maxiter = _SE_MODE_MAXITER)
            ok || return grad ? (1e18, fill(NaN, length(θ))) : 1e18
        else
            b, ch, iters, ok = _poisson_laplace_mode(y, η0, Z, compid, logσ; b0 = last_b)
            if !ok
                b, ch, iters, ok = _poisson_laplace_mode(y, η0, Z, compid, logσ; b0 = zeros(size(Z, 2)))
            end
            last_iters[] = iters
            ok || return grad ? (1e18, fill(NaN, length(θ))) : 1e18
            last_b .= b
        end
        η = clamp.(η0 .+ Z * b, -30.0, 30.0)
        μ = exp.(η)
        data = zero(eltype(θ))
        @inbounds for i in eachindex(y)
            data += μ[i] - y[i] * η[i] + lf[i]
        end
        invvar = exp.(-2 .* logσ[compid])
        prior = 0.5 * sum(invvar .* b .* b)
        logprior_scale = sum(Gks[k] * logσ[k] for k in 1:K)
        val = data + prior + logprior_scale + 0.5 * logdet(ch)
        grad || return val

        # Exact Laplace gradient via the implicit-function theorem (#165),
        # generalising the verified two-block crossed path
        # (`_fit_crossed_mean_laplace`) to K components. For Poisson the data
        # Hessian weight and its η-derivative coincide (d²ℓ = d³ℓ = μ), so a
        # single μ drives both the logdet term and the cross term.
        #
        # The marginal is  L(θ) = f(b̂,θ) + ½ logdet H,  H = Z'diag(μ)Z + P.
        # Because b̂ solves ∂f/∂b = 0, the total derivative splits into an
        # explicit part (b̂ held fixed) plus an implicit part through db̂/dθ:
        #   dL/dθ = ∂L/∂θ + (∂[½ logdet H]/∂b)·db̂/dθ,
        #   db̂/dθ = −H⁻¹ (∂²f/∂b∂θ).
        # O(nnz) selected-inverse spine (#326): read hd = diag(H⁻¹) and the
        # per-observation lever zᵢ' H⁻¹ zᵢ from the Takahashi selected inverse
        # rather than materialising a dense q×q H⁻¹. Every co-occurring column
        # pair S[obscol[i,k], obscol[i,l]] is inside the selected-inverse pattern
        # (those columns interact in H), so the lever is EXACT. Falls back to the
        # dense inverse only if the factor is not a sparse CHOLMOD factor.
        if ch isa SparseArrays.CHOLMOD.Factor
            S = takahashi_selinv(ch)
            hd = diag(S)
            lever = Vector{Float64}(undef, n)
            @inbounds for i in 1:n
                acc = 0.0
                # zᵢ' H⁻¹ zᵢ = Σ zᵢₖ zᵢₗ S[.,.]: a random-slope loading is not 1 (W12D-06-F1)
                for k in 1:K, l in 1:K
                    acc += obsw[i, k] * S[obscol[i, k], obscol[i, l]] * obsw[i, l]
                end
                lever[i] = acc
            end
        else
            Hinv = ch \ Matrix{Float64}(I, size(Z, 2), size(Z, 2))
            ZH = Z * Hinv
            lever = vec(sum(ZH .* Z, dims = 2))          # zᵢ' H⁻¹ zᵢ  (exact)
            hd = diag(Hinv)
        end

        # Explicit part (b̂ frozen): data score + ½ tr(H⁻¹ ∂H/∂θ).
        gβ = Vector(Xμ' * (μ .- y .+ 0.5 .* μ .* lever))
        gσ = zeros(K)
        @inbounds for j in eachindex(compid)
            k = compid[j]
            gσ[k] += -invvar[j] * b[j]^2 - invvar[j] * hd[j]
        end
        @inbounds for k in 1:K
            gσ[k] += Gks[k]
        end

        # Implicit part: tlogdet = ∂(2·½ logdet H)/∂b carrier = Z'(μ ⊙ lever),
        # implicit = H⁻¹ tlogdet, contracted against the mixed second
        # derivatives ∂²f/∂b∂β = Z'diag(μ)X and ∂²f/∂b∂logσ_k = −2 invvar b.
        tlogdet = Vector(Z' * (μ .* lever))
        implicit = ch \ tlogdet                          # H⁻¹ tlogdet via the factor (O(nnz))
        crossβ = Matrix(Z' * (μ .* Xμ))                  # q × pμ
        @inbounds for k in 1:pμ
            gβ[k] -= 0.5 * dot(@view(crossβ[:, k]), implicit)
        end
        @inbounds for j in eachindex(compid)
            gσ[compid[j]] += implicit[j] * invvar[j] * b[j]
        end
        return val, vcat(gβ, gσ)
    end
    nll(θ) = eval_laplace(θ; grad = false)
    function grad!(G, θ)
        _, g = eval_laplace(θ; grad = true)
        G .= g
        return G
    end

    θ0 = zeros(pμ + K)
    θ0[1:pμ] .= _poisson_fixed_start(y, Xμ)
    for k in 1:K
        θ0[pμ+k] = log(0.4)
    end
    od = Optim.OnceDifferentiable(nll, grad!, θ0)
    method = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking())
    res_fast = Optim.optimize(od, θ0, method, Optim.Options(g_tol = g_tol, iterations = 250))
    res = if polish_iterations > 0
        try
            # Short polish on the exact gradient (no longer a finite-difference
            # step — the analytic gradient above is the true Laplace gradient).
            θp = Optim.minimizer(res_fast)
            odp = Optim.OnceDifferentiable(nll, grad!, θp)
            Optim.optimize(odp, θp, Optim.LBFGS(),
                           Optim.Options(g_tol = g_tol, iterations = polish_iterations))
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the fit (#1705)
            res_fast
        end
    else
        res_fast
    end
    θ̂ = Optim.minimizer(res)
    V = if se
        H = if _se_hessian_path(θ̂; sd = (pμ + 1):(pμ + K), sd_lo = _SE_LOGSD_LO) === :value
            _warn_value_hessian("sparse-Laplace Poisson (crossed)")
            _finite_hessian(nll, θ̂; h = _fd_hessian_step(n))
        else
            _finite_hessian_from_gradient(
                _se_grad((θ, tol) -> begin
                    val, g = eval_laplace(θ; grad = true, tight = true, mode_tol = tol)
                    (val, g, nothing, all(isfinite, g) && isfinite(val) && val < 1e17)
                end),
                θ̂; context = "sparse-Laplace Poisson (crossed)")
        end
        _vcov_from_fd_hessian(H; context = "sparse-Laplace Poisson (crossed)")
    else
        fill(NaN, length(θ̂), length(θ̂))
    end

    blocks = [:mu => 1:pμ, :resd => (pμ+1):(pμ+K)]
    names = [:mu => nmμ, :resd => labels]
    means = Dict(:mu => exp.(Xμ * θ̂[1:pμ]))
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict{Symbol,Vector{Float64}}()
    # #491 audit catch: this was the ONE fit function in the file still
    # reporting raw `Optim.converged(res)` — the exact anti-correlated design
    # the header documents as rejected. It never called
    # `_laplace_outer_converged` at all, so the Wave A sweep over that
    # helper's call sites could not find it. Same fixed relative criterion as
    # every sibling route now.
    nllhat = nll(θ̂)
    gfinal = zeros(length(θ̂))
    grad!(gfinal, θ̂)
    converged = _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol)
    # fitted-row modes for `fitted(fit)` (conditional default): fresh mode solve at θ̂ (step tolerance 1e-8)
    let (bm, _, _, okm) = _poisson_laplace_mode(y, Xμ * θ̂[1:pμ], Z, compid,
                                                clamp.(θ̂[pμ+1:pμ+K], -8.0, 3.0);
                                                b0 = zeros(size(Z, 2)), tol = 1e-8)
        okm ? _record_cond_fit!(scales, Z * bm) : (scales[:cond_fit_failed] = [1.0])
    end
    fit = DrmFit(fam, blocks, names, θ̂, Matrix(V), -nllhat, n, converged, means, obs, scales)
    _warn_laplace_clamp(fit)   # #959: say when a clamp is active
    return _withnll(fit, nll, grad!)
end

_laplace_logistic(η) = η >= 0 ? 1 / (1 + exp(-η)) : exp(η) / (1 + exp(η))

function _laplace_value(::Val{:binomial}, aux, i, η)
    s = aux.s[i]
    n = aux.ntr[i]
    return n * _log1pexp(η) - s * η - aux.logchoose[i]
end

function _laplace_d1(::Val{:binomial}, aux, i, η)
    return aux.ntr[i] * _laplace_logistic(η) - aux.s[i]
end

function _laplace_d2(::Val{:binomial}, aux, i, η)
    p = _laplace_logistic(η)
    return aux.ntr[i] * p * (1 - p)
end

function _laplace_d3(::Val{:binomial}, aux, i, η)
    p = _laplace_logistic(η)
    return aux.ntr[i] * p * (1 - p) * (1 - 2p)
end

_laplace_mean(::Val{:binomial}, η) = _laplace_logistic(η)
_laplace_obs(::Val{:binomial}, aux, i) = aux.s[i] / aux.ntr[i]

function _laplace_value(::Val{:nb2_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    y = aux.y[i]
    r = aux.size
    return -(aux.lconst[i] + y * log(μ) + r * log(r) - (y + r) * log(r + μ))
end

function _laplace_d1(::Val{:nb2_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    y = aux.y[i]
    r = aux.size
    return (y + r) * μ / (r + μ) - y
end

function _laplace_d2(::Val{:nb2_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    y = aux.y[i]
    r = aux.size
    return (y + r) * r * μ / (r + μ)^2
end

function _laplace_d3(::Val{:nb2_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    y = aux.y[i]
    r = aux.size
    return (y + r) * r * μ * (r - μ) / (r + μ)^3
end

_laplace_mean(::Val{:nb2_fixed}, η) = exp(clamp(η, -30.0, 30.0))
_laplace_obs(::Val{:nb2_fixed}, aux, i) = aux.y[i]

function _laplace_nuisance_value(::Val{:nb2_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    y = aux.y[i]
    r = aux.size
    dldr = -(digamma(y + r) - digamma(r)) - log(r) - 1 + log(r + μ) + (y + r) / (r + μ)
    return r * dldr
end

function _laplace_nuisance_d1(::Val{:nb2_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    y = aux.y[i]
    r = aux.size
    return r * μ * (μ - y) / (r + μ)^2
end

function _laplace_nuisance_d2(::Val{:nb2_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    y = aux.y[i]
    r = aux.size
    return r * μ * ((y + 2r) / (r + μ)^2 - 2r * (y + r) / (r + μ)^3)
end

# ---- NB2 with a per-observation log-dispersion (`sigma ~ x`; #164) ----------
# Identical likelihood to `:nb2_fixed`, but the size r is a per-observation
# vector `aux.size[i] = exp(Xσ[i,:]·βσ)` rather than one scalar. Each nuisance
# derivative is the derivative w.r.t. that observation's `log r_i` (the σ-axis
# linear predictor), so the outer fitter can chain it by Xσ to a vector βσ
# gradient. With a one-column constant Xσ this reduces exactly to `:nb2_fixed`.
function _laplace_value(::Val{:nb2_hetero}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    y = aux.y[i]
    r = aux.size[i]
    return -(aux.lconst[i] + y * log(μ) + r * log(r) - (y + r) * log(r + μ))
end

function _laplace_d12(::Val{:nb2_hetero}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    y = aux.y[i]
    r = aux.size[i]
    den = r + μ
    return (y + r) * μ / den - y, (y + r) * r * μ / den^2
end

function _laplace_v123(::Val{:nb2_hetero}, aux, i, η)
    ηc = clamp(η, -30.0, 30.0)
    μ = exp(ηc)
    y = aux.y[i]
    r = aux.size[i]
    den = r + μ
    v = -(aux.lconst[i] + y * ηc + r * log(r) - (y + r) * log(den))
    d1 = (y + r) * μ / den - y
    d2 = (y + r) * r * μ / den^2
    d3 = (y + r) * r * μ * (r - μ) / den^3
    return v, d1, d2, d3
end

function _laplace_v123_nuisance(::Val{:nb2_hetero}, aux, i, η)
    ηc = clamp(η, -30.0, 30.0)
    μ = exp(ηc)
    y = aux.y[i]
    r = aux.size[i]
    den = r + μ
    v = -(aux.lconst[i] + y * ηc + r * log(r) - (y + r) * log(den))
    d1 = (y + r) * μ / den - y
    d2 = (y + r) * r * μ / den^2
    d3 = (y + r) * r * μ * (r - μ) / den^3
    dldr = -(digamma(y + r) - digamma(r)) - log(r) - 1 + log(den) + (y + r) / den
    nv = -2 * r * dldr            # ψ = log σ, size = exp(−2ψ): chain ∂(log r)/∂ψ = −2
    nd1 = -2 * r * μ * (μ - y) / den^2
    nd2 = -2 * r * μ * ((y + 2r) / den^2 - 2r * (y + r) / den^3)
    return v, d1, d2, d3, nv, nd1, nd2
end

_laplace_mean(::Val{:nb2_hetero}, η) = exp(clamp(η, -30.0, 30.0))
_laplace_obs(::Val{:nb2_hetero}, aux, i) = aux.y[i]

# ---- Gamma with a per-observation log-dispersion (`sigma ~ x`; #164) ---------
# Identical likelihood to `:gamma_fixed`, but the shape α is a per-observation
# vector `aux.shape[i] = exp(-2·Xσ[i,:]·βσ)` rather than one scalar. Each
# nuisance derivative is the derivative w.r.t. that observation's σ-axis linear
# predictor ησ_i = Xσ[i,:]·βσ (so dα_i/dησ_i = -2α_i), letting the outer fitter
# chain it by Xσ to a vector βσ gradient. With a one-column constant Xσ this
# reduces exactly to `:gamma_fixed`.
function _laplace_value(::Val{:gamma_hetero}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    y = aux.y[i]
    α = aux.shape[i]
    return -(aux.lconst[i] - α * log(μ) - α * y / μ)
end

function _laplace_d12(::Val{:gamma_hetero}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    αy_over_μ = aux.shape[i] * aux.y[i] / μ
    return aux.shape[i] - αy_over_μ, αy_over_μ
end

function _laplace_v123(::Val{:gamma_hetero}, aux, i, η)
    ηc = clamp(η, -30.0, 30.0)
    μ = exp(ηc)
    α = aux.shape[i]
    αy_over_μ = α * aux.y[i] / μ
    v = -(aux.lconst[i] - α * ηc - αy_over_μ)
    return v, α - αy_over_μ, αy_over_μ, -αy_over_μ
end

function _laplace_v123_nuisance(::Val{:gamma_hetero}, aux, i, η)
    ηc = clamp(η, -30.0, 30.0)
    μ = exp(ηc)
    y = aux.y[i]
    α = aux.shape[i]
    αy_over_μ = α * y / μ
    v = -(aux.lconst[i] - α * ηc - αy_over_μ)
    d1 = α - αy_over_μ
    d2 = αy_over_μ
    d3 = -αy_over_μ
    dldα = -log(α) - 1 + digamma(α) - log(y) + ηc + y / μ
    return v, d1, d2, d3, -2α * dldα, -2α * (1 - y / μ), -2α * y / μ
end

_laplace_mean(::Val{:gamma_hetero}, η) = exp(clamp(η, -30.0, 30.0))
_laplace_obs(::Val{:gamma_hetero}, aux, i) = aux.y[i]

function _laplace_value(::Val{:gamma_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    y = aux.y[i]
    α = aux.shape
    return -(aux.lconst[i] - α * log(μ) - α * y / μ)
end

function _laplace_d1(::Val{:gamma_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    α = aux.shape
    return α - α * aux.y[i] / μ
end

function _laplace_d2(::Val{:gamma_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    return aux.shape * aux.y[i] / μ
end

function _laplace_d3(::Val{:gamma_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    return -aux.shape * aux.y[i] / μ
end

_laplace_mean(::Val{:gamma_fixed}, η) = exp(clamp(η, -30.0, 30.0))
_laplace_obs(::Val{:gamma_fixed}, aux, i) = aux.y[i]

function _laplace_nuisance_value(::Val{:gamma_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    y = aux.y[i]
    α = aux.shape
    dldα = -log(α) - 1 + digamma(α) - log(y) + log(μ) + y / μ
    return -2α * dldα
end

function _laplace_nuisance_d1(::Val{:gamma_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    α = aux.shape
    return -2α * (1 - aux.y[i] / μ)
end

function _laplace_nuisance_d2(::Val{:gamma_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    return -2 * aux.shape * aux.y[i] / μ
end

function _laplace_beta_terms(aux, i, η)
    μ = _laplace_logistic(clamp(η, -30.0, 30.0))
    φ = aux.precision
    a = μ * φ
    b = (1 - μ) * φ
    ylogit = aux.ylogit[i]
    A = φ * (digamma(a) - digamma(b) - ylogit)
    B = φ^2 * (trigamma(a) + trigamma(b))
    C = φ^3 * (polygamma(2, a) - polygamma(2, b))
    v = μ * (1 - μ)
    u = 1 - 2μ
    vp = v * u
    vpp = v * u^2 - 2v^2
    return μ, A, B, C, v, vp, vpp
end

function _laplace_value(::Val{:beta_fixed}, aux, i, η)
    μ = _laplace_logistic(clamp(η, -30.0, 30.0))
    φ = aux.precision
    a = μ * φ
    b = (1 - μ) * φ
    y = aux.y[i]
    return -(aux.lgammaφ - loggamma(a) - loggamma(b) + (a - 1) * log(y) + (b - 1) * log1p(-y))
end

function _laplace_d1(::Val{:beta_fixed}, aux, i, η)
    _, A, _, _, v, _, _ = _laplace_beta_terms(aux, i, η)
    return A * v
end

function _laplace_d2(::Val{:beta_fixed}, aux, i, η)
    _, A, B, _, v, vp, _ = _laplace_beta_terms(aux, i, η)
    return B * v^2 + A * vp
end

function _laplace_d3(::Val{:beta_fixed}, aux, i, η)
    _, A, B, C, v, vp, vpp = _laplace_beta_terms(aux, i, η)
    return C * v^3 + 3 * B * v * vp + A * vpp
end

_laplace_mean(::Val{:beta_fixed}, η) = _laplace_logistic(clamp(η, -30.0, 30.0))
_laplace_obs(::Val{:beta_fixed}, aux, i) = aux.y[i]

function _laplace_beta_nuisance_terms(aux, i, η)
    μ = _laplace_logistic(clamp(η, -30.0, 30.0))
    φ = aux.precision
    a = μ * φ
    b = (1 - μ) * φ
    y = aux.y[i]
    v = μ * (1 - μ)
    vp = v * (1 - 2μ)
    ta = trigamma(a)
    tb = trigamma(b)
    dA = digamma(a) - digamma(b) - aux.ylogit[i] + φ * (μ * ta - (1 - μ) * tb)
    dB = 2φ * (ta + tb) + φ^2 * (μ * polygamma(2, a) + (1 - μ) * polygamma(2, b))
    dL = -digamma(φ) + μ * digamma(a) + (1 - μ) * digamma(b) -
         μ * log(y) - (1 - μ) * log1p(-y)
    return φ, v, vp, dL, dA, dB
end

function _laplace_nuisance_value(::Val{:beta_fixed}, aux, i, η)
    φ, _, _, dL, _, _ = _laplace_beta_nuisance_terms(aux, i, η)
    return -2φ * dL
end

function _laplace_nuisance_d1(::Val{:beta_fixed}, aux, i, η)
    φ, v, _, _, dA, _ = _laplace_beta_nuisance_terms(aux, i, η)
    return -2φ * dA * v
end

function _laplace_nuisance_d2(::Val{:beta_fixed}, aux, i, η)
    φ, v, vp, _, dA, dB = _laplace_beta_nuisance_terms(aux, i, η)
    return -2φ * (dB * v^2 + dA * vp)
end

# ---- Zero-one-inflated beta (mean phylo/relmat spine; #739) ----------------
# `ZeroOneBeta()`'s mixture is P(y=0)=zoi·(1-coi), P(y=1)=zoi·coi,
# f(y∈(0,1))=(1-zoi)·Beta(y;μφ,(1-μ)φ) (zeroonebeta.jl). `zoi`/`coi` do not
# depend on the mean linear predictor η at all — an atom row (`aux.isatom[i]`)
# contributes a term that is CONSTANT in η, so its η-derivatives are exactly
# zero and it never enters the phylo/relmat mode-finding Newton solve or the
# β/σ gradient (only through the additive `value`, which is what the outer
# marginal log-likelihood needs). An interior row is exactly the `:beta_fixed`
# kernel (same `A,B,C,v,vp,vpp` closed forms) plus a `-log1p(-zoi)` offset that
# is also constant in η. `zoi`/`coi` are themselves fixed (closed-form, since
# intercept-only `zoi ~ 1`/`coi ~ 1` are Bernoulli MLEs completely separable
# from the mean/dispersion/random-effect likelihood — see
# `_zeroonebeta_laplace_setup` in zeroonebeta.jl) and travel in `aux`, not in
# the optimized θ, so no change to the nuisance-Laplace spine itself is needed.
function _laplace_value(::Val{:zeroonebeta_fixed}, aux, i, η)
    if aux.isatom[i]
        return aux.y[i] == 1 ? -(log(aux.zoi) + log(aux.coi)) : -(log(aux.zoi) + log1p(-aux.coi))
    end
    return _laplace_value(Val(:beta_fixed), aux, i, η) - log1p(-aux.zoi)
end

function _laplace_d1(::Val{:zeroonebeta_fixed}, aux, i, η)
    aux.isatom[i] && return 0.0
    return _laplace_d1(Val(:beta_fixed), aux, i, η)
end

function _laplace_d2(::Val{:zeroonebeta_fixed}, aux, i, η)
    aux.isatom[i] && return 0.0
    return _laplace_d2(Val(:beta_fixed), aux, i, η)
end

function _laplace_d3(::Val{:zeroonebeta_fixed}, aux, i, η)
    aux.isatom[i] && return 0.0
    return _laplace_d3(Val(:beta_fixed), aux, i, η)
end

_laplace_mean(::Val{:zeroonebeta_fixed}, η) = _laplace_logistic(clamp(η, -30.0, 30.0))
_laplace_obs(::Val{:zeroonebeta_fixed}, aux, i) = aux.y[i]

function _laplace_nuisance_value(::Val{:zeroonebeta_fixed}, aux, i, η)
    aux.isatom[i] && return 0.0
    return _laplace_nuisance_value(Val(:beta_fixed), aux, i, η)
end

function _laplace_nuisance_d1(::Val{:zeroonebeta_fixed}, aux, i, η)
    aux.isatom[i] && return 0.0
    return _laplace_nuisance_d1(Val(:beta_fixed), aux, i, η)
end

function _laplace_nuisance_d2(::Val{:zeroonebeta_fixed}, aux, i, η)
    aux.isatom[i] && return 0.0
    return _laplace_nuisance_d2(Val(:beta_fixed), aux, i, η)
end

# ---- Beta-binomial (successes out of known trials, constant σ; #166) --------
# Generalizes the `:beta_fixed` kernel above from Beta's continuous data term
# to beta-binomial's discrete known-trials term. log P(s) = logchoose(n,s) +
# loggamma(s+a) + loggamma(n-s+b) - loggamma(n+φ) - loggamma(a) - loggamma(b) +
# loggamma(φ), a = μφ, b = (1-μ)φ. The mean-axis score/curvature/skew (A, B, C)
# take the same `φ·(digamma(a)-digamma(b))`-type forms as `:beta_fixed`, but
# evaluated once at (a, b) and once at the *shifted* arguments (s+a, n-s+b) and
# subtracted — the "shifted digamma/trigamma/polygamma" from the design note
# (docs/dev-log/plans/2026-08-02-166-betabinomial-kernel-design.md). Constant-σ
# (overdispersion) only: `aux.precision` is a fixed scalar φ, exactly mirroring
# `:beta_fixed`'s aux shape plus the trials/logchoose/lgamma_nphi data fields.
function _laplace_betabinomial_terms(aux, i, η)
    μ = _laplace_logistic(clamp(η, -30.0, 30.0))
    φ = aux.precision
    a = μ * φ
    b = (1 - μ) * φ
    s = aux.s[i]
    n = aux.ntr[i]
    sa = s + a
    nsb = (n - s) + b
    A = φ * (digamma(a) - digamma(b)) - φ * (digamma(sa) - digamma(nsb))
    B = φ^2 * (trigamma(a) + trigamma(b)) - φ^2 * (trigamma(sa) + trigamma(nsb))
    C = φ^3 * (polygamma(2, a) - polygamma(2, b)) - φ^3 * (polygamma(2, sa) - polygamma(2, nsb))
    v = μ * (1 - μ)
    u = 1 - 2μ
    vp = v * u
    vpp = v * u^2 - 2v^2
    return μ, A, B, C, v, vp, vpp
end

function _laplace_value(::Val{:betabinomial_fixed}, aux, i, η)
    μ = _laplace_logistic(clamp(η, -30.0, 30.0))
    φ = aux.precision
    a = μ * φ
    b = (1 - μ) * φ
    s = aux.s[i]
    n = aux.ntr[i]
    return -(aux.logchoose[i] + loggamma(s + a) + loggamma((n - s) + b) -
              aux.lgamma_nphi[i] - loggamma(a) - loggamma(b) + aux.lgammaφ)
end

function _laplace_d1(::Val{:betabinomial_fixed}, aux, i, η)
    _, A, _, _, v, _, _ = _laplace_betabinomial_terms(aux, i, η)
    return A * v
end

function _laplace_d2(::Val{:betabinomial_fixed}, aux, i, η)
    _, A, B, _, v, vp, _ = _laplace_betabinomial_terms(aux, i, η)
    return B * v^2 + A * vp
end

function _laplace_d3(::Val{:betabinomial_fixed}, aux, i, η)
    _, A, B, C, v, vp, vpp = _laplace_betabinomial_terms(aux, i, η)
    return C * v^3 + 3 * B * v * vp + A * vpp
end

_laplace_mean(::Val{:betabinomial_fixed}, η) = _laplace_logistic(clamp(η, -30.0, 30.0))
_laplace_obs(::Val{:betabinomial_fixed}, aux, i) = aux.s[i] / aux.ntr[i]

# φ-axis (nuisance) derivatives for the constant-σ phylo/crossed spine. By
# Clairaut's theorem the mixed partials reuse the same (a, b, sa, nsb) terms —
# `dA`/`dB` below are ∂A/∂φ, ∂B/∂φ, exactly as `_laplace_beta_nuisance_terms`
# computes for `:beta_fixed` (see the design note for the closed forms).
function _laplace_betabinomial_nuisance_terms(aux, i, η)
    μ = _laplace_logistic(clamp(η, -30.0, 30.0))
    φ = aux.precision
    a = μ * φ
    b = (1 - μ) * φ
    s = aux.s[i]
    n = aux.ntr[i]
    sa = s + a
    nsb = (n - s) + b
    da = digamma(a); db = digamma(b); dsa = digamma(sa); dnsb = digamma(nsb)
    ta = trigamma(a); tb = trigamma(b); tsa = trigamma(sa); tnsb = trigamma(nsb)
    p2a = polygamma(2, a); p2b = polygamma(2, b)
    p2sa = polygamma(2, sa); p2nsb = polygamma(2, nsb)
    v = μ * (1 - μ)
    vp = v * (1 - 2μ)
    dL = digamma(n + φ) - aux.digammaφ + μ * (da - dsa) + (1 - μ) * (db - dnsb)
    dA = (da - db - dsa + dnsb) + φ * μ * (ta - tsa) - φ * (1 - μ) * (tb - tnsb)
    dB = 2φ * ((ta + tb) - (tsa + tnsb)) +
         φ^2 * μ * (p2a - p2sa) + φ^2 * (1 - μ) * (p2b - p2nsb)
    return φ, v, vp, dL, dA, dB
end

function _laplace_nuisance_value(::Val{:betabinomial_fixed}, aux, i, η)
    φ, _, _, dL, _, _ = _laplace_betabinomial_nuisance_terms(aux, i, η)
    return -2φ * dL
end

function _laplace_nuisance_d1(::Val{:betabinomial_fixed}, aux, i, η)
    φ, v, _, _, dA, _ = _laplace_betabinomial_nuisance_terms(aux, i, η)
    return -2φ * dA * v
end

function _laplace_nuisance_d2(::Val{:betabinomial_fixed}, aux, i, η)
    φ, v, vp, _, dA, dB = _laplace_betabinomial_nuisance_terms(aux, i, η)
    return -2φ * (dB * v^2 + dA * vp)
end

# ---- Beta with a per-observation log-dispersion (`sigma ~ x`; #164) ----------
# Identical likelihood to `:beta_fixed`, but the precision φ is a per-observation
# vector `aux.precision[i] = exp(-2·Xσ[i,:]·βσ)` rather than one scalar. The
# σ-axis derivatives are taken w.r.t. each observation's ησ_i = Xσ[i,:]·βσ
# (so dφ_i/dησ_i = -2φ_i), letting the outer fitter chain them by Xσ to a vector
# βσ gradient. The aux carries per-observation `lgammaφ[i] = loggamma(φ_i)` and
# `digammaφ[i] = digamma(φ_i)`. A one-column constant Xσ reduces this exactly to
# `:beta_fixed`.
function _laplace_value(::Val{:beta_hetero}, aux, i, η)
    μ = _laplace_logistic(clamp(η, -30.0, 30.0))
    φ = aux.precision[i]
    a = μ * φ
    b = (1 - μ) * φ
    y = aux.y[i]
    return -(aux.lgammaφ[i] - loggamma(a) - loggamma(b) + (a - 1) * log(y) + (b - 1) * log1p(-y))
end

function _laplace_d12(::Val{:beta_hetero}, aux, i, η)
    μ = _laplace_logistic(clamp(η, -30.0, 30.0))
    φ = aux.precision[i]
    a = μ * φ
    b = (1 - μ) * φ
    A = φ * (digamma(a) - digamma(b) - aux.ylogit[i])
    B = φ^2 * (trigamma(a) + trigamma(b))
    v = μ * (1 - μ)
    vp = v * (1 - 2μ)
    return A * v, B * v^2 + A * vp
end

function _laplace_v123(::Val{:beta_hetero}, aux, i, η)
    μ = _laplace_logistic(clamp(η, -30.0, 30.0))
    φ = aux.precision[i]
    a = μ * φ
    b = (1 - μ) * φ
    y = aux.y[i]
    A = φ * (digamma(a) - digamma(b) - aux.ylogit[i])
    B = φ^2 * (trigamma(a) + trigamma(b))
    C = φ^3 * (polygamma(2, a) - polygamma(2, b))
    v = μ * (1 - μ)
    u = 1 - 2μ
    vp = v * u
    vpp = v * u^2 - 2v^2
    value = -(aux.lgammaφ[i] - loggamma(a) - loggamma(b) +
              (a - 1) * log(y) + (b - 1) * log1p(-y))
    return value, A * v, B * v^2 + A * vp, C * v^3 + 3 * B * v * vp + A * vpp
end

function _laplace_v123_nuisance(::Val{:beta_hetero}, aux, i, η)
    μ = _laplace_logistic(clamp(η, -30.0, 30.0))
    φ = aux.precision[i]
    a = μ * φ
    b = (1 - μ) * φ
    y = aux.y[i]
    logy = log(y)
    log1my = log1p(-y)
    da = digamma(a)
    db = digamma(b)
    ta = trigamma(a)
    tb = trigamma(b)
    p2a = polygamma(2, a)
    p2b = polygamma(2, b)
    v = μ * (1 - μ)
    u = 1 - 2μ
    vp = v * u
    vpp = v * u^2 - 2v^2
    A = φ * (da - db - aux.ylogit[i])
    B = φ^2 * (ta + tb)
    C = φ^3 * (p2a - p2b)
    value = -(aux.lgammaφ[i] - loggamma(a) - loggamma(b) +
              (a - 1) * logy + (b - 1) * log1my)
    dL = -aux.digammaφ[i] + μ * da + (1 - μ) * db - μ * logy - (1 - μ) * log1my
    dA = da - db - aux.ylogit[i] + φ * (μ * ta - (1 - μ) * tb)
    dB = 2φ * (ta + tb) + φ^2 * (μ * p2a + (1 - μ) * p2b)
    return (value,
            A * v,
            B * v^2 + A * vp,
            C * v^3 + 3 * B * v * vp + A * vpp,
            -2φ * dL,
            -2φ * dA * v,
            -2φ * (dB * v^2 + dA * vp))
end

_laplace_mean(::Val{:beta_hetero}, η) = _laplace_logistic(clamp(η, -30.0, 30.0))
_laplace_obs(::Val{:beta_hetero}, aux, i) = aux.y[i]

function _laplace_d12(kind, aux, i, η)
    return _laplace_d1(kind, aux, i, η), _laplace_d2(kind, aux, i, η)
end

function _laplace_v123(kind, aux, i, η)
    return (_laplace_value(kind, aux, i, η),
            _laplace_d1(kind, aux, i, η),
            _laplace_d2(kind, aux, i, η),
            _laplace_d3(kind, aux, i, η))
end

function _laplace_v123_nuisance(kind, aux, i, η)
    return (_laplace_value(kind, aux, i, η),
            _laplace_d1(kind, aux, i, η),
            _laplace_d2(kind, aux, i, η),
            _laplace_d3(kind, aux, i, η),
            _laplace_nuisance_value(kind, aux, i, η),
            _laplace_nuisance_d1(kind, aux, i, η),
            _laplace_nuisance_d2(kind, aux, i, η))
end

function _laplace_d12(::Val{:binomial}, aux, i, η)
    p = _laplace_logistic(η)
    w = aux.ntr[i] * p * (1 - p)
    return aux.ntr[i] * p - aux.s[i], w
end

function _laplace_v123(::Val{:binomial}, aux, i, η)
    return (_laplace_value(Val(:binomial), aux, i, η),
            _laplace_d1(Val(:binomial), aux, i, η),
            _laplace_d2(Val(:binomial), aux, i, η),
            _laplace_d3(Val(:binomial), aux, i, η))
end

function _laplace_d12(::Val{:nb2_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    y = aux.y[i]
    r = aux.size
    den = r + μ
    return (y + r) * μ / den - y, (y + r) * r * μ / den^2
end

function _laplace_v123(::Val{:nb2_fixed}, aux, i, η)
    ηc = clamp(η, -30.0, 30.0)
    μ = exp(ηc)
    y = aux.y[i]
    r = aux.size
    den = r + μ
    v = -(aux.lconst[i] + y * ηc + r * log(r) - (y + r) * log(den))
    d1 = (y + r) * μ / den - y
    d2 = (y + r) * r * μ / den^2
    d3 = (y + r) * r * μ * (r - μ) / den^3
    return v, d1, d2, d3
end

function _laplace_v123_nuisance(::Val{:nb2_fixed}, aux, i, η)
    ηc = clamp(η, -30.0, 30.0)
    μ = exp(ηc)
    y = aux.y[i]
    r = aux.size
    den = r + μ
    v = -(aux.lconst[i] + y * ηc + r * log(r) - (y + r) * log(den))
    d1 = (y + r) * μ / den - y
    d2 = (y + r) * r * μ / den^2
    d3 = (y + r) * r * μ * (r - μ) / den^3
    dldr = -(digamma(y + r) - digamma(r)) - log(r) - 1 + log(den) + (y + r) / den
    nv = -2 * r * dldr            # ψ = log σ, size = exp(−2ψ): chain ∂(log r)/∂ψ = −2
    nd1 = -2 * r * μ * (μ - y) / den^2
    nd2 = -2 * r * μ * ((y + 2r) / den^2 - 2r * (y + r) / den^3)
    return v, d1, d2, d3, nv, nd1, nd2
end

function _laplace_d12(::Val{:gamma_fixed}, aux, i, η)
    μ = exp(clamp(η, -30.0, 30.0))
    αy_over_μ = aux.shape * aux.y[i] / μ
    return aux.shape - αy_over_μ, αy_over_μ
end

function _laplace_v123(::Val{:gamma_fixed}, aux, i, η)
    ηc = clamp(η, -30.0, 30.0)
    μ = exp(ηc)
    αy_over_μ = aux.shape * aux.y[i] / μ
    v = -(aux.lconst[i] - aux.shape * ηc - αy_over_μ)
    return v, aux.shape - αy_over_μ, αy_over_μ, -αy_over_μ
end

function _laplace_v123_nuisance(::Val{:gamma_fixed}, aux, i, η)
    ηc = clamp(η, -30.0, 30.0)
    μ = exp(ηc)
    y = aux.y[i]
    α = aux.shape
    αy_over_μ = α * y / μ
    v = -(aux.lconst[i] - α * ηc - αy_over_μ)
    d1 = α - αy_over_μ
    d2 = αy_over_μ
    d3 = -αy_over_μ
    dldα = -log(α) - 1 + digamma(α) - log(y) + ηc + y / μ
    return v, d1, d2, d3, -2α * dldα, -2α * (1 - y / μ), -2α * y / μ
end

function _laplace_d12(::Val{:beta_fixed}, aux, i, η)
    μ = _laplace_logistic(clamp(η, -30.0, 30.0))
    φ = aux.precision
    a = μ * φ
    b = (1 - μ) * φ
    A = φ * (digamma(a) - digamma(b) - aux.ylogit[i])
    B = φ^2 * (trigamma(a) + trigamma(b))
    v = μ * (1 - μ)
    vp = v * (1 - 2μ)
    return A * v, B * v^2 + A * vp
end

function _laplace_v123(::Val{:beta_fixed}, aux, i, η)
    μ, A, B, C, v, vp, vpp = _laplace_beta_terms(aux, i, η)
    φ = aux.precision
    a = μ * φ
    b = (1 - μ) * φ
    y = aux.y[i]
    value = -(aux.lgammaφ - loggamma(a) - loggamma(b) +
              (a - 1) * log(y) + (b - 1) * log1p(-y))
    return value, A * v, B * v^2 + A * vp, C * v^3 + 3 * B * v * vp + A * vpp
end

_laplace_beta_digamma_precision(aux) =
    hasproperty(aux, :digammaφ) ? aux.digammaφ : digamma(aux.precision)

function _laplace_v123_nuisance(::Val{:beta_fixed}, aux, i, η)
    μ = _laplace_logistic(clamp(η, -30.0, 30.0))
    φ = aux.precision
    a = μ * φ
    b = (1 - μ) * φ
    y = aux.y[i]
    logy = log(y)
    log1my = log1p(-y)
    da = digamma(a)
    db = digamma(b)
    ta = trigamma(a)
    tb = trigamma(b)
    p2a = polygamma(2, a)
    p2b = polygamma(2, b)
    v = μ * (1 - μ)
    u = 1 - 2μ
    vp = v * u
    vpp = v * u^2 - 2v^2
    A = φ * (da - db - aux.ylogit[i])
    B = φ^2 * (ta + tb)
    C = φ^3 * (p2a - p2b)
    value = -(aux.lgammaφ - loggamma(a) - loggamma(b) +
              (a - 1) * logy + (b - 1) * log1my)
    dL = -_laplace_beta_digamma_precision(aux) + μ * da + (1 - μ) * db -
         μ * logy - (1 - μ) * log1my
    dA = da - db - aux.ylogit[i] + φ * (μ * ta - (1 - μ) * tb)
    dB = 2φ * (ta + tb) + φ^2 * (μ * p2a + (1 - μ) * p2b)
    return (value,
            A * v,
            B * v^2 + A * vp,
            C * v^3 + 3 * B * v * vp + A * vpp,
            -2φ * dL,
            -2φ * dA * v,
            -2φ * (dB * v^2 + dA * vp))
end

function _laplace_d12(::Val{:betabinomial_fixed}, aux, i, η)
    _, A, B, _, v, vp, _ = _laplace_betabinomial_terms(aux, i, η)
    return A * v, B * v^2 + A * vp
end

function _laplace_v123(::Val{:betabinomial_fixed}, aux, i, η)
    μ, A, B, C, v, vp, vpp = _laplace_betabinomial_terms(aux, i, η)
    φ = aux.precision
    a = μ * φ
    b = (1 - μ) * φ
    s = aux.s[i]
    n = aux.ntr[i]
    value = -(aux.logchoose[i] + loggamma(s + a) + loggamma((n - s) + b) -
              aux.lgamma_nphi[i] - loggamma(a) - loggamma(b) + aux.lgammaφ)
    return value, A * v, B * v^2 + A * vp, C * v^3 + 3 * B * v * vp + A * vpp
end

function _laplace_v123_nuisance(::Val{:betabinomial_fixed}, aux, i, η)
    μ, A, B, C, v, vp, vpp = _laplace_betabinomial_terms(aux, i, η)
    φ = aux.precision
    a = μ * φ
    b = (1 - μ) * φ
    s = aux.s[i]
    n = aux.ntr[i]
    value = -(aux.logchoose[i] + loggamma(s + a) + loggamma((n - s) + b) -
              aux.lgamma_nphi[i] - loggamma(a) - loggamma(b) + aux.lgammaφ)
    _, _, _, dL, dA, dB = _laplace_betabinomial_nuisance_terms(aux, i, η)
    return (value,
            A * v,
            B * v^2 + A * vp,
            C * v^3 + 3 * B * v * vp + A * vpp,
            -2φ * dL,
            -2φ * dA * v,
            -2φ * (dB * v^2 + dA * vp))
end

function _crossed_mean_mode(kind, aux, η0, gidx, G, hidx, Hh, logσ; b0 = nothing,
                            maxiter::Int = 60, tol::Real = 1e-8)
    q = G + Hh
    b = b0 === nothing ? zeros(q) : copy(b0)
    invg = exp(-2 * logσ[1])
    invh = exp(-2 * logσ[2])

    function joint(bb)
        s = zero(eltype(bb))
        @inbounds for i in eachindex(η0)
            η = η0[i] + bb[gidx[i]] + bb[G+hidx[i]]
            s += _laplace_value(kind, aux, i, η)
        end
        return s + 0.5 * invg * sum(abs2, @view bb[1:G]) +
                   0.5 * invh * sum(abs2, @view bb[G+1:G+Hh])
    end

    ch = nothing
    iters = 0
    for iter in 1:maxiter
        iters = iter
        T = eltype(b)
        grad = zeros(T, q)
        diagH = zeros(Float64, q)
        weights = Vector{Float64}(undef, length(η0))
        all_w_nonneg = true
        @inbounds for i in eachindex(η0)
            gi = gidx[i]
            hi = G + hidx[i]
            η = η0[i] + b[gi] + b[hi]
            r, w = _laplace_d12(kind, aux, i, η)
            grad[gi] += r
            grad[hi] += r
            diagH[gi] += w
            diagH[hi] += w
            weights[i] = w
            w < 0 && (all_w_nonneg = false)
        end
        @inbounds for j in 1:G
            grad[j] += invg * b[j]
            diagH[j] += invg
        end
        @inbounds for j in (G+1):q
            grad[j] += invh * b[j]
            diagH[j] += invh
        end
        Hmat = _crossed_hessian(diagH, weights, gidx, G, hidx, Hh)
        ch = cholesky(Symmetric(Hmat); check = false)
        issuccess(ch) || return b, ch, iters, false
        step = ch \ grad
        sn = norm(step)
        sn <= tol * (1 + norm(b)) && return b, ch, iters, true

        # Same convexity-gated full-Newton-in-basin fix as `_phylo_mean_mode` /
        # `_poisson_crossed_mode`: avoid the line search stalling on rounding-level
        # decreases near the mode when the data term is locally convex.
        if all_w_nonneg && sn <= 1e-3 * (1 + norm(b))
            b = b .- step
        else
            f0 = joint(b)
            α = 1.0
            accepted = false
            # Rounding slack (#1093): near the mode the true decrease is below
            # the floating-point resolution of a joint worth hundreds of nats,
            # so a strict `<=` rejects every step and the search reports failure
            # at a point that is already the mode to ~1e-9.
            slack = 8 * eps(Float64) * (1 + abs(f0))
            while α >= 1e-4
                trial = b .- α .* step
                if joint(trial) <= f0 + slack
                    b = trial
                    accepted = true
                    break
                end
                α *= 0.5
            end
            if !accepted
                # `ch` succeeded, so the Hessian is positive definite and the
                # Newton step is a descent direction. Once that step is tiny we
                # are inside the quadratic basin and the objective cannot resolve
                # it: take it in full rather than fail closed.
                sn <= 1e-6 * (1 + norm(b)) || return b, ch, iters, false
                b = b .- step
            end
        end
    end
    # Cap exhausted without the step meeting `tol` (#1024): `b` is not the mode
    # and `ch` factors the Hessian at the previous iterate, so report failure
    # and let the caller take its non-finite-objective sentinel path.
    return b, ch, iters, false
end

# A log-SD coordinate whose finite-difference stencil lies entirely outside the
# clamp [-8, 3] does not enter the crossed-mean objective. The true curvature
# of that column is 0. Roundoff can leave a tiny negative diagonal, which
# `_vcov_from_hessian` would read as "not a minimum" and replace the whole
# covariance with NaN. Zero that column so the existing singular path applies.
# A column that is large relative to the Hessian scale is left unchanged: that
# is a saddle, and it must not be pseudo-inverted (`_VCOV_RTOL` is not the
# cutoff here). 1e-3 is the gap between the measured clamp noise (about 1e-7
# of the scale on the H = 1 binomial fit) and a genuine indefinite eigenvalue.
function _zero_flat_clamped_logsd_columns!(H, θ, ks, h; lo::Float64 = -8.0, hi::Float64 = 3.0)
    all(isfinite, H) || return H
    scale = maximum(abs, H)
    rel = 1e-3
    for k in ks
        hs = max(h, h * (1 + abs(θ[k])))
        flat = (θ[k] + hs < lo) || (θ[k] - hs > hi)
        flat || continue
        colmax = maximum(abs, @view H[:, k])
        tiny = scale == 0 || colmax <= rel * scale
        tiny || continue
        H[:, k] .= 0
        H[k, :] .= 0
    end
    return H
end

# #1190: covariance when a log-SD coordinate sits at its clamp. There the objective is flat
# in that coordinate, so its Hessian row is (near) zero and inverting the whole matrix breaks
# down: the pseudo-inverse reports a meaningless SE for the clamped coordinate and, when
# finite-difference noise tips one eigenvalue negative, blanks every SE. Treat each clamped
# log SD as fixed at the boundary and invert the Hessian of the remaining coordinates. The
# clamped coordinate gets NaN (NA) variances and covariances, with a boundary warning.
_clamped_logsd_coords(θ, ks; lo::Real = -8.0, hi::Real = 3.0, tol::Real = 1e-3) =
    [k for k in ks if θ[k] <= lo + tol || θ[k] >= hi - tol]

# Covariance from the Hessian block `Hfree` of the coordinates `free`, with the `fixed`
# coordinates (a clamped log SD) reported as NaN.
function _vcov_with_fixed_coords(Hfree, n::Int, free, fixed; context::AbstractString = "",
                                 lo::Real = -8.0, hi::Real = 3.0)
    all(isfinite, Hfree) || return fill(NaN, n, n)
    V = _derived_vcov(_vcov_from_fd_hessian(Hfree; context = context), free) do v
        out = fill(NaN, n, n)
        out[free, free] .= v
        out
    end
    get(task_local_storage(), :drm_quiet_boundary, false) === true ||
        @warn("$context vcov: random-effect log SD coordinate(s) $(collect(fixed)) sit at the " *
              "clamp [$(lo), $(hi)], so the Hessian is flat there. They are treated as fixed " *
              "at the boundary: standard errors of the other coordinates come from the Hessian " *
              "of the remaining parameters. The standard error of the clamped coordinate is not " *
              "trustworthy and is reported as NaN.")
    return V
end

# `_vcov_from_fd_hessian` of a full Hessian `H`, with the clamped log-SD coordinates in `ks`
# fixed. With none clamped this is exactly `_vcov_from_fd_hessian`.
function _vcov_with_clamped_logsd_fixed(H, θ, ks; context::AbstractString = "",
                                        lo::Real = -8.0, hi::Real = 3.0, tol::Real = 1e-3)
    fixed = _clamped_logsd_coords(θ, ks; lo = lo, hi = hi, tol = tol)
    isempty(fixed) && return _vcov_from_fd_hessian(H; context = context)
    all(isfinite, H) || return fill(NaN, size(H)...)
    free = setdiff(axes(H, 1), fixed)
    return _vcov_with_fixed_coords(H[free, free], size(H, 1), free, fixed;
                                   context = context, lo = lo, hi = hi)
end

function _fit_crossed_mean_laplace(fam, kind, aux, n::Int, Xμ, gidx, G, hidx, Hh,
                                   nmμ, labels, g_tol; θβ0 = nothing,
                                   se::Bool = false, polish_iterations::Int = 0,
                                   extra_scales = Dict{Symbol,Vector{Float64}}())
    pμ = size(Xμ, 2)
    last_b = zeros(G + Hh)

    function eval_laplace(θ; grad::Bool = false, tight::Bool = false)
        βμ = θ[1:pμ]
        logσ = clamp.(θ[pμ+1:pμ+2], -8.0, 3.0)
        η0 = Xμ * βμ
        if tight
            # SE build (#1073): cold start, tightened inner solve, no warm-state
            # carry-over, so the stencil sees the same mode solve at every point.
            b, ch, _, ok = _crossed_mean_mode(kind, aux, η0, gidx, G, hidx, Hh, logσ;
                                              b0 = zeros(G + Hh), tol = _SE_MODE_TOL,
                                              maxiter = _SE_MODE_MAXITER)
            ok || return grad ? (1e18, fill(NaN, length(θ))) : 1e18
        else
            b, ch, _, ok = _crossed_mean_mode(kind, aux, η0, gidx, G, hidx, Hh, logσ; b0 = last_b)
            if !ok
                b, ch, _, ok = _crossed_mean_mode(kind, aux, η0, gidx, G, hidx, Hh, logσ; b0 = zeros(G + Hh))
            end
            ok || return grad ? (1e18, fill(NaN, length(θ))) : 1e18
            last_b .= b
        end

        invg = exp(-2 * logσ[1])
        invh = exp(-2 * logσ[2])
        data = zero(eltype(θ))
        gradβ_raw = zeros(eltype(θ), pμ)
        wstore = Vector{eltype(θ)}(undef, n)
        tstore = Vector{eltype(θ)}(undef, n)
        @inbounds for i in 1:n
            η = η0[i] + b[gidx[i]] + b[G+hidx[i]]
            v, r, w, t = _laplace_v123(kind, aux, i, η)
            data += v
            wstore[i] = w
            tstore[i] = t
            for k in 1:pμ
                gradβ_raw[k] += Xμ[i, k] * r
            end
        end
        prior = 0.5 * invg * sum(abs2, @view b[1:G]) +
                0.5 * invh * sum(abs2, @view b[G+1:G+Hh])
        val = data + prior + G * logσ[1] + Hh * logσ[2] + 0.5 * logdet(ch)
        grad || return val

        hd, crossinv = _crossed_selected_inverse_entries(ch, gidx, G, hidx, Hh)
        tlogdet = zeros(eltype(θ), G + Hh)
        crossβ = zeros(eltype(θ), G + Hh, pμ)
        gβ = gradβ_raw
        @inbounds for i in 1:n
            gi = gidx[i]
            hi = G + hidx[i]
            lever = hd[gi] + hd[hi] + 2 * crossinv[i]
            tlever = tstore[i] * lever
            tlogdet[gi] += tlever
            tlogdet[hi] += tlever
            adj = 0.5 * tlever
            for k in 1:pμ
                xik = Xμ[i, k]
                gβ[k] += xik * adj
                crossβ[gi, k] += wstore[i] * xik
                crossβ[hi, k] += wstore[i] * xik
            end
        end
        implicit = ch \ tlogdet
        @inbounds for k in 1:pμ
            gβ[k] -= 0.5 * dot(@view(crossβ[:, k]), implicit)
        end
        gσ1 = G - invg * (sum(abs2, @view b[1:G]) + sum(@view hd[1:G]))
        gσ2 = Hh - invh * (sum(abs2, @view b[G+1:G+Hh]) + sum(@view hd[G+1:G+Hh]))
        gσ1 += dot(@view(implicit[1:G]), invg .* @view(b[1:G]))
        gσ2 += dot(@view(implicit[G+1:G+Hh]), invh .* @view(b[G+1:G+Hh]))
        return val, vcat(gβ, [gσ1, gσ2])
    end

    nll(θ) = eval_laplace(θ; grad = false)
    function grad!(Gout, θ)
        _, g = eval_laplace(θ; grad = true)
        Gout .= g
        return Gout
    end

    θ0 = zeros(pμ + 2)
    if θβ0 === nothing
        θ0[1:pμ] .= 0.0
    else
        θ0[1:pμ] .= θβ0
    end
    θ0[pμ+1] = log(0.4)
    θ0[pμ+2] = log(0.4)
    od = Optim.OnceDifferentiable(nll, grad!, θ0)
    method = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking())
    res_fast = Optim.optimize(od, θ0, method, Optim.Options(g_tol = g_tol, iterations = 250))
    res = if polish_iterations > 0
        try
            Optim.optimize(nll, Optim.minimizer(res_fast), Optim.LBFGS(),
                           Optim.Options(g_tol = g_tol, iterations = polish_iterations))
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the fit (#1705)
            res_fast
        end
    else
        res_fast
    end
    θ̂ = Optim.minimizer(res)
    gfinal = zeros(length(θ̂))
    grad!(gfinal, θ̂)
    nllhat = nll(θ̂)
    converged = _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol)
    V = if se
        hstep = _fd_hessian_step(n)
        # #1073: central differences of the exact gradient with a tight, cold
        # inner solve. When a log-SD is at its clamp the objective is flat there
        # but the gradient is not, so that case keeps the value-based path and
        # the flat-column handling below.
        use_grad_hessian = _se_hessian_path(θ̂; sd = (pμ + 1):(pμ + 2)) === :gradient
        use_grad_hessian || _warn_value_hessian("sparse-Laplace GLMM (crossed-mean)")
        Hθ = if use_grad_hessian
            se_grad!(Gout, θ) = (Gout .= eval_laplace(θ; grad = true, tight = true)[2])
            _finite_hessian_from_gradient(se_grad!, θ̂;
                context = "sparse-Laplace GLMM (crossed-mean)")
        else
            _finite_hessian(nll, θ̂; h = hstep)
        end
        # log σ is clamped to [-8, 3]. Past that box the objective does not
        # depend on the coordinate, so a settled stencil is exact 0 and the
        # singular path keeps the intercept and slope. Finite-difference
        # noise can leave a tiny negative diagonal (about -5e-4 against a
        # scale of about 4e3 on the H = 1 binomial fit) which the eigenvalue
        # guard would otherwise call "not a minimum" and blank every SE.
        # Zero only a column that is tiny relative to the Hessian scale. A
        # large negative column stays for that guard and is not pseudo-inverted.
        _zero_flat_clamped_logsd_columns!(Hθ, θ̂, (pμ + 1):(pμ + 2), hstep)
        _vcov_from_fd_hessian(Hθ; context = "sparse-Laplace GLMM (crossed-mean)")
    else
        fill(NaN, length(θ̂), length(θ̂))
    end
    blocks = [:mu => 1:pμ, :resd => (pμ+1):(pμ+2)]
    names = [:mu => nmμ, :resd => labels]
    means = Dict(:mu => [_laplace_mean(kind, dot(@view(Xμ[i, :]), θ̂[1:pμ])) for i in 1:n])
    obs = Dict(:mu => [_laplace_obs(kind, aux, i) for i in 1:n])
    scales = Dict{Symbol,Vector{Float64}}(extra_scales)  # e.g. Binomial `:trials`, read by `simulate`
    # fitted-row modes for `fitted(fit)` (conditional default): fresh mode solve at θ̂ (step tolerance 1e-8)
    let (bm, _, _, okm) = _crossed_mean_mode(kind, aux, Xμ * θ̂[1:pμ], gidx, G, hidx, Hh,
                                             clamp.(θ̂[pμ+1:pμ+2], -8.0, 3.0);
                                             b0 = zeros(G + Hh), tol = 1e-8)
        okm ? _record_cond_fit!(scales, bm[gidx] .+ bm[G .+ hidx]) : (scales[:cond_fit_failed] = [1.0])
    end
    fit = DrmFit(fam, blocks, names, θ̂, Matrix(V), -nllhat, n, converged, means, obs, scales)
    _warn_laplace_clamp(fit)   # #959: say when a clamp is active
    return _withnll(fit, nll, grad!)
end

function _crossed_mean_laplace_nuisance_fg(kind, aux_from, n::Int, Xμ, gidx, G,
                                           hidx, Hh, θ; grad::Bool = false,
                                           b0 = nothing, mode_tol::Real = 1e-8,
                                           mode_maxiter::Int = 60)
    pμ = length(θ) - 3
    βμ = θ[1:pμ]
    θσ = clamp(θ[pμ+1], -8.0, 8.0)
    logσ = clamp.(θ[pμ+2:pμ+3], -8.0, 3.0)
    aux = aux_from(θσ)
    η0 = Xμ * βμ
    b, ch, _, ok = _crossed_mean_mode(kind, aux, η0, gidx, G, hidx, Hh, logσ; b0 = b0,
                                      tol = mode_tol, maxiter = mode_maxiter)
    if !ok
        return grad ? (1e18, fill(NaN, length(θ)), b, false) : (1e18, b, false)
    end

    invg = exp(-2 * logσ[1])
    invh = exp(-2 * logσ[2])
    data = zero(eltype(θ))
    prior = 0.5 * invg * sum(abs2, @view b[1:G]) +
            0.5 * invh * sum(abs2, @view b[G+1:G+Hh])
    gradβ_raw = zeros(eltype(θ), pμ)
    dataν = zero(eltype(θ))
    wstore = Vector{eltype(θ)}(undef, n)
    tstore = Vector{eltype(θ)}(undef, n)
    rνstore = Vector{eltype(θ)}(undef, n)
    wνstore = Vector{eltype(θ)}(undef, n)
    @inbounds for i in 1:n
        η = η0[i] + b[gidx[i]] + b[G+hidx[i]]
        v, r, w, t, nval, nr, nw = _laplace_v123_nuisance(kind, aux, i, η)
        data += v
        wstore[i] = w
        tstore[i] = t
        dataν += nval
        rνstore[i] = nr
        wνstore[i] = nw
        for k in 1:pμ
            gradβ_raw[k] += Xμ[i, k] * r
        end
    end
    val = data + prior + G * logσ[1] + Hh * logσ[2] + 0.5 * logdet(ch)
    grad || return val, b, true

    hd, crossinv = _crossed_selected_inverse_entries(ch, gidx, G, hidx, Hh)
    tlogdet = zeros(eltype(θ), G + Hh)
    crossβ = zeros(eltype(θ), G + Hh, pμ)
    crossν = zeros(eltype(θ), G + Hh)
    gβ = gradβ_raw
    gnuis = dataν
    @inbounds for i in 1:n
        gi = gidx[i]
        hi = G + hidx[i]
        lever = hd[gi] + hd[hi] + 2 * crossinv[i]
        tlever = tstore[i] * lever
        tlogdet[gi] += tlever
        tlogdet[hi] += tlever
        adj = 0.5 * tlever
        gnuis += 0.5 * wνstore[i] * lever
        crossν[gi] += rνstore[i]
        crossν[hi] += rνstore[i]
        for k in 1:pμ
            xik = Xμ[i, k]
            gβ[k] += xik * adj
            crossβ[gi, k] += wstore[i] * xik
            crossβ[hi, k] += wstore[i] * xik
        end
    end
    implicit = ch \ tlogdet
    @inbounds for k in 1:pμ
        gβ[k] -= 0.5 * dot(@view(crossβ[:, k]), implicit)
    end
    gnuis -= 0.5 * dot(crossν, implicit)
    gσ1 = G - invg * (sum(abs2, @view b[1:G]) + sum(@view hd[1:G]))
    gσ2 = Hh - invh * (sum(abs2, @view b[G+1:G+Hh]) + sum(@view hd[G+1:G+Hh]))
    gσ1 += dot(@view(implicit[1:G]), invg .* @view(b[1:G]))
    gσ2 += dot(@view(implicit[G+1:G+Hh]), invh .* @view(b[G+1:G+Hh]))
    return val, vcat(gβ, [gnuis, gσ1, gσ2]), b, true
end

function _fit_crossed_mean_laplace_nuisance(fam, kind, aux_from, n::Int, Xμ, gidx, G,
                                            hidx, Hh, nmμ, nmσ, labels, g_tol;
                                            θβ0, θσ0::Real, sigma_scale,
                                            se::Bool = false,
                                            polish_iterations::Int = 0,
                                            recover_runoff::Bool = true,
                                            extra_scales = Dict{Symbol,Vector{Float64}}(),
                                            logsd0 = (log(0.4), log(0.4)),
                                            alphaguess = nothing)
    pμ = size(Xμ, 2)
    last_b = zeros(G + Hh)

    function eval_laplace(θ; grad::Bool = false)
        if grad
            val, g, b, ok = _crossed_mean_laplace_nuisance_fg(
                kind, aux_from, n, Xμ, gidx, G, hidx, Hh, θ; grad = true, b0 = last_b
            )
            if !ok
                val, g, b, ok = _crossed_mean_laplace_nuisance_fg(
                    kind, aux_from, n, Xμ, gidx, G, hidx, Hh, θ;
                    grad = true, b0 = zeros(G + Hh)
                )
            end
            ok || return 1e18, fill(NaN, length(θ))
            last_b .= b
            return val, g
        else
            val, b, ok = _crossed_mean_laplace_nuisance_fg(
                kind, aux_from, n, Xμ, gidx, G, hidx, Hh, θ; grad = false, b0 = last_b
            )
            if !ok
                val, b, ok = _crossed_mean_laplace_nuisance_fg(
                    kind, aux_from, n, Xμ, gidx, G, hidx, Hh, θ;
                    grad = false, b0 = zeros(G + Hh)
                )
            end
            ok || return 1e18
            last_b .= b
            return val
        end
    end

    nll(θ) = eval_laplace(θ; grad = false)
    function grad!(Gout, θ)
        _, g = eval_laplace(θ; grad = true)
        Gout .= g
        return Gout
    end

    θ0 = zeros(pμ + 3)
    θ0[1:pμ] .= θβ0
    θ0[pμ+1] = θσ0
    θ0[pμ+2] = logsd0[1]
    θ0[pμ+3] = logsd0[2]
    od = Optim.OnceDifferentiable(nll, grad!, θ0)
    method = alphaguess === nothing ?
        Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking()) :
        Optim.LBFGS(alphaguess = alphaguess, linesearch = Optim.LineSearches.BackTracking())
    res_fast = Optim.optimize(od, θ0, method, Optim.Options(g_tol = g_tol, iterations = 250))
    # #1069: an NB2 fit that ended at the lower dispersion clamp is re-run once from an
    # interior start (a no-op for every other kernel)
    res_fast = _nb2_laplace_refit(kind, res_fast, nll, θ0, (pμ+1):(pμ+1), nothing; warm = last_b) do θs
        Optim.optimize(Optim.OnceDifferentiable(nll, grad!, θs), θs, method,
                       Optim.Options(g_tol = g_tol, iterations = 250))
    end
    res = if polish_iterations > 0
        try
            θp = Optim.minimizer(res_fast)
            odp = Optim.OnceDifferentiable(nll, grad!, θp)
            Optim.optimize(odp, θp, Optim.LBFGS(),
                           Optim.Options(g_tol = g_tol, iterations = polish_iterations))
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the fit (#1705)
            res_fast
        end
    else
        res_fast
    end
    θ̂ = Optim.minimizer(res)
    # #1088: a first pass that ran off past an upper clamp is re-fitted inside the clamp box;
    # the re-fit is adopted only if it strictly lowers the objective. Fits that stay inside
    # the box take exactly the path they took before.
    disp_bound = _dispersion_clamp(kind)
    # A first pass that ends with a log SD at (or past) its lower clamp -8 can be a run-off
    # rather than a boundary optimum: from the default start both SDs can shrink together
    # along a ridge and overshoot to the clamp, where the gradient in log SD vanishes (Gamma
    # (1|g)+(1|h) on the parity scorecard's main2 data ended 0.198 logLik below drmTMB). Like
    # the #1088 re-fit below, re-fit once from log SD = -2 for both terms and adopt the re-fit
    # only if it strictly lowers the objective; otherwise the inner-mode warm start is restored.
    # Fits with no log SD at the lower clamp take exactly the path they took before.
    if recover_runoff && !isempty(_clamped_logsd_coords(θ̂, (pμ + 2):(pμ + 3); hi = Inf))
        nll_low = nll(θ̂)
        b_keep = copy(last_b)
        θr0 = copy(θ0)
        θr0[pμ+2] = -2.0
        θr0[pμ+3] = -2.0
        rlow = try
            r = Optim.optimize(Optim.OnceDifferentiable(nll, grad!, θr0), θr0, method,
                               Optim.Options(g_tol = g_tol, iterations = 250))
            if polish_iterations > 0
                θp = Optim.minimizer(r)
                r = Optim.optimize(Optim.OnceDifferentiable(nll, grad!, θp), θp, Optim.LBFGS(),
                                   Optim.Options(g_tol = g_tol, iterations = polish_iterations))
            end
            r
        catch err
            err isa InterruptException && rethrow()
            nothing
        end
        θrl = rlow === nothing ? nothing : copy(Optim.minimizer(rlow))
        if θrl !== nothing && isfinite(nll(θrl)) && nll(θrl) < nll_low
            res = rlow
            θ̂ = θrl
        else
            last_b .= b_keep
        end
    end
    if recover_runoff && _nuisance_runoff(θ̂, pμ, disp_bound) !== nothing
        nll_runoff = nll(θ̂)
        rec = _crossed_nuisance_box_refit(nll, grad!, θ0, pμ, disp_bound, g_tol)
        if rec !== nothing
            θrec = copy(Optim.minimizer(rec))
            if isfinite(nll(θrec)) && nll(θrec) < nll_runoff
                res = rec
                θ̂ = θrec
            end
        end
    end
    # Lower-side run-off of the log-dispersion. LBFGS's first, unscaled step can throw log sigma
    # far below its lower clamp (NB2 / Gamma / Beta: size, shape, precision past exp(2 * bound),
    # the no-dispersion limit), e.g. from -0.2 to -6.5, -17 or -40 on small NB2 data sets (n about
    # 50-150). Below the clamp the objective is flat in log sigma but the analytic gradient is not
    # zero, so the next line searches fail and the fit stops, not converged, at the best point of
    # the flat region, up to 7.6 log-likelihood below the interior optimum drmTMB finds. Only a
    # first pass that did NOT meet the gradient test and ended past the lower clamp is re-fitted,
    # inside the box (same Fminbox re-fit as above) and the re-fit is adopted only if it strictly
    # lowers the objective; every fit that met the test, or ended inside the clamp, is untouched.
    if recover_runoff && θ̂[pμ+1] < -disp_bound - 1e-6
        g_low = zeros(length(θ̂))
        grad!(g_low, θ̂)
        nll_low = nll(θ̂)
        if !_laplace_outer_converged(res, nll_low, g_low, θ̂, n, g_tol)
            b_keep = copy(last_b)
            rec = _crossed_nuisance_box_refit(nll, grad!, θ0, pμ, disp_bound, g_tol;
                                              counter = _CROSSED_NUISANCE_LOWER_REFITS)
            θrec = rec === nothing ? nothing : copy(Optim.minimizer(rec))
            # A re-fit that ends on the edge of the box is no estimate either (a separated mean
            # coefficient then runs off on the flat likelihood and would pass the gradient test).
            if θrec !== nothing && θrec[pμ+1] > -disp_bound + 1e-2 &&
               isfinite(nll(θrec)) && nll(θrec) < nll_low
                res = rec
                θ̂ = θrec
            else
                last_b .= b_keep
            end
        end
    end
    gfinal = zeros(length(θ̂))
    grad!(gfinal, θ̂)
    nllhat = nll(θ̂)
    converged = _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol)
    runoff = _nuisance_runoff(θ̂, pμ, disp_bound)
    if runoff !== nothing
        converged = false
        _warn_nuisance_runoff("sparse Laplace, crossed random intercepts with an estimated dispersion",
                              runoff; refit_tried = recover_runoff)
    end
    if !isfinite(nllhat) || nllhat >= 1e17
        _warn_crossed_nuisance_failed(
            "sparse Laplace, crossed random intercepts with an estimated dispersion", nllhat)
    end
    V = if se
        # #1073: central differences of the exact gradient, inner mode solve
        # tightened and cold-started at each stencil point. A clamped coordinate
        # (flat objective, non-flat gradient) keeps the value-based path.
        se_tight = _se_grad((θ, tol) -> _crossed_mean_laplace_nuisance_fg(
            kind, aux_from, n, Xμ, gidx, G, hidx, Hh, θ; grad = true,
            b0 = zeros(G + Hh), mode_tol = tol, mode_maxiter = _SE_MODE_MAXITER))
        ctx = "sparse-Laplace GLMM (crossed-mean nuisance)"
        sd_ks = (pμ + 2):(pμ + 3)
        disp_clamped = _clamp_active(θ̂, (pμ + 1,); lo = -disp_bound, hi = disp_bound)
        fixed_sd = _clamped_logsd_coords(θ̂, sd_ks)
        if !isempty(fixed_sd) && !disp_clamped
            # #1190: a log SD at its clamp is held fixed there. The objective is flat in that
            # coordinate but the analytic gradient of every other coordinate is exact at the
            # clamped value, so the gradient-difference Hessian of the remaining coordinates
            # stays valid (and far less noisy than the value stencil). Falls back to the value
            # stencil if a stencil inner solve fails.
            free = setdiff(eachindex(θ̂), fixed_sd)
            _SE_MODE_TOL_USED[] = NaN
            Hfree = _finite_hessian_from_gradient(se_tight, θ̂; context = ctx, coords = free)
            _warn_se_mode_fallback(ctx, _SE_MODE_TOL_USED[])
            if !all(isfinite, Hfree)
                Hfree = _finite_hessian(nll, θ̂; h = _fd_hessian_step(n))[free, free]
            end
            _vcov_with_fixed_coords(Hfree, length(θ̂), free, fixed_sd; context = ctx)
        else
            Hθ = if _se_hessian_path(θ̂; disp = (pμ + 1,), sd = sd_ks,
                                     disp_bound = disp_bound) === :value
                _warn_value_hessian(ctx)
                _finite_hessian(nll, θ̂; h = _fd_hessian_step(n))
            else
                # Tolerance ladder (ported from J3e, #1073): at log-dispersion in (3, 4) the
                # counts are heavy-tailed and the cold 1e-12 solve stalls on its rounding floor.
                _SE_MODE_TOL_USED[] = NaN
                Hgrad = _finite_hessian_from_gradient(se_tight, θ̂; context = ctx)
                _warn_se_mode_fallback(ctx, _SE_MODE_TOL_USED[])
                Hgrad
            end
            _vcov_with_clamped_logsd_fixed(Hθ, θ̂, sd_ks; context = ctx)
        end
    else
        fill(NaN, length(θ̂), length(θ̂))
    end
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+1), :resd => (pμ+2):(pμ+3)]
    names = [:mu => nmμ, :sigma => nmσ, :resd => labels]
    auxhat = aux_from(clamp(θ̂[pμ+1], -8.0, 8.0))
    means = Dict(:mu => [_laplace_mean(kind, dot(@view(Xμ[i, :]), θ̂[1:pμ])) for i in 1:n])
    obs = Dict(:mu => [_laplace_obs(kind, auxhat, i) for i in 1:n])
    scales = merge(Dict(:sigma => fill(sigma_scale(θ̂[pμ+1]), n)), extra_scales)
    _record_clamps!(scales; sigma = _kind_sigma_clamp(kind))
    # fitted-row modes for `fitted(fit)` (conditional default): fresh mode solve at θ̂ (step tolerance 1e-8)
    let (bm, _, _, okm) = _crossed_mean_mode(kind, auxhat, Xμ * θ̂[1:pμ], gidx, G, hidx, Hh,
                                             clamp.(θ̂[pμ+2:pμ+3], -8.0, 3.0);
                                             b0 = zeros(G + Hh), tol = 1e-8)
        okm ? _record_cond_fit!(scales, bm[gidx] .+ bm[G .+ hidx]) : (scales[:cond_fit_failed] = [1.0])
    end
    fit = DrmFit(fam, blocks, names, θ̂, Matrix(V), -nllhat, n, converged, means, obs, scales)
    _warn_laplace_clamp(fit; logsigma = θ̂[pμ+1:pμ+1], bound = _dispersion_clamp(kind))   # #959: say when a clamp is active
    return _withnll(fit, nll, grad!)
end

function _fit_binomial_crossed_laplace(fam, s, ntr, Xμ, comps, nmμ, g_tol; se::Bool = true,
                                       polish_iterations::Int = 0)
    length(comps) == 2 || error("_fit_binomial_crossed_laplace requires two random-intercept components")
    all(==(1.0), comps[1][1]) && all(==(1.0), comps[2][1]) ||
        error("_fit_binomial_crossed_laplace supports scalar random intercepts only")
    sint = round.(Int, s)
    nint = round.(Int, ntr)
    logchoose = [_logfactorial(nint[i]) - _logfactorial(sint[i]) - _logfactorial(nint[i] - sint[i]) for i in eachindex(sint)]
    aux = (s = sint, ntr = nint, logchoose = logchoose)
    p̄ = clamp(sum(s) / max(sum(ntr), 1), 1e-4, 1 - 1e-4)
    θβ0 = zeros(size(Xμ, 2))
    θβ0[1] = log(p̄ / (1 - p̄))
    fit = _fit_crossed_mean_laplace(
        fam, Val(:binomial), aux, length(s), Xμ, comps[1][2], comps[1][3],
        comps[2][2], comps[2][3], nmμ, [comps[1][4], comps[2][4]], g_tol;
        θβ0 = θβ0, se = se, polish_iterations = polish_iterations,
        extra_scales = Dict(:trials => Float64.(nint))   # `simulate` needs the trials
    )
    fit.scales[:trials] = Float64.(nint)    # per-row trials, as every other Binomial route
    return fit
end

# ---------------------------------------------------------------------------
# `marginal = :AGHQ` for crossed random intercepts (1 | g) + (1 | h) (#761).
#
# The default crossed route above is the first-order Laplace approximation over the
# stacked (u_g, u_h) — the drmTMB / lme4 integrator, matched to 4 decimals. Laplace
# is BIASED LOW for Bernoulli / small-count data with a large random-intercept SD and
# few observations per group: on a G = 300, H = 4, n = 1600 Bernoulli design with
# σ_g = 2.5 (≈5 obs per g-group) it sits ≈9.5 nat below the true log-likelihood and
# shrinks σ_g. The opt-in `marginal = :AGHQ` route integrates the SAME model
# accurately when one grouping has few levels (H ≤ `_CROSSED_AGHQ_HMAX`): per-g
# q = 1 AGHQ conditional on u_h, and a tensor AGHQ over the H-dim u_h
# (`_crossed_aghq_loglik`, adaptive_ghq.jl). `fit.nll` IS the objective whose
# optimum is reported: `fit.loglik == -fit.nll(fit.theta)`.
#
# Family opt-in is one line: pass the per-observation log-density closure
# `ll(i, η)`. Every `Val(kind)` of the crossed-mean table above opts in with
# `(i, η) -> -_laplace_value(kind, aux, i, η)`; families whose nuisance parameter is
# ESTIMATED (the `_nuisance` routes) would need that parameter in θ and are not
# wired here.
# ---------------------------------------------------------------------------

# Node counts. Sweep on the #850 Bernoulli design (G = 300, H = 4, n = 1600,
# σ_g = 2.5, σ_h = 0.3), logLik at the crossed-Laplace optimum against K_g = 40:
#   inner (K_h = 1): K_g = 5 +0.78, 9 +0.0064, 15 −0.0004, 25 +0.0000 nat;
#   outer (K_g = 15): K_h = 1 −0.236, 2 −0.0128, 3 −0.0008, 4 (reference) nat.
# K_g = 15 is the first inner rule inside 0.001 nat. K_h = 3 puts the outer error at
# ~0.001 nat (3⁴ = 81 inner passes). The outer grid has K_h^H nodes, each a full
# inner pass, so for 5 ≤ H ≤ 8 the default drops to K_h = 2 (≤ 256 nodes; ~0.01 nat
# at H = 4) and above H = 8 the route refuses rather than run for hours.
const _CROSSED_AGHQ_KG = 15
const _CROSSED_AGHQ_HMAX = 8
_crossed_aghq_default_kh(H::Integer) = H <= 4 ? 3 : 2

"""
    _fit_crossed_mean_aghq(fam, ll, n, Xμ, comps, nmμ, g_tol; θ0, meanfun, obsvec,
                           K_g = _CROSSED_AGHQ_KG, K_h = nothing, se = true)

Fit crossed random intercepts `(1 | g) + (1 | h)` on the mean by nested adaptive
Gauss–Hermite quadrature (`marginal = :AGHQ`). `ll(i, η)` is the log-density of
observation `i` at linear predictor `η`; `comps` is the two-component list used by
the Laplace routes. The grouping with FEWER levels is integrated by the outer tensor
rule (`K_h` nodes per axis, default `_crossed_aghq_default_kh(H)`, at most
`_CROSSED_AGHQ_HMAX` levels); the other by per-group 1-D AGHQ (`K_g` nodes).
θ = [β; log σ₁; log σ₂] in `comps` order, as in the Laplace route.
`K_g = K_h = 1` is the crossed Laplace objective exactly.
"""
function _fit_crossed_mean_aghq(fam, ll, n::Int, Xμ, comps, nmμ, g_tol; θ0,
                                meanfun, obsvec, K_g::Int = _CROSSED_AGHQ_KG,
                                K_h::Union{Nothing,Int} = nothing, se::Bool = true,
                                extra_scales = Dict{Symbol,Vector{Float64}}())
    length(comps) == 2 && all(==(1.0), comps[1][1]) && all(==(1.0), comps[2][1]) ||
        throw(ArgumentError("marginal = :AGHQ on crossed random effects supports exactly two " *
                            "random intercepts `(1 | g) + (1 | h)`"))
    labels = [comps[1][4], comps[2][4]]
    outer = comps[1][3] <= comps[2][3] ? 1 : 2
    inner = 3 - outer
    Hh = comps[outer][3]
    Hh <= _CROSSED_AGHQ_HMAX || throw(ArgumentError(
        "marginal = :AGHQ on crossed random intercepts needs one grouping with at most " *
        "$(_CROSSED_AGHQ_HMAX) levels (its random effects are integrated by a tensor grid of " *
        "K_h^H points); here the smaller grouping `$(labels[outer])` has $Hh levels. Use the " *
        "default marginal (crossed Laplace, as drmTMB/lme4) (#761)."))
    gidx = comps[inner][2]; G = comps[inner][3]; hidx = comps[outer][2]
    gmembers = [Int[] for _ in 1:G]
    for i in 1:n
        push!(gmembers[gidx[i]], i)
    end
    rule_g = _AGHQRule(1, K_g)
    rule_h = _AGHQRule(Hh, K_h === nothing ? _crossed_aghq_default_kh(Hh) : K_h)
    cache = (ug = zeros(G), uh = zeros(Hh), Zre = ones(n, 1))
    pμ = size(Xμ, 2)
    function nll(θ)
        logσ = clamp.(θ[pμ+1:pμ+2], -8.0, 3.0)      # same box as the crossed Laplace route
        η0 = Xμ * θ[1:pμ]
        v = -_crossed_aghq_loglik(ll, gmembers, gidx, hidx, Hh, η0, exp(logσ[inner]),
                                  exp(logσ[outer]), rule_g, rule_h, cache)
        return isfinite(_aghq_primal(v)) ? v : convert(typeof(v), 1e18)
    end
    grad!(Gout, θ) = ForwardDiff.gradient!(Gout, nll, θ)
    res = Optim.optimize(nll, grad!, Float64.(θ0), Optim.LBFGS(),
                         Optim.Options(g_tol = g_tol, iterations = 250))
    θ̂ = Optim.minimizer(res)
    nllhat = nll(θ̂)
    gfinal = ForwardDiff.gradient(nll, θ̂)
    converged = _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol)
    V = se ? _vcov_from_hessian(ForwardDiff.hessian(nll, θ̂); context = "crossed AGHQ") :
             fill(NaN, length(θ̂), length(θ̂))
    blocks = [:mu => 1:pμ, :resd => (pμ+1):(pμ+2)]
    names = [:mu => nmμ, :resd => labels]
    means = Dict(:mu => [meanfun(dot(@view(Xμ[i, :]), θ̂[1:pμ])) for i in 1:n])
    obs = Dict(:mu => Vector{Float64}(obsvec))
    scales = Dict{Symbol,Vector{Float64}}(extra_scales)
    fit = DrmFit(fam, blocks, names, θ̂, Matrix(V), -nllhat, n, converged, means, obs, scales)
    _warn_laplace_clamp(fit)   # #959: say when a clamp is active
    return _withiterations(_withmarginal(_withnll(fit, nll, grad!), :AGHQ), Optim.iterations(res))
end

# Laplace optimum as the AGHQ start (cheap, and usually close). log σ starts are
# floored so a Laplace fit that collapsed a variance to the box edge (where the
# clamp makes the gradient zero) cannot pin the AGHQ fit there.
function _crossed_aghq_start(lap, pμ)
    θ0 = copy(lap.theta)
    θ0[pμ+1:pμ+2] .= max.(θ0[pμ+1:pμ+2], log(0.05))
    return θ0
end

# Laplace-nuisance optimum as the AGHQ-nuisance start; θ = [β; nuisance; log σ₁;
# log σ₂] (see `_fit_crossed_mean_aghq_nuisance` below), so only the LAST two
# entries (the variance components) are floored — the nuisance entry (pμ+1) is
# kept as the Laplace fit found it.
function _crossed_aghq_nuisance_start(lap, pμ)
    θ0 = copy(lap.theta)
    θ0[pμ+2:pμ+3] .= max.(θ0[pμ+2:pμ+3], log(0.05))
    return θ0
end

"""
    _fit_crossed_mean_aghq_nuisance(fam, kind, aux_from, n, Xμ, comps, nmμ, nmσ, g_tol;
                                    θ0, sigma_scale, K_g, K_h, se, extra_scales)

Crossed random intercepts `(1 | g) + (1 | h)` under `marginal = :AGHQ`
(`_crossed_aghq_loglik`, adaptive_ghq.jl) for a family whose nuisance parameter
(NB2 size, Gamma shape, Beta/BetaBinomial precision) is ESTIMATED JOINTLY with β
and the two variance components — the AGHQ twin of
[`_fit_crossed_mean_laplace_nuisance`](@ref). θ = [β; nuisance log-scale; log σ₁;
log σ₂], the same order that function uses. `aux_from(nuisance_value)` rebuilds
the family aux at the current nuisance value; unlike `_fit_crossed_mean_aghq`
(fixed-nuisance families, `ll` built once), `ll` is rebuilt on every objective
evaluation here because `aux` — and hence the per-observation log-density —
depends on θ. `K_g = K_h = 1` reproduces the crossed-Laplace-nuisance objective
exactly, by the same argument as `_fit_crossed_mean_aghq`'s docstring.
"""
function _fit_crossed_mean_aghq_nuisance(fam, kind, aux_from, n::Int, Xμ, comps, nmμ, nmσ, g_tol;
                                         θ0, sigma_scale,
                                         K_g::Int = _CROSSED_AGHQ_KG,
                                         K_h::Union{Nothing,Int} = nothing, se::Bool = true,
                                         extra_scales = Dict{Symbol,Vector{Float64}}())
    length(comps) == 2 && all(==(1.0), comps[1][1]) && all(==(1.0), comps[2][1]) ||
        throw(ArgumentError("marginal = :AGHQ on crossed random effects supports exactly two " *
                            "random intercepts `(1 | g) + (1 | h)`"))
    labels = [comps[1][4], comps[2][4]]
    outer = comps[1][3] <= comps[2][3] ? 1 : 2
    inner = 3 - outer
    Hh = comps[outer][3]
    Hh <= _CROSSED_AGHQ_HMAX || throw(ArgumentError(
        "marginal = :AGHQ on crossed random intercepts needs one grouping with at most " *
        "$(_CROSSED_AGHQ_HMAX) levels (its random effects are integrated by a tensor grid of " *
        "K_h^H points); here the smaller grouping `$(labels[outer])` has $Hh levels. Use the " *
        "default marginal (crossed Laplace, as drmTMB/lme4) (#761)."))
    gidx = comps[inner][2]; G = comps[inner][3]; hidx = comps[outer][2]
    gmembers = [Int[] for _ in 1:G]
    for i in 1:n
        push!(gmembers[gidx[i]], i)
    end
    rule_g = _AGHQRule(1, K_g)
    rule_h = _AGHQRule(Hh, K_h === nothing ? _crossed_aghq_default_kh(Hh) : K_h)
    cache = (ug = zeros(G), uh = zeros(Hh), Zre = ones(n, 1))
    pμ = size(Xμ, 2)
    function nll(θ)
        logσnu = clamp(θ[pμ+1], -8.0, 8.0)
        logσ = clamp.(θ[pμ+2:pμ+3], -8.0, 3.0)
        aux = aux_from(logσnu)
        ll = (i, η) -> -_laplace_value(kind, aux, i, η)
        η0 = Xμ * θ[1:pμ]
        v = -_crossed_aghq_loglik(ll, gmembers, gidx, hidx, Hh, η0, exp(logσ[inner]),
                                  exp(logσ[outer]), rule_g, rule_h, cache)
        return isfinite(_aghq_primal(v)) ? v : convert(typeof(v), 1e18)
    end
    grad!(Gout, θ) = ForwardDiff.gradient!(Gout, nll, θ)
    res = Optim.optimize(nll, grad!, Float64.(θ0), Optim.LBFGS(),
                         Optim.Options(g_tol = g_tol, iterations = 250))
    θ̂ = Optim.minimizer(res)
    nllhat = nll(θ̂)
    gfinal = ForwardDiff.gradient(nll, θ̂)
    converged = _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol)
    V = se ? _vcov_from_hessian(ForwardDiff.hessian(nll, θ̂); context = "crossed AGHQ (nuisance)") :
             fill(NaN, length(θ̂), length(θ̂))
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+1), :resd => (pμ+2):(pμ+3)]
    names = [:mu => nmμ, :sigma => nmσ, :resd => labels]
    auxhat = aux_from(clamp(θ̂[pμ+1], -8.0, 8.0))
    means = Dict(:mu => [_laplace_mean(kind, dot(@view(Xμ[i, :]), θ̂[1:pμ])) for i in 1:n])
    obs = Dict(:mu => [_laplace_obs(kind, auxhat, i) for i in 1:n])
    scales = merge(Dict(:sigma => fill(sigma_scale(θ̂[pμ+1]), n)), extra_scales)
    _record_clamps!(scales; sigma = _kind_sigma_clamp(kind))
    fit = DrmFit(fam, blocks, names, θ̂, Matrix(V), -nllhat, n, converged, means, obs, scales)
    _warn_laplace_clamp(fit; logsigma = θ̂[pμ+1:pμ+1])   # #959: say when a clamp is active
    return _withiterations(_withmarginal(_withnll(fit, nll, grad!), :AGHQ), Optim.iterations(res))
end

"""
    _fit_binomial_crossed_aghq(fam, s, ntr, Xμ, comps, nmμ, g_tol; K_g, K_h, se)

Binomial / Bernoulli crossed random intercepts under `marginal = :AGHQ`
(`_fit_crossed_mean_aghq`). This is the case Laplace gets wrong: Bernoulli data with
a large σ and few observations per group.
"""
function _fit_binomial_crossed_aghq(fam, s, ntr, Xμ, comps, nmμ, g_tol; se::Bool = true,
                                    K_g::Int = _CROSSED_AGHQ_KG, K_h::Union{Nothing,Int} = nothing)
    sint = round.(Int, s)
    nint = round.(Int, ntr)
    logchoose = [_logfactorial(nint[i]) - _logfactorial(sint[i]) - _logfactorial(nint[i] - sint[i]) for i in eachindex(sint)]
    aux = (s = sint, ntr = nint, logchoose = logchoose)
    lap = _fit_binomial_crossed_laplace(fam, s, ntr, Xμ, comps, nmμ, g_tol)
    ll = (i, η) -> -_laplace_value(Val(:binomial), aux, i, η)
    return _fit_crossed_mean_aghq(fam, ll, length(s), Xμ, comps, nmμ, g_tol;
                                  θ0 = _crossed_aghq_start(lap, size(Xμ, 2)),
                                  meanfun = η -> _laplace_mean(Val(:binomial), η),
                                  obsvec = [_laplace_obs(Val(:binomial), aux, i) for i in eachindex(sint)],
                                  K_g = K_g, K_h = K_h, se = se,
                                  extra_scales = Dict(:trials => Float64.(nint)))
end

"""
    _fit_poisson_crossed_aghq(fam, y, Xμ, comps, nmμ, g_tol; K_g, K_h, se)

Poisson crossed random intercepts under `marginal = :AGHQ` (`_fit_crossed_mean_aghq`).
"""
function _fit_poisson_crossed_aghq(fam, y, Xμ, comps, nmμ, g_tol; se::Bool = true,
                                   K_g::Int = _CROSSED_AGHQ_KG, K_h::Union{Nothing,Int} = nothing)
    lf = [_logfactorial(round(Int, yi)) for yi in y]
    lap = _fit_poisson_crossed_laplace(fam, y, Xμ, comps, nmμ, g_tol; se = false)
    ll = (i, η) -> (ηc = clamp(η, -30.0, 30.0); y[i] * ηc - exp(ηc) - lf[i])
    return _fit_crossed_mean_aghq(fam, ll, length(y), Xμ, comps, nmμ, g_tol;
                                  θ0 = _crossed_aghq_start(lap, size(Xμ, 2)),
                                  meanfun = η -> exp(clamp(η, -30.0, 30.0)), obsvec = y,
                                  K_g = K_g, K_h = K_h, se = se)
end

function _fit_nb2_crossed_laplace(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol;
                                  se::Bool = false, polish_iterations::Int = 0,
                                  recover_runoff::Bool = true)
    length(comps) == 2 || error("_fit_nb2_crossed_laplace requires two random-intercept components")
    (size(Xσ, 2) == 1 && all(==(1.0), @view Xσ[:, 1])) || error("drm(NegBinomial2()): crossed random intercepts `(1 | g) + (1 | h)` require `sigma ~ 1`; a covariate `sigma` formula is not implemented on this route. Refit with `sigma ~ 1` (#945).")
    yint = round.(Int, y)
    function aux_from(logσ)
        r = exp(clamp(-2 * logσ, -8.0, 8.0))      # ψ = log σ; size r = 1/σ² = exp(−2ψ) (drmTMB)
        lconst = [loggamma(yint[i] + r) - loggamma(r) - _logfactorial(yint[i]) for i in eachindex(yint)]
        return (y = Float64.(yint), size = r, lconst = lconst)
    end
    m = sum(y) / length(y)
    v = sum(abs2, y .- m) / max(length(y) - 1, 1)
    # `aux_from` above sets size = exp(−2·logσ), so the Method-of-Moments size
    # s_MoM = m²/(v−m) maps to logσ = −0.5·log(s_MoM) (matching `_nb2_laplace_setup`
    # line 1109 and the gamma/beta crossed fitters at 2771/2795). The previous
    # `+log(s_MoM)` dropped the −0.5 and flipped the sign → start size = 1/s_MoM².
    θσ0 = -0.5 * log(max(m^2 / max(v - m, 0.1 * m + eps()), 0.5))
    return _fit_crossed_mean_laplace_nuisance(
        fam, Val(:nb2_fixed), aux_from, length(y), Xμ, comps[1][2], comps[1][3],
        comps[2][2], comps[2][3], nmμ, nmσ, [comps[1][4], comps[2][4]], g_tol;
        θβ0 = _poisson_fixed_start(y, Xμ), θσ0 = θσ0, sigma_scale = exp,
        se = se, polish_iterations = polish_iterations, recover_runoff = recover_runoff
    )
end

"""
    _fit_nb2_crossed_aghq(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol; K_g, K_h, se)

NB2 crossed random intercepts `(1 | g) + (1 | h)` under `marginal = :AGHQ`
(`_fit_crossed_mean_aghq_nuisance`); the dispersion size `r = exp(-2·logσ)` is
ESTIMATED JOINTLY with β and the two variance components, using the same
`aux_from` as `_fit_nb2_crossed_laplace`. Started from that function's Laplace
optimum (`_crossed_aghq_nuisance_start`).
"""
function _fit_nb2_crossed_aghq(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol; se::Bool = true,
                               K_g::Int = _CROSSED_AGHQ_KG, K_h::Union{Nothing,Int} = nothing)
    length(comps) == 2 || error("_fit_nb2_crossed_aghq requires two random-intercept components")
    (size(Xσ, 2) == 1 && all(==(1.0), @view Xσ[:, 1])) || error("drm(NegBinomial2()): crossed random intercepts `(1 | g) + (1 | h)` require `sigma ~ 1`; a covariate `sigma` formula is not implemented on this route. Refit with `sigma ~ 1` (#945).")
    yint = round.(Int, y)
    function aux_from(logσ)
        r = exp(clamp(-2 * logσ, -8.0, 8.0))
        lconst = [loggamma(yint[i] + r) - loggamma(r) - _logfactorial(yint[i]) for i in eachindex(yint)]
        return (y = Float64.(yint), size = r, lconst = lconst)
    end
    # The Laplace fit is only the start; its clamp / Poisson-limit warnings would repeat
    # the AGHQ fit's own (#1072), so it runs silent.
    lap = _without_boundary_warnings(() ->
        _fit_nb2_crossed_laplace(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol; se = false))
    return _fit_crossed_mean_aghq_nuisance(fam, Val(:nb2_fixed), aux_from, length(y), Xμ, comps,
                                           nmμ, nmσ, g_tol;
                                           θ0 = _crossed_aghq_nuisance_start(lap, size(Xμ, 2)),
                                           sigma_scale = exp, K_g = K_g, K_h = K_h, se = se)
end

function _fit_gamma_crossed_laplace(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol;
                                    se::Bool = true, polish_iterations::Int = 5,
                                    recover_runoff::Bool = true)
    length(comps) == 2 || error("_fit_gamma_crossed_laplace requires two random-intercept components")
    (size(Xσ, 2) == 1 && all(==(1.0), @view Xσ[:, 1])) || error("drm(Gamma()): crossed random intercepts `(1 | g) + (1 | h)` require `sigma ~ 1`; a covariate `sigma` formula is not implemented on this route. Refit with `sigma ~ 1` (#945).")
    yv = Float64.(y)
    function aux_from(logsigma)
        α = exp(clamp(-2 * logsigma, -8.0, 8.0))
        lconst = [α * log(α) - loggamma(α) + (α - 1) * log(yv[i]) for i in eachindex(yv)]
        return (y = yv, shape = α, lconst = lconst)
    end
    ȳ = sum(yv) / length(yv)
    v = sum(abs2, yv .- ȳ) / max(length(yv) - 1, 1)
    α0 = max(ȳ^2 / max(v, eps()), 3.0)
    θβ0 = zeros(size(Xμ, 2))
    θβ0[1] = log(ȳ + eps())
    return _fit_crossed_mean_laplace_nuisance(
        fam, Val(:gamma_fixed), aux_from, length(yv), Xμ, comps[1][2], comps[1][3],
        comps[2][2], comps[2][3], nmμ, nmσ, [comps[1][4], comps[2][4]], g_tol;
        θβ0 = θβ0, θσ0 = -0.5 * log(α0), sigma_scale = exp,
        se = se, polish_iterations = polish_iterations, recover_runoff = recover_runoff
    )
end

"""
    _fit_gamma_crossed_aghq(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol; K_g, K_h, se)

Gamma crossed random intercepts `(1 | g) + (1 | h)` under `marginal = :AGHQ`
(`_fit_crossed_mean_aghq_nuisance`); the shape `α = exp(-2·logσ)` is ESTIMATED
JOINTLY with β and the two variance components, using the same `aux_from` as
`_fit_gamma_crossed_laplace`. Started from that function's Laplace optimum
(`_crossed_aghq_nuisance_start`).
"""
function _fit_gamma_crossed_aghq(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol; se::Bool = true,
                                 K_g::Int = _CROSSED_AGHQ_KG, K_h::Union{Nothing,Int} = nothing)
    length(comps) == 2 || error("_fit_gamma_crossed_aghq requires two random-intercept components")
    (size(Xσ, 2) == 1 && all(==(1.0), @view Xσ[:, 1])) || error("drm(Gamma()): crossed random intercepts `(1 | g) + (1 | h)` require `sigma ~ 1`; a covariate `sigma` formula is not implemented on this route. Refit with `sigma ~ 1` (#945).")
    yv = Float64.(y)
    function aux_from(logsigma)
        α = exp(clamp(-2 * logsigma, -8.0, 8.0))
        lconst = [α * log(α) - loggamma(α) + (α - 1) * log(yv[i]) for i in eachindex(yv)]
        return (y = yv, shape = α, lconst = lconst)
    end
    lap = _fit_gamma_crossed_laplace(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol; se = false)
    return _fit_crossed_mean_aghq_nuisance(fam, Val(:gamma_fixed), aux_from, length(yv), Xμ, comps,
                                           nmμ, nmσ, g_tol;
                                           θ0 = _crossed_aghq_nuisance_start(lap, size(Xμ, 2)),
                                           sigma_scale = exp, K_g = K_g, K_h = K_h, se = se)
end

function _fit_beta_crossed_laplace(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol;
                                   se::Bool = true, polish_iterations::Int = 0,
                                   recover_runoff::Bool = true)
    length(comps) == 2 || error("_fit_beta_crossed_laplace requires two random-intercept components")
    (size(Xσ, 2) == 1 && all(==(1.0), @view Xσ[:, 1])) || error("drm(Beta()): crossed random intercepts `(1 | g) + (1 | h)` require `sigma ~ 1`; a covariate `sigma` formula is not implemented on this route. Refit with `sigma ~ 1` (#945).")
    yv = Float64.(y)
    ylogit = log.(yv) .- log1p.(-yv)
    function aux_from(logsigma)
        φ = exp(clamp(-2 * logsigma, -8.0, 8.0))
        return (y = yv, precision = φ, ylogit = ylogit,
                lgammaφ = loggamma(φ), digammaφ = digamma(φ))
    end
    ȳ = clamp(sum(yv) / length(yv), 1e-4, 1 - 1e-4)
    v = sum(abs2, yv .- ȳ) / max(length(yv) - 1, 1)
    φ0 = max(ȳ * (1 - ȳ) / max(v, eps()) - 1, 0.5)
    θβ0 = zeros(size(Xμ, 2))
    θβ0[1] = log(ȳ / (1 - ȳ))
    return _fit_crossed_mean_laplace_nuisance(
        fam, Val(:beta_fixed), aux_from, length(yv), Xμ, comps[1][2], comps[1][3],
        comps[2][2], comps[2][3], nmμ, nmσ, [comps[1][4], comps[2][4]], g_tol;
        θβ0 = θβ0, θσ0 = -0.5 * log(φ0), sigma_scale = exp,
        se = se, polish_iterations = polish_iterations, recover_runoff = recover_runoff
    )
end

"""
    _fit_beta_crossed_aghq(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol; K_g, K_h, se)

Beta crossed random intercepts `(1 | g) + (1 | h)` under `marginal = :AGHQ`
(`_fit_crossed_mean_aghq_nuisance`); the precision `φ = exp(-2·logσ)` is
ESTIMATED JOINTLY with β and the two variance components, using the same
`aux_from` as `_fit_beta_crossed_laplace`. Started from that function's Laplace
optimum (`_crossed_aghq_nuisance_start`).
"""
function _fit_beta_crossed_aghq(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol; se::Bool = true,
                                K_g::Int = _CROSSED_AGHQ_KG, K_h::Union{Nothing,Int} = nothing)
    length(comps) == 2 || error("_fit_beta_crossed_aghq requires two random-intercept components")
    (size(Xσ, 2) == 1 && all(==(1.0), @view Xσ[:, 1])) || error("drm(Beta()): crossed random intercepts `(1 | g) + (1 | h)` require `sigma ~ 1`; a covariate `sigma` formula is not implemented on this route. Refit with `sigma ~ 1` (#945).")
    yv = Float64.(y)
    ylogit = log.(yv) .- log1p.(-yv)
    function aux_from(logsigma)
        φ = exp(clamp(-2 * logsigma, -8.0, 8.0))
        return (y = yv, precision = φ, ylogit = ylogit,
                lgammaφ = loggamma(φ), digammaφ = digamma(φ))
    end
    lap = _fit_beta_crossed_laplace(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol; se = false)
    return _fit_crossed_mean_aghq_nuisance(fam, Val(:beta_fixed), aux_from, length(yv), Xμ, comps,
                                           nmμ, nmσ, g_tol;
                                           θ0 = _crossed_aghq_nuisance_start(lap, size(Xμ, 2)),
                                           sigma_scale = exp, K_g = K_g, K_h = K_h, se = se)
end

"""
    _fit_betabinomial_crossed_laplace(fam, s, ntr, Xμ, comps, nmμ, nmσ, g_tol; se)

Beta-binomial sparse-Laplace fit with two crossed random intercepts on the
logit mean, e.g. `(1 | g) + (1 | h)`, constant-σ (overdispersion) only. Reuses
the verified Beta-family crossed nuisance Laplace spine
([`_fit_crossed_mean_laplace_nuisance`](@ref)) with the `:betabinomial_fixed`
kernel.
"""
function _fit_betabinomial_crossed_laplace(fam, s, ntr, Xμ, comps, nmμ, nmσ, g_tol;
                                           se::Bool = true, polish_iterations::Int = 0,
                                           recover_runoff::Bool = true)
    length(comps) == 2 || error("_fit_betabinomial_crossed_laplace requires two random-intercept components")
    all(==(1.0), comps[1][1]) && all(==(1.0), comps[2][1]) ||
        error("_fit_betabinomial_crossed_laplace supports scalar random intercepts only")
    aux_from, θβ0, θσ0 = _betabinomial_laplace_setup(s, ntr, Xμ)
    nint = round.(Int, ntr)
    return _fit_crossed_mean_laplace_nuisance(
        fam, Val(:betabinomial_fixed), aux_from, length(s), Xμ, comps[1][2], comps[1][3],
        comps[2][2], comps[2][3], nmμ, nmσ, [comps[1][4], comps[2][4]], g_tol;
        θβ0 = θβ0, θσ0 = θσ0, sigma_scale = exp,
        se = se, polish_iterations = polish_iterations, recover_runoff = recover_runoff,
        extra_scales = Dict(:trials => Float64.(nint))
    )
end

"""
    _fit_betabinomial_crossed_aghq(fam, s, ntr, Xμ, comps, nmμ, nmσ, g_tol; K_g, K_h, se)

Beta-binomial crossed random intercepts `(1 | g) + (1 | h)` under
`marginal = :AGHQ` (`_fit_crossed_mean_aghq_nuisance`); the precision
`φ = exp(-2·logσ)` is ESTIMATED JOINTLY with β and the two variance components,
using the same `aux_from` (`_betabinomial_laplace_setup`) as
`_fit_betabinomial_crossed_laplace`. Started from that function's Laplace
optimum (`_crossed_aghq_nuisance_start`).
"""
function _fit_betabinomial_crossed_aghq(fam, s, ntr, Xμ, comps, nmμ, nmσ, g_tol; se::Bool = true,
                                        K_g::Int = _CROSSED_AGHQ_KG, K_h::Union{Nothing,Int} = nothing)
    length(comps) == 2 || error("_fit_betabinomial_crossed_aghq requires two random-intercept components")
    all(==(1.0), comps[1][1]) && all(==(1.0), comps[2][1]) ||
        error("_fit_betabinomial_crossed_aghq supports scalar random intercepts only")
    aux_from, _, _ = _betabinomial_laplace_setup(s, ntr, Xμ)
    nint = round.(Int, ntr)
    lap = _fit_betabinomial_crossed_laplace(fam, s, ntr, Xμ, comps, nmμ, nmσ, g_tol; se = false)
    return _fit_crossed_mean_aghq_nuisance(fam, Val(:betabinomial_fixed), aux_from, length(s), Xμ, comps,
                                           nmμ, nmσ, g_tol;
                                           θ0 = _crossed_aghq_nuisance_start(lap, size(Xμ, 2)),
                                           sigma_scale = exp, K_g = K_g, K_h = K_h, se = se,
                                           extra_scales = Dict(:trials => Float64.(nint)))
end

function _fit_nb2_fixed_crossed_laplace(fam, y, size::Real, Xμ, comps, nmμ, g_tol;
                                        se::Bool = false, polish_iterations::Int = 0)
    length(comps) == 2 || error("_fit_nb2_fixed_crossed_laplace requires two random-intercept components")
    yint = round.(Int, y)
    r = float(size)
    lconst = [loggamma(yint[i] + r) - loggamma(r) - _logfactorial(yint[i]) for i in eachindex(yint)]
    aux = (y = Float64.(yint), size = r, lconst = lconst)
    θβ0 = _poisson_fixed_start(y, Xμ)
    return _fit_crossed_mean_laplace(
        fam, Val(:nb2_fixed), aux, length(y), Xμ, comps[1][2], comps[1][3],
        comps[2][2], comps[2][3], nmμ, [comps[1][4], comps[2][4]], g_tol;
        θβ0 = θβ0, se = se, polish_iterations = polish_iterations
    )
end

function _fit_gamma_fixed_crossed_laplace(fam, y, shape::Real, Xμ, comps, nmμ, g_tol;
                                          se::Bool = false, polish_iterations::Int = 5)
    length(comps) == 2 || error("_fit_gamma_fixed_crossed_laplace requires two random-intercept components")
    α = float(shape)
    lconst = [α * log(α) - loggamma(α) + (α - 1) * log(y[i]) for i in eachindex(y)]
    aux = (y = Float64.(y), shape = α, lconst = lconst)
    θβ0 = zeros(size(Xμ, 2))
    θβ0[1] = log(sum(y) / length(y) + eps())
    return _fit_crossed_mean_laplace(
        fam, Val(:gamma_fixed), aux, length(y), Xμ, comps[1][2], comps[1][3],
        comps[2][2], comps[2][3], nmμ, [comps[1][4], comps[2][4]], g_tol;
        θβ0 = θβ0, se = se, polish_iterations = polish_iterations
    )
end

function _fit_beta_fixed_crossed_laplace(fam, y, precision::Real, Xμ, comps, nmμ, g_tol;
                                         se::Bool = false, polish_iterations::Int = 0)
    length(comps) == 2 || error("_fit_beta_fixed_crossed_laplace requires two random-intercept components")
    φ = float(precision)
    yv = Float64.(y)
    ylogit = log.(yv) .- log1p.(-yv)
    aux = (y = yv, precision = φ, ylogit = ylogit,
           lgammaφ = loggamma(φ), digammaφ = digamma(φ))
    ȳ = clamp(sum(yv) / length(yv), 1e-4, 1 - 1e-4)
    θβ0 = zeros(size(Xμ, 2))
    θβ0[1] = log(ȳ / (1 - ȳ))
    return _fit_crossed_mean_laplace(
        fam, Val(:beta_fixed), aux, length(yv), Xμ, comps[1][2], comps[1][3],
        comps[2][2], comps[2][3], nmμ, [comps[1][4], comps[2][4]], g_tol;
        θβ0 = θβ0, se = se, polish_iterations = polish_iterations
    )
end
