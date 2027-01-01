# student.jl — Student-t family: robust location–scale–shape regression.
# A formula per parameter: μ (location, identity), σ (scale, log link), ν
# (degrees of freedom, ν = 2 + exp(η) → ν > 2, finite variance). Location-scale t:
# logpdf = logpdf(TDist(ν), (y-μ)/σ) − log σ. Heavy tails downweight outliers;
# ν → ∞ recovers Gaussian. Fixed effects (ML), plus a random intercept `(1|g)` or
# a correlated random intercept+slope `(1+x|g)` on the mean μ (integrated out by
# Gauss–Hermite quadrature; σ and ν stay fixed). Mirrors drmTMB's `student`.

using Distributions: TDist, logpdf

# Standardised Student-t log-density log f_t(z; ν) with ν = 2 + exp(ην), stable for
# all ην (#721). `Distributions.TDist` evaluates loggamma((ν+1)/2) − loggamma(ν/2)
# − ½log(νπ) as a difference of numbers of size ~ν·log ν, which cancels
# catastrophically for large ν (at ν ≈ 1e16 it is off by ~31 nats), so an optimiser
# on the flat near-Gaussian ν ridge could walk into a spurious region and report a
# garbage loglik. For ν > ~1100 (ην > 7) we use the asymptotic expansion
#   loggamma(x+½) − loggamma(x) = ½log x − 1/(8x) + 1/(192x³) + O(x⁻⁵),  x = ν/2,
# written in r = 1/ν (computed without overflow), so the constant is
# −½log(2π) − r/4 + r³/24 (truncation error < 1e-16 here), and the kernel
# (ν+1)/2·log1p(z²/ν) = (1+r)/2 · z² · log1p(u)/u with u = z²r. As ην → ∞ this
# tends exactly to the Normal logpdf. Below the switch, TDist is accurate (< 1e-12).
function _student_logpdf_std(z, ην)
    if abs(z) > sqrt(floatmax(Float64))
        isinf(z) && return -Inf
        # Form log(z²/ν) without squaring z or exponentiating a large ην.
        logν = ην > 7 ? ην + log1p(2 * exp(-ην)) : log(2 + exp(ην))
        a = 2 * log(abs(z)) - logν
        if a > 0
            # log1p(exp(a)) in the far tail. The normalising constant is
            # the density at zero on the log scale.
            halfν1 = exp(ην - log(2)) + 1.5
            return _student_logpdf_std(zero(z), ην) - halfν1 * (a + log1p(exp(-a)))
        end
        # Here ν ≥ z² exceeds Float64 range. Half the square can still fit.
        u = exp(a)
        L = u < 1e-8 ? 1 - u / 2 : log1p(u) / u
        return -(z / 2) * (z * L)
    end
    ην > 7 || return logpdf(TDist(2 + exp(ην)), z)
    e = exp(-ην); r = e / (1 + 2e)                  # r = 1/ν, → 0 without overflow
    u = z^2 * r
    L = u < 1e-4 ? 1 - u / 2 + u^2 / 3 - u^3 / 4 : log1p(u) / u   # log1p(u)/u
    return -0.5 * log(2π) - r / 4 + r^3 / 24 - (1 + r) / 2 * z^2 * L
end

# DRModels.jl#937: second start of the single-start Student routes.
# ν = 2 + exp(ην) is a flat ridge once ην is large: the objective is identical to
# the Gaussian one to ~1e-12, so a single LBFGS start from ν = 12 can slide down
# the ridge and stop there while a heavy-tailed optimum sits several nll units
# lower (sleepstudy, `Student()`, `(1 | Subject)`, `sigma ~ Days`: logLik -891.912 at
# ν ≈ 1.3e12 against -887.51 at ν ≈ 4.6). Run off means the cut of `_student_nu_boundary`.
_student_nu_runoff(ν::AbstractVector) = any(v -> 1 / v < _STUDENT_NU_BOUNDARY_INV, ν)

# ν block of the second start: ν = 4 in every row. Without an intercept column the
# constant is projected on `Xν`; if that is unusable, zeros (ν = 3).
function _student_nu_second_start(Xν)
    βν = zeros(size(Xν, 2))
    if all(isone, @view Xν[:, 1])
        βν[1] = log(2.0)
        return βν
    end
    βν .= Xν \ fill(log(2.0), size(Xν, 1))
    ν = 2 .+ exp.(Xν * βν)
    return all(isfinite, ν) && !_student_nu_runoff(ν) ? βν : zero(βν)
end

# A second LBFGS start, as the crossed-intercept route restarts (#827). Run only when
# the first run did not converge or ended with ν at the Gaussian limit. `θ1` is the
# alternative start: ν back in the heavy-tailed range and the random-effect scale on the
# scale of the data (the fixed `σ_b = 0.5` first start is what lets sleepstudy slide onto
# the Gaussian ridge; restarting from θ̂ or from ν = 4 alone stays on it). The better
# minimiser wins, compared on a FRESH nll at each minimiser (never `Optim.minimum`, see
# optim_minimum_guard.jl). `bcache` holds the per-group modes; it is zeroed before the
# second run and before each comparison, so neither depends on what was evaluated before.
# A failed second run (a line-search exception) keeps the first result. The `(1 | g)`
# and `(1 + x | g)` quadrature routes call this; the opt-in `marginal = :Laplace`
# `(1 | g)` route makes the same second start itself (ordinary_laplace.jl). The
# fixed-effects-only route has none: there the Gaussian limit is the optimum
# (DRModels.jl#937), and `convergence_status` rejects the ν runoff.
function _student_second_start(nll, res, θ1, Xν, iν, g_tol, bcache)
    runoff = _student_nu_runoff(2 .+ exp.(Xν * Optim.minimizer(res)[iν]))
    !runoff && (drm_optim_converged(res) || _ctl_start_converged(nll, res)) && return res
    bcache .= 0.0
    res2 = try
        Optim.optimize(nll, θ1, Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
    catch err
        err isa Union{ErrorException,AssertionError} || rethrow()
        nothing
    end
    cold_nll(θ) = (bcache .= 0.0; nll(θ))
    best = res2 === nothing ? res : _better_restart(cold_nll, res, res2)
    bcache .= 0.0
    return best
end

"""
    Student()

Student-t response family: identity link on the location `μ`, log link on the
scale `σ`, and the degrees of freedom as `ν = 2 + exp(η)` (so `ν > 2` and the
variance is always finite; `ν` coefficients act on `log(ν − 2)`). In `Float64`,
`2 + exp(η)` rounds to `2.0` once `exp(η) <= 2^-52` (`η <= -52 * log(2) ≈ -36.04`);
public fitted scales (`fit.scales[:nu]`, `sigma(fit)[:nu]`) and response-scale
predictions (`predict_parameters`) floor the published `ν` at
`nextfloat(2.0)` for finite working coordinates, so it stays strictly above `2`, while the working
coordinate `η` (`coef(fit, :nu)`, `type = :link`) and likelihood evaluations remain
unmodified. Note that `σ` is
the scale, not the standard deviation: for `ν > 2`, `SD[y] = σ·sqrt(ν/(ν − 2))`
(mirroring `drmTMB`). When a fit reaches the `ν → 2⁺` finite-variance boundary
(`ν − 2 < 1e-6`), the response variance diverges and variance-dependent reports or
Wald SEs for `nu` are not valid (`convergence_status` is `:boundary` only when every row is near this boundary). Robust sibling of [`Gaussian`](@ref) — heavy tails downweight
outliers, and `ν → ∞` tends to Gaussian. Mirrors `drmTMB`'s `student` family.

```julia
fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1)), Student(); data = dat)
2 + exp(coef(fit, :nu)[1])  # estimated degrees of freedom (ν = 2 + exp(η))
predict_parameters(fit, dat)[:nu]   # same quantity (response-scale ν, not exp(η))

# Opt-in TMB-convention Laplace for one ordinary `(1 | g)` on the mean (what drmTMB fits):
fit_lap = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Student(); data = dat,
              marginal = :Laplace)

# A group-level covariate can model an ordinary mean intercept's SD:
# `dat` must include numeric `z` values that are constant within each `g` group.
fit_sd = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1),
                   @formula(nu ~ 1), @formula(sd(g) ~ z)), Student(); data = dat)
# It can also model the coefficient SD of one independent numeric mean slope:
fit_slope_sd = drm(bf(@formula(y ~ x + (0 + x | g)), @formula(sigma ~ 1),
                           @formula(nu ~ 1), @formula(sd(g, coef(x)) ~ z)),
                       Student(); data = dat)

# Independent random intercept and slope on one factor (#960, as drmTMB fits it; Laplace):
fit_ind = drm(bf(@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(sigma ~ 1)), Student(); data = dat)
exp.(coef(fit_ind, :resd))         # SDs of the intercept and slope effects
```

Student-t SD regression currently supports one ordinary mean intercept or one
independent numeric mean slope, after the family's existing observed-response
filtering, with predictors that are constant within each retained group. For
multiple possible coefficients, use the matching `coef(intercept)` or
`coef(x)` selector. A slope formula models the SD of its random coefficient;
the observation-level contribution also depends on the slope predictor. This
route requires fixed `sigma ~ 1` and `nu ~ 1` submodels. It uses adaptive
Gauss–Hermite quadrature (`marginal = :LA`); correlated blocks, structured
effects, and `marginal = :Laplace` are not admitted on this route yet.
"""
struct Student end

# FX3b: `se = false` is recorded on the fit (`DrmFit.uncertainty`), so
# `convergence_status` does not read the skipped (NaN) covariance as a failure.
@drm_entry function drm(f::DrmFormula, fam::Student; se::Bool = true, kwargs...)
    # #936: fit on y / sd(y) and map back for the simple fixed-effect / `(1 | g)` slice.
    plan = _y_rescale_plan(f, fam, (; se, kwargs...), (:data, :g_tol, :se))
    if plan !== nothing
        kw_s = merge((; kwargs...), (; data = plan.data))
        fit_s = _withuncertainty(_drm_student_fit(f, fam; se = se, kw_s...), se)
        fit_r = _y_rescale_restore(fit_s, plan)
        fit_r === nothing || return _warn_student_nu_boundary(fit_r)
    end
    return _warn_student_nu_boundary(_withuncertainty(_drm_student_fit(f, fam; se = se, kwargs...), se))
end

# Response-scale degrees of freedom ν = 2 + exp(η) for Student() (Refs #2070).
# In Float64, `2.0 + exp(η)` rounds to exact `2.0` once `exp(η) <= 2^-52`
# (`η <= -52 * log(2) ≈ -36.0437`), collapsing a finite working coordinate onto the
# infinite-variance boundary `ν = 2`. For every finite `η`, keep the published
# response-scale value strictly above 2 by flooring at `nextfloat(2.0)` while leaving
# the working coordinate `η` untouched for likelihood evaluation and diagnostics.
# Non-finite `η` keeps plain `2.0 + exp(η)` (`2.0` at `-Inf`, `Inf` at `+Inf`, `NaN` at `NaN`).
function _student_nu_response(η::Real)
    ηf = Float64(η)
    ν = 2.0 + exp(ηf)
    return isfinite(ηf) && ν == 2.0 ? nextfloat(2.0) : ν
end

# #969: Student ν at the Gaussian limit. When the data have no heavy tails the ML
# estimate runs to ν → ∞ (1/ν → 0): the likelihood is flat in the ν linear predictor,
# the Hessian is singular there, and the pseudo-inverse can hand back a variance of
# ~0, which prints as SE(ν) = 0 and a zero-width Wald interval. Such a fit is
# `convergence_status` `:boundary` when every row is past the cut (so `is_converged`
# is false); `vcov` and `stderror`
# are NOT changed (how the ν SE should be reported is an owner decision; see #969).
# `1/ν < 1e-3` is the cut the issue's harness uses.
const _STUDENT_NU_BOUNDARY_INV = 1e-3
# Refs #2070: Student ν at the lower finite-variance boundary (ν → 2⁺, η → −∞).
const _STUDENT_NU_LOWER_BOUNDARY_EXCESS = 1e-6

# Largest fitted ν over the rows, or `nothing` if the fit has no finite ν.
function _student_nu_boundary(fit::DrmFit)
    fit.family isa Student || return nothing
    nu = get(fit.scales, :nu, nothing)
    nu === nothing && return nothing
    v = filter(isfinite, collect(Float64, nu))
    isempty(v) && return nothing
    νmax = maximum(v)
    return 1 / νmax < _STUDENT_NU_BOUNDARY_INV ? νmax : nothing
end

# Is the WHOLE fit at the Gaussian limit? With `nu ~ x`, ν may pass the cut at a few
# extreme rows while the rest of the data are heavy-tailed; that fit is identified.
function _student_all_gaussian_limit(fit::DrmFit)
    _student_nu_boundary(fit) === nothing && return false
    return all(ν -> 1 / ν < _STUDENT_NU_BOUNDARY_INV, fit.scales[:nu])
end

# Published response-scale validity for Student `nu`: every used row must satisfy
# `nu > 2` (not `<= 2` and not `NaN`). Checked separately from the working coordinate
# so diagnostics distinguish a near-boundary fit (`nu == nextfloat(2.0)`, `η << 0`)
# from an invalid response-scale parameter (`nu <= 2` or `NaN`).
function _student_nu_response_valid(fit::DrmFit)
    fit.family isa Student || return true
    nu = get(fit.scales, :nu, nothing)
    nu === nothing && return true
    nu_used = _on_used_rows(fit, nu)
    return !isempty(nu_used) && all(v -> !isnan(v) && v > 2.0, nu_used)
end

# Per-row excess `ν - 2 = exp(η)` for a Student() fit, preferring the retained
# working coordinate `:eta_nu` when present and consistent with `scales[:nu]`, and
# falling back to `scales[:nu] .- 2` otherwise. Returns `nothing` when not applicable
# or when the published `scales[:nu]` is invalid (`<= 2` or `NaN`).
function _student_nu_excess(fit::DrmFit)
    fit.family isa Student || return nothing
    nu = get(fit.scales, :nu, nothing)
    nu === nothing && return nothing
    nu_used = _on_used_rows(fit, nu)
    (!isempty(nu_used) && all(v -> !isnan(v) && v > 2.0, nu_used)) || return nothing
    eta = get(fit.scales, :eta_nu, nothing)
    if eta !== nothing
        eta_used = _on_used_rows(fit, eta)
        if length(eta_used) == length(nu_used) &&
           all(i -> isfinite(eta_used[i]) &&
                    _student_nu_response(eta_used[i]) === Float64(nu_used[i]),
               eachindex(nu_used))
            return exp.(Float64.(eta_used))
        end
    end
    return Float64.(nu_used) .- 2.0
end

# Smallest fitted excess `ν - 2` over the rows when any row is at the lower
# finite-variance boundary (`ν - 2 < _STUDENT_NU_LOWER_BOUNDARY_EXCESS`), else `nothing`.
function _student_nu_lower_boundary(fit::DrmFit)
    ex = _student_nu_excess(fit)
    ex === nothing && return nothing
    exmin = minimum(ex)
    return exmin < _STUDENT_NU_LOWER_BOUNDARY_EXCESS ? exmin : nothing
end

# Is the WHOLE fit at the lower finite-variance boundary (`ν → 2⁺`)?
function _student_all_lower_boundary(fit::DrmFit)
    ex = _student_nu_excess(fit)
    ex === nothing && return false
    return all(d -> d < _STUDENT_NU_LOWER_BOUNDARY_EXCESS, ex)
end

function _warn_student_nu_boundary(fit)
    fit isa DrmFit || return fit
    get(task_local_storage(), :drm_quiet_boundary, false) === true && return fit
    νmax = _student_nu_boundary(fit)
    if νmax !== nothing
        @warn "drm: Student() degrees of freedom ν reached the Gaussian limit (fitted ν up to " *
              "$(round(νmax; sigdigits = 3)), 1/ν < $(_STUDENT_NU_BOUNDARY_INV)): boundary (limit). " *
              "The likelihood is flat in the `nu` coefficients, so their estimates are an arbitrary " *
              "optimiser stop and their Wald SE / interval are NOT valid (a reported SE of 0 means " *
              "'not computable', not 'precise'). The Gaussian family is the appropriate model; " *
              "compare it by likelihood ratio with a 0.5χ²₀ + 0.5χ²₁ boundary mixture (DRModels.jl #969). " *
              "`stderror` and `vcov` are unchanged; `convergence_status` is :boundary if every row is there."
    end
    exmin = _student_nu_lower_boundary(fit)
    if exmin !== nothing
        @warn "drm: Student() degrees of freedom ν reached the finite-variance lower boundary " *
              "(ν → 2⁺, fitted ν − 2 down to $(round(exmin; sigdigits = 3)) < $(_STUDENT_NU_LOWER_BOUNDARY_EXCESS)): " *
              "boundary (limit). Published response-scale ν values for finite working coordinates stay " *
              "strictly above 2 (floored at nextfloat(2.0) when 2 + exp(η) rounds to 2.0), while the " *
              "working coordinate η (`coef(fit, :nu)` / `type = :link`) is unchanged. Because ν is at " *
              "the ν → 2⁺ boundary, the response variance σ²·ν/(ν − 2) diverges and variance-dependent " *
              "summaries or Wald SEs for `nu` are not valid; `convergence_status` is :boundary if every " *
              "row is there (Refs #2070)."
    end
    return fit
end

# The slope symbol of an independent `spatial(1 + x | g)` term on the mean, else `nothing`. The labelled
# (correlated) form `spatial(1 + x | p | g)` is not this route and keeps its refusal.
function _student_spatial_slope(mu)
    block = _animal_intercept_slope(mu; kind = spatial, allow_label = true)
    (block === nothing || block.label !== nothing) && return nothing
    return block.slope
end

function _drm_student_fit(f::DrmFormula, fam::Student; data, g_tol::Real = 1e-8,
             se::Bool = true, marginal::Symbol = :LA, coords = nothing)
    _drm_entry_guard(f, fam, data; coords = coords)   # #1027 #1022
    # #1219: `maxit` / `start` / `multi_start` with a random intercept are honoured by the default
    # `(1 | g)` fitter only.
    _ctl_require_default_route(fam, marginal === :LA, "`marginal`")
    # `marginal = :Laplace` (opt-in, ordinary `(1 | g)` on the mean): the TMB-convention
    # Laplace integrator drmTMB uses; the default `:LA` is unchanged (adaptive GHQ).
    laplace = _scalar_laplace_requested(marginal)
    laplace || marginal === :LA || throw(ArgumentError(
        "drm (Student): marginal = :$marginal is not available; use `:LA` (default) " *
        "or `:Laplace` (ordinary `(1 | g)` on the mean)."))
    missing_fit = _fit_observed_response_rows(f, data) do data_observed
        coords_o = _relatedness_for_observed_rows(f, data, data_observed, nothing, nothing, coords, nothing)[3]
        drm(f, fam; data = data_observed, g_tol = g_tol, se = se, marginal = marginal, coords = coords_o)
    end
    missing_fit !== nothing && return missing_fit
    coords = _resolve_coords_labels(f, data, coords, nothing)   # #957: match `coords` by site label

    if !isempty(_sd_target_parts(f)) || !isempty(_sdphylo_parts(f))
        return _drm_student_sd_regression(f, fam; data, g_tol, se, marginal)
    end
    _lss_only_gaussian_guard(f, fam)   # #544: refuse, never silently drop, sd() parts
    rhs = Dict(f.forms)
    # `spatial(1 + x | g)`: `nothing` unless that form. Only read when `coords` is given, so a forgotten `coords`
    # keeps the refusal that `_split_ranef` raised for the slope form before this route existed.
    sp_slope = coords === nothing ? nothing : _student_spatial_slope(rhs[:mu])
    fixed_mu, re, mv, st = _split_ranef(rhs[:mu]; allow_spatial_intercept_slope = sp_slope !== nothing)
    fixed_mu, offset_term = _extract_offset(fixed_mu)   # #938: offset(z), coefficient fixed at 1
    if st !== nothing && st[1] === :spatial && mv === nothing && isempty(re) && coords !== nothing &&
       length(_collect_structured(rhs[:mu])) == 1   # a second structured marker keeps its refusal below
        offset_term === nothing || _refuse_offset_route(fam, "a random, structured or `meta_V` term on the mean")
        for (pname, r) in f.forms
            pname === :mu && continue
            _, re2, mv2, st2 = _split_ranef(r)
            (isempty(re2) && mv2 === nothing && st2 === nothing) ||
                error("Student(): only the mean formula may carry a random effect")
        end
        y, Xμ, nmμ = _design(f.response, fixed_mu, data)
        _, Xσ, nmσ = _design(f.response, get(rhs, :sigma, ConstantTerm(1)), data)
        _, Xν, nmν = _design(f.response, get(rhs, :nu, ConstantTerm(1)), data)
        labels = getproperty(data, st[2])
        _, Gsp = _group_index(labels)
        Csp = _spatial_covariance_from_coords(st[2], Gsp, coords, nothing)
        slope = sp_slope === nothing ? nothing : getproperty(data, sp_slope)
        return _withformula(_fit_student_structured_laplace(fam, y, Xμ, Xσ, Xν, Csp, labels, slope, sp_slope,
                                                             nmμ, nmσ, nmν, st[2], g_tol; se = se), f)
    end
    offset_term === nothing || _refuse_offset_unless_ordinary_intercept!(fam, re, st, mv)   # one `(1 | g)` takes the offset (#1337 design)
    (mv === nothing && st === nothing) ||
        error("Student() does not support meta_V / structured markers")
    for (pname, r) in f.forms          # only the mean may carry a random effect
        pname === :mu && continue
        _, re2, mv2, st2 = _split_ranef(r)
        (isempty(re2) && mv2 === nothing && st2 === nothing) ||
            error("Student(): only the mean formula may carry a random effect")
    end
    y, Xμ, nmμ = _design(f.response, fixed_mu, data)
    _, Xσ, nmσ = _design(f.response, get(rhs, :sigma, ConstantTerm(1)), data)
    _, Xν, nmν = _design(f.response, get(rhs, :nu, ConstantTerm(1)), data)
    # Independent intercepts and slopes `(1 | g) + (0 + x | g)` are fitted by this Laplace approximation
    # already and the fit says so (`fit.marginal === :Laplace`), so naming it asks for the same fit.
    # A bootstrap refit repeats the stored `marginal` and needs this.
    if laplace && !(length(re) == 1 && _re_kind(re[1][1])[1] in (:intercept, :slope)) &&
       !(length(re) > 1 && _has_indep_slopes(re))
        throw(ArgumentError("marginal = :Laplace is not available for Student() with " *
            (isempty(re) ? "no random effect (fixed-effects-only)" :
             length(re) > 1 ? "crossed/multiple random effects (already fitted by Laplace by default)" :
             "a correlated block `(1 + x | g)`") *
            ". This route covers exactly one ordinary random intercept `(1 | g)` or independent slope `(0 + x | g)` on the mean; " *
            "omit `marginal` (the default `:LA`) for other models."))
    end
    if length(re) > 1                                     # crossed intercepts → Laplace (#725)
        # Independent intercepts + slopes `(1 | g) + (0 + x | g)` (#960): TMB-convention
        # Laplace, as drmTMB fits them.
        slope_comps = _indep_slope_comps(re, data, length(y))
        slope_comps === nothing ||
            return _withformula(_fit_indep_re_laplace(fam, Val(:student), y, Xμ, Xσ, Xν,
                                                      slope_comps, nmμ, nmσ, nmν, g_tol), f)
        (length(re) == 2 && all(_re_kind(r[1])[1] === :intercept for r in re)) ||
            error("Student() supports multiple random effects on the mean only as two crossed/nested " *
                  "intercepts `(1 | g) + (1 | h)` or independent intercepts and slopes " *
                  "`(1 | g) + (0 + x | g)`")
        comps = map(re) do r
            gidx, G = _group_index(getproperty(data, r[2]); col = r[2])
            (gidx, G, String(r[2]))
        end
        return _withformula(_fit_student_crossed_laplace(fam, y, Xμ, Xσ, Xν, comps, nmμ, nmσ, nmν, g_tol; se = se), f)
    end
    if !isempty(re)                                       # random effect on the mean → GHQ
        length(re) == 1 || error("Student() supports a single random-effect term on the mean")
        (rk, var) = _re_kind(re[1][1]); grp = re[1][2]; gidx, G = _group_index(getproperty(data, grp); col = grp)
        if rk === :intercept                              # (1 | g) → 1-D GHQ (or opt-in Laplace)
            laplace && return _withformula(_withmarginal(_fit_student_ordinary_laplace(
                fam, y, Xμ, Xσ, Xν, gidx, G, nmμ, nmσ, nmν, grp, g_tol; se = se,
                offset = _offset_for_fit(fam, offset_term, data, length(y))), :Laplace), f)
            return _withformula(_fit_student_ranef(fam, y, Xμ, Xσ, Xν, gidx, G, nmμ, nmσ, nmν, grp, g_tol;
                                                   offset = _offset_for_fit(fam, offset_term, data, length(y))), f)
        elseif rk === :corr                               # (1 + x | g) → 2-D GHQ
            xs = Float64.(getproperty(data, var))
            return _withformula(_fit_student_corr_ranef(fam, y, Xμ, Xσ, Xν, xs, gidx, G, nmμ, nmσ, nmν, grp, g_tol), f)
        elseif rk === :slope                              # (0 + x | g) → TMB-convention Laplace (independent route)
            _require_finite_data_column(data, var)
            return _withformula(_fit_indep_re_laplace(fam, Val(:student), y, Xμ, Xσ, Xν,
                                                      _indep_slope_comps(re, data, length(y)),
                                                      nmμ, nmσ, nmν, g_tol), f)
        else
            error("Student() supports `(1 | g)`, `(0 + x | g)` or `(1 + x | g)` random effects on the mean")
        end
    end
    return _withformula(_fit_student(fam, y, Xμ, Xσ, Xν, nmμ, nmσ, nmν, g_tol; offset = _offset_for_fit(fam, offset_term, data, size(Xμ, 1))), f)
end

# Crossed intercepts `(1 | g) + (1 | h)` with one `sd(g) ~ …` and one `sd(h) ~ …` formula: the
# sparse-Laplace crossed Student fit with a log-SD regression per factor.
function _drm_student_crossed_sd_regression(f::DrmFormula, fam::Student, targets; data, g_tol, se::Bool = true)
    who = "Student crossed SD regression"
    all(t -> t.target.level === :iid && t.target.dpar === :mu && t.target.block === nothing &&
             t.target.member in (nothing, :intercept), targets) || throw(ArgumentError(
        "$who targets the ordinary mean intercepts only."))
    isempty(_sdphylo_parts(f)) || throw(ArgumentError("$who does not support structured SD formulas."))
    rhs = Dict(f.forms)
    fixed_mu, re, mv, st = _split_ranef(rhs[:mu])
    (mv === nothing && st === nothing && length(re) == 2 &&
     all(r -> _re_kind(r[1])[1] === :intercept, re) && re[1][2] !== re[2][2]) || throw(ArgumentError(
        "$who requires exactly two crossed intercepts `(1 | g) + (1 | h)` on the mean, " *
        "each with its own `sd(group) ~ …` formula."))
    ts = map(re) do r
        ms = filter(t -> t.target.group === r[2], targets)
        length(ms) == 1 || throw(ArgumentError(
            "$who needs exactly one `sd($(r[2])) ~ …` formula per grouping factor."))
        only(ms)
    end
    for (pname, form) in f.forms
        (pname === :mu || pname in (ts[1].key, ts[2].key)) && continue
        pname in (:sigma, :nu) && form isa ConstantTerm && form == ConstantTerm(1) && continue
        throw(ArgumentError("$who supports only `mu`, fixed `sigma ~ 1`, fixed `nu ~ 1` and its two SD formulas."))
    end
    fixed_mu, offset_term = _extract_offset(fixed_mu)
    offset_term === nothing || throw(ArgumentError("$who does not support `offset(...)`."))
    all(_formula_response_observed_mask(f, data)) || throw(ArgumentError(
        "$who requires observed responses; remove incomplete rows before fitting."))
    y, Xmu, nmmu = _design(f.response, fixed_mu, data)
    _, Xsigma, nmsigma = _design(f.response, ConstantTerm(1), data)
    _, Xnu, nmnu = _design(f.response, ConstantTerm(1), data)
    comps = map(re) do r
        gidx, G = _group_index(getproperty(data, r[2]); col = r[2])
        (gidx, G, String(r[2]))
    end
    designs = map(zip(re, ts, comps)) do (r, t, c)
        Zg, nm = _sd_group_design(f.response, t.rhs, data, c[1], c[2], r[2];
                                  schema_cache = f.schema_cache, schema_key = t.key)
        size(Zg, 2) <= c[2] && rank(Zg) == size(Zg, 2) || throw(ArgumentError(
            "$who: the `sd($(r[2]))` group-level design is rank deficient; use predictors that vary independently across groups."))
        (Zg, nm)
    end
    blocks = [_sd_target_block(t.target; disambiguate = true) for t in ts]
    fit = _fit_student_crossed_laplace(fam, y, Xmu, Xsigma, Xnu, Tuple(comps), nmmu, nmsigma, nmnu, g_tol;
        se = se, sd_designs = (designs[1][1], designs[2][1], [designs[1][2], designs[2][2]], blocks))
    return _withformula(fit, f)
end

# Student SD regression: one ordinary intercept or one independent numeric
# slope on μ, with a group-constant fixed-effect design for log(SD). The groupwise AGHQ integral
# uses the same Student scale σ and ν = 2 + exp(η) parameterizations as the
# ordinary Student random-effect fit. Correlated and structured effects remain
# explicit refusals until their Student likelihoods are reviewed.
function _drm_student_sd_regression(f::DrmFormula, fam::Student; data,
                                    g_tol::Real, se::Bool, marginal::Symbol)
    laplace_fit = _laplace_sd_route(f, fam, Val(:student), marginal; data, g_tol)
    laplace_fit === nothing || return laplace_fit
    marginal === :LA || throw(ArgumentError(
        "Student `sd(group) ~ …` currently supports `marginal = :LA` only."))
    isempty(_sdphylo_parts(f)) || throw(ArgumentError(
        "Student `sd(group, phylogenetic) ~ …` is not implemented by the ordinary random-intercept route."))
    targets = _sd_target_parts(f)
    # Crossed random intercepts `(1 | g) + (1 | h)` with one SD formula each keep the route
    # checked against drmTMB (`test_struct_sd_counts.jl`); every other independent-term shape
    # goes to the shared independent-term Laplace route.
    indep_shape = _indep_sd_shape(f)
    crossed_pair = indep_shape !== nothing && length(targets) == 2 &&
        length(indep_shape.re) == 2 && all(k -> k[1] === :intercept, indep_shape.kinds)
    crossed_pair && return _drm_student_crossed_sd_regression(f, fam, targets; data, g_tol, se)
    indep_shape === nothing ||
        return _drm_indep_sd_laplace(f, fam, Val(:student), indep_shape; data, g_tol)
    length(targets) == 2 && return _drm_student_crossed_sd_regression(f, fam, targets; data, g_tol, se)
    length(targets) == 1 || throw(ArgumentError(
        "Student random-effect SD regression currently requires exactly one `sd(group) ~ …` formula, " *
        "or one per factor of crossed intercepts `(1 | g) + (1 | h)`."))
    target = only(targets)
    (target.target.level === :iid && target.target.dpar === :mu &&
     target.target.block === nothing) ||
        throw(ArgumentError("Student random-effect SD regression currently targets only an ordinary mean intercept or independent slope on `mu`."))
    rhs = Dict(f.forms)
    fixed_mu, re, mv, st = _split_ranef(rhs[:mu])
    (mv === nothing && st === nothing) || throw(ArgumentError(
        "Student `sd($(target.target.group))` currently supports one ordinary intercept or independent numeric slope only."))
    length(re) == 1 || throw(ArgumentError(
        "Student random-effect SD regression currently supports exactly one ordinary random-effect coefficient."))
    effect_kind, effect_term = _re_kind(re[1][1])
    effect_member = if effect_kind === :intercept
        :intercept
    elseif effect_kind === :slope
        effect_term
    else
        throw(ArgumentError(
            "Student SD regression supports `(1 | group)` or one independent numeric `(0 + x | group)` term; correlated blocks are not admitted."))
    end
    target.target.member in (nothing, effect_member) || throw(ArgumentError(
        "Student SD target `coef($(target.target.member))` does not match the fitted random-effect coefficient `$(effect_member)`."))
    grp = re[1][2]
    target.target.group === grp || throw(ArgumentError(
        "Student `sd($(target.target.group))` must name the random-effect grouping variable `$grp`."))
    sigma_rhs = get(rhs, :sigma, ConstantTerm(1))
    sigma_rhs isa ConstantTerm && sigma_rhs == ConstantTerm(1) || throw(ArgumentError(
        "Student `sd($grp)` currently requires a fixed `sigma ~ 1` submodel."))
    nu_rhs = get(rhs, :nu, ConstantTerm(1))
    nu_rhs isa ConstantTerm && nu_rhs == ConstantTerm(1) || throw(ArgumentError(
        "Student `sd($grp)` currently requires a fixed `nu ~ 1` submodel."))
    for (pname, form) in f.forms
        pname == target.key && continue
        pname === :mu && continue
        _, re2, mv2, st2 = _split_ranef(form)
        (isempty(re2) && mv2 === nothing && st2 === nothing) || throw(ArgumentError(
            "Student(): only the mean formula may carry a random effect."))
        pname in (:sigma, :nu) || throw(ArgumentError(
            "Student `sd($grp)` supports only `mu`, `sigma`, `nu`, and one `sd($grp)` formula."))
    end
    y, Xmu, nmmu = _design(f.response, fixed_mu, data)
    _, Xsigma, nmsigma = _design(f.response, sigma_rhs, data)
    _, Xnu, nmnu = _design(f.response, nu_rhs, data)
    gidx, G = _group_index(getproperty(data, grp))
    Zre = if effect_kind === :intercept
        ones(length(y), 1)
    else
        hasproperty(data, effect_term) || throw(ArgumentError(
            "Student random-slope predictor `$(effect_term)` is absent from data."))
        values = getproperty(data, effect_term)
        values isa AbstractVector{<:Real} || throw(ArgumentError(
            "Student random-slope predictor `$(effect_term)` must be numeric."))
        length(values) == length(y) && all(isfinite, values) || throw(ArgumentError(
            "Student random-slope predictor `$(effect_term)` must contain one finite value per retained response."))
        reshape(Float64.(values), :, 1)
    end
    Zg, nmsd = _sd_group_design(f.response, target.rhs, data, gidx, G, grp;
                                schema_cache = f.schema_cache, schema_key = target.key)
    size(Zg, 2) <= G && rank(Zg) == size(Zg, 2) || throw(ArgumentError(
        "Student `sd($grp)` group-level design is rank deficient; use predictors that vary independently across groups."))
    return _withformula(_fit_student_sd_regression(fam, y, Xmu, Xsigma, Xnu, Zre, Zg,
        gidx, G, nmmu, nmsigma, nmnu, nmsd, grp, g_tol; se), f)
end

function _fit_student_sd_regression(fam::Student, y, Xmu, Xsigma, Xnu, Zre, Zg,
                                    gidx, G, nmmu, nmsigma, nmnu, nmsd,
                                    grp, g_tol; se::Bool = true,
                                    K::Int = _RANEF1D_AGHQ_K)
    K >= 1 || throw(ArgumentError("nAGQ must be ≥ 1; got $K"))
    n = length(y); pmu, psigma, pnu, psd = size(Xmu, 2), size(Xsigma, 2), size(Xnu, 2), size(Zg, 2)
    members = [Int[] for _ in 1:G]
    for i in 1:n
        push!(members[gidx[i]], i)
    end
    rule = _AGHQRule(1, K)
    size(Zre) == (n, 1) || throw(ArgumentError(
        "Student SD regression currently requires exactly one scalar random-effect coefficient."))
    bcache = [zeros(1, G) for _ in 1:Threads.maxthreadid()]
    function nll(theta)
        beta_mu = @view theta[1:pmu]
        beta_sigma = @view theta[(pmu+1):(pmu+psigma)]
        beta_nu = @view theta[(pmu+psigma+1):(pmu+psigma+pnu)]
        alpha = @view theta[(pmu+psigma+pnu+1):(pmu+psigma+pnu+psd)]
        eta_mu = Xmu * beta_mu
        eta_sigma = Xsigma * beta_sigma
        eta_nu = Xnu * beta_nu
        sdgroup = exp.(Zg * alpha)
        cache = bcache[Threads.threadid()]
        ll = (i, eta) -> begin
            z = (y[i] - eta) * exp(-eta_sigma[i])
            _student_logpdf_std(z, eta_nu[i]) - eta_sigma[i]
        end
        total = zero(eltype(theta))
        for gi in 1:G
            Lg = reshape([sdgroup[gi]], 1, 1)
            value, bhat = _aghq_group_logint(ll, members[gi], eta_mu, Zre,
                                               Lg, rule, @view(cache[:, gi]))
            cache[1, gi] = isfinite(bhat[1]) ? bhat[1] : 0.0
            total += value
        end
        return -total
    end
    beta_mu0 = Xmu \ Float64.(y)
    theta0 = zeros(pmu + psigma + pnu + psd)
    theta0[1:pmu] .= beta_mu0
    logs0 = log(std(y - Xmu * beta_mu0) + eps())
    theta0[pmu+1] = logs0
    theta0[pmu+psigma+1] = log(10.0)
    theta0[(pmu+psigma+pnu+1):end] .= Zg \ fill(log(0.5), G)
    res = Optim.optimize(nll, theta0, Optim.LBFGS(),
                         Optim.Options(g_tol = g_tol); autodiff = :forward)
    # #937: as on `_fit_student_ranef` and `_fit_student_ordinary_laplace`, a fixed
    # `sd = 0.5` first start on large-scale heavy-tailed data can slide onto the flat
    # ν → ∞ Gaussian ridge. Retry once from ν = 4 and SD scaled to half the residual SD.
    i_nu = (pmu+psigma+1):(pmu+psigma+pnu)
    runoff = _student_nu_runoff(2 .+ exp.(Xnu * Optim.minimizer(res)[i_nu]))
    if runoff || !(drm_optim_converged(res) || _ctl_start_converged(nll, res))
        z_rms = max(sqrt(mean(abs2, Zre)), 1e-3)
        theta1 = copy(theta0)
        theta1[i_nu] .= _student_nu_second_start(Xnu)
        theta1[(pmu+psigma+pnu+1):end] .= Zg \ fill(logs0 - log(2.0) - log(z_rms), G)
        for c in bcache
            fill!(c, 0.0)
        end
        res2 = try
            Optim.optimize(nll, theta1, Optim.LBFGS(),
                           Optim.Options(g_tol = g_tol); autodiff = :forward)
        catch err
            err isa Union{ErrorException,AssertionError} || rethrow()
            nothing
        end
        cold_nll(theta) = (for c in bcache; fill!(c, 0.0); end; nll(theta))
        res = res2 === nothing ? res : _better_restart(cold_nll, res, res2)
        for c in bcache
            fill!(c, 0.0)
        end
    end
    theta_hat = Optim.minimizer(res)
    H = ForwardDiff.hessian(nll, theta_hat)
    V, hess_finite = _vcov_from_hessian_checked(H,
        _all_finite(y, Xmu, Xsigma, Xnu, Zg); context = "Student SD regression")
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = hess_finite && !_optim_capped(res) &&
        _unitfree_converged(H, ForwardDiff.gradient(nll, theta_hat))
    blocks = [:mu => 1:pmu, :sigma => (pmu+1):(pmu+psigma),
              :nu => (pmu+psigma+1):(pmu+psigma+pnu),
              :sd => (pmu+psigma+pnu+1):(pmu+psigma+pnu+psd)]
    names = [:mu => nmmu, :sigma => nmsigma, :nu => nmnu, :sd => nmsd]
    sdgroup = exp.(Zg * theta_hat[(pmu+psigma+pnu+1):end])
    means = Dict(:mu => Xmu * theta_hat[1:pmu])
    obs = Dict(:mu => Vector{Float64}(y))
    eta_nu_hat = Float64.(Xnu * theta_hat[(pmu+psigma+1):(pmu+psigma+pnu)])
    scales = Dict(:sigma => exp.(Xsigma * theta_hat[(pmu+1):(pmu+psigma)]),
                  :nu => _student_nu_response.(eta_nu_hat),
                  :eta_nu => eta_nu_hat,
                  :sd_group => sdgroup, :sd => sdgroup[gidx],
                  :sd_group_index => Float64.(gidx), :aghq_nodes => [Float64(K)])
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, theta_hat, V, -nll(theta_hat), n,
                        opt_converged,
                        means, obs, scales), nll), Optim.iterations(res))
end

# Student-t GLMM with a random intercept (1|g) on the mean μ (identity link).
# b_g ~ N(0,σ_b²) is integrated out per group by 32-node Gauss–Hermite quadrature
# (substitution b = √2 σ_b z, logsumexp over K nodes, normaliser −½ logπ); the
# scale σ and degrees of freedom ν stay fixed effects. Same scheme as the NB2/Gamma
# random-intercept GLMMs. θ = [βμ; βσ; βν; log σ_b]. O(n·K) per eval, differentiable.
function _fit_student_ranef(fam::Student, y, Xμ, Xσ, Xν, gidx, G, nmμ, nmσ, nmν, grp, g_tol; K::Int = _RANEF1D_AGHQ_K, offset = nothing)
    n = length(y); pμ, pσ, pν = size(Xμ, 2), size(Xσ, 2), size(Xν, 2)
    members = [Int[] for _ in 1:G]
    for i in 1:n
        push!(members[gidx[i]], i)
    end
    rule = _AGHQRule(1, K); Zre = ones(n, 1); bcache = zeros(1, G)   # #719: per-group AGHQ
    function nll(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]; βν = θ[pμ+pσ+1:pμ+pσ+pν]; σb = exp(θ[pμ+pσ+pν+1])
        η0 = _eta_with_offset(Xμ, βμ, offset); ησ = Xσ * βσ; ην = Xν * βν     # μ identity → no exp clamp on the mean
        ll = (i, η) -> (zt = (y[i] - η) * exp(-ησ[i]); _student_logpdf_std(zt, ην[i]) - ησ[i])
        L = reshape([σb], 1, 1)
        return -_aghq_marginal_loglik(ll, members, η0, Zre, L, rule, bcache)
    end
    yc = offset === nothing ? y : y .- offset         # #938: start on the offset-free response
    βμ0 = Xμ \ yc
    θ0 = zeros(pμ + pσ + pν + 1)
    θ0[1:pμ] .= βμ0
    logs0 = log(std(yc - Xμ * βμ0) + eps()); θ0[pμ+1] = logs0   # σ init
    θ0[pμ+pσ+1] = log(10.0)                           # ν init (mildly heavy-tailed)
    θ0[pμ+pσ+pν+1] = log(0.5)                         # σ_b init
    iν = (pμ+pσ+1):(pμ+pσ+pν)
    θ1 = copy(θ0); θ1[iν] = _student_nu_second_start(Xν)   # #937: second start at ν = 4 ...
    θ1[pμ+pσ+pν+1] = logs0 - log(2.0)                 # ... and σ_b = half the residual SD (crossed route)
    # control: maxit / start / multi_start (#1219). With `multi_start` alone the first start is the
    # default fit, second start included; a requested `start` or `maxit` skips that second start.
    second = r -> _student_second_start(nll, r, θ1, Xν, iν, g_tol, bcache)
    s = _active_control_scope()
    asked = s !== nothing && _ctl_starts_requested(s.control)
    res = _ctl_optimize_nll(nll, θ0; g_tol = g_tol, cache = bcache,
        first_run = (x0, opts, method) -> begin
            r = Optim.optimize(nll, x0, method, opts; autodiff = :forward)
            s.control.start === nothing && s.control.maxit === nothing ? second(r) : r
        end)
    asked || (res = second(res))
    θ̂ = Optim.minimizer(res)
    # #961: a non-finite Hessian on finite data is a degenerate fit, not a crash.
    H = ForwardDiff.hessian(nll, θ̂)
    V, hess_finite = _vcov_from_hessian_checked(H,
                                                _all_finite(y, Xμ, Xσ, Xν); context = "Student")
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = hess_finite && !_optim_capped(res) &&
        _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ), :nu => (pμ+pσ+1):(pμ+pσ+pν), :resd => (pμ+pσ+pν+1):(pμ+pσ+pν+1)]
    names = [:mu => nmμ, :sigma => nmσ, :nu => nmν, :resd => [String(grp)]]
    means = Dict(:mu => _eta_with_offset(Xμ, θ̂[1:pμ], offset)); obs = Dict(:mu => Vector{Float64}(y))   # population μ (b=0)
    ην_hat = Float64.(Xν * θ̂[(pμ+pσ+1):(pμ+pσ+pν)])
    scales = Dict(:sigma => exp.(Xσ * θ̂[(pμ+1):(pμ+pσ)]),
                  :nu => _student_nu_response.(ην_hat),
                  :eta_nu => ην_hat)
    _record_cond_fit_aghq!(scales, nll, θ̂, bcache, gidx, Zre)   # fitted-row modes for `fitted(fit)`
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, opt_converged, means, obs, scales), nll),
        Optim.iterations(res))
end

# Student-t GLMM with a correlated random intercept+slope (1 + x | g) on the mean μ.
# Per group (b0,b1) ~ N(0, Σ); because groups are disjoint the 2-D integral factorises,
# and each group is integrated by per-group ADAPTIVE Gauss–Hermite quadrature
# (`_aghq_marginal_loglik`, #834: nodes b̂_g + √2 C z at each group's mode),
# `nq` nodes per axis. Σ is the log-Cholesky parameterisation L = [exp(a) 0; cc exp(b)]
# (the `vc` convention), so vc(fit) reconstructs Σ = L Lᵀ. The scale σ and df ν stay
# fixed effects. θ = [βμ; βσ; βν; a, b, cc].
function _fit_student_corr_ranef(fam::Student, y, Xμ, Xσ, Xν, xs, gidx, G, nmμ, nmσ, nmν, grp, g_tol; nq::Int = _CORR_RANEF_AGHQ_K)
    n = length(y); pμ, pσ, pν = size(Xμ, 2), size(Xσ, 2), size(Xν, 2)
    members = [Int[] for _ in 1:G]
    for i in 1:n
        push!(members[gidx[i]], i)
    end
    rule = _AGHQRule(2, nq); Zre = hcat(ones(n), Float64.(xs)); bcache = zeros(2, G)   # #834: per-group AGHQ
    function nll_with_cache(θ, cache; count_resets::Bool=true)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]; βν = θ[pμ+pσ+1:pμ+pσ+pν]
        L = _corr_ranef_L(θ[pμ+pσ+pν+1], θ[pμ+pσ+pν+2], θ[pμ+pσ+pν+3])
        η0 = Xμ * βμ; ησ = Xσ * βσ; ην = Xν * βν
        ll = (i, η) -> (zt = (y[i] - η) * exp(-ησ[i]); _student_logpdf_std(zt, ην[i]) - ησ[i])
        return -_aghq_marginal_loglik(ll, members, η0, Zre, L, rule, cache; count_resets=count_resets)
    end
    nll(θ) = nll_with_cache(θ, bcache)
    diagnostic_nll(θ, cache) = nll_with_cache(θ, cache; count_resets=false)
    βμ0 = Xμ \ y
    θ0 = zeros(pμ + pσ + pν + 3)
    θ0[1:pμ] .= βμ0
    logs0 = log(std(y - Xμ * βμ0) + eps()); θ0[pμ+1] = logs0   # σ init
    θ0[pμ+pσ+1] = log(10.0)                           # ν init
    θ0[pμ+pσ+pν+1] = log(0.4); θ0[pμ+pσ+pν+2] = log(0.4); θ0[pμ+pσ+pν+3] = 0.0   # log-Cholesky init
    res = _optimize_corr_ranef(nll, θ0, g_tol, bcache)
    iν = (pμ+pσ+1):(pμ+pσ+pν)
    θ1 = copy(θ0); θ1[iν] = _student_nu_second_start(Xν)   # #937: second start at ν = 4 ...
    θ1[pμ+pσ+pν+1] = θ1[pμ+pσ+pν+2] = logs0 - log(2.0)     # ... and L11, L22 at half the residual SD
    res = _student_second_start(nll, res, θ1, Xν, iν, g_tol, bcache)
    θ̂ = Optim.minimizer(res)
    # #961: a non-finite Hessian on finite data is a degenerate fit, not a crash.
    H = ForwardDiff.hessian(nll, θ̂)
    V, hess_finite = _vcov_from_hessian_checked(H,
                                                _all_finite(y, Xμ, Xσ, Xν); context = "Student")
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = hess_finite && !_optim_capped(res) &&
        _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ), :nu => (pμ+pσ+1):(pμ+pσ+pν), :recov => (pμ+pσ+pν+1):(pμ+pσ+pν+3)]
    names = [:mu => nmμ, :sigma => nmσ, :nu => nmν, :recov => ["$(grp):L11", "$(grp):L22", "$(grp):L21"]]
    means = Dict(:mu => Xμ * θ̂[1:pμ]); obs = Dict(:mu => Vector{Float64}(y))
    ην_hat = Float64.(Xν * θ̂[(pμ+pσ+1):(pμ+pσ+pν)])
    scales = Dict(:sigma => exp.(Xσ * θ̂[(pμ+1):(pμ+pσ)]),
                  :nu => _student_nu_response.(ην_hat),
                  :eta_nu => ην_hat)
    _record_cond_fit_aghq!(scales, nll, θ̂, bcache, gidx, Zre)   # fitted-row modes for `fitted(fit)`
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, opt_converged, means, obs, scales),
                 _AGHQDiagnosticObjective(nll, diagnostic_nll, bcache)),
        Optim.iterations(res))
end

function _fit_student(fam::Student, y, Xμ, Xσ, Xν, nmμ, nmσ, nmν, g_tol; offset = nothing)
    n = length(y)
    pμ, pσ, pν = size(Xμ, 2), size(Xσ, 2), size(Xν, 2)
    w = _ctl_weights(n)                  # prior weights: row log-lik multipliers (#931)
    function nll(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]; βν = θ[pμ+pσ+1:pμ+pσ+pν]
        ημ = _eta_with_offset(Xμ, βμ, offset); ησ = Xσ * βσ; ην = Xν * βν
        s = zero(eltype(θ))
        @inbounds for i in 1:n
            z = (y[i] - ημ[i]) * exp(-ησ[i])
            s -= w[i] * (_student_logpdf_std(z, ην[i]) - ησ[i])       # − log σ Jacobian
        end
        return s
    end
    yo = _add_offset(y, offset === nothing ? nothing : -offset)   # #938: start from y - offset
    βμ0 = Xμ \ yo
    θ0 = zeros(pμ + pσ + pν)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(std(yo - Xμ * βμ0) + eps())       # σ init
    θ0[pμ+pσ+1] = log(10.0)                          # ν init (mildly heavy-tailed)
    res = _ctl_optimize((x0, opts, method) -> Optim.optimize(nll, x0, method, opts; autodiff = :forward),
                       θ0; g_tol = g_tol, objective = nll)   # control: maxit / start / multi_start (#948 #994)
    θ̂ = Optim.minimizer(res)
    # #961: a non-finite Hessian on finite data is a degenerate fit, not a crash.
    # The Hessian is always formed: the unit-free converged flag needs it even when
    # control says `se = false` and the stored covariance is left as NaN (#1050).
    H = ForwardDiff.hessian(nll, θ̂)
    Vh, hess_finite = _vcov_from_hessian_checked(H, _all_finite(y, Xμ, Xσ, Xν); context = "Student")
    V = _ctl_se(θ̂) do
        Vh
    end
    # Not the iteration cap, and the Newton step in SE units (#1050). Neither
    # `g_converged` (absolute 1e-8) nor the x/f/g OR is part of this flag (#983).
    converged = hess_finite && !Optim.iteration_limit_reached(res) &&
        _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ), :nu => (pμ+pσ+1):(pμ+pσ+pν)]
    names = [:mu => nmμ, :sigma => nmσ, :nu => nmν]
    means = Dict(:mu => _eta_with_offset(Xμ, θ̂[1:pμ], offset)); obs = Dict(:mu => Vector{Float64}(y))
    ην_hat = Float64.(Xν * θ̂[(pμ+pσ+1):(pμ+pσ+pν)])
    scales = Dict(:sigma => exp.(Xσ * θ̂[(pμ+1):(pμ+pσ)]),
                  :nu => _student_nu_response.(ην_hat),
                  :eta_nu => ην_hat)
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, converged && !_scale_runoff(scales), means, obs, scales), nll),
        Optim.iterations(res))
end

# Strip (possibly nested) ForwardDiff duals to Float64.
_student_fval(x::ForwardDiff.Dual) = _student_fval(ForwardDiff.value(x))
_student_fval(x::Real) = Float64(x)

# Inner-Newton stopping floors shared by the Student Laplace inner solves (also used by
# student_structured.jl and indep_slopes_laplace.jl).
# Newton decrement below what the objective `J0` can resolve: the line search would be decided by
# rounding, so take the step and stop.
_newton_decrement_floor(grad, step, J0) = 0.5 * dot(grad, step) <= 1e-13 * (1 + abs(J0))
# Past 25 iterations a step still at 1e-6 relative is the objective's noise floor, not divergence.
_newton_stall_floor(it, step, b) = it > 25 && norm(step) <= 1e-6 * (1 + norm(b))
# The decrement floor for a Hessian that may be nearly singular (the Student observed weights can
# be negative). A tiny gradient along a near-zero eigenvalue gives a decrement under the floor
# together with a long step, where the quadratic model behind the floor does not hold: taking that
# step unchecked can raise the objective. So the unchecked step is taken only when it is also
# short, on the scale of `_newton_stall_floor`; a long one is left to the line search.
_newton_decrement_floor(grad, step, J0, b) =
    _newton_decrement_floor(grad, step, J0) && norm(step) <= 1e-6 * (1 + norm(b))

# Student-t GLMM with two crossed (or nested) random intercepts on the mean,
# `(1 | g) + (1 | h)` (#725; drmTMB `student()` fits these by TMB's Laplace).
# b = [b_g; b_h] ~ N(0, diag(σ_g² I, σ_h² I)); the marginal likelihood is the
# Laplace approximation
#   nll(θ) = Σᵢ −log f(yᵢ | b̂) + ½ b̂ᵀΛb̂ + G log σ_g + H log σ_h + ½ logdet 𝐇(b̂),
# 𝐇 = ZᵀWZ + Λ, W = the observed (not expected) second derivative of −log f in μ.
# σ and ν may carry their own fixed-effect formulas. The Student data term is
# not log-concave, so the inner Newton falls back to the always-positive expected
# information (ν+1)/((ν+3)σ²) for its direction when 𝐇 is indefinite, with a
# line search; the Laplace term uses the observed 𝐇 and the evaluation fails
# closed (nll = 1e18) if 𝐇 is not positive definite at the mode. Derivatives are
# exact ForwardDiff: the Float64 mode b̂ is lifted to the dual numbers by two
# Newton steps at θ, which carry db̂/dθ (implicit-function theorem) accurately
# to second order, so the Hessian for vcov is exact as well.
# 𝐇 is dense (G+H)²: fine for hundreds of levels, slow for many thousands.
# θ = [βμ; βσ; βν; log σ_g; log σ_h].
# `sd_designs = nothing` is the constant-SD crossed route (one log SD per factor, block `:resd`).
# With `sd_designs = (Zg, Zh, nmsds, blocks)` each factor's log SD is a regression on its
# group-level design (`sd(g) ~ …`, `sd(h) ~ …`), so the prior precision and the log-determinant
# term are per level; the constant route is the special case Zg = 1, Zh = 1.
function _fit_student_crossed_laplace(fam::Student, y, Xμ, Xσ, Xν, comps, nmμ, nmσ, nmν, g_tol;
                                      se::Bool = true, sd_designs = nothing)
    n = length(y); pμ, pσ, pν = size(Xμ, 2), size(Xσ, 2), size(Xν, 2)
    (gidx, G, lg), (hidx, Hh, lh) = comps
    Zg = sd_designs === nothing ? ones(G, 1) : Matrix{Float64}(sd_designs[1])
    Zh = sd_designs === nothing ? ones(Hh, 1) : Matrix{Float64}(sd_designs[2])
    pg, ph = size(Zg, 2), size(Zh, 2)
    q = G + Hh
    yv = Float64.(y)
    # −log f and its μ-derivatives for observation i at mean μ. With t = (y−μ)/σ
    # and r = 1/ν (overflow-free, as in `_student_logpdf_std`):
    #   d/dμ = −(1+r) t / (σ(1 + r t²)),   d²/dμ² = (1+r)(1 − r t²) / (σ²(1 + r t²)²).
    function obs_terms(i, μ, lσ, ην)
        σ = exp(lσ); t = (yv[i] - μ) / σ
        r = ην > 0 ? exp(-ην) / (1 + 2 * exp(-ην)) : 1 / (2 + exp(ην))
        d = 1 + r * t^2
        val = lσ - _student_logpdf_std(t, ην)
        g1 = -(1 + r) * t / (σ * d)
        w = (1 + r) * (1 - r * t^2) / (σ^2 * d^2)
        wE = (1 + r) / ((1 + 3r) * σ^2)
        return val, g1, w, wE
    end
    function joint_terms(b, η0, ησ, ην, invg, invh; expected::Bool = false)
        T = promote_type(eltype(b), eltype(η0), eltype(ησ), eltype(ην), eltype(invg))
        H = zeros(T, q, q); grad = zeros(T, q); data = zero(T)
        @inbounds for i in 1:n
            a = gidx[i]; c = G + hidx[i]
            v, g1, w, wE = obs_terms(i, η0[i] + b[a] + b[c], ησ[i], ην[i])
            expected && (w = wE)
            data += v; grad[a] += g1; grad[c] += g1
            H[a, a] += w; H[c, c] += w; H[a, c] += w; H[c, a] += w
        end
        @inbounds for j in 1:G
            grad[j] += invg[j] * b[j]; H[j, j] += invg[j]
        end
        @inbounds for j in (G+1):q
            grad[j] += invh[j-G] * b[j]; H[j, j] += invh[j-G]
        end
        joint = data + 0.5 * sum(invg .* abs2.(@view b[1:G])) + 0.5 * sum(invh .* abs2.(@view b[G+1:q]))
        return joint, grad, H
    end
    function inner_mode(η0, ησ, ην, invg, invh, b0; maxiter::Int = 100, tol::Real = 1e-10)
        b = copy(b0)
        for it in 1:maxiter
            J0, grad, H = joint_terms(b, η0, ησ, ην, invg, invh)
            ch = cholesky(Symmetric(H); check = false)
            if !issuccess(ch)                     # indefinite: expected-information direction
                ch = cholesky(Symmetric(last(joint_terms(b, η0, ησ, ην, invg, invh; expected = true)));
                              check = false)
                issuccess(ch) || return b, false  # fail closed: even the expected info is not PD here
            end
            step = ch \ grad
            norm(step) <= tol * (1 + norm(b)) && return b, true
            # Float-floor stall (scorecard row re_student_crossed): with heavy-tailed observed
            # weights the Newton step bottoms out near 1e-9 and never crosses the strict `tol`
            # above, so `ok = false` would poison the outer nll with 1e18 at the very start. Use
            # the same two inner-Newton floors as student_structured.jl / indep_slopes_laplace.jl,
            # the decrement floor only for a short step (near-singular H: see its definition).
            _newton_decrement_floor(grad, step, J0, b) && return b .- step, true
            _newton_stall_floor(it, step, b) && return b, true
            α = 1.0; accepted = false
            while α >= 1e-8
                trial = b .- α .* step
                if first(joint_terms(trial, η0, ησ, ην, invg, invh)) <= J0
                    b = trial; accepted = true; break
                end
                α /= 2
            end
            # A near-zero crossed variance makes invg/invh (and so H's diagonal) large,
            # which raises the floating-point floor the Newton gradient can reach before
            # line-search steps underflow -- confirmed on #827's sdh0 data: the gradient
            # plateaus at ~4e-6 (well converged in relative terms) but never crosses the
            # old 1e-8*(1+n) floor, so the line-search failure reads as non-convergence
            # and poisons the outer nll with a spurious 1e18. Loosened by 100x (still a
            # tight absolute tolerance relative to a Hessian diagonal of order invh).
            accepted || return b, norm(grad, Inf) <= 1e-6 * (1 + n)
        end
        return b, false
    end
    last_b = zeros(q)
    function nll(θ)
        T = eltype(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]; βν = θ[pμ+pσ+1:pμ+pσ+pν]
        k0 = pμ + pσ + pν
        lsg = Zg * θ[k0+1:k0+pg]; lsh = Zh * θ[k0+pg+1:k0+pg+ph]
        # Wide guard, not a tight wall (#827 review): a crossed variance genuinely at
        # its zero boundary reports as log σ ≈ −12 to −13 (drmTMB's sdh0 case puts it
        # at −12.57), so a wall at 12 rejects a legitimate MLE outright. invg/invh stay
        # finite (no Float64 overflow) out to |log σ| ≈ 350, so 30 is generous headroom
        # while still catching a runaway line-search probe before invg/invh overflow.
        (any(x -> abs(_student_fval(x)) > 30, lsg) || any(x -> abs(_student_fval(x)) > 30, lsh)) && return T(1e18)
        η0 = Xμ * βμ; ησ = Xσ * βσ; ην = Xν * βν
        invg = exp.(-2 .* lsg); invh = exp.(-2 .* lsh)
        (all(x -> isfinite(_student_fval(x)), invg) && all(x -> isfinite(_student_fval(x)), invh)) ||
            return T(1e18)
        f0 = (_student_fval.(η0), _student_fval.(ησ), _student_fval.(ην),
              _student_fval.(invg), _student_fval.(invh))
        b̂, ok = inner_mode(f0..., last_b)
        ok || ((b̂, ok) = inner_mode(f0..., zeros(q)))
        ok || return T(1e18)
        T === Float64 && (last_b .= b̂)
        b = b̂
        for _ in 1:2                              # lift b̂ to b̂(θ) in dual arithmetic
            _, grad, H = joint_terms(b, η0, ησ, ην, invg, invh)
            ch = cholesky(Symmetric(H); check = false)
            issuccess(ch) || return T(1e18)
            b = b .- (ch \ grad)
        end
        J, _, H = joint_terms(b, η0, ησ, ην, invg, invh)
        ch = cholesky(Symmetric(H); check = false)
        issuccess(ch) || return T(1e18)
        return J + sum(lsg) + sum(lsh) + 0.5 * logdet(ch)
    end
    βμ0 = Xμ \ yv
    k = pμ + pσ + pν
    θ0 = zeros(k + pg + ph)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(std(yv - Xμ * βμ0) + eps()) - log(2.0)   # σ init (REs take a share)
    θ0[pμ+pσ+1] = log(10.0)                                  # ν init (mildly heavy-tailed)
    θ0[k+1:k+pg] .= Zg \ fill(θ0[pμ+1], G)                   # σ_g, σ_h init
    θ0[k+pg+1:k+pg+ph] .= Zh \ fill(θ0[pμ+1], Hh)
    opts = Optim.Options(g_tol = g_tol, iterations = 1000)
    # Repeated restart from θ̂ on non-convergence (#827 review; mirrors #837): a non-converged
    # LBFGS run can stop early after its line search crosses the fail-closed 1e18 region even
    # on ordinary, well-conditioned data (confirmed: restarting from θ̂ walks the reviewer's
    # "gauss" data to drmTMB's optimum). Each restart's own line search can fail again a few
    # steps later (still short of the outer g_tol), so this restarts a bounded number of times
    # rather than once, keeping whichever minimizer is best each time. `Optim.minimum` is NOT
    # trustworthy for that comparison: on a "line search failed" result it reports the value of
    # the LAST (rejected) trial point, not of `Optim.minimizer` (confirmed: the restart's own
    # minimizer was a genuine improvement, nll 296.22 vs 296.37, while its reported `minimum`
    # read 1e18) -- so `nll` is re-evaluated at each minimizer directly instead.
    function run_from(start)
        r = Optim.optimize(nll, start, Optim.LBFGS(), opts; autodiff = :forward)
        for _ in 1:8
            Optim.converged(r) && break
            r2 = try
                Optim.optimize(nll, Optim.minimizer(r), Optim.LBFGS(), opts; autodiff = :forward)
            catch err
                err isa Union{ErrorException,AssertionError} || rethrow()
                break
            end
            improved = nll(Optim.minimizer(r2)) < nll(Optim.minimizer(r))
            improved || break
            r = r2
        end
        return r
    end
    res = run_from(θ0)
    # #937: one second start (ν = 4, cold mode cache) when ν ran off to the Gaussian limit
    # or the first run did not converge; keep whichever minimiser has the lower cold nll.
    iν = (pμ+pσ+1):k
    if _student_nu_runoff(2 .+ exp.(Xν * Optim.minimizer(res)[iν])) || !Optim.converged(res)
        θ1 = copy(θ0)
        θ1[iν] .= _student_nu_second_start(Xν)
        fill!(last_b, 0.0)
        res2 = try
            run_from(θ1)
        catch err
            err isa Union{ErrorException,AssertionError} || rethrow()
            nothing
        end
        cold_nll(θ) = (fill!(last_b, 0.0); nll(θ))
        res2 === nothing || (res = _better_restart(cold_nll, res, res2))
        fill!(last_b, 0.0)
    end
    θ̂ = Optim.minimizer(res)
    nllhat = nll(θ̂)
    gfinal = ForwardDiff.gradient(nll, θ̂)
    converged = nllhat < 1e17 && all(isfinite, gfinal) &&
                (Optim.converged(res) || _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol))
    V = se ? _vcov_from_hessian(ForwardDiff.hessian(nll, θ̂);
                                context = "sparse-Laplace Student (crossed intercepts)") :
             fill(NaN, length(θ̂), length(θ̂))
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ), :nu => (pμ+pσ+1):k, :resd => (k+1):(k+2)]
    names = [:mu => nmμ, :sigma => nmσ, :nu => nmν, :resd => [lg, lh]]
    if sd_designs !== nothing
        blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ), :nu => (pμ+pσ+1):k,
                  sd_designs[4][1] => (k+1):(k+pg), sd_designs[4][2] => (k+pg+1):(k+pg+ph)]
        names = [:mu => nmμ, :sigma => nmσ, :nu => nmν,
                 sd_designs[4][1] => sd_designs[3][1], sd_designs[4][2] => sd_designs[3][2]]
    end
    means = Dict(:mu => Xμ * θ̂[1:pμ]); obs = Dict(:mu => yv)      # population μ (b = 0)
    ην_hat = Float64.(Xν * θ̂[(pμ+pσ+1):k])
    scales = Dict(:sigma => exp.(Xσ * θ̂[(pμ+1):(pμ+pσ)]),
                  :nu => _student_nu_response.(ην_hat),
                  :eta_nu => ην_hat)
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -nllhat, n, converged, means, obs, scales), nll),
        Optim.iterations(res))
end
