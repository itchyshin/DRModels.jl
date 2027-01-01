# control.jl — `DRMControl`, the one `control =` keyword of `drm()`, and prior
# `weights =` on the fixed-effect routes (owner decisions 8 and 9, 11 Oct 2026;
# #942 #948 #994 #971 #931).
#
# How it reaches every family route without a keyword on every fitter:
#
#   * `@drm_entry` wraps each public `drm(::Formula, ::Family; ...)` method. It
#     adds the `control` and `weights` keywords and runs the method body inside
#     a task-local *control scope*.
#   * A fitter that honours a field reads the scope through one helper and marks
#     the field as consumed: `_ctl_optimize` (maxit / start / multi_start),
#     `_ctl_se` (se) and `_ctl_weights` (weights).
#   * When the route returns, `_ctl_finish` checks that every field the user set
#     was consumed. A field that no fitter consumed is a named refusal
#     (`ArgumentError`), never a silent no-op. The one exception is `se = false`:
#     a route with no skip path still computes its Hessian, and the wrapper then
#     drops the standard errors and records `se = :discarded` in the report.
#
# The names follow drmTMB's `drm_control()` (`maxit`, `start`, `multi_start`,
# `se`). No drmTMB source is used; only the documented argument names.

using Random: Xoshiro, randn

# #1470: shared restart-picker rule. Starts have a rank: 2 converged with a positive-definite
# Hessian, 1 converged without one (a flat or singular point), 0 not converged. A finite
# candidate replaces the incumbent when its rank is higher (whatever the objectives), or when
# the ranks are equal and its objective is lower. If no start has a positive-definite Hessian,
# or none converged, the lowest objective among the best rank is kept as before; the route's
# own convergence_status/warning machinery then reports it (nothing is masked here).
_restart_prefer(cand_rank::Integer, cand_obj::Real, best_rank::Integer, best_obj::Real) =
    cand_rank > best_rank || (cand_rank == best_rank && cand_obj < best_obj)

_restart_rank(converged::Bool, hessian_pd::Bool) = converged ? 1 + hessian_pd : 0

# Is the Hessian at a start's optimum positive definite, in any units of the coordinates? A
# log SD that ran off to zero leaves a curvature of about 1e-8 or less, which unit diagonal
# would hide, so a coordinate that is flat next to the others (the rule of
# `_vcov_from_hessian`) fails too, but only when its standard error would also count as
# inflated: a covariate in large units does not make the other coordinates flat. A covariate in
# very small units does read as flat, in every start alike, and then the objective decides.
function _restart_hessian_pd(H::AbstractMatrix)
    all(isfinite, H) || return false
    Hs = Matrix(Symmetric(_sym_mid.(H, H')))
    d = diag(Hs)
    (!isempty(d) && all(>(0), d)) || return false
    flat = min(_VCOV_RTOL * maximum(d), 1 / _TWIN_INFLATED_SE_FLOOR^2)
    return all(>(flat), d) && _inverse_if_unit_diagonal_regular(Hs) !== nothing
end

# Distinguish an omitted band (legacy Julia likelihood) from explicitly
# requesting the R defaults or disabling the limit with nothing.
struct _UnsetSigmaLimit end

"""
    DRMControl(; maxit = nothing, start = nothing, multi_start = 1, se = true,
                 seed = 1, jitter = 0.5, optimizer = :default,
                 logsigma_clamp = (-12, 12), logsigma_clamp_margin = 3)

Optimiser and inference settings for [`drm`](@ref), passed as one keyword:
`drm(f, family; data, control = DRMControl(...))`. The field names follow
drmTMB's `drm_control()`.

| Field | Meaning |
|:--|:--|
| `logsigma_clamp` | Increasing pair of finite bounds for Gaussian log σ. Use `nothing` to disable the soft limit. |
| `logsigma_clamp_margin` | Positive distance from each bound to its asymptote. Values inside the band are unchanged. |
| `maxit` | Iteration cap of the outer optimiser (`nothing` = the route's default cap). |
| `start` | Starting values: a vector on the internal parameter scale, in `coef(fit)` order of a default fit. `fit.coefnames` groups its labels by parameter block. `nothing` = the route's own start. |
| `multi_start` | Positive whole number of starts (e.g. `2` or `2.0`). `1` = a single start. With `k > 1`, the first start is `start` (or the route's own start), and starts `2:k` add reproducible perturbations to it. The converged fit with a positive-definite Hessian and the lowest objective is kept. If there is none, the converged fit with the lowest objective is kept, and if no start converged, the fit with the lowest objective. A start at a flat or singular point can therefore be passed over although its log-likelihood is higher; `control_info(fit).start_logliks` shows every start. |
| `se` | `false` skips the standard errors. `vcov(fit)` is then all `NaN`. |
| `seed` | Seed of the perturbations for `multi_start` (a DRModels.jl extension). |
| `jitter` | Perturbation size for `multi_start`. Start `j > 1` is `x0 .+ jitter .* max.(abs.(x0), 1) .* z`, where `z` is standard normal (a DRModels.jl extension). The perturbation is **coefficient-relative**: a coordinate at 20 is moved by SD `jitter * 20`, while drmTMB's default restart perturbation is absolute (SD 0.5 on every coordinate). This is deliberate (it keeps the restarts unit-free); the two packages therefore search different regions for the same `multi_start` count. To compare packages without depending on random draws, give both identical explicit restart vectors (see below). |
| `optimizer` | `:default` preserves the route's current method and restart policy. `:lbfgs` or `:bfgs` runs that Optim.jl method directly on qualified routes. |

# Restart jitter and cross-package comparisons

The default `multi_start` restarts jitter each coordinate by
`jitter * max(|x0_j|, 1)` (W16D-03-F4): relative to the
coefficient, not an absolute 0.5 as in drmTMB's default restart law. A
multi-start comparison against drmTMB must not rely on the two random streams.
Pass the same explicit restart vectors to both packages instead: fit once per
vector with `DRMControl(start = v)` (`multi_start = 1`) and keep the lowest
objective. `control_info(fit).optimizer_runs` records the exact vector of every
start, so the vectors of a `multi_start` fit can be replayed as explicit starts.

# Which routes honour which field

* `se = false` works on **every** route. Fixed-effect fits of every univariate
  family skip the Hessian. Routes that already had an `se` keyword skip it too.
  On any other route, the Hessian is still computed and then discarded.
  [`control_info`](@ref)`(fit).se` tells you which case applied (`:skipped` or
  `:discarded`).
* `maxit`, `start` and `multi_start` are honoured on the **fixed-effect** routes
  of every univariate family. This includes the main Gaussian location-scale
  route. They are also honoured on a model with **one ordinary random intercept
  `(1 | g)` on the mean** and no other random term, for `Gaussian` (ML or REML),
  `Poisson` (ML), `NegBinomial2`, `Gamma`, `Beta`, `LogNormal`, `Student` and
  `Binomial`, on the default fitting route (#1219). There
  the first start of `multi_start` is the default fit itself (under REML, the fit
  with `algorithm = :lbfgs`, since these options belong to that search), and the
  other starts are compared with it. A Gaussian ML fit of a response whose SD is
  outside 0.01 to 100 runs on the rescaled response there, as the default fit
  does; `start` stays on the scale of the data. Any other model with random, structured
  (`phylo`, `relmat`, `spatial`, …) or `meta_V` terms, a bivariate model, and a
  random-intercept model with `priors` or sent to another route by `marginal`,
  `nAGQ`, `algorithm` and the like, refuses these fields with an `ArgumentError` before
  fitting (drmTMB's `drm_control(multi_start =)` accepts them on every mixed
  model; #1219 tracks the rest). A route that does not honour a field it was
  given never ignores it silently: it throws an `ArgumentError` that names the
  field and cites #1219 when the refusal is for a random-effect route.
* `optimizer = :lbfgs` and `optimizer = :bfgs` work on the fixed-effect ML
  routes above and Gaussian ML with one mean random intercept `(1 | g)`.
  That random-intercept route keeps its own conditional two-start restart.
  Other latent, structured, bivariate and REML routes refuse an explicit
  optimizer, alone or together with `maxit`, `start` or `multi_start`. Gaussian
  selection also requires `algorithm = :auto` and no alternate integration,
  imputation or profiling options.
  This control selects the primary fit only. Fit-based `profile_result`,
  `confint(...; method = :profile)` and `bootstrap_*` refuse an explicitly
  selected fit until their refits can forward the method. Wald intervals remain
  available when standard errors were computed.

Omit both log-scale keywords to keep the existing Julia likelihood. Supplying
either selects drmTMB's soft limit, with `(-12, 12)` and margin `3` for omitted
values. Custom limits apply to univariate Gaussian ML with fixed effects, one
ordinary mean intercept, or independent mean and log-scale intercepts on the same
group. For example, `DRMControl(logsigma_clamp = (-2, 2), logsigma_clamp_margin = 0.8)`
leaves log σ unchanged from −2 to 2 and approaches ±2.8 in the tails. The limit
acts after the group effect is added. If the standardized fit exceeds the
band, the fit retries in the original units. Outside the response SD range
0.01 to 100, an unstandardized fit widens the band by adding log SD to the
lower or upper bound, respectively. Other routes reject custom limits.

The default `DRMControl()` changes nothing: a fit with it is identical to a fit
without `control`.

See [`control_info`](@ref) for the requested and actual method, attempted
stages, native stopping settings, the kept start and the `se` outcome.

# Example
```julia
f = bf(@formula(dist ~ 1 + speed), @formula(sigma ~ 1 + speed))
fit = drm(f, Gaussian(); data = cars, control = DRMControl(se = false))
all(isnan, vcov(fit))                                  # no standard errors

fit5 = drm(f, Gamma(); data = dat, control = DRMControl(multi_start = 5, maxit = 2000))
control_info(fit5).start_logliks                       # one log-likelihood per start
```
"""
struct DRMControl
    maxit::Union{Nothing,Int}
    start::Union{Nothing,Vector{Float64}}
    multi_start::Int
    se::Bool
    seed::Int
    jitter::Float64
    optimizer::Symbol
    logsigma_clamp::Union{Nothing,NTuple{2,Float64}}
    logsigma_clamp_margin::Float64
    logsigma_clamp_set::Bool
    function DRMControl(maxit, start, multi_start, se, seed, jitter, optimizer,
                        logsigma_clamp = _UnsetSigmaLimit(), logsigma_clamp_margin = _UnsetSigmaLimit())
        maxit === nothing || maxit >= 1 ||
            throw(ArgumentError("DRMControl: `maxit` must be a positive integer or `nothing`; got $maxit"))
        # Julia's Bool is an Integer, but drm_control distinguishes flags from counts.
        (multi_start isa Real && !(multi_start isa Bool) && isinteger(multi_start) &&
         1 <= multi_start <= typemax(Int)) ||
            throw(ArgumentError("DRMControl: `multi_start` must be a whole number of at least 1; got $multi_start"))
        se isa Bool || throw(ArgumentError("DRMControl: `se` must be true or false"))
        if start !== nothing
            (start isa AbstractVector{<:Real} && !(start isa AbstractVector{Bool})) ||
                throw(ArgumentError("DRMControl: `start` must be a real vector on the internal " *
                                    "parameter scale, in `coef(fit)` order; got $(typeof(start))"))
            # Check the stored values, since finite inputs can overflow Float64.
            start = Vector{Float64}(start)
            isempty(start) && throw(ArgumentError("DRMControl: `start` is empty"))
            all(isfinite, start) ||
                throw(ArgumentError("DRMControl: `start` must contain only finite values"))
        end
        (isfinite(jitter) && jitter > 0) ||
            throw(ArgumentError("DRMControl: `jitter` must be a positive finite number; got $jitter"))
        optimizer in (:default, :lbfgs, :bfgs) ||
            throw(ArgumentError("DRMControl: `optimizer` must be :default, :lbfgs or :bfgs; got $(repr(optimizer))"))
        requested = !(logsigma_clamp isa _UnsetSigmaLimit && logsigma_clamp_margin isa _UnsetSigmaLimit)
        logsigma_clamp isa _UnsetSigmaLimit && (logsigma_clamp = (-12.0, 12.0))
        logsigma_clamp_margin isa _UnsetSigmaLimit && (logsigma_clamp_margin = 3.0)
        finite_number(x) = x isa Real && !(x isa Bool) && isfinite(Float64(x))
        if logsigma_clamp !== nothing
            (logsigma_clamp isa Union{Tuple,AbstractVector} && length(logsigma_clamp) == 2 &&
             all(finite_number, logsigma_clamp) &&
             Float64(first(logsigma_clamp)) < Float64(last(logsigma_clamp))) ||
                throw(ArgumentError("DRMControl: `logsigma_clamp` must be nothing or two finite numbers with lo < hi"))
            logsigma_clamp = (Float64(first(logsigma_clamp)), Float64(last(logsigma_clamp)))
        end
        finite_number(logsigma_clamp_margin) && Float64(logsigma_clamp_margin) > 0 ||
            throw(ArgumentError("DRMControl: `logsigma_clamp_margin` must be a positive finite number"))
        new(maxit, start, multi_start, se, seed, jitter, optimizer, logsigma_clamp, logsigma_clamp_margin, requested)
    end
end

# Preserve the six-argument constructor supplied by the original control API.
DRMControl(maxit, start, multi_start, se, seed, jitter) =
    DRMControl(maxit, start, multi_start, se, seed, jitter, :default)

function DRMControl(; maxit = nothing, start = nothing, multi_start::Real = 1,
                    se::Bool = true, seed::Integer = 1, jitter::Real = 0.5,
                    optimizer::Symbol = :default, logsigma_clamp = _UnsetSigmaLimit(),
                    logsigma_clamp_margin = _UnsetSigmaLimit())
    maxit === nothing || maxit isa Integer ||
        throw(ArgumentError("DRMControl: `maxit` must be a positive integer or `nothing`; got $(repr(maxit))"))
    return DRMControl(maxit === nothing ? nothing : Int(maxit), start, multi_start, se,
                      Int(seed), Float64(jitter), optimizer, logsigma_clamp, logsigma_clamp_margin)
end

function Base.show(io::IO, c::DRMControl)
    print(io, "DRMControl(maxit = ", repr(c.maxit), ", start = ",
          c.start === nothing ? "nothing" : "[$(length(c.start)) values]",
          ", multi_start = ", c.multi_start, ", se = ", c.se,
          ", optimizer = ", repr(c.optimizer))
    c.logsigma_clamp_set && print(io, ", logsigma_clamp = ", repr(c.logsigma_clamp),
                                  ", logsigma_clamp_margin = ", c.logsigma_clamp_margin)
    print(io, ")")
end

_ctl_optim_requested(c::DRMControl) =
    c.maxit !== nothing || c.start !== nothing || c.multi_start > 1 || c.optimizer !== :default

# `maxit`, `start` or `multi_start` was set (an explicit `optimizer` alone is not one of these).
_ctl_starts_requested(c::DRMControl) =
    c.maxit !== nothing || c.start !== nothing || c.multi_start > 1

"""
    DRMControlReport

What `drm(...; control, weights)` did, returned by [`control_info`](@ref).

Fields:
- `control::DRMControl`: the settings used.
- `start_logliks::Vector{Float64}`: Optim.jl's reported log-likelihood from each
  start, in start order (`NaN` for a start that failed). Empty when the
  optimiser settings were not used.
- `kept_start::Int`: index of the start that was kept (`0` when not used).
- `starts_agree::Bool`: `true` when every successful start reached the kept
  log-likelihood to within `1e-6 * (1 + |loglik|)`.
- `se::Symbol`: `:computed`, `:skipped` (the Hessian was not computed) or
  `:discarded` (the route computed it, and the wrapper dropped it because
  `se = false`).
- `weights`: the prior weights, or `nothing`.
- `requested_optimizer` / `actual_optimizer`: the request and the method run
  on the selected stage (`:unrecorded` when this route does not expose its
  optimizer to this report).
- `optimizer_runs`: immutable per-attempt records in execution order with
  method, stage, start, native iterations/convergence/objective/gradient
  residual, stopping settings and finite/error status. The objective and
  gradient residual on fixed-effect routes are Optim.jl's reported values;
  Gaussian random-intercept entries recompute both at the returned minimizer.
  When the fit ran on the rescaled response (a Gaussian response with an SD
  outside 0.01 to 100), `start` and `objective` are given on the original
  scale, and `gradient_inf` is the value on the fitting scale.
- `selected_optimizer_stage`: the stage that supplied the returned fit.
- `native_controls`: a per-fit snapshot of `maxit`, `start`, `multi_start`,
  `seed`, `jitter` and `se`.
"""
struct DRMControlReport
    control::DRMControl
    start_logliks::Vector{Float64}
    kept_start::Int
    starts_agree::Bool
    se::Symbol
    weights::Union{Nothing,Vector{Float64}}
    requested_optimizer::Symbol
    actual_optimizer::Symbol
    optimizer_runs::Tuple
    selected_optimizer_stage::Symbol
    native_controls::NamedTuple
    discarded_curvature::Union{Nothing,NamedTuple}
end

_ctl_clamp_keywords(c::DRMControl) = c.logsigma_clamp_set ?
    (; logsigma_clamp = c.logsigma_clamp, logsigma_clamp_margin = c.logsigma_clamp_margin) : (;)

_ctl_control_snapshot(c::DRMControl) =
    DRMControl(; maxit = c.maxit, start = c.start === nothing ? nothing : copy(c.start),
               multi_start = c.multi_start, se = c.se, seed = c.seed,
               jitter = c.jitter, optimizer = c.optimizer, _ctl_clamp_keywords(c)...)

_ctl_native_controls(c::DRMControl) =
    (; maxit = c.maxit, start = c.start === nothing ? nothing : Tuple(c.start),
       multi_start = c.multi_start, seed = c.seed, jitter = c.jitter, se = c.se,
       _ctl_clamp_keywords(c)...)

# Preserve the solver-trace constructor used before discarded curvature was recorded.
function DRMControlReport(c::DRMControl, lls::Vector{Float64}, kept::Int,
                          agree::Bool, se::Symbol, weights::Union{Nothing,Vector{Float64}},
                          requested::Symbol, actual::Symbol, runs::Tuple,
                          stage::Symbol, native::NamedTuple)
    return DRMControlReport(c, lls, kept, agree, se, weights, requested, actual,
                            runs, stage, native, nothing)
end

# Retain the report constructor exported by the original six-field control API.
# It has no solver trace, so the actual method must remain unrecorded.
function DRMControlReport(c::DRMControl, lls::Vector{Float64}, kept::Int,
                          agree::Bool, se::Symbol, weights::Union{Nothing,Vector{Float64}})
    return DRMControlReport(_ctl_control_snapshot(c), copy(lls), kept, agree, se,
                            weights === nothing ? nothing : copy(weights),
                            c.optimizer, :unrecorded, (), :none, _ctl_native_controls(c))
end

# ---------------------------------------------------------------------------
# The task-local control scope
# ---------------------------------------------------------------------------

mutable struct _ControlScope
    control::DRMControl
    weights::Union{Nothing,Vector{Float64}}
    formula::Any                 # the formula object the scope was opened for
    used_optim::Bool
    used_se::Bool
    used_weights::Bool
    start_nll::Vector{Float64}
    kept::Int
    optimizer_runs::Vector{NamedTuple}
    selected_optimizer_stage::Symbol
    # `nothing`, or the response scale `(; s, n, ...)` while this scope's fit runs on
    # y / sd(y) (src/rescale_response.jl): a user `start` is then mapped to that scale.
    rescale::Union{Nothing,NamedTuple}
    # Rows of `data` when rows were dropped and `weights` had another length, so it was not cut
    # (`_drop_scope_weight_rows!`); 0 otherwise.
    weights_rows::Int
    used_clamp::Bool
end

_ControlScope(control, weights, formula, used_optim, used_se, used_weights, start_nll, kept,
              optimizer_runs, stage) =
    _ControlScope(control, weights, formula, used_optim, used_se, used_weights, start_nll, kept,
                  optimizer_runs, stage, nothing, 0, false)

const _CTL_KEY = :DRModels_drm_control_scope

_active_control_scope() = get(task_local_storage(), _CTL_KEY, nothing)

# Capture the effective limits once. The stored objective can be evaluated after
# the task-local scope has ended. Non-standardised fits widen only the far end.
function _gaussian_sigma_band(y)
    scope = _active_control_scope()
    (scope === nothing || !scope.control.logsigma_clamp_set) && return nothing
    scope.used_clamp = true
    c = scope.control
    c.logsigma_clamp === nothing && return nothing
    lo, hi = c.logsigma_clamp
    margin = c.logsigma_clamp_margin
    s = _y_rescale_spread(y)
    if s !== nothing
        s < _RESCALE_WINDOW[1] && (lo += log(s))
        s > _RESCALE_WINDOW[2] && (hi += log(s))
    end
    return (lo, hi, margin)
end

_guard_logsigma(η, ::Nothing) = η
_guard_logsigma(η, band) = _softclamp.(η, band...)

function _check_prior_weights(w)
    w === nothing && return nothing
    (w isa AbstractVector{<:Real} && !(w isa AbstractVector{Bool})) ||
        throw(ArgumentError("drm: `weights` must be a vector of non-negative real numbers, " *
                            "one per row of `data`; got $(typeof(w))"))
    wv = Vector{Float64}(w)
    isempty(wv) && throw(ArgumentError("drm: `weights` is empty"))
    all(x -> isfinite(x) && x >= 0, wv) ||
        throw(ArgumentError("drm: `weights` must be finite and non-negative"))
    any(>(0), wv) || throw(ArgumentError("drm: `weights` are all zero"))
    return wv
end

# Does any formula of `f` carry a random, structured, meta_V or sd() term? On
# such a model the optimiser fields and `weights` are refused before fitting.
function _ctl_has_latent_terms(f)
    f isa DrmFormula || return true          # bivariate / other bundles: not a fixed-effect route
    try
        isempty(_sd_parts(f)) || return true
        isempty(_sdphylo_parts(f)) || return true
        for (_, rhs) in f.forms
            _, re, mv, st = _split_ranef(rhs; allow_phylo_slope = true, allow_temporal = true)
            (isempty(re) && mv === nothing && st === nothing) || return true
        end
    catch err
        err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
        return false     # unparseable here: let the route decide, `_ctl_finish` still checks
    end
    return false
end

# The only latent route qualified for explicit solver choice is Gaussian ML
# with one mean random intercept. Its own two-start safeguard stays in charge.
function _ctl_simple_gaussian_re(f, fam)
    f isa DrmFormula && fam isa Gaussian || return false
    try
        isempty(_sd_parts(f)) && isempty(_sdphylo_parts(f)) || return false
        for (axis, rhs) in f.forms
            _, re, mv, st = _split_ranef(rhs; allow_phylo_slope = true, allow_temporal = true)
            (mv === nothing && st === nothing) || return false
            if axis === :mu
                length(re) == 1 && _re_kind(re[1][1])[1] === :intercept || return false
            else
                isempty(re) || return false
            end
        end
        return true
    catch err
        err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
        return false
    end
end

# Latent-term shapes whose fitter reads prior `weights` (#1219, drmTMB row log-likelihood
# multipliers): a Gaussian or Poisson mean with ONE ordinary random intercept `(1 | g)`, and a
# Gaussian mean with `meta_V(v)`; every other axis fixed-effect only. Anything else keeps the
# refusal below. Each admitted fitter calls `_ctl_weights`, and `_ctl_finish` still refuses a
# fit that did not read them.
function _ctl_weights_latent_ok(f, fam)
    if f isa BivariateDrmFormula          # residual-only bivariate Gaussian: no latent term anywhere
        fam isa Gaussian || return false
        try
            for (_, rhs) in f.forms
                _, re, mv, st = _split_ranef(rhs; allow_phylo_slope = true, allow_temporal = true)
                (isempty(re) && mv === nothing && st === nothing) || return false
            end
            return true
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
            return false
        end
    end
    f isa DrmFormula && (fam isa Gaussian || fam isa Poisson) || return false
    try
        isempty(_sd_parts(f)) && isempty(_sdphylo_parts(f)) || return false
        for (axis, rhs) in f.forms
            _, re, mv, st = _split_ranef(rhs; allow_phylo_slope = true, allow_temporal = true)
            st === nothing || return false
            if axis === :mu
                if mv !== nothing
                    fam isa Gaussian && isempty(re) || return false
                else
                    length(re) == 1 && _re_kind(re[1][1])[1] === :intercept || return false
                end
            else
                (isempty(re) && mv === nothing) || return false
            end
        end
        return true
    catch err
        err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
        return false
    end
end

# Latent-term shapes whose fitter honours `maxit` / `start` / `multi_start` (#1219, #1508):
# ONE ordinary random intercept `(1 | g)` on the mean of a Gaussian, Poisson, NegBinomial2, Gamma,
# Beta, LogNormal, Student or Binomial model, with `mu` (and `sigma`, and `nu` for Student) the only
# formulas and every other axis fixed-effect only.
# Each admitted fitter calls `_ctl_optimize`; a keyword that sends such a model to another
# fitter is refused by `_ctl_require_default_route` in the family's entry, also before any
# fitting, and `_ctl_finish` still refuses a fit that did not consume the fields.
function _ctl_optim_latent_ok(f, fam)
    f isa DrmFormula && fam isa Union{Gaussian,Poisson,NegBinomial2,Gamma,Beta,LogNormal,Student,
                                      Binomial} || return false
    try
        isempty(_sd_parts(f)) && isempty(_sdphylo_parts(f)) || return false
        for (axis, rhs) in f.forms
            axis === :mu || axis === :sigma || (axis === :nu && fam isa Student) || return false
            parts = _split_ranef(rhs; allow_phylo_slope = true, allow_temporal = true)
            re = parts[2]
            all(isnothing, parts[3:end]) || return false      # meta_V, structured, temporal
            if axis === :mu
                length(re) == 1 && _re_kind(re[1][1])[1] === :intercept || return false
            else
                isempty(re) || return false
            end
        end
        return true
    catch err
        err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
        return false
    end
end

"""
    _ctl_require_default_route(fam, default_route, what)

Called by a family's entry once its route-selecting keywords are known. When the user set
`maxit` / `start` / `multi_start` on a model with random terms and `default_route` is
`false` (a keyword described by `what` selects a fitter that does not honour them), refuse
before any fitting. A no-op in every other case.
"""
function _ctl_require_default_route(fam, default_route::Bool, what::AbstractString)
    default_route && return nothing
    s = _active_control_scope()
    (s === nothing || !_ctl_starts_requested(s.control)) && return nothing
    _ctl_has_latent_terms(s.formula) || return nothing
    throw(ArgumentError("drm: `control = DRMControl(maxit, start, multi_start)` on a " *
        "$(nameof(typeof(fam))) model with a random intercept is honoured on the default " *
        "fitting route only (#1219). This call leaves that route with " * what *
        ", so the fit was refused before it started, not run with the fields ignored. " *
        "Drop that keyword, or drop `maxit`, `start` and `multi_start`."))
end

function _ctl_preflight(scope::_ControlScope, f, fam)
    c = scope.control
    c.logsigma_clamp_set && !(fam isa Gaussian) &&
        throw(ArgumentError("drm: custom `logsigma_clamp` settings require a Gaussian model"))
    wants_optim = _ctl_optim_requested(c)
    wants_w = scope.weights !== nothing
    (wants_optim || wants_w) || return nothing
    _ctl_has_latent_terms(f) || return nothing
    wants_w && !wants_optim && _ctl_weights_latent_ok(f, fam) && return nothing
    wants_w && !wants_optim && _ctl_weights_biv_re_ok(f, fam) && return nothing
    if c.optimizer !== :default && !wants_w && c.maxit === nothing &&
       c.start === nothing && c.multi_start == 1 && c.seed == 1 && c.jitter == 0.5 &&
       _ctl_simple_gaussian_re(f, fam)
        return nothing
    end
    # #1219 / #1508: `maxit`, `start` and `multi_start` (with `seed` / `jitter` when there is
    # more than one start) on one ordinary random intercept. `weights` may ride along where
    # the same fitter reads them: every start then minimises the weighted objective.
    if _ctl_starts_requested(c) && c.optimizer === :default &&
       (c.multi_start > 1 || (c.seed == 1 && c.jitter == 0.5)) &&
       _ctl_optim_latent_ok(f, fam) && (!wants_w || _ctl_weights_latent_ok(f, fam))
        return nothing
    end
    what = String[]
    c.maxit !== nothing && push!(what, "maxit")
    c.start !== nothing && push!(what, "start")
    c.multi_start > 1 && push!(what, "multi_start")
    c.seed != 1 && push!(what, "seed")
    c.jitter != 0.5 && push!(what, "jitter")
    c.optimizer !== :default && push!(what, "optimizer")
    wants_optim && (what = ["`control = DRMControl(" * join(what, ", ") * " = …)`"])
    wants_w && push!(what, "`weights`")
    kind = f isa DrmFormula ? "a model with random, structured, `meta_V` or `sd()` terms" :
                              "a bivariate or multi-response model"
    meta_mix = ""
    if wants_w && f isa DrmFormula && fam isa Gaussian
        try
            for (axis, rhs) in f.forms
                axis === :mu || continue
                _, re_mu, mv_mu, st_mu = _split_ranef(rhs; allow_phylo_slope = true, allow_temporal = true)
                (mv_mu !== nothing && (!isempty(re_mu) || st_mu !== nothing)) &&
                (meta_mix = " `weights` together with `meta_V(...)` and a random effect on the mean is not " *
                            "supported (drmTMB fits it, but no Julia implementation is checked against it). " *
                            "Try `meta_V(...)` with `weights` and no random effect (ML or `method = :REML`), " *
                            "or drop `weights`.")
            end
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
        end
    end
    if wants_w && !wants_optim
        throw(ArgumentError("drm: `weights` is supported on fixed-effect routes of univariate " *
            "families, on a Gaussian or Poisson mean with one random intercept `(1 | g)`, and " *
            "on a Gaussian mean with `meta_V`, and on a residual-only bivariate Gaussian, Student-t or lognormal model " *
            "(no random terms), and on a bivariate Gaussian with the same `(1 | p | g)` on both means. This is " * kind * " of another shape " *
            "($(typeof(fam))), so the fit was refused before it started, not run with the " *
            "weights ignored." * meta_mix))
    end
    throw(ArgumentError("drm: " * join(what, " and ") * " is supported only on the " *
        "fixed-effect routes of univariate families (#948 and #994 closed on those routes), " *
        "and, for `maxit`, `start` and `multi_start`, on a Gaussian, Poisson, NegBinomial2, " *
        "Gamma, Beta, LogNormal, Student or Binomial model with one random intercept `(1 | g)` on the mean and no other random term " *
        "(the rest of mixed-model support is #1219). This is " *
        kind * " ($(typeof(fam))), so the fit was refused before it started, not run " *
        "with the field ignored. drmTMB's `drm_control(multi_start =)` does accept these " *
        "fields on mixed models. `control = DRMControl(se = false)` works on every route." * meta_mix))
end

# ---------------------------------------------------------------------------
# Unsupported keywords: a readable refusal instead of a raw MethodError
# ---------------------------------------------------------------------------
# A keyword a family route does not take (`method = :REML` on LogNormal, Student or
# Tweedie; `tree`/`K`/`A`/`ids`/`coords` on a route with no structured provider)
# used to reach the user as `MethodError: no method matching drm(...; method=...)`,
# while the same call without the keyword gave a model-support message. Two entry
# points close this, neither of which changes a call that works:
#   * `@drm_entry` gives every public `drm` method a trailing `kwargs...` and checks
#     it first (methods that already had one are left alone);
#   * `_drm_run_controlled` turns the keyword `MethodError` a route's inner fitter
#     raises for a keyword it does not declare into the same refusal.

# What to try, per keyword. `R` is what drmTMB 0.8.1 does for the same request, from
# the refusal-gap map (docs/dev-log/parity-crosswalk-evidence-20261107/fuzz-gap-map).
function _kw_advice(key::Symbol, fam, accepted = Symbol[])
    famn = string(nameof(typeof(fam)))
    if key === :ids && (:A in accepted || :coords in accepted)
        return "`ids` labels the rows of `A` or `coords`, and this route reads them in the order " *
               "the group levels first appear in the data. Drop `ids` and pass `A` (or `coords`) " *
               "in that order." * _kw_r_note(:A, fam)
    elseif key === :method
        r = fam isa Union{LogNormal,Student,Tweedie} ?
            " drmTMB 0.8.1 does not fit REML = TRUE for this family either." : ""
        return "this route is ML-only: drop `method` (ML is the default). REML exists only on " *
               "the routes that document it (for example Gaussian)." * r
    elseif key === :tree
        return "`tree` is read by a `phylo(...)` term, and $famn has no phylogenetic route for " *
               "this model. Drop `tree` and the `phylo(...)` term, or use a family with a " *
               "phylogenetic route." * _kw_r_note(key, fam)
    elseif key === :K
        return "`K` is read by a `relmat(...)` term, and $famn has no relmat route for this " *
               "model. Drop `K` and the `relmat(...)` term, or use a family with a relmat route." *
               _kw_r_note(key, fam)
    elseif key === :A || key === :Ainv || key === :ids
        return "`A`/`Ainv`/`ids` are read by an `animal(...)` term, and $famn has no animal route " *
               "for this model. Drop them and the `animal(...)` term, or use a family with an " *
               "animal route." * _kw_r_note(key, fam)
    elseif key === :coords
        return "`coords` is read by a `spatial(...)` term, and $famn has no spatial route for " *
               "this model. Drop `coords` and the `spatial(...)` term, or use a family with a " *
               "spatial route." * _kw_r_note(key, fam)
    elseif key === :contrasts
        return "DRModels.jl codes every factor with treatment contrasts (StatsModels default). " *
               "The `contrasts` keyword is not supported; recode the factor in the data instead. " *
               "See the Formula grammar developer note."
    end
    if key === :se
        return "`se` is not a keyword of this route. Use `control = DRMControl(se = false)`, " *
               "which works on every route."
    end
    return "check the spelling, or drop it."
end

# What the refusal-gap map says drmTMB 0.8.1 does for a structured term of these families:
# (family, structured kind) => (cells drmTMB fitted, cells run). The 50 cells per entry are the
# random-effect SD-regression grid of docs/dev-log/parity-crosswalk-evidence-20261107/fuzz-gap-map/
# gap_map.tsv; the grid does NOT cover every model (drmTMB fits a Student `nu ~ phylo(1 | id,
# tree = tree)`, which no cell exercises), so a refusal outside it is "not verified against drmTMB".
const _KW_R_GRID = Dict{Tuple{Symbol,Symbol},Tuple{Int,Int}}(
    (:Student, :phylo) => (0, 50), (:Student, :relmat) => (0, 50),
    (:Student, :animal) => (0, 50), (:Student, :spatial) => (2, 50),
    (:LogNormal, :phylo) => (1, 50), (:LogNormal, :relmat) => (1, 50),
    (:LogNormal, :animal) => (0, 50), (:LogNormal, :spatial) => (0, 50),
    (:Tweedie, :phylo) => (3, 50), (:Tweedie, :relmat) => (3, 50),
    (:Tweedie, :animal) => (0, 50), (:Tweedie, :spatial) => (0, 50),
    (:Binomial, :phylo) => (8, 50), (:Binomial, :relmat) => (6, 50),
    (:Binomial, :animal) => (7, 50), (:Binomial, :spatial) => (6, 50),
)

_kw_structured_kind(key::Symbol) =
    key === :tree ? :phylo : key === :K ? :relmat :
    key in (:A, :Ainv, :ids) ? :animal : key === :coords ? :spatial : nothing

# Only claim what the grid shows; anything else says "not verified against drmTMB".
function _kw_r_note(key::Symbol, fam)
    kind = _kw_structured_kind(key)
    fn = nameof(typeof(fam))
    (kind === nothing || !haskey(_KW_R_GRID, (fn, kind))) &&
        return " Not verified against drmTMB for this model."
    fits, cells = _KW_R_GRID[(fn, kind)]
    what = "`$(kind)(...)` $(fn) cells of the refusal-gap map (a random-effect SD-regression grid)"
    return fits == 0 ?
        " drmTMB 0.8.1 refused all $cells $what; the grid does not cover every model " *
        "(drmTMB does fit a Student `nu ~ phylo(1 | id, tree = tree)`), so for other models " *
        "this is not verified against drmTMB." :
        " drmTMB 0.8.1 fitted $fits of the $cells $what, so for those models this is a gap " *
        "on the Julia side; for other models it is not verified against drmTMB."
end

function _refuse_unsupported_kwargs(unknown, f, fam, accepted)
    keys_ = collect(Symbol, unknown)
    famn = string(nameof(typeof(fam)))
    kind = f isa DrmFormula ? "" : " (multi-response route)"
    accepted = collect(Symbol, accepted)
    acc = join(("`$k`" for k in sort(accepted)), ", ")
    lines = [string("`", k, "`: ", _kw_advice(k, fam, accepted)) for k in keys_]
    throw(ArgumentError("drm: the $famn route$kind does not accept the keyword" *
        (length(keys_) > 1 ? "s " : " ") * join(("`$k`" for k in keys_), ", ") *
        ". It was refused before any fitting, not run with the keyword ignored. " *
        join(lines, " ") * " Keywords this route accepts: $acc."))
end

# Keywords any method of `fn` accepts for `(f, fam)` (without the splat marker).
function _accepted_kwargs(fn, f, fam)
    ks = Symbol[]
    for m in methods(fn, Tuple{typeof(f),typeof(fam)})
        for k in Base.kwarg_decl(m)
            endswith(string(k), "...") || push!(ks, k)
        end
    end
    # `control` and `weights` are inserted into every public `drm` method by `@drm_entry`;
    # an inner fitter's own signature does not list them, so read them off the public method.
    for m in methods(drm, Tuple{typeof(f),typeof(fam)})
        for k in Base.kwarg_decl(m)
            k in (:control, :weights) && push!(ks, k)
        end
    end
    return unique!(ks)
end

# Re-raise a keyword `MethodError` from a route's fitter as the refusal above. Anything
# else (another MethodError, a different function, a keyword the fitter does declare) is
# left alone.
function _refuse_kwarg_methoderror(e::MethodError, f, fam)
    e.f === Core.kwcall && length(e.args) >= 4 || return nothing
    kw, fn, pf, pfam = e.args[1], e.args[2], e.args[3], e.args[4]
    (kw isa NamedTuple && fn isa Function && pf === f && typeof(pfam) === typeof(fam)) || return nothing
    nm = string(nameof(fn))
    (nm == "drm" || startswith(nm, "_drm_")) || return nothing
    accepted = _accepted_kwargs(fn, f, fam)
    isempty(accepted) && return nothing
    unknown = [k for k in keys(kw) if !(k in accepted)]
    isempty(unknown) && return nothing
    _refuse_unsupported_kwargs(unknown, f, fam, accepted)
end

# Run a `drm` method body under the control scope. Called by `@drm_entry`.
function _drm_run_controlled_inner(body::Function, f, fam, control, weights)
    outer = _active_control_scope()
    if control === nothing && weights === nothing
        outer === nothing && return body()
        # The missing-response wrappers re-enter `drm` on the SAME formula object
        # with the observed rows: that call belongs to the scope. Any other nested
        # `drm` call (an internal sub-fit) runs without the user's control.
        outer.formula === f && return body()
        return task_local_storage(body, _CTL_KEY, nothing)
    end
    control === nothing && (control = DRMControl())
    control isa DRMControl ||
        throw(ArgumentError("drm: `control` must be a `DRMControl(...)`; got $(typeof(control))"))
    scope = _ControlScope(control, _check_prior_weights(weights), f,
                          false, false, false, Float64[], 0, NamedTuple[], :none)
    _ctl_preflight(scope, f, fam)
    fit = task_local_storage(body, _CTL_KEY, scope)
    return _ctl_finish(fit, scope, fam)
end

# The fixed spatial range (median positive pairwise distance between sites) is not a
# parameter. The kernel builder leaves it in task-local storage under this key; the entry
# wrapper below moves it onto the fit it returns.
const _SPATIAL_RANGE_KEY = :drm_spatial_fixed_range

function _drm_run_controlled(body::Function, f, fam, control, weights)
    # The Hessian guard records what it flags during this call; `_reconcile_guard_flags`
    # finishes the judgement once the fit is named (src/vcov_guard.jl).
    recs = _GuardRecords()
    fit = task_local_storage(_GUARD_RECORDS_KEY, recs) do
        tls = task_local_storage()
        old = get(tls, _SPATIAL_RANGE_KEY, nothing)
        tls[_SPATIAL_RANGE_KEY] = nothing
        try
            fit = _drm_run_controlled_inner(body, f, fam, control, weights)
            rng = tls[_SPATIAL_RANGE_KEY]
            if fit isa DrmFit && rng !== nothing && !haskey(fit.scales, :spatial_range)
                fit.scales[:spatial_range] = [rng]
            end
            return fit
        catch e
            e isa MethodError && _refuse_kwarg_methoderror(e, f, fam)
            rethrow()
        finally
            # An enclosing `drm` call (the missing-response wrappers re-enter `drm`) keeps what this
            # call recorded; otherwise the earlier value is restored.
            seen = get(tls, _SPATIAL_RANGE_KEY, nothing)
            tls[_SPATIAL_RANGE_KEY] = seen === nothing ? old : seen
        end
    end
    return _note_status_centring(_reconcile_guard_flags(fit, recs), recs, fit isa DrmFit ? fit.vcov : nothing)
end

function _ctl_finish(fit, scope::_ControlScope, fam)
    c = scope.control
    route = "$(typeof(fam)) route"
    if c.logsigma_clamp_set && !scope.used_clamp
        throw(ArgumentError("drm: this $route does not support custom `logsigma_clamp` settings. " *
            "Use Gaussian ML with fixed effects, a mean intercept or same-group mean and sigma intercepts."))
    end
    if _ctl_optim_requested(c) && !scope.used_optim
        throw(ArgumentError("drm: this $route does not honour `control = DRMControl(maxit, " *
            "start, multi_start, optimizer)` (#1219 for mixed and structured routes). " *
            "The fit was not returned. Drop those fields or use a fixed-effect model."))
    end
    if scope.weights !== nothing && !scope.used_weights
        throw(ArgumentError("drm: this $route does not support prior `weights` yet (#931); " *
            "the fit was not returned. Weights are implemented on the fixed-effect ML " *
            "routes of univariate families."))
    end
    fit isa DrmFit || throw(ArgumentError("drm: `control` / `weights` are not supported " *
        "on this $route, which returns a $(typeof(fit))"))
    se = :computed
    V = fit.vcov
    discarded_curvature = nothing
    if !c.se
        if scope.used_se || all(isnan, V)
            se = :skipped
        else
            se = :discarded
            prior_se = _twin_standard_errors(V)
            discarded_curvature = (positive_definite=_twin_vcov_positive_definite(V),
                finite_se=!isempty(prior_se) && all(isfinite, prior_se),
                inflated_se=_twin_inflated_se(prior_se), covariance=V)
            V = fill(NaN, size(V))
        end
    end
    lls = -scope.start_nll
    agree = true
    if scope.kept > 0
        best = lls[scope.kept]
        tol = 1e-6 * (1 + abs(best))
        agree = all(ll -> !isfinite(ll) || abs(ll - best) <= tol, lls)
        nfail = count(!isfinite, lls)
        if !agree || nfail > 0
            @warn "drm: the $(length(lls)) starts of `multi_start` did not all agree. " *
                  "Kept start $(scope.kept) (logLik $(best)); the log-likelihoods per start " *
                  "are $(lls)$(nfail > 0 ? "; $nfail start(s) failed" : ""). See `control_info(fit)`."
        end
    end
    selected_run = scope.kept > 0 ? scope.kept : length(scope.optimizer_runs)
    actual = isempty(scope.optimizer_runs) ? :unrecorded : scope.optimizer_runs[selected_run].method
    report = DRMControlReport(_ctl_control_snapshot(c), copy(lls), scope.kept, agree, se,
                              scope.weights === nothing ? nothing : copy(scope.weights),
                              c.optimizer, actual, Tuple(scope.optimizer_runs),
                              scope.selected_optimizer_stage, _ctl_native_controls(c), discarded_curvature)
    return _withcontrolinfo(fit, V, report)
end

_withcontrolinfo(fit, V, report) = DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta,
    V, fit.loglik, fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula, fit.nll,
    fit.nllgrad, fit.ranef, fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal,
    fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale, report,
    fit.uncertainty, fit.geometry)

# ---------------------------------------------------------------------------
# Helpers the fitters call
# ---------------------------------------------------------------------------

"""
    _ctl_optimize(run, θ0; g_tol, objective = nothing) -> Optim result

Run the outer optimiser of a fixed-effect route. `run(x0, options, method)` must call
`Optim.optimize` from `x0` with `options`. Without an active `maxit` / `start` /
`multi_start` or explicit selector, this uses the route's original LBFGS
method and `Optim.Options(g_tol = g_tol)`.

The multi-start picker keeps the lowest objective among the converged starts whose Hessian
is positive definite; when there is none, among the converged starts; and when none
converged, among all starts (#1470). `objective`, when given, is the function `run`
minimises. The picker then checks convergence on it, and scores each start by
`objective(Optim.minimizer(res))` instead of the cached `Optim.minimum(res)`, which
holds a rejected trial's value after a failed line search (see `optim_minimum_guard.jl`).
For a converged run the two are identical.

`first_run`, when given, replaces `run` for the first start: a random-effect route passes
its whole default procedure there (a conditional restart, a refit), so that the first start
of `multi_start` is the default fit. `converged`, when given, is the route's own
`res -> Bool` rule for the picker, the one that sets `converged` on its fit.

`finish`, when given, maps a result to the point the route reports (Newton steps after the
optimiser, #936). Each start is then scored and judged at that point. It needs `objective`.
"""
function _ctl_optimize(run::Function, θ0::AbstractVector; g_tol::Real, objective = nothing,
                       first_run = nothing, converged = nothing, finish = nothing)
    point = finish === nothing ? Optim.minimizer : finish
    s = _active_control_scope()
    if s === nothing || !_ctl_optim_requested(s.control)
        res = run(θ0, Optim.Options(g_tol = g_tol), Optim.LBFGS())
        if s !== nothing
            push!(s.optimizer_runs, _ctl_run_record(:lbfgs, :primary, 1, θ0, res, g_tol, nothing))
            s.selected_optimizer_stage = :primary
        end
        return res
    end
    c = s.control
    s.used_optim = true
    selected = c.optimizer === :bfgs ? Optim.BFGS() : Optim.LBFGS()
    method = c.optimizer === :bfgs ? :bfgs : :lbfgs
    x0 = Vector{Float64}(θ0)
    if c.start !== nothing
        length(c.start) == length(x0) ||
            throw(ArgumentError("DRMControl: `start` has $(length(c.start)) values but this " *
                "model has $(length(x0)) parameters (in `coef(fit)` order; see " *
                "`fit.coefnames` of a default fit)"))
        x0 = _y_rescale_start(s, c.start)   # a copy; on the fitting scale when the response is rescaled
    end
    opts = c.maxit === nothing ? Optim.Options(g_tol = g_tol) :
                                 Optim.Options(g_tol = g_tol, iterations = c.maxit)
    rng = Xoshiro(c.seed)
    nll = fill(NaN, c.multi_start)
    best = nothing; kept = 0; best_v = nothing; best_rank = 0
    for k in 1:c.multi_start
        xk = k == 1 ? x0 : x0 .+ c.jitter .* max.(abs.(x0), 1.0) .* randn(rng, length(x0))
        res = try
            (k == 1 && first_run !== nothing ? first_run : run)(xk, opts, selected)
        catch e
            (e isa InterruptException || c.multi_start == 1) && rethrow()
            nothing
        end
        if res === nothing
            push!(s.optimizer_runs, (method = method, stage = :start, start_index = k,
                                     start = Tuple(xk), iterations = missing,
                                     converged = false, objective = NaN, gradient_inf = missing,
                                     g_tol = Float64(g_tol), maxit = c.maxit, status = :error))
            continue
        end
        v = _ctl_start_score(objective, res, point)
        # The gradient at the point that is scored: it differs from the optimiser's after `finish`.
        ginf = finish === nothing || !isfinite(v) || point(res) == Optim.minimizer(res) ?
               Optim.g_residual(res) :
               maximum(abs, ForwardDiff.gradient(objective, point(res)))
        push!(s.optimizer_runs, _ctl_run_record(method, :start, k, xk, res, g_tol, c.maxit;
                                                objective = v, gradient_inf = ginf))
        isfinite(v) || continue
        nll[k] = v
        rank = c.multi_start > 1 ? _ctl_start_rank(objective, res, converged, point) : 0
        if best === nothing || _restart_prefer(rank, v, best_rank, best_v)
            best = res; kept = k; best_v = v; best_rank = rank
        end
    end
    best === nothing &&
        error("drm: none of the $(c.multi_start) starts reached a finite objective")
    s.start_nll = nll; s.kept = kept
    s.selected_optimizer_stage = :start
    return best
end

"""
    _ctl_optimize_nll(nll, θ0; g_tol, cache = nothing, first_run = nothing,
                      converged = nothing, run = nothing, finish = nothing) -> Optim result

Outer optimiser of a random-effect route that minimises a plain `nll(θ)` with ForwardDiff
(#1219, #1508). Without an active `maxit` / `start` / `multi_start` this is the route's
original call, `Optim.optimize(nll, θ0, LBFGS(), Options(g_tol); autodiff = :forward)`, and
nothing else. With them it runs `_ctl_optimize` on the same objective. `run(x0, options,
method)`, when given, is the route's own single optimiser call and replaces that call in both
cases.

`cache` is the array the objective warm-starts from between evaluations (the per-group modes
of an adaptive quadrature), if it keeps one. Every start then begins from a zeroed cache, as
a default fit does, and the cache is put back to what the kept start left, so the kept start
and everything computed after it do not depend on the other starts.

`finish`, when given, is the route's `res -> θ` step after the optimiser; see `_ctl_optimize`.
The caller applies it to the returned result itself.
"""
function _ctl_optimize_nll(nll, θ0::AbstractVector; g_tol::Real, cache = nothing,
                           first_run = nothing, converged = nothing, run = nothing,
                           finish = nothing)
    plain = run === nothing ?
        ((x0, opts, method) -> Optim.optimize(nll, x0, method, opts; autodiff = :forward)) : run
    s = _active_control_scope()
    (s === nothing || !_ctl_starts_requested(s.control)) &&
        return plain(θ0, Optim.Options(g_tol = g_tol), Optim.LBFGS())
    left = Any[]                                   # (result, cache after that start)
    fresh(f) = (x0, opts, method) -> begin
        cache === nothing || fill!(cache, zero(eltype(cache)))
        r = f(x0, opts, method)
        cache === nothing || push!(left, (r, copy(cache)))
        r
    end
    res = _ctl_optimize(fresh(plain), θ0; g_tol = g_tol, objective = nll, converged = converged,
                        finish = finish,
                        first_run = first_run === nothing ? nothing : fresh(first_run))
    for (r, state) in left
        r === res && copyto!(cache, state)
    end
    return res
end

# Score of one start: the objective evaluated at the returned minimizer when the route
# supplies it (W16D-03-F1), else the cached `Optim.minimum(res)`.
function _ctl_start_score(objective, res, point = Optim.minimizer)
    objective === nothing && return Optim.minimum(res)
    # An objective that cannot be evaluated at the returned point leaves that start unscorable
    # (NaN); the stale cached value is not used as a stand-in.
    return try
        objective(point(res))
    catch e
        e isa InterruptException && rethrow()
        NaN
    end
end

# Convergence of one start for the multi-start picker (#1470): the unit-free check the
# fixed-effect routes report (`_unitfree_converged`), so a stationary start is not passed
# over because a predictor is in large units, and a stalled line search (which Optim calls
# converged, #944) does not count. Without an evaluable objective: Optim's gradient rule.
_ctl_start_converged(objective, res) = _ctl_start_rank(objective, res, nothing) > 0

# Rank of one start for `_restart_prefer`: whether it converged, by the route's own rule
# `converged` or by the check above, and whether its Hessian is positive definite. Without a
# Hessian (no evaluable objective) a converged start has rank 1.
function _ctl_start_rank(objective, res, converged, point = Optim.minimizer)
    if converged === nothing
        _optim_capped(res) && return 0
    else
        converged(res)::Bool || return 0
    end
    θ = point(res)
    H = objective === nothing ? nothing : try
        ForwardDiff.hessian(objective, θ)
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    ok = converged !== nothing || (H === nothing ? drm_optim_converged(res) : try
        _unitfree_converged(H, ForwardDiff.gradient(objective, θ))
    catch e
        e isa InterruptException && rethrow()
        drm_optim_converged(res)
    end)
    return _restart_rank(ok, ok && H !== nothing && _restart_hessian_pd(H))
end

_ctl_run_record(method, stage, k, start, res, g_tol, maxit; objective = Optim.minimum(res),
                gradient_inf = Optim.g_residual(res)) =
    (method = method, stage = stage, start_index = k, start = Tuple(Float64.(start)),
     iterations = Optim.iterations(res), converged = Optim.converged(res),
     objective = objective, gradient_inf = gradient_inf,
     g_tol = Float64(g_tol), maxit = maxit,
     status = isfinite(objective) && all(isfinite, Optim.minimizer(res)) ?
              :finite : :nonfinite)

"""
    _ctl_se(compute, θ̂) -> Matrix

Return `compute()` (the route's covariance), unless the active control says
`se = false`. In that case return an all-`NaN` matrix without calling `compute`.
"""
function _ctl_se(compute::Function, θ̂::AbstractVector)
    s = _active_control_scope()
    if s !== nothing && !s.control.se
        s.used_se = true
        return fill(NaN, length(θ̂), length(θ̂))
    end
    return compute()
end

# Merge a route's own `se` keyword with the active control (used by `@drm_entry`).
function _ctl_merge_se(se::Bool)
    s = _active_control_scope()
    return s === nothing ? se : (se && s.control.se)
end

"""
    _ctl_weights(n; route) -> Vector{Float64}

Prior weights for an `n`-row fixed-effect likelihood: the user's `weights`, or
`ones(n)` when none were given. A fitter that calls this multiplies row `i`'s
log-likelihood by `w[i]` (drmTMB semantics). Pass `supported = false` from a
fitter whose estimator cannot take weights. It then refuses them by name.
"""
function _ctl_weights(n::Integer; supported::Bool = true, route::AbstractString = "this route")
    s = _active_control_scope()
    (s === nothing || s.weights === nothing) && return ones(n)
    supported || throw(ArgumentError("drm: prior `weights` are not supported on $route (#931)"))
    w = s.weights
    length(w) == n || throw(DimensionMismatch("drm: `weights` has $(length(w)) entries but " *
        "the model uses $n rows. Give one weight per row of `data`."))
    s.used_weights = true
    return w
end

# Refuse a `weights` vector that was not cut together with the rows a missing value removed. One that
# happens to have the length of the kept rows would otherwise be taken as aligned with them. Called by
# routes that ask for one weight per row of `data`, as R does.
function _ctl_refuse_cut_weights()
    s = _active_control_scope()
    (s === nothing || s.weights === nothing || s.weights_rows == 0) && return nothing
    throw(DimensionMismatch("drm: `weights` has $(length(s.weights)) entries but `data` has " *
        "$(s.weights_rows) rows. Give one weight per row of `data`, including any rows with a " *
        "missing predictor or response value (they are dropped together with their weights)."))
end

# `_ctl_weights`, but `nothing` (not `ones(n)`) when the user gave no weights, for the
# routes whose unweighted arithmetic must stay byte-for-byte what it was.
function _ctl_weights_or_nothing(n::Integer)
    s = _active_control_scope()
    (s === nothing || s.weights === nothing) && return nothing
    return _ctl_weights(n)
end

# ---------------------------------------------------------------------------
# @drm_entry: add `control` / `weights` to a public `drm` method
# ---------------------------------------------------------------------------

_kwname(p::Symbol) = p
function _kwname(p::Expr)
    p.head === :kw && return _kwname(p.args[1])
    p.head === :(::) && return _kwname(p.args[1])
    p.head === :... && return :...
    error("@drm_entry: unexpected keyword form $p")
end

"""
    @drm_entry function drm(f::Formula, fam::Family; kw...) ... end

Add the `control` and `weights` keywords to a public `drm` method, and run its
body under the control scope (see src/control.jl). A method with an `se`
keyword also has `se` merged with `control.se`.
"""
macro drm_entry(fdef)
    (fdef isa Expr && fdef.head === :function) || error("@drm_entry needs a function definition")
    sig = fdef.args[1]
    call = sig.head === :where ? sig.args[1] : sig
    (call.head === :call && length(call.args) >= 4 && call.args[2] isa Expr &&
     call.args[2].head === :parameters) ||
        error("@drm_entry needs `drm(formula, family; keywords...)`")
    params = call.args[2]
    names = map(_kwname, params.args)
    splat = findfirst(==(:...), names)
    insert_at = splat === nothing ? length(params.args) + 1 : splat
    insert!(params.args, insert_at, Expr(:kw, :weights, nothing))
    insert!(params.args, insert_at, Expr(:kw, :control, nothing))
    fname = _kwname(call.args[3])
    famname = _kwname(call.args[4])
    # A method with no `kwargs...` of its own gets one, so an unsupported keyword
    # reaches `_refuse_unsupported_kwargs` instead of failing dispatch with a MethodError.
    extra_check = nothing
    if splat === nothing
        accepted = Tuple(vcat(names, [:control, :weights]))
        push!(params.args, Expr(:..., :_drm_extra_kw))
        extra_check = :(isempty(_drm_extra_kw) ||
            _refuse_unsupported_kwargs(keys(_drm_extra_kw), $fname, $famname, $accepted))
    end
    body = fdef.args[2]
    if :se in names
        # A route's own `se = false` keyword is the same request as
        # `control = DRMControl(se = false)`: route it through the scope so the
        # fixed-effect fitters skip the Hessian too (#942).
        body = :(let se = _ctl_merge_se(se); $body; end)
        pre = :(se || control !== nothing || _active_control_scope() !== nothing || (control = DRMControl(se = false)))
    else
        pre = nothing
    end
    # `data` is a named keyword on some routes and travels inside `kwargs...` on others.
    record = if :data in names
        :(_record_factor_levels!($fname, data))
    elseif splat !== nothing
        # `insert!` above moved the splat, so find it again.
        kwsplat = params.args[findfirst(a -> a isa Expr && a.head === :..., params.args)].args[1]
        :(haskey($kwsplat, :data) && _record_factor_levels!($fname, $kwsplat[:data]))
    else
        # the extra-keyword splat added above is named `_drm_extra_kw`
        :(haskey(_drm_extra_kw, :data) && _record_factor_levels!($fname, _drm_extra_kw[:data]))
    end
    # The fixed-effect design rank check (#1110) for every route but the Gaussian one, which
    # makes its own call; `_apply_design_rank` flags the finished fit when the check found an alias.
    precheck = if :data in names
        :(_precheck_design_rank($fname, $famname, data))
    elseif splat !== nothing
        kwsplat2 = params.args[findfirst(a -> a isa Expr && a.head === :..., params.args)].args[1]
        :(haskey($kwsplat2, :data) && _precheck_design_rank($fname, $famname, $kwsplat2[:data]))
    else
        :(haskey(_drm_extra_kw, :data) && _precheck_design_rank($fname, $famname, _drm_extra_kw[:data]))
    end
    # Each fit works on its own copy of the formula bundle (`_fit_formula`): the schema cache, the
    # factor levels and the `poly` bases written at fit time belong to the fit, never to the
    # user's `bf(...)` object, so a formula reused on other data (a second fit, a cross-validation
    # loop, two threads) behaves like a fresh one.
    fdef.args[2] = quote
        _check_family_object($famname)
        $extra_check
        $pre
        let $fname = _fit_formula($fname)
            $record
            $precheck
            return _apply_design_rank(task_local_storage(_FIT_FORMULA_KEY, $fname) do
                _drm_run_controlled($fname, $famname, control, weights) do
                    $body
                end
            end)
        end
    end
    return esc(:(Base.@__doc__ $fdef))
end
