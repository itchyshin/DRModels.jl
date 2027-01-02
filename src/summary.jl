# summary.jl — human-readable printout for a fitted `DrmFit`.
#
# Two entry points, both built only on existing direct dependencies:
#   * `Base.show(io, MIME"text/plain"(), fit)` — dependency-free REPL summary:
#     family / nobs / logLik / convergence, then a Wald coefficient table
#     (Coef. / Std.Error / z / Pr(>|z|)) sectioned by parameter block, in the
#     order the blocks appear on the fit. This is the always-available verb.
#   * `coeftable(fit; level)` — a `StatsBase.CoefTable` (Estimate / Std.Error /
#     z / Pr(>|z|) / Lower / Upper) across every block. `coeftable` and
#     `CoefTable` both come from StatsModels (a direct dep, re-exporting
#     StatsBase/StatsAPI), so this adds no new dependency.
#
# z = estimate / se on each block's working scale (μ on the response scale; σ on
# log σ; ρ12 on atanh ρ12; random-effect SDs on log σ_b — matching `confint`).
# z / Pr(>|z|) are reported for EVERY coefficient with a finite standard error,
# always ON THE WORKING SCALE shown in the block heading -- for dispersion that is
# log σ, where a Wald test is symmetric and unbounded and therefore appropriate.
#
# CHANGED 2026-09-06, superseding the blanket suppression of issue #320. That rule
# blanked z / p for every coefficient of :sigma/:resd/:recov/:phylocov because
# log σ = 0 ⇔ σ = 1 is not a scientific null. The premise is true; withholding the
# test is not the right response to it, and per-BLOCK application was inconsistent
# twice over:
#
#   * the μ INTERCEPT null is equally arbitrary -- "the mean is 0 at x = 0" is as
#     unit- and origin-dependent as "σ = 1" -- and was printed without comment.
#     Suppressing one arbitrary null while printing another does not protect anyone.
#   * a SLOPE on log σ is a log-RATIO of SDs: β = 0 means the groups vary equally.
#     That is a real, unit-free null, and blanking it shipped the flagship
#     location-scale demonstration with an untestable coefficient.
#
# gamlss, glmmTMB and brms all report these. The honest alternative to hiding a
# test is to state its null, which `_block_null_note` does under each heading.
#
# The one suppression that REMAINS is #323.2: a boundary / singular direction
# (non-finite SE) prints NaN, because there is genuinely no test -- not the
# misleading z = est/Inf = 0, p = 1 that reads as a confident null.

using Printf: @sprintf
using Distributions: Normal, ccdf
import StatsAPI: coeftable
using StatsModels: CoefTable

# Readable section title for each block symbol. Unknown blocks fall back to the
# bare symbol so new families print sensibly without touching this file.
function _block_title(p::Symbol)
    p === :mu      && return "Mean model (μ)"
    p === :mu1     && return "Mean model 1 (μ1)"
    p === :mu2     && return "Mean model 2 (μ2)"
    p === :sigma   && return "Scale model (log σ)"
    p === :sigma1  && return "Scale model 1 (log σ1)"
    p === :sigma2  && return "Scale model 2 (log σ2)"
    p === :rho12   && return "Correlation (atanh ρ12)"
    p === :nu      && return "Shape (ν, working scale)"
    p === :zi      && return "Zero-inflation (logit)"
    p === :hu      && return "Hurdle (logit)"
    p === :zoi     && return "Zero-or-one inflation (logit)"
    p === :coi     && return "Conditional-one inflation (logit)"
    p === :cutpoints && return "Cutpoints"
    p === :range   && return "Spatial range (log)"
    p === :temporal_phi   && return "Temporal AR1 persistence (atanh φ)"
    p === :temporal_decay && return "Temporal OU decay (log λ)"
    p === :temporal_pac   && return "Temporal Toeplitz partial autocorrelations (atanh)"
    p === :resd    && return "Random-effect SD (log σ_b)"
    p === :sd      && return "RE SD model sd(group) (log σ_b)"
    p === :sd_phylo && return "Phylo SD model sd_phylo(group) (log σ_a)"
    p === :resid   && return "Residual scale (log σ)"
    p === :recov   && return "Random-effect covariance (Cholesky)"
    p === :phylocov && return "Group-level covariance Σ_a (log-Cholesky; Wald intervals uncalibrated)"
    p === _BIV_RE_GROUP_BLOCK && return "Group-level covariance Σ_g (log-Cholesky)"
    return String(p)
end

# Clean family label, e.g. `Gaussian()` → "Gaussian". Families are singleton
# structs, so the type name is the right human label.
_family_name(fam) = String(nameof(typeof(fam)))

# Blocks whose zero-on-working-scale null is a MEANINGFUL hypothesis, so a Wald
# z / two-sided p against 0 is interpretable. Location blocks (:mu/:mu1/:mu2) test
# coefficient = 0; :rho12 tests atanh ρ12 = 0 ⇔ ρ12 = 0, a real "no correlation"
# What the zero null MEANS on each block's working scale. Stated under the block
# heading instead of withholding the test (see the 2026-09-06 note above).
function _block_null_note(p::Symbol)
    p in (:mu, :mu1, :mu2)          && return ("H0: coefficient = 0",)
    p === :rho12                    && return ("H0: rho12 = 0 (atanh scale)",)
    p in (:sigma, :sigma1, :sigma2) && return ("H0: coefficient = 0 on log σ",
                                                "intercept ⇔ σ = 1 (unit-dependent); slope ⇔ equal dispersion")
    p in (:resd, :resid)            && return ("H0: coefficient = 0 on log σ_b",
                                                "NOT the σ_b = 0 boundary")
    p in (:recov, :phylocov, _BIV_RE_GROUP_BLOCK) && return ("H0: Cholesky entry = 0 (no single interpretable null)",)
    p === :temporal_phi             && return ("H0: φ = 0 (atanh scale)",)
    p === :temporal_decay           && return ("H0: log λ = 0 ⇔ λ = 1 (depends on the time unit)",)
    p === :temporal_pac             && return ("H0: partial autocorrelation = 0 (atanh scale)",)
    return ()
end

# Wald z and two-sided p for one coefficient, honouring two suppression rules:
#   * a boundary / singular direction (Inf SE, issue #323.2) gets NaN — NOT the
#     misleading z = est/Inf = 0, p = 2·Φ̄(0) = 1 that reads as a confident null.
# NaN prints as "NaN" in both show and coeftable, flagging "not a hypothesis test"
# / "unidentified direction" rather than a spurious decision.
function _wald_zp(p::Symbol, est::Real, se::Real)
    isfinite(se) || return (NaN, NaN)
    z = est / se
    return (z, 2 * ccdf(Normal(), abs(z)))
end

"""
    family(fit::DrmFit)

Return the response family object the model was fitted with, e.g. `Gaussian()`,
`Poisson()`, `Student()`. This is the post-fit accessor for the `family` slot
passed to [`drm`](@ref); `family(fit) === fit.family`.

For `Poisson`, `Gamma`, `Beta` and `LogNormal` the result prints with default parameters, for
example `Poisson(1.0)`. These numbers are placeholders, not estimates; use `coef(fit)` for the
estimates.
"""
family(fit::DrmFit) = fit.family

"""
    rho12(fit; type = :response)
    rho12(fit, newdata; type = :response)

Fitted or predicted **residual correlation** ρ12 for a bivariate model
(`bf(mu1=…, mu2=…, rho12=…)`), one value per observation. Mirrors drmTMB's
`rho12(object, newdata = NULL, type = c("response", "link"))`.

With `type = :response` (default), returns ρ12 ∈ (-1, 1) on the response scale;
with `type = :link`, returns the guarded `atanh` linear predictor. When
`newdata` is supplied, predicts via `predict_parameters(fit, newdata; type)[:rho12]`.
Errors for univariate fits, which have no residual correlation.
"""
function rho12(fit::DrmFit; type::Symbol = :response)
    haskey(fit.scales, :rho12) || throw(ArgumentError(
        "rho12 is defined only for bivariate models (bf(mu1=…, mu2=…, rho12=…)); this fit has no residual correlation"))
    type in (:response, :link) || throw(ArgumentError(
        "rho12: `type` must be :response or :link (got $(repr(type)))"))
    type === :response && return fit.scales[:rho12]
    return _rho12_eta(fit)
end

# The guard in ρ12 = guard * tanh(η): RHO_GUARD, except under an LKJ prior on rho12.
function _rho12_guard(fit::DrmFit)
    meta = fit.penalty
    meta isa NamedTuple && hasproperty(meta, :correlation_row) &&
        meta.correlation_row !== nothing || return RHO_GUARD
    return meta.correlation_row.guard
end

# The linear predictor of the fitted rows. Taken from the coefficients, not by
# `atanh` of the stored ρ12, which is Inf once tanh(η) rounds to 1.
function _rho12_eta(fit::DrmFit)
    haskey(fit.scales, :eta_rho12) && return fit.scales[:eta_rho12]
    ρ = fit.scales[:rho12]
    block = Dict(fit.blocks)[:rho12]
    Dict(fit.coefnames)[:rho12] == ["(Intercept)"] && return fill(fit.theta[first(block)], length(ρ))
    return atanh.(ρ ./ _rho12_guard(fit))
end

function rho12(fit::DrmFit, newdata; type::Symbol = :response)
    haskey(fit.scales, :rho12) || throw(ArgumentError(
        "rho12 is defined only for bivariate models (bf(mu1=…, mu2=…, rho12=…)); this fit has no residual correlation"))
    newdata === nothing && return rho12(fit; type = type)
    type in (:response, :link) || throw(ArgumentError(
        "rho12: `type` must be :response or :link (got $(repr(type)))"))
    _check_newdata_groups(fit, newdata, (:rho12,); context = "rho12")
    return _predict_parameters_zero_re(fit, newdata; type = type)[:rho12]
end

# `is_converged`, `converged` and `convergence_status` live in convergence_status.jl
# (the FX3b twin contract with drmTMB).

# The degeneracy test behind `convergence_status`'s geometry step (and
# `_converged_nondegenerate`). GAUSSIAN ONLY: for NB2/Beta/Gamma the
# `:sigma` slot holds a dispersion or shape, where a genuinely small value is
# legitimate, so applying a residual-scale test there would reject good fits.
#
# Sentinel bar. A failed objective evaluation is reported as a 1e18 sentinel nll,
# so a fit stuck on that plateau has loglik = -1e18: FINITE, and (a zero-gradient
# plateau) even "converged" per Optim. `DrmFit` flags it as `failed`.
#
# The same flag as `loglik()` (set by `_loglik_is_failed`): the sentinel, a non-finite value, OR a runaway
# magnitude (>= 1e15) on a fit with converged = false (a Gaussian q2 fit with a covariate scaled by
# 1e6 stored +3.6e76, which would otherwise give the best-looking AIC and a huge LR statistic).
_sentinel_loglik(fit::DrmFit) = fit.failed

function _nondegenerate_fit(fit::DrmFit)
    _sentinel_loglik(fit) && return false
    # Same coefficient rule as `_report_converged`, so `is_converged` and
    # `fit.converged` agree when a coefficient is non-finite.
    _coefficients_finite(fit.theta) || return false
    _design_rank_deficient(fit) && return false   # #1110: aliased fixed-effect column
    _student_nu_response_valid(fit) || return false   # Refs #2070: Student nu must satisfy nu > 2
    fit.family isa Gaussian || return true
    # A temporal Gaussian puts the response variance in the AR/OU term. A
    # residual SD near 0 is that split (`sigma_ratio` in `_temporal_boundary`),
    # which the optimiser can report as converged. It is not the saturated-mean
    # collapse this bar rejects (#461). Treating it as degeneracy drops every
    # bootstrap replicate of a boundary temporal fit.
    _is_temporal_fit(fit) && return true
    haskey(fit.scales, :sigma) || return true
    s = _on_used_rows(fit, fit.scales[:sigma])   # a row left out of the fit can hold NaN
    smax = maximum(abs, s)
    isfinite(smax) || return false
    # Scale-free bar: a residual SD a millionth of the response SD is
    # interpolation, not a fit. An absolute floor alone would misjudge data
    # measured in small units.
    #
    # The scale is taken over the OBSERVED responses only. The missing-response
    # routes store the full-design response in `obs[:mu]`, NaN in the masked
    # positions (`_with_full_fixed_gaussian_rows`), and `std` of a NaN-carrying
    # vector is NaN. Every `>` against NaN is false under IEEE-754, so the bar
    # used to reject EVERY missing-response Gaussian fit however large `smax`
    # was -- `is_converged` returned false on a fit whose optimiser had
    # genuinely converged, and `bootstrap_result(check_converged = true)` threw
    # all of its replicates away on that false negative (#646).
    yv = get(fit.obs, :mu, nothing)
    yscale = 1.0
    if yv isa AbstractVector
        obs = filter(isfinite, yv)
        length(obs) > 1 && (yscale = std(obs))
    end
    isfinite(yscale) || (yscale = 1.0)
    return smax > 1e-6 * max(yscale, eps(Float64))
end

"""
    deviance(fit::DrmFit) -> Float64

Deviance of the fitted model, `-2 · loglik(fit)` — drmTMB's `deviance()`.
`NaN` (with a warning) on a fit stranded on the failed-objective sentinel. The value
stays finite, with a warning, on a fit that did not converge or is degenerate.
Extends `StatsAPI.deviance`.
"""
function deviance(fit::DrmFit)
    # A fit stranded on the failed-objective sentinel has no deviance (#1093).
    _sentinel_infocrit_nan(fit, "deviance") && return NaN
    _unconverged_infocrit_warn(fit, "deviance")
    return -2 * fit.loglik
end

"""
    dof_residual(fit::DrmFit) -> Int

Residual degrees of freedom, `nobs(fit) - dof(fit)` (R's `df.residual`).
Extends `StatsAPI.dof_residual`.
"""
dof_residual(fit::DrmFit) = nobs(fit) - dof(fit)

# #1071: name the integrator behind the printed logLik. `:LA` (the default) and
# `:Laplace` give different logLik values for the same random-effect model: the
# default is the more accurate, `:Laplace` is the one-point approximation drmTMB
# reports. A cross-engine or cross-approximation AIC / LRT is only valid between
# like approximations. The quadrature node count is deliberately not printed: it
# differs by route, so a fixed "GHQ-32" would sometimes be false. Not printed for a
# random-effect-free fit (exact logLik, nothing to name) or a Gaussian `:LA` fit
# (the Gaussian marginal is exact), so those outputs are unchanged. The "has a
# random effect" test is `_fit_is_re_free` (comparison.jl), not
# `fit.ranef === nothing`: Poisson / Binomial `(1|g)` never store BLUPs.
# #1850: `marginal = :Laplace` is refused for a structured random effect (relmat, animal,
# phylo, spatial, phylo_interaction), so there the note names the integrator only.
function _has_structured_term(fit::DrmFit)
    f = fit.formula
    f isa Union{DrmFormula,BivariateDrmFormula} || return false
    return any(f.forms) do (_, rhs)
        any(t -> t isa FunctionTerm && (_is_structured_marker(t) || t.f === phylo_interaction),
            rhs isa Tuple ? rhs : (rhs,))
    end
end

function _marginal_note(fit::DrmFit)
    m = fit.marginal
    (_fit_is_re_free(fit) || (m === :LA && fit.family isa Gaussian)) && return nothing
    desc = m === :LA && _has_structured_term(fit) ? "default integrator" :
           m === :LA      ? "default integrator, not the one-point Laplace drmTMB reports; " *
                            "`marginal = :Laplace` matches drmTMB" :
           m === :Laplace ? "one-point Laplace approximation, as drmTMB" :
           m === :VA      ? "variational ELBO, not a log-likelihood" :
           m === :AGHQ    ? "adaptive Gauss-Hermite quadrature" : "integrator"
    return "logLik (marginal :" * String(m) * ", " * desc * ")"
end

# `max|grad nll|` at the reported optimum, from the same producer `check_drm` uses (`max_abs_grad`,
# `grad_source`). Nothing is printed when no gradient could be produced, and a failure here never
# stops the fit from printing. Costs one gradient evaluation, only for fits whose optimiser did not converge.
function _final_gradient_note(io::IO, fit::DrmFit)
    g = try
        _check_max_abs_grad(fit)
    catch err
        err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
        return nothing
    end
    (g.source in (:none, :unavailable) || !isfinite(g.magnitude)) && return nothing
    println(io, "  final gradient: max|grad| = ", @sprintf("%.3e", g.magnitude),
            g.source === :finite ? " (central finite difference)" : "")
    return nothing
end

# Count random coefficients, not groups, covariance parameters or stored BLUPs.
# A labelled (1 + x | p | g) contributes two, just like (1 + x | g).
function _display_re_count(t)
    t isa FunctionTerm || return 0
    t.f === temporal && return 1
    t.f === phylo_interaction && return 1
    bar = _is_structured_marker(t) ? first(t.args) : t
    bar isa FunctionTerm && bar.f === (|) || return 0
    lhs = first(bar.args)
    lhs isa FunctionTerm && lhs.f === (|) && (lhs = first(lhs.args))
    terms = _re_coefficients(_implicit_re_intercept(lhs))
    return terms === nothing ? 1 : length(terms)
end

function _show_re_counts(io, f::Union{DrmFormula,BivariateDrmFormula})
    mu = sigma = 0
    for (p, rhs) in f.forms
        n = sum(_display_re_count, rhs isa Tuple ? rhs : (rhs,); init = 0)
        p in (:mu, :mu1, :mu2) && (mu += n)
        p in (:sigma, :sigma1, :sigma2) && (sigma += n)
    end
    mu > 0 && println(io, "  mu random-effect terms: ", mu)
    sigma > 0 && println(io, "  sigma random-effect terms: ", sigma)
    return nothing
end

function _show_fit_header(io, fit::DrmFit, family)
    fam = _family_name(family)
    family isa Binomial && (fam *= ", $(family.link) link")
    println(io, "Distributional regression fit (", fam, ")")
    # #1989: a failed fit's point estimates are not an optimum, so say so before printing them.
    fit.failed && println(io, "  FAILED FIT: the log-likelihood is non-finite, a failure sentinel or a ",
        "runaway value.\n  The estimates below are not valid; do not use this fit.")
    info = convergence_info(fit)
    status = info.convergence_status
    println(io, "  estimator = ", fit.estim_method, "   optimizer_code = ", info.optimizer_code)
    println(io, "  nobs = ", nobs(fit),
                "   logLik = ", @sprintf("%.4f", _display_loglik(fit)),
                "   convergence_status = ", status,
                "   converged = ", status === :converged)
    return status
end

function _show_estimates(io, labels, estimates)
    for (label, value) in zip(labels, estimates)
        println(io, "    ", label, "  ", @sprintf("%.4f", value))
    end
end

function Base.show(io::IO, ::MIME"text/plain", fit::DrmFit)
    report = fit.control_info
    skipped = fit.uncertainty === :skipped ||
              (report isa DRMControlReport && report.se in (:skipped, :discarded))
    se = skipped ? nothing : _display_se(fit)
    fixed_map = _is_fixed_prior_fit(fit) && fit.estim_method === :MAP
    status = _show_fit_header(io, fit, fit.family)
    skipped && println(io, "  standard errors: unavailable (skipped); point estimates only.")
    fixed_map && println(io, "  MAP fit; logLik is the data likelihood. ",
                         "Standard errors are local penalized curvature, and z/p values are withheld.")
    fit.estim_method === :MAP && !fixed_map && fit.penalty !== nothing &&
        println(io, "  Phylogenetic MAP penalty; logLik is the unpenalized data likelihood.")
    fit.formula isa Union{DrmFormula,BivariateDrmFormula} && _show_re_counts(io, fit.formula)
    mnote = _marginal_note(fit)
    mnote === nothing || println(io, "  ", mnote)
    haskey(fit.scales, :spatial_range) && println(io, "  Spatial range = ",
        @sprintf("%.4g", first(fit.scales[:spatial_range])),
        " (fixed at the median distance between sites, as drmTMB; not estimated)")
    # #949: show the trusted accessor; say so when the raw optimiser flag disagrees.
    (fit.converged && status !== :converged) && println(io, "  (the optimiser stopped normally, " *
        "but convergence_status is ", status, " -- see `convergence_status`)")
    # The final gradient norm of an optimiser that did not converge, so the reader sees how far from
    # stationary the reported point is. Printed only then: a converged fit's output is unchanged.
    fit.converged || _final_gradient_note(io, fit)
    _wald_withheld(fit) && println(io, "  Wald SEs withheld (homogeneous Toeplitz, as drmTMB): `sigma` is the " *
        "TOTAL within-series SD; use profile intervals for mean coefficients.")
    # #1193: no Wald SEs from an unconverged fit or a non-PD Hessian.
    if !skipped && !_wald_withheld(fit)
        why = _wald_unreliable(fit)
        why === nothing || println(io, "  Wald SEs withheld: ", why, ".\n",
            "  Std.Error, z and p are NaN; `stderror(fit)` still reports the Hessian values " *
            "(NaN at a flagged coordinate).")
    end

    # Residual SD on the RESPONSE scale + residual dof (issue #752). An R user
    # looks for these first: lm() prints both and drmTMB prints sigma. The value
    # is already computed (fit.scales[:sigma]); this only prints it.
    #
    # GATED TO Gaussian ON PURPOSE. The :sigma slot holds a SHAPE for Gamma and a
    # DISPERSION for NB2, so a "Residual SD" label there would be simply wrong.
    #
    # With a MODELLED σ there is no single residual SD -- it varies by observation
    # -- so the range is printed and labelled as varying rather than collapsing it
    # to one number the reader would take as "the" residual SD.
    if fit.family isa Gaussian && haskey(fit.scales, :sigma)
        sg = _on_used_rows(fit, fit.scales[:sigma])   # a row left out of the fit can hold NaN
        if !isempty(sg) && all(isfinite, sg)
            lo, hi = extrema(sg)
            # A single residual SD only when the fitted SDs are identical; a relative
            # tolerance collapsed small but genuinely varying SDs to the first row (W16D-07-F1).
            scale = fit.failed ? "response scale, failed fit: not a valid estimate" : "response scale"
            if hi == lo
                println(io, "  Residual SD (", scale, ") = ", @sprintf("%.4f", first(sg)),
                            "   dof_residual = ", dof_residual(fit))
            else
                println(io, "  Residual SD (", scale, ") varies with the σ model: ",
                            @sprintf("%.4f", lo), " to ", @sprintf("%.4f", hi),
                            "   dof_residual = ", dof_residual(fit))
            end
        end
    end

    # Pre-format every cell so column widths fit the actual content.
    fmt(x) = isfinite(x) ? @sprintf("%.4f", x) : (isnan(x) ? "NaN" : (x > 0 ? "Inf" : "-Inf"))
    fmtp(x) = isfinite(x) ? @sprintf("%.4g", x) : "NaN"
    headers = ("Coef.", "Std.Error", "z", "Pr(>|z|)")

    for ((p, r), (_, nms)) in zip(fit.blocks, fit.coefnames)
        println(io)
        println(io, _block_title(p), fit.failed ? " [failed fit: not valid estimates]" : "", ":")
        # One line per note, so nothing wraps in a 78-column code block (the book's
        # width; requested by the stats-hours lane 2026-09-06).
        for note in (fixed_map || skipped ? () : _block_null_note(p))
            println(io, "  ", note)
        end
        # #969: flag the Student ν Gaussian-limit boundary under the `nu` block.
        if p === :nu && _student_nu_boundary(fit) !== nothing
            println(io, "  boundary (limit): 1/ν < ", _STUDENT_NU_BOUNDARY_INV,
                    " (Gaussian limit); these Std.Error / z / p values are not valid,")
            println(io, "  a Std.Error of 0 means 'not computable'. Compare with Gaussian() by a 0.5χ²₀ + 0.5χ²₁ LRT.")
        end
        # Refs #2070: flag the Student ν finite-variance lower boundary under the `nu` block.
        if p === :nu && _student_nu_lower_boundary(fit) !== nothing
            println(io, "  boundary (limit): ν → 2⁺ (ν − 2 < ", _STUDENT_NU_LOWER_BOUNDARY_EXCESS,
                    ", finite-variance boundary); published ν is kept > 2 (nextfloat(2.0) on Float64 underflow),")
            println(io, "  response variance σ²·ν/(ν − 2) diverges and these Std.Error / z / p values are not valid.")
        end
        if skipped
            _show_estimates(io, nms, view(fit.theta, r))
            continue
        end
        # Build the rows for this block.
        labels = String[]; c1 = String[]; c2 = String[]; c3 = String[]; c4 = String[]
        for (j, idx) in enumerate(r)
            est = fit.theta[idx]
            s = se[idx]
            z, pval = fixed_map ? (NaN, NaN) : _wald_zp(p, est, s)
            push!(labels, nms[j])
            push!(c1, fmt(est)); push!(c2, fmt(s)); push!(c3, fmt(z)); push!(c4, fmtp(pval))
        end
        # Column widths: header vs widest cell, right-aligned numerics.
        wlab = maximum(length, labels; init = 0)
        w1 = max(length(headers[1]), maximum(length, c1; init = 0))
        w2 = max(length(headers[2]), maximum(length, c2; init = 0))
        w3 = max(length(headers[3]), maximum(length, c3; init = 0))
        w4 = max(length(headers[4]), maximum(length, c4; init = 0))
        println(io, "  ", rpad("", wlab), "  ",
                    lpad(headers[1], w1), "  ", lpad(headers[2], w2), "  ",
                    lpad(headers[3], w3), "  ", lpad(headers[4], w4))
        for j in eachindex(labels)
            println(io, "  ", rpad(labels[j], wlab), "  ",
                        lpad(c1[j], w1), "  ", lpad(c2[j], w2), "  ",
                        lpad(c3[j], w3), "  ", lpad(c4[j], w4))
        end
    end
    return nothing
end

"""
    summary(fit::DrmFit)

Coefficient table for a fitted model — the DRModels.jl analogue of drmTMB's `summary()`.
Returns the same `CoefTable` as [`coeftable`](@ref). Fixed-prior MAP fits
withhold z, p and interval columns; their SEs describe local penalized curvature.
"""
Base.summary(fit::DrmFit) = coeftable(fit)

"""
    coeftable(fit::DrmFit; level = 0.95) -> StatsBase.CoefTable

Coefficient table across every parameter block: columns Estimate,
Std.Error, z, Pr(>|z|), and a `level` confidence interval (Lower/Upper). Values
are on each block's working scale (μ on the response scale; σ on log σ; ρ12 on
atanh ρ12; random-effect SDs on log σ_b). Row names are prefixed with the block
(e.g. `"mu: (Intercept)"`) so they stay unique across blocks.

The `z` and `Pr(>|z|)` columns are the Wald `z = Estimate / Std.Error` and its
two-sided normal p-value for rows with a finite standard error, except on
fixed-prior MAP fits where z, p and interval columns are withheld. The
null is always "coefficient = 0 **on the working scale** of that block":

| block | null tested by the z and p columns |
|:------|:--------------------------------|
| `:mu`, `:mu1`, `:mu2` | coefficient = 0 |
| `:rho12` | atanh ρ12 = 0, i.e. ρ12 = 0 |
| `:sigma`, `:sigma1`, `:sigma2` | coefficient = 0 on log σ: an intercept tests σ = 1 (unit-dependent), a slope tests equal dispersion |
| `:resd`, `:resid` | `log σ_b = 0`, i.e. `σ_b = 1` — **not** the `σ_b = 0` variance boundary |
| `:recov`, `:phylocov` | Cholesky entry = 0 (no single interpretable null) |

The table object carries no statement of these nulls (`show(fit)` prints them
under each block heading). To test a variance component against 0 use a
boundary-corrected likelihood-ratio test (`lrt_boundary`), not the `:resd`
row. A boundary / singular direction (non-finite SE) reports `NaN` z / p rather
than a spurious `z = 0, p = 1`.

When the fit is not converged ([`is_converged`](@ref) is `false`) or its Hessian
is not positive definite, the Std.Error, z, p and interval columns are all `NaN`
(#1193), as drmTMB refuses `vcov()` there; `show(fit)` prints the reason.
[`stderror`](@ref) and `vcov` still return the Hessian-based values.
"""
function coeftable(fit::DrmFit; level::Real = 0.95)
    level = _validate_ci_level(level; what="coeftable")
    se = _display_se(fit)
    z = quantile(Normal(), 1 - (1 - level) / 2)
    est = Float64[]; ses = Float64[]; zs = Float64[]; ps = Float64[]
    lo = Float64[]; hi = Float64[]; rownms = String[]
    fixed_map = _is_fixed_prior_fit(fit) && fit.estim_method === :MAP
    for ((p, r), (_, nms)) in zip(fit.blocks, fit.coefnames)
        for (j, idx) in enumerate(r)
            e = fit.theta[idx]; s = se[idx]
            zval, pval = fixed_map ? (NaN, NaN) : _wald_zp(p, e, s)
            push!(est, e); push!(ses, s); push!(zs, zval)
            push!(ps, pval)
            push!(lo, fixed_map ? NaN : e - z * s); push!(hi, fixed_map ? NaN : e + z * s)
            push!(rownms, string(p, ": ", nms[j]))
        end
    end
    # Preserve fractional confidence levels without adding decimals to e.g. 95%.
    pct = 100 * level
    lvl = @sprintf("%.15g", pct)
    lvl == "100" && (lvl = string(pct))  # avoid rounding a near-unit level up
    colnms = ["Estimate", "Std.Error", "z", "Pr(>|z|)", "Lower $lvl%", "Upper $lvl%"]
    mat = hcat(est, ses, zs, ps, lo, hi)
    return CoefTable(mat, colnms, rownms, 4, 3)   # pvalcol = 4, teststatcol = 3
end
