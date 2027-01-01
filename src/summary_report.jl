# Keep the default CoefTable independent of this snapshot. Rendering the snapshot
# never evaluates the objective or accesses the training data again.
struct _DrmSummary{T}
    fields::T
end
Base.propertynames(s::_DrmSummary, private::Bool = false) = propertynames(getfield(s, :fields))
Base.getproperty(s::_DrmSummary, key::Symbol) = getproperty(getfield(s, :fields), key)

function _summary_parameter(component, dpar, term, parm, estimate;
                            se = NaN, limits = (NaN, NaN), target = nothing,
                            note = "derived_target")
    ready = target !== nothing && target.profile_ready
    reason = target === nothing ? note : ready ? "ready" : target.profile_note
    return (; component, dpar, term, parm, estimate, std_error = isfinite(se) ? se : NaN,
            minimum = limits[1], maximum = limits[2], scale = :response,
            profile_ready = ready, profile_note = reason)
end

function _summary_distribution(fit, se, targets)
    coefficients, direct, ranges = NamedTuple[], NamedTuple[], NamedTuple[]
    forms = fit.formula === nothing ? Dict() : Dict(fit.formula.forms)
    for ((p, indices), (_, names)) in zip(fit.blocks, fit.coefnames)
        sdmodel = startswith(String(p), "sd") && !_is_intercept_only_sd_block(fit, p)
        p in (:mu, :resid, _UNIVARIATE_DPARS..., _BIVARIATE_DPARS...) || sdmodel || continue
        dpar = p === :resid ? :sigma : sdmodel ? Symbol(_sd_block_label(fit, p)) : p
        for (i, term) in zip(indices, names)
            push!(coefficients, (; parm = "$dpar:$term", dpar, term,
                                 estimate = fit.theta[i], std_error = se[i]))
        end
        dpar in (:mu, :mu1, :mu2) && continue
        component = dpar === :rho12 ? "residual-correlation" :
                    dpar === :nu ? "shape" : sdmodel ? "random-effect-sd" :
                    dpar in (:zi, :hu, :zoi, :coi) ? "probability" : "distributional-scale"
        scalar = (names == ["(Intercept)"] || p === :resid) &&
                 dpar in (:sigma, :sigma1, :sigma2, :rho12) &&
                 !(haskey(forms, dpar) && _rhs_has_random_term(forms[dpar]))
        if scalar
            i = only(indices)
            # A known sampling variance may be included in scales[:sigma].
            # The direct parameter is the model SD before that addition.
            if dpar === :rho12
                guard = _rho12_guard(fit)
                value = guard * tanh(fit.theta[i])
                derivative = guard * (1 - tanh(fit.theta[i])^2)
            else
                value = derivative = exp(fit.theta[i])
            end
            push!(direct, _summary_parameter(component, dpar, "(constant)", String(dpar), value;
                se = _is_temporal_fit(fit) ? NaN : derivative * se[i], target = targets[i]))
        else
            values = _fitted_row_parameter(fit, p, nobs(fit))
            (values === nothing || isempty(values)) && continue
            note = dpar in (:sigma, :sigma1, :sigma2, :rho12) ? "use_confint_newdata" : "fitted_range_only"
            push!(ranges, _summary_parameter(component, dpar, "fitted range", "fitted:$dpar",
                mean(values); limits = extrema(values), note))
        end
    end
    return coefficients, direct, ranges
end

# Decode the axes of vc(fit) separately from the residual correlation rho12.
function _summary_axes(fit, group, q)
    if fit.ranef isa NamedTuple && haskey(fit.ranef, :Sigma_a)
        return fit.ranef.axes, fill("(Intercept)", q), get(fit.ranef, :structured_type, :phylo)
    elseif _is_biv_ordinary_re_fit(fit) || _is_biv_sigma_re_fit(fit)
        return _is_biv_sigma_re_fit(fit) ? [:sigma1, :sigma2] : [:mu1, :mu2],
               fill("(Intercept)", q), :group
    elseif _twin_recov_spans_sigma(fit)
        return [:mu, :sigma], fill("(Intercept)", q), :group
    end
    labels = ["(Intercept)"; ["slope$i" for i in 1:q-1]]
    if fit.formula isa DrmFormula
        rhs = _formula_mu_rhs(fit.formula)
        for t in (rhs isa Tuple ? rhs : (rhs,))
            t isa FunctionTerm && t.f === (|) || continue
            lhs, g = t.args
            g isa Term && g.sym === group && lhs isa FunctionTerm && lhs.f === (+) || continue
            slopes = [String(v.sym) for v in lhs.args if v isa Term]
            length(slopes) == q - 1 && (labels[2:end] = slopes)
        end
    end
    return fill(:mu, q), labels, :group
end

# Delta method for the ordinary intercept/slope Cholesky block. L21 affects
# both the slope SD and the correlation, so use the full covariance of L.
function _summary_pair_se(fit, group, se)
    names = _block_names(fit, :recov)
    names == ["$group:L11", "$group:L22", "$group:L21"] || return nothing
    idx = Dict(fit.blocks)[:recov]
    all(isfinite, se[idx]) || return nothing
    J = ForwardDiff.jacobian(fit.theta[idx]) do t
        sd = hypot(exp(t[2]), t[3])
        [exp(t[1]), sd, t[3] / sd]
    end
    return map(_boundary_se, diag(J * fit.vcov[idx, idx] * J'))
end

function _summary_random!(parameters, fit, se, targets)
    covariance = NamedTuple[]
    intercepts = NamedTuple[]
    if _has_sd_regression_block(fit) && _split_logsd_decode(fit) === nothing &&
       _corr_theta_decode(fit) === nothing
        return covariance, intercepts
    end
    matrices = vc(fit)
    for group in sort!(collect(keys(matrices)))
        V = matrices[group]
        q = size(V, 1)
        if q == 1
            name = String(group)
            dpar = _is_logsigma_re(fit, name) ? :sigma : :mu
            key = _canonical_resd_name(fit, name)
            kind, g = key == name ? ("iid", name) : split(key, ':'; limit = 2)
            dpar === :sigma && (g = replace(g, r"_logsigma$" => ""))
            parts = split(g, ':'; limit = 2)
            lhs = length(parts) == 2 ? "0 + $(parts[2])" : "1"
            term = (kind == "iid" ? "" : kind) * "($lhs | $(first(parts)))"
            j = findfirst(==(name), _block_names(fit, :resd))
            i = j === nothing ? nothing : Dict(fit.blocks)[:resd][j]
            sd = sqrt(V[1,1])
            if dpar === :mu && lhs == "1"
                level = kind == "iid" ? :group : kind == "phylo" ? :phylogenetic : Symbol(kind)
                push!(intercepts, (; level, group = Symbol(first(parts)), term, estimate = sd))
            end
            push!(parameters, _summary_parameter("random-effect-sd", dpar, term, "sd:$dpar:$term", sd;
                target = i === nothing ? nothing : targets[i],
                se = i === nothing || _is_temporal_fit(fit) ? NaN : sd * se[i]))
            continue
        end
        dpars, labels, level = _summary_axes(fit, group, q)
        sds = sqrt.(diag(V))
        errors = q == 2 ? _summary_pair_se(fit, group, se) : nothing
        lhs = join(["1"; labels[2:end]], " + ")
        prefix = level === :group ? "" : String(level)
        terms = all(==(:mu), dpars) ? ["($lhs | $group):$l" for l in labels] :
                fill("$prefix(1 | $group)", q)
        for i in 1:q
            push!(parameters, _summary_parameter("random-effect-sd", dpars[i], terms[i],
                "sd:$(dpars[i]):$(terms[i])", sds[i]; se = errors === nothing ? NaN : errors[i]))
        end
        for i in 1:q-1, j in i+1:q
            a, b = dpars[i], dpars[j]
            from, to = labels[i], labels[j]
            dpar = a === b ? a : Symbol(a, "_", b)
            term = a === b ? "cor($from,$to | $group)" : "cor($a,$b | $group)"
            cor = clamp(V[i,j] / (sds[i] * sds[j]), -1.0, 1.0)
            parm = "cor:$dpar:$term"
            push!(parameters, _summary_parameter("random-effect-correlation", dpar, term, parm, cor;
                se = errors === nothing ? NaN : errors[3]))
            push!(covariance, (; level, group, from_dpar = a, to_dpar = b, from_coef = from,
                to_coef = to, parameter = term, correlation_target = parm, correlation = cor,
                from_sd = sds[i], to_sd = sds[j], from_variance = V[i,i], to_variance = V[j,j],
                covariance = V[i,j], covariance_conf_status = :not_requested))
        end
    end
    return covariance, intercepts
end

function _summary_derived(fit, parameters, intercepts)
    rows = NamedTuple[]
    fit.family isa Gaussian && haskey(fit.means, :mu) && !fit.failed || return rows, nothing
    idx = findfirst(r -> r.parm == "sigma", parameters)
    idx === nothing && return rows, "A single residual variance is unavailable for this sigma model."
    _is_temporal_fit(fit) && return rows, nothing
    sigma = parameters[idx].estimate
    # These are shares of the total variance across ALL mean components.
    # A random slope has no single variance contribution across observations.
    isempty(intercepts) && return rows, nothing
    nmean = count(r -> r.component == "random-effect-sd" && r.dpar === :mu, parameters)
    nmean == length(intercepts) || return rows, nothing
    total = sigma^2 + sum(r -> r.estimate^2, intercepts)
    isfinite(total) && total > 0 || return rows, nothing
    for row in intercepts
        (; level, group) = row
        level in (:group, :phylogenetic) || continue
        quantity = level === :group ? :total_variance_share : :phylo_total_variance_share
        push!(rows, (; quantity, level, group, dpar = :mu, term = row.term,
            estimate = row.estimate^2 / total, random_effect_sd = row.estimate,
            random_effect_variance = row.estimate^2, residual_sd = sigma,
            residual_variance = sigma^2, scale = :response, parm = "derived:$quantity($group)",
            target_type = :derived, profile_ready = false, profile_note = "derived_target",
            conf_low = NaN, conf_high = NaN, conf_method = nothing, conf_status = :not_requested))
    end
    return rows, nothing
end

function _summary_by_dpar(rows, component)
    result = Dict{Symbol,Dict{String,Float64}}()
    for r in rows
        r.component == component && r.term != "fitted range" || continue
        get!(Dict{String,Float64}, result, r.dpar)[r.term] = r.estimate
    end
    return result
end

function _drmtmb_summary(fit)
    info = convergence_info(fit)
    se = map(x -> isfinite(x) ? x : NaN, _display_se(fit))
    targets = Dict(r.index => r for r in profile_targets(fit))
    coefficients, parameters, ranges = _summary_distribution(fit, se, targets)
    covariance, intercepts = _summary_random!(parameters, fit, se, targets)
    temporal = _is_temporal_fit(fit)
    if temporal
        t = temporal_parameters(fit)
        if t.structure === :homtoep
            for (lag, value) in enumerate(t.cor)
                push!(parameters, _summary_parameter("temporal-correlation", :temporal,
                    "lag $lag", "temporal:lag$lag", value; note = "point_only"))
            end
        else
            decay = t.structure === :ou
            parm = decay ? "decay" : "phi"
            push!(parameters, _summary_parameter(decay ? "temporal-decay" : "random-effect-correlation",
                :temporal, parm, "temporal:$parm", decay ? t.decay : t.phi; note = "point_only"))
        end
    end
    append!(parameters, ranges)
    derived, derived_message = _summary_derived(fit, parameters, intercepts)
    ordinal = isempty(_block_names(fit, :cutpoints)) ? nothing :
              (cutpoints = _cumulative_cuts(coef(fit, :cutpoints)),)
    reml = fit.estim_method === :REML
    fixed_map = _is_fixed_prior_fit(fit) && fit.estim_method === :MAP
    # se=false can skip the Hessian or discard a covariance after fitting.
    disabled = fit.control_info isa DRMControlReport && fit.control_info.se in (:skipped, :discarded)
    status = disabled ? :skipped : fit.uncertainty !== :ok ? fit.uncertainty :
             all(isnan, se) ? :unavailable : any(isnan, se) ? :partial : :ok
    uncertainty = (; status, se = any(isfinite, se), message = status === :ok ? nothing :
        "Standard errors: $status. Unavailable entries are shown as NA.")
    return _DrmSummary((; call = fit.formula, family = fit.family, nobs = nobs(fit),
        coefficients, parameters, covariance, derived, derived_message,
        sdpars = _summary_by_dpar(parameters, "random-effect-sd"),
        corpars = _summary_by_dpar(parameters, "random-effect-correlation"),
        decaypars = _summary_by_dpar(parameters, "temporal-decay"), ordinal, uncertainty,
        logLik = _display_loglik(fit), mspl = nothing, estimator = fit.estim_method,
        estimator_exact = reml && fit.family isa Gaussian && fit.marginal === :LA ? true : missing,
        se_convention = reml ? :julia : missing,
        convergence_status = info.convergence_status, converged = info.converged,
        boundary_params = info.boundary_params, pd_hessian = info.pd_hessian,
        max_gradient = info.max_gradient, convergence = info.optimizer_code,
        convergence_message = info.optimizer_message, conf_int = false, conf_level = NaN,
        conf_method = nothing, confint = nothing, temporal_parameters_point_only = temporal,
        covariance_interpretation = fixed_map ? :local_penalized_curvature : nothing,
        marginal_note = _marginal_note(fit), failed = fit.failed))
end

_summary_number(x) = isfinite(x) ? @sprintf("%.6g", x) : "NA"

function _summary_table(io, rows, columns)
    isempty(rows) && return
    fmt(x) = x isa Real ? _summary_number(x) : string(x)
    cells = [[fmt(getproperty(row, k)) for k in columns] for row in rows]
    headings = string.(collect(columns))
    widths = [max(textwidth(h), maximum(r -> textwidth(r[i]), cells)) for (i, h) in enumerate(headings)]
    for row in Iterators.flatten(([headings], cells))
        println(io, join((i == 1 ? rpad(s, widths[i]) : lpad(s, widths[i]) for (i, s) in enumerate(row)), "  "))
    end
end

Base.show(io::IO, ::MIME"text/plain", s::_DrmSummary) = show(io, s)
function Base.show(io::IO, s::_DrmSummary)
    println(io, "<summary.drmTMB>  ", _family_name(s.family), "  nobs: ", s.nobs)
    println(io, "estimator: ", s.estimator, s.estimator_exact === true ? " (exact restricted likelihood)" : "")
    s.failed && println(io, "FAILED FIT: estimates are invalid.")
    s.se_convention === :julia && println(io, "REML mean standard errors use the Julia convention.")
    s.covariance_interpretation === nothing || println(io, "Standard errors describe local penalized curvature.")
    s.uncertainty.message === nothing || println(io, s.uncertainty.message)
    any(r -> r.dpar === :rho12, s.coefficients) &&
        println(io, "rho12 coefficients use the Fisher-z link. The parameter table gives residual correlations.")
    _summary_table(io, s.coefficients, (:parm, :estimate, :std_error))
    if !isempty(s.parameters)
        println(io, "\nDistributional, random-effect, scale, and correlation parameters:")
        cols = (:parm, :estimate, :std_error)
        any(r -> isfinite(r.minimum), s.parameters) && (cols = (cols..., :minimum, :maximum))
        _summary_table(io, s.parameters, (:component, cols..., :scale))
        s.temporal_parameters_point_only && println(io, "Temporal parameters are point estimates only.")
    end
    if !isempty(s.covariance)
        println(io, "\nRandom-effect covariance summaries:")
        _summary_table(io, s.covariance, (:level, :group, :parameter, :correlation, :from_sd, :to_sd, :covariance))
    end
    if !isempty(s.derived)
        println(io, "\nDerived summaries:")
        _summary_table(io, s.derived, (:parm, :estimate, :random_effect_variance, :residual_variance))
    elseif s.derived_message !== nothing
        println(io, "Derived summaries: ", s.derived_message)
    end
    s.ordinal === nothing || println(io, "Ordinal cutpoints: ", s.ordinal.cutpoints)
    s.marginal_note === nothing || println(io, s.marginal_note)
    println(io, "logLik: ", _summary_number(s.logLik))
    println(io, "convergence_status: ", s.convergence_status)
    isempty(s.boundary_params) || println(io, "boundary_params: ", s.boundary_params)
    s.converged || s.failed || println(io, "Treat the estimates with caution. See check_drm(fit).")
    print(io, "convergence: ", s.convergence, " (", s.convergence_message, ")")
end
