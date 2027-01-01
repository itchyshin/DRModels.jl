# joint_missing_betabinomial.jl — exact joint likelihood for one missing
# beta-binomial (success / trials) predictor, as drmTMB's
# `impute_model(success ~ z, family = beta_binomial(), trials = trials)`.
#
# Contract (mirrors drmTMB `mi_family == 12`):
#   * the response mean uses the success PROPORTION  x_i = k_i / n_i  as its
#     `mi(x)` covariate:   y_i | x_i ~ N(a_i + b * x_i, sigma_i^2);
#   * the predictor model is  k_i ~ BetaBinomial(n_i, mu_i, phi),
#     logit(mu_i) = Xpredictor_i * alpha,  phi = 1 / sigma_bb^2, with ONE
#     overdispersion sigma_bb (coordinate kappa = log sigma_bb);
#   * a row with a missing success count has its x integrated by the exact
#     finite sum over k = 0..n_i (no quadrature error, no random effects);
#   * a row with the success count observed contributes log BB(k_i | n_i, ...)
#     plus the Gaussian response density when y_i is observed;
#   * a row with both missing contributes 0 (the predictor model integrates to 1).
#
# Raw parameter order: `beta, b, delta, alpha, kappa`, the same as the Gaussian
# predictor kernel (kappa there is log tau, the predictor SD).  The BetaBinomial
# log-pmf is the verified `_betabinomial_logit_ll` of betabinomial.jl.

"""Tag for the prepared beta-binomial-predictor kernel."""
struct PreparedJointBetaBinomial end

# drmTMB refuses trial counts above this (its first slice needs a support of
# 0:max(trials) per missing row); the same bound keeps the finite sum small.
const _BBJ_MAX_TRIALS = 2000

"""
    PreparedJointBetaBinomialModel

Validated, formula-free input for a Gaussian response with one potentially
missing beta-binomial predictor.  `successes[i]` is `missing` exactly when the
predictor is missing; `trials` is complete.  `x` is the success proportion
`successes / trials` (`missing` where the count is missing).  `Xmu` excludes the
predictor; its coefficient is the separate `b` coordinate in the fixed parameter
order `beta, b, delta, alpha, kappa`.
"""
struct PreparedJointBetaBinomialModel
    predictor::Symbol
    y::Vector{Union{Missing,Float64}}
    x::Vector{Union{Missing,Float64}}
    successes::Vector{Union{Missing,Int}}
    trials::Vector{Int}
    Xmu::Matrix{Float64}
    Xsigma::Matrix{Float64}
    Xpredictor::Matrix{Float64}
    mu_names::Vector{String}
    sigma_names::Vector{String}
    predictor_names::Vector{String}
    original_row::Vector{Int}
    row_state::Vector{Symbol}
    observed_y::BitVector
    observed_x::BitVector
end

"""
    PreparedJointBetaBinomialFit

Result wrapper for the prepared beta-binomial-predictor kernel; the analogue of
[`PreparedJointFit`](@ref). `fit` is a normal `DrmFit`.
"""
struct PreparedJointBetaBinomialFit
    fit::DrmFit
    prepared::PreparedJointBetaBinomialModel
    metadata::JointMissingMetadata
end

"""
    prepared_joint_betabinomial_model(y, successes, trials, Xmu, Xsigma, Xpredictor;
                                      mu_names, sigma_names, predictor_names, original_row)

Construct a complete-design, original-row-preserving prepared model.
Missingness is permitted only in `y` and `successes`; `trials` must be complete
positive integers (at most $(_BBJ_MAX_TRIALS)) and an observed success count
must lie in `0:trials`.
"""
function prepared_joint_betabinomial_model(y, successes, trials, Xmu, Xsigma, Xpredictor;
                                           mu_names = ["mu[$j]" for j in 1:size(Xmu, 2)],
                                           sigma_names = ["sigma[$j]" for j in 1:size(Xsigma, 2)],
                                           predictor_names = ["x[$j]" for j in 1:size(Xpredictor, 2)],
                                           original_row = collect(eachindex(y)))
    n = length(y)
    n > 0 || throw(ArgumentError("prepared joint data must contain at least one row"))
    length(successes) == n && length(trials) == n ||
        throw(ArgumentError("y, successes and trials must have equal length"))
    yy = Union{Missing,Float64}[_joint_float_or_missing(v, "y") for v in y]
    tol = sqrt(eps(Float64))
    nn = Vector{Int}(undef, n)
    for i in 1:n
        v = trials[i]
        v isa Real && isfinite(v) && v >= 1 && abs(v - round(v)) <= tol ||
            throw(ArgumentError("trials must be complete positive integers"))
        nn[i] = Int(round(v))
    end
    maximum(nn) <= _BBJ_MAX_TRIALS || throw(ArgumentError(
        "the largest trial count is $(maximum(nn)); the beta-binomial predictor route supports at most $(_BBJ_MAX_TRIALS)"))
    kk = Vector{Union{Missing,Int}}(undef, n)
    xx = Vector{Union{Missing,Float64}}(undef, n)
    for i in 1:n
        v = successes[i]
        if v === missing
            kk[i] = missing
            xx[i] = missing
            continue
        end
        v isa Real && isfinite(v) && abs(v - round(v)) <= tol && 0 <= v <= nn[i] ||
            throw(ArgumentError("Beta-binomial missing-predictor models require observed success counts between 0 and the trial count"))
        kk[i] = Int(round(v))
        xx[i] = kk[i] / nn[i]
    end
    Xμ = _joint_matrix(Xmu, n, "Xmu")
    Xσ = _joint_matrix(Xsigma, n, "Xsigma")
    Xx = _joint_matrix(Xpredictor, n, "Xpredictor")
    rows = Int.(collect(original_row))
    length(rows) == n || throw(ArgumentError("original_row must have $n entries"))
    all(>(0), rows) || throw(ArgumentError("original_row must be positive"))
    length(unique(rows)) == n || throw(ArgumentError("original_row must be unique"))
    obs_y = BitVector(v !== missing for v in yy)
    obs_x = BitVector(v !== missing for v in kk)
    state = Vector{Symbol}(undef, n)
    @inbounds for i in 1:n
        state[i] = obs_x[i] ? (obs_y[i] ? :complete : :x_observed_y_missing) :
                   (obs_y[i] ? :x_missing_y_observed : :both_missing)
    end
    mu_labels = _joint_names(mu_names, size(Xμ, 2), "mu_names")
    "mi(x)" in mu_labels && throw(ArgumentError("mu_names may not contain reserved appended name mi(x)"))
    return PreparedJointBetaBinomialModel(:betabinomial, yy, xx, kk, nn, Xμ, Xσ, Xx, mu_labels,
                                          _joint_names(sigma_names, size(Xσ, 2), "sigma_names"),
                                          _joint_names(predictor_names, size(Xx, 2), "predictor_names"),
                                          rows, state, obs_y, obs_x)
end

_bbj_nbeta(m::PreparedJointBetaBinomialModel) = size(m.Xmu, 2)
_bbj_ndelta(m::PreparedJointBetaBinomialModel) = size(m.Xsigma, 2)
_bbj_nalpha(m::PreparedJointBetaBinomialModel) = size(m.Xpredictor, 2)
_bbj_ntheta(m::PreparedJointBetaBinomialModel) = _bbj_nbeta(m) + 1 + _bbj_ndelta(m) + _bbj_nalpha(m) + 1

function _bbj_linear_predictors(model::PreparedJointBetaBinomialModel, theta::AbstractVector)
    length(theta) == _bbj_ntheta(model) ||
        throw(ArgumentError("theta has length $(length(theta)); expected $(_bbj_ntheta(model))"))
    all(isfinite, theta) || throw(ArgumentError("theta contains a non-finite value"))
    p = _bbj_nbeta(model)
    r = _bbj_ndelta(model)
    q = _bbj_nalpha(model)
    beta = @view theta[1:p]
    b = theta[p + 1]
    delta = @view theta[(p + 2):(p + 1 + r)]
    alpha = @view theta[(p + 2 + r):(p + 1 + r + q)]
    kappa = theta[end]
    return model.Xmu * beta, b, model.Xsigma * delta, model.Xpredictor * alpha, kappa
end

function _bbj_logsumexp(v::AbstractVector)
    m = maximum(v)
    return m + log(sum(exp.(v .- m)))
end

# log BB(k | n_i, logit eta_i, phi) + log N(y_i | a_i + b k / n_i, sigma_i) for
# k = 0, ..., n_i: the unnormalised log posterior weights of a row with the
# success count missing and the response observed.
function _bbj_log_terms(model::PreparedJointBetaBinomialModel, i::Int, a_i, b, sigma_i, eta_i, phi, ::Type{T}) where {T}
    n = model.trials[i]
    terms = Vector{T}(undef, n + 1)
    for k in 0:n
        terms[k + 1] = _betabinomial_logit_ll(Float64(n), Float64(k), eta_i, phi) +
            _joint_logpdf_normal(model.y[i], a_i + b * (k / n), sigma_i)
    end
    return terms
end

"""
    prepared_joint_betabinomial_rowloglik(model, theta)

Exact marginal log-likelihood contributions in original prepared-row order. A
missing success count is integrated by the finite sum over `0:trials`, with
log-sum-exp stabilisation.
"""
function prepared_joint_betabinomial_rowloglik(model::PreparedJointBetaBinomialModel, theta::AbstractVector)
    a, b, log_sigma, eta_x, kappa = _bbj_linear_predictors(model, theta)
    T = promote_type(eltype(theta), Float64)
    phi = exp(-2 * kappa)
    result = Vector{T}(undef, length(model.y))
    @inbounds for i in eachindex(result)
        sigma = exp(log_sigma[i])
        state = model.row_state[i]
        if state === :complete
            n = model.trials[i]
            k = model.successes[i]
            result[i] = _betabinomial_logit_ll(Float64(n), Float64(k), eta_x[i], phi) +
                _joint_logpdf_normal(model.y[i], a[i] + b * model.x[i], sigma)
        elseif state === :x_observed_y_missing
            result[i] = _betabinomial_logit_ll(Float64(model.trials[i]), Float64(model.successes[i]), eta_x[i], phi)
        elseif state === :x_missing_y_observed
            result[i] = _bbj_logsumexp(_bbj_log_terms(model, i, a[i], b, sigma, eta_x[i], phi, T))
        else
            result[i] = zero(T)
        end
    end
    return result
end

prepared_joint_betabinomial_nll(model::PreparedJointBetaBinomialModel, theta::AbstractVector) =
    -sum(prepared_joint_betabinomial_rowloglik(model, theta))

"""
    prepared_joint_betabinomial_conditional_moments(model, theta)

Named vectors `(mean, variance, status)` for the success proportion `x = k / n`
conditional on the available row data, in original prepared-row order. A row
with the response observed uses the exact posterior over `k = 0:n`; a row with
no data on `x` or `y` uses the beta-binomial prior (mean `mu`, variance
`mu (1 - mu) (n + phi) / (n (1 + phi))`).
"""
function prepared_joint_betabinomial_conditional_moments(model::PreparedJointBetaBinomialModel, theta::AbstractVector)
    a, b, log_sigma, eta_x, kappa = _bbj_linear_predictors(model, theta)
    T = promote_type(eltype(theta), Float64)
    phi = exp(-2 * kappa)
    n_rows = length(model.y)
    xmean = Vector{T}(undef, n_rows)
    xvar = Vector{T}(undef, n_rows)
    status = Vector{Symbol}(undef, n_rows)
    @inbounds for i in 1:n_rows
        state = model.row_state[i]
        n = model.trials[i]
        if state === :complete || state === :x_observed_y_missing
            xmean[i] = model.x[i]
            xvar[i] = zero(T)
            status[i] = :observed
        elseif state === :x_missing_y_observed
            sigma = exp(log_sigma[i])
            terms = _bbj_log_terms(model, i, a[i], b, sigma, eta_x[i], phi, T)
            lse = _bbj_logsumexp(terms)
            m1 = zero(T)
            for k in 0:n
                m1 += exp(terms[k + 1] - lse) * (k / n)
            end
            v = zero(T)
            for k in 0:n
                v += exp(terms[k + 1] - lse) * ((k / n) - m1)^2
            end
            xmean[i] = m1
            xvar[i] = v
            status[i] = :betabinomial_posterior
        else
            mu = _logistic(eta_x[i])
            xmean[i] = mu
            xvar[i] = mu * (1 - mu) * (n + phi) / (n * (1 + phi))
            status[i] = :predictor_only
        end
    end
    return (mean = xmean, variance = xvar, status = status)
end

"""A finite, neutral initial parameter vector in the documented fixed order."""
function prepared_joint_betabinomial_initial(model::PreparedJointBetaBinomialModel)
    theta = zeros(Float64, _bbj_ntheta(model))
    p = _bbj_nbeta(model)
    r = _bbj_ndelta(model)
    q = _bbj_nalpha(model)
    observed = findall(model.observed_y .& model.observed_x)
    if !isempty(observed)
        X = hcat(model.Xmu[observed, :], Float64[model.x[i] for i in observed])
        response = Float64[model.y[i] for i in observed]
        coeff = try
            X \ response
        catch _e
            _e isa InterruptException && rethrow()
            zeros(size(X, 2))
        end
        theta[1:length(coeff)] .= coeff
        residual = response - X * coeff
        residual_sd = length(residual) > 1 ? std(residual) : 1.0
        theta[p + 2] = log(isfinite(residual_sd) && residual_sd > sqrt(eps(Float64)) ?
                           residual_sd : sqrt(eps(Float64)))
    end
    # Predictor model: an all-ones column starts at the pooled observed logit.
    obs_x = findall(model.observed_x)
    total_trials = sum(model.trials[i] for i in obs_x)
    pbar = clamp(sum(model.successes[i] for i in obs_x) / total_trials, 0.01, 0.99)
    for j in 1:q
        if all(==(1.0), @view model.Xpredictor[:, j])
            theta[p + 1 + r + j] = log(pbar / (1 - pbar))
            break
        end
    end
    theta[end] = log(0.35)   # drmTMB's fallback start for the overdispersion SD
    return theta
end

function _bbj_copy_model(model::PreparedJointBetaBinomialModel)
    return PreparedJointBetaBinomialModel(model.predictor, copy(model.y), copy(model.x),
        copy(model.successes), copy(model.trials), copy(model.Xmu), copy(model.Xsigma),
        copy(model.Xpredictor), copy(model.mu_names), copy(model.sigma_names),
        copy(model.predictor_names), copy(model.original_row), copy(model.row_state),
        copy(model.observed_y), copy(model.observed_x))
end

"""
    fit_prepared_joint_betabinomial(model; initial = prepared_joint_betabinomial_initial(model), g_tol = 1e-8)

Fit the exact prepared beta-binomial-predictor kernel by forward-mode AD and
LBFGS, recording optimiser and covariance status separately (as
[`fit_prepared_joint`](@ref)).
"""
function fit_prepared_joint_betabinomial(model::PreparedJointBetaBinomialModel;
                                         initial::AbstractVector = prepared_joint_betabinomial_initial(model),
                                         g_tol::Real = 1e-8)
    model = _bbj_copy_model(model)
    theta0 = Float64.(collect(initial))
    length(theta0) == _bbj_ntheta(model) || throw(ArgumentError("initial has wrong length"))
    all(isfinite, theta0) || throw(ArgumentError("initial contains a non-finite value"))
    isfinite(g_tol) && g_tol > 0 || throw(ArgumentError("g_tol must be finite and positive"))
    nll = theta -> prepared_joint_betabinomial_nll(model, theta)
    result = Optim.optimize(nll, theta0, Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
    theta = Float64.(Optim.minimizer(result))
    nll_value = nll(theta)
    converged = drm_optim_converged(result) && isfinite(nll_value) && all(isfinite, theta)
    optimizer_status = converged ? :converged : :not_converged
    covariance, covariance_status = _joint_hessian_covariance(nll, theta)
    moments = prepared_joint_betabinomial_conditional_moments(model, theta)
    p = _bbj_nbeta(model)
    r = _bbj_ndelta(model)
    q = _bbj_nalpha(model)
    delta_range = (p + 2):(p + 1 + r)
    alpha_range = (p + 2 + r):(p + 1 + r + q)
    blocks = Pair{Symbol,UnitRange{Int}}[:mu => (1:(p + 1)), :sigma => delta_range,
                                          :mi_x => alpha_range,
                                          :logsd_mi_x => (length(theta):length(theta))]
    names = Pair{Symbol,Vector{String}}[:mu => [model.mu_names; "mi(x)"],
                                         :sigma => model.sigma_names,
                                         :mi_x => model.predictor_names,
                                         :logsd_mi_x => ["log_sd"]]
    yobs = Float64[v === missing ? NaN : v for v in model.y]
    means = Dict{Symbol,Vector{Float64}}(:mu => Float64.(model.Xmu * theta[1:p] .+ theta[p + 1] .* moments.mean))
    obs = Dict{Symbol,Vector{Float64}}(:mu => yobs)
    scales = Dict{Symbol,Vector{Float64}}(:sigma => exp.(model.Xsigma * theta[delta_range]))
    base = DrmFit(PreparedJointBetaBinomial(), blocks, names, theta, covariance, -nll_value,
                  count(model.observed_y), converged, means, obs, scales)
    base = _withiterations(_withnll(base, nll), Optim.iterations(result))
    metadata = JointMissingMetadata(model.predictor, copy(model.original_row), copy(model.row_state),
                                    copy(model.observed_y), copy(model.observed_x), Float64.(moments.mean),
                                    Float64.(moments.variance), copy(moments.status), length(model.y),
                                    count(==(:x_observed_y_missing), model.row_state), :not_computed,
                                    optimizer_status, covariance_status)
    return PreparedJointBetaBinomialFit(base, model, metadata)
end

"""
    joint_missing_summary(fit::PreparedJointBetaBinomialFit)

Copy-safe named summary of prepared-row conditional moments and data-only masks,
as for [`PreparedJointFit`](@ref).
"""
function joint_missing_summary(fit::PreparedJointBetaBinomialFit)
    m = fit.metadata
    return (predictor = m.predictor,
            original_row = copy(m.original_row),
            row_state = copy(m.row_state),
            observed_y = copy(m.observed_y),
            observed_x = copy(m.observed_x),
            conditional_mean = copy(m.conditional_mean),
            conditional_variance = copy(m.conditional_variance),
            conditional_status = copy(m.conditional_status),
            all_rows = m.all_rows,
            predictor_only_rows = m.predictor_only_rows,
            uncertainty_status = m.uncertainty_status,
            optimizer_status = m.optimizer_status,
            covariance_status = m.covariance_status)
end

function _imputed_joint(fit::PreparedJointBetaBinomialFit, variable::Symbol; rows = :missing, se::Bool = true)
    choice = rows isa Symbol ? rows : rows isa AbstractString ? Symbol(rows) : nothing
    choice in (:missing, :all) || throw(ArgumentError("imputed: rows must be :missing or :all"))
    # The moment-based route-conditional SD (no parameter-variance term) is the
    # one the Bernoulli predictor uses; `_joint_imputation_uncertainty` reads the
    # moments through `prepared_joint_conditional_moments`, extended below.
    values = _joint_imputation_uncertainty(fit.prepared, fit.fit.theta, fit.fit.vcov;
        se = se, covariance_status = fit.metadata.covariance_status)
    model = fit.prepared
    ids = choice === :all ? collect(eachindex(model.y)) : findall(.!model.observed_x)
    sd = Union{Missing,Float64}[isfinite(values.std_error[i]) ? values.std_error[i] : missing for i in ids]
    source = [model.observed_x[i] ? "observed" : "conditional_proportion_mean" for i in ids]
    return (variable = fill(String(variable), length(ids)), original_row = copy(model.original_row[ids]),
            model_row = ids, observed = copy(model.observed_x[ids]), estimate = copy(values.estimate[ids]),
            std_error = sd, source = source, uncertainty_status = copy(values.uncertainty_status[ids]))
end

# `_joint_imputation_uncertainty` is written against `PreparedJointModel`; give it
# the moments of this kernel under the same name so it is reused unchanged.
prepared_joint_conditional_moments(model::PreparedJointBetaBinomialModel, theta::AbstractVector) =
    prepared_joint_betabinomial_conditional_moments(model, theta)

"""
    imputed(fit::PreparedJointBetaBinomialFit; rows = :missing, se = true)

Column table of conditional success-proportion means for the missing rows (all
rows with `rows = :all`), with the route-conditional standard deviation as
`std_error`, matching [`imputed`](@ref) for a prepared Bernoulli predictor.
"""
function imputed(fit::PreparedJointBetaBinomialFit; variable = :x, rows = :missing, se::Bool = true)
    (variable === :x || variable === nothing || (variable isa AbstractString && variable == "x")) ||
        throw(ArgumentError("imputed: the prepared predictor is named x"))
    return _imputed_joint(fit, :x; rows = rows, se = se)
end

"""
    JointBetaBinomialDrmFit

Formula-facing wrapper for one missing beta-binomial (success/trials) predictor.
Raw coefficients and `vcov` keep the kernel order `beta, b, delta, alpha, kappa`
where `kappa = log sigma_bb`; the natural overdispersion SD is
`coef(fit, :sigma_mi_<variable>)` and the predictor-model logit coefficients are
`coef(fit, :mi_<variable>)`. The success and trial columns are recorded in
`success_variable` and `trials_variable`.
"""
struct JointBetaBinomialDrmFit
    prepared::PreparedJointBetaBinomialFit
    formula::DrmFormula
    variable::Symbol
    success_variable::Symbol
    trials_variable::Symbol
end

coef(fit::JointBetaBinomialDrmFit) = coef(fit.prepared.fit)

function coef(fit::JointBetaBinomialDrmFit, parameter::Symbol)
    if parameter === Symbol(:mi_, fit.variable)
        return coef(fit.prepared.fit, :mi_x)
    elseif parameter === Symbol(:logsd_mi_, fit.variable)
        return coef(fit.prepared.fit, :logsd_mi_x)
    elseif parameter === Symbol(:sigma_mi_, fit.variable)
        return exp.(coef(fit.prepared.fit, :logsd_mi_x))
    end
    return coef(fit.prepared.fit, parameter)
end

vcov(fit::JointBetaBinomialDrmFit) = vcov(fit.prepared.fit)
loglik(fit::JointBetaBinomialDrmFit) = loglik(fit.prepared.fit)
nobs(fit::JointBetaBinomialDrmFit) = nobs(fit.prepared.fit)
is_converged(fit::JointBetaBinomialDrmFit) = is_converged(fit.prepared.fit)
convergence_status(fit::JointBetaBinomialDrmFit) = convergence_status(fit.prepared.fit)
_converged_nondegenerate(fit::JointBetaBinomialDrmFit) = _converged_nondegenerate(fit.prepared.fit)
niterations(fit::JointBetaBinomialDrmFit) = niterations(fit.prepared.fit)
family(::JointBetaBinomialDrmFit) = Gaussian()
joint_missing_summary(fit::JointBetaBinomialDrmFit) = joint_missing_summary(fit.prepared)

"""Conditional success-proportion imputation for the marker variable in a formula-based fit."""
function imputed(fit::JointBetaBinomialDrmFit; variable = nothing, rows = :missing, se::Bool = true)
    requested = variable isa AbstractString ? Symbol(variable) : variable
    requested === nothing || requested isa Symbol ||
        throw(ArgumentError("joint missing-predictor frontend: `variable` must be a Symbol, String, or nothing"))
    requested === nothing || requested === fit.variable ||
        throw(ArgumentError("joint missing-predictor frontend: this fit models `$(fit.variable)`, not `$variable`"))
    return _imputed_joint(fit.prepared, fit.variable; rows = rows, se = se)
end

# --- formula admission -------------------------------------------------------

function _bbj_column(data, name::Symbol, role::AbstractString)
    try
        return _table_column(data, name)
    catch err
        err isa InterruptException && rethrow()
        throw(ArgumentError(
            "joint missing-predictor frontend: BetaBinomial() $role column `$name` is not in `data`"))
    end
end

# `spec` is a `JointImputeModel` and `missing` a `JointMissingControl`; both types
# are defined in joint_missing_frontend.jl (included after this file), so the
# arguments are left unannotated here and validated by the caller.
function _fit_betabinomial_joint_formula(f::DrmFormula, data, variable::Symbol, fixed_mu, rhs_sigma,
                                         spec;
                                         missing,
                                         g_tol::Real)
    spec.trials === nothing && throw(ArgumentError(
        "joint missing-predictor frontend: BetaBinomial() predictor models require a `trials` column, e.g. `impute_model(@formula(k ~ z); family = BetaBinomial(), trials = :n)`"))
    success_sym = spec.formula.lhs.sym
    trials_sym = spec.trials
    success_sym !== trials_sym || throw(ArgumentError(
        "joint missing-predictor frontend: BetaBinomial() `trials` must differ from the success-count column `$success_sym`"))
    trials_sym !== variable && trials_sym !== f.response || throw(ArgumentError(
        "joint missing-predictor frontend: BetaBinomial() `trials` column `$trials_sym` cannot be the response or the `mi()` variable"))
    success_sym !== f.response || throw(ArgumentError(
        "joint missing-predictor frontend: the BetaBinomial() success-count column cannot be the response"))
    for term in _joint_frontend_terms(spec.formula.rhs), name in _joint_term_symbols(term)
        name === success_sym && throw(ArgumentError(
            "joint missing-predictor frontend: the BetaBinomial() predictor design cannot use its own success column (`$name`)"))
    end

    raw_k = _bbj_column(data, success_sym, "success-count")
    raw_n = _bbj_column(data, trials_sym, "trials")
    raw_x = _bbj_column(data, variable, "success-proportion (`mi()` variable)")
    n = length(raw_k)
    length(raw_n) == n && length(raw_x) == n || throw(ArgumentError(
        "joint missing-predictor frontend: success, trials and `$variable` columns must have equal length"))

    tol = sqrt(eps(Float64))
    any(_joint_frontend_missing, raw_n) && throw(ArgumentError(
        "joint missing-predictor frontend: BetaBinomial() trial column `$trials_sym` must be complete positive integers"))
    trials = Vector{Int}(undef, n)
    for i in 1:n
        v = raw_n[i]
        v isa Real && isfinite(v) && v > 0 && abs(v - round(v)) <= tol || throw(ArgumentError(
            "joint missing-predictor frontend: BetaBinomial() trial column `$trials_sym` must be complete positive integers"))
        trials[i] = Int(round(v))
    end
    maximum(trials) <= _BBJ_MAX_TRIALS || throw(ArgumentError(
        "joint missing-predictor frontend: the largest trial count is $(maximum(trials)); the beta-binomial predictor route supports at most $(_BBJ_MAX_TRIALS)"))

    successes = Vector{Union{Base.Missing,Int}}(undef, n)
    for i in 1:n
        v = raw_k[i]
        if _joint_frontend_missing(v)
            successes[i] = Base.missing
            continue
        end
        v isa Real && isfinite(v) && abs(v - round(v)) <= tol && 0 <= v <= trials[i] || throw(ArgumentError(
            "joint missing-predictor frontend: Beta-binomial missing-predictor models require observed success counts between 0 and the trial count; success column `$success_sym` contains invalid observed counts"))
        successes[i] = Int(round(v))
    end
    for i in 1:n
        _joint_frontend_missing(raw_x[i]) && continue
        raw_x[i] isa Real && isfinite(raw_x[i]) && 0 <= raw_x[i] <= 1 || throw(ArgumentError(
            "joint missing-predictor frontend: the `mi($variable)` column of a BetaBinomial() predictor must be a proportion in [0, 1] when observed"))
        successes[i] === Base.missing && throw(ArgumentError(
            "joint missing-predictor frontend: `$variable` is observed in a row where the success count `$success_sym` is missing; the success counts define the missing rows"))
        abs(raw_x[i] - successes[i] / trials[i]) <= max(1e-8, tol) || throw(ArgumentError(
            "joint missing-predictor frontend: observed `$variable` must equal `$success_sym` / `$trials_sym`"))
    end
    observed_x = BitVector(successes[i] !== Base.missing for i in 1:n)
    any(.!observed_x) || throw(ArgumentError(
        "joint missing-predictor frontend: BetaBinomial() `$variable` admission requires at least one missing success count"))
    any(observed_x) || throw(ArgumentError(
        "joint missing-predictor frontend: at least one observed BetaBinomial() success count is required"))

    y, Xmu, mu_names = _design(f.response, fixed_mu, data)
    missing.response === :fail && any(isnan, y) &&
        throw(ArgumentError("joint missing-predictor frontend: response has missing values; use `miss_control(response = \"include\", predictor = \"model\")`"))
    _, Xsigma, sigma_names = _design(f.response, rhs_sigma, data)
    Xpredictor, predictor_names = _joint_finite_predictor_design(data, success_sym, spec.formula.rhs)
    size(Xmu, 2) > 0 || throw(ArgumentError(
        "joint missing-predictor frontend: `0 + mi($variable)` leaves a zero-width mean design, which the prepared engine does not support"))
    size(Xmu, 1) == n && size(Xsigma, 1) == n && size(Xpredictor, 1) == n && length(y) == n || throw(ArgumentError(
        "joint missing-predictor frontend: response and design rows must agree"))
    count(observed_x) > size(Xpredictor, 2) + 1 || throw(ArgumentError(
        "joint missing-predictor frontend: BetaBinomial() `$variable` has $(count(observed_x)) observed success counts, insufficient for its $(size(Xpredictor, 2) + 1) predictor-model coefficient and scale parameters"))

    prepared = prepared_joint_betabinomial_model(_joint_missing_vector(y), successes, trials,
        Xmu, Xsigma, Xpredictor;
        mu_names = mu_names, sigma_names = sigma_names, predictor_names = predictor_names,
        original_row = collect(1:n))
    fit = fit_prepared_joint_betabinomial(prepared; g_tol = g_tol)
    return JointBetaBinomialDrmFit(fit, f, variable, success_sym, trials_sym)
end
