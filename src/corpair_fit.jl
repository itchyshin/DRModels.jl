# Gaussian group and phylogenetic correlation models, adapted from afa37963.

struct _CorpairSpec{F}
    formula::F
    block::Symbol
    level::Symbol
end

"""
    corpair(@formula(group ~ predictors); block, level=:group, from=:mu1, to=:mu2)

Specify a correlation model for the two mean random intercepts in a shared
labelled block of a bivariate Gaussian fit. The left side names the grouping
column, and the predictors on the right must be constant within each group.
Supply the result as `corpair=` to [`drm`](@ref). Keep the covariance selectors
outside `@formula` so StatsModels can build the predictor design.

Set `level=:phylogenetic` for a matching `phylo(1 | block | group)` term
in each mean, and supply the tree to `drm` with `tree=`.
The supported fits use maximum likelihood with constant residual scales
and correlation. At least one group must contain repeated
observation pairs to distinguish the group and residual covariance.

Use `predict(fit; dpar=:corpair)` for one correlation per group in the
order of `ranef(fit).group`. Use `confint(fit; parm=:corpair)` for Wald
intervals on the link scale. Training means include the fitted group
effects. With new data the mean predictions contain fixed effects only.
"""
function corpair(formula::FormulaTerm; block, level=:group, from=:mu1, to=:mu2)
    formula.lhs isa Term || throw(ArgumentError("corpair requires a grouping column on the left of the formula"))
    block isa Union{Symbol,AbstractString} && !isempty(String(block)) ||
        throw(ArgumentError("corpair requires the shared random-effect label as block"))
    Symbol(block) in (:rho12, :zi, :hu, :zoi, :coi, :nu, :phi) &&
        throw(ArgumentError("corpair block label `$block` is reserved for a distributional parameter"))
    level in (:group, "group", :phylogenetic, "phylogenetic") &&
        from in (:mu1, "mu1") && to in (:mu2, "mu2") ||
        throw(ArgumentError("corpair supports level=:group or :phylogenetic with from=:mu1 and to=:mu2"))
    return _CorpairSpec(formula, Symbol(block), Symbol(level))
end

struct _CorpairGaussianFit{F,T} <: StatisticalModel
    spec::F
    training::T
    theta::Vector{Float64}
    covariance::Matrix{Float64}
    loglik::Float64
end

_corpair_group(spec) = spec.formula.lhs.sym
_corpair_label(spec) = "corpair($(_corpair_group(spec)), level = \"$(spec.level)\", block = \"$(spec.block)\", from = \"mu1\", to = \"mu2\")"

_corpair_covariance(a, b, rho) = Symmetric([a*a rho*a*b; rho*a*b b*b])

# drmTMB uses a bound closer to one for ordinary groups (RHO_GUARD)
# than for the phylogenetic loadings and the residual correlation.
const _CORPAIR_RHO_LIMIT = 0.999999

function _corpair_residual_covariance(theta, p)
    return _corpair_covariance(exp(theta[p+1]), exp(theta[p+2]), _CORPAIR_RHO_LIMIT * tanh(theta[p+3]))
end

function _corpair_group_covariance(theta, p, link)
    return _corpair_covariance(exp(theta[p+4]), exp(theta[p+5]), RHO_GUARD * tanh(link))
end

# Orthogonal within-group contrasts see only the residual covariance. The
# remaining coordinate is sqrt(m) times the group mean and sees S + m*G.
function _corpair_objective(theta, y, X, Z, rows)
    p1, p2 = size(X[1], 2), size(X[2], 2)
    p = p1 + p2
    S = _corpair_residual_covariance(theta, p)
    all(isfinite, S) && isposdef(S) || return oftype(theta[1], 1e18)
    W = inv(S)
    ldS = logdet(S)
    residual1 = y[:, 1] - X[1] * view(theta, 1:p1)
    residual2 = y[:, 2] - X[2] * view(theta, (p1+1):p)
    link = Z * view(theta, (p+6):length(theta))
    value = length(residual1) * log(2π)
    for (g, ix) in enumerate(rows)
        m = length(ix)
        G = _corpair_group_covariance(theta, p, link[g])
        total = Symmetric(S + m * G)
        all(isfinite, total) && isposdef(total) || return oftype(theta[1], 1e18)
        e1, e2 = view(residual1, ix), view(residual2, ix)
        avg1, avg2 = mean(e1), mean(e2)
        a, b = e1 .- avg1, e2 .- avg2
        within = W[1, 1] * sum(abs2, a) + 2 * W[1, 2] * dot(a, b) + W[2, 2] * sum(abs2, b)
        avg = [avg1, avg2]
        value += 0.5 * ((m-1) * ldS + logdet(total) + within + m * dot(avg, total \ avg))
    end
    return isfinite(value) ? value : oftype(theta[1], 1e18)
end

function _corpair_design(form, response, rhs, data, key; store_schema=true)
    table = Tables.columntable(data)
    isempty(table) && throw(ArgumentError("corpair requires a nonempty predictor table"))
    table = merge(table, NamedTuple{(response,)}((zeros(_predict_table_nrows(table)),)))
    _, design, names = _design(response, rhs, table; schema_cache=form.schema_cache,
        schema_key=key, store_schema)
    return design, names
end

function _corpair_phylo_tree_covariance(tree, labels)
    phy = _as_augmented_phy(tree)
    ids = _phylo_species_index(phy, string.(labels))
    depths = _phylo_tip_depths(phy)
    height = maximum(depths)
    height - minimum(depths) <= sqrt(eps(Float64)) * height ||
        throw(ArgumentError("phylogenetic corpair requires an ultrametric tree"))
    nodes = filter(!=(phy.root_index), 1:phy.n_total)
    positions = Dict(node => i for (i, node) in enumerate(nodes))
    fitted_tips = [positions[phy.leaf_indices[id]] for id in ids]
    factor = cholesky(Symmetric(phy.Q_topology[nodes, nodes]))
    covariance = Matrix{Float64}(undef, length(ids), length(ids))
    indicator = zeros(length(nodes))
    # Use the full root-conditioned precision even when some tips are absent.
    for (j, index) in enumerate(fitted_tips)
        indicator[index] = 1.0
        solution = factor \ indicator
        covariance[:, j] = solution[fitted_tips] ./ height
        indicator[index] = 0.0
    end
    return Symmetric(covariance)
end

function _corpair_mean_formulas(rhs, spec, tree)
    group = _corpair_group(spec)
    if spec.level === :group
        tree === nothing || throw(ArgumentError("ordinary corpair does not use a tree"))
        fixed, pair = _extract_ordinary_biv_re(rhs)
        pair == (spec.block, group) ||
            throw(ArgumentError("corpair must name the shared (1 | block | group) term in both mean formulas"))
        return fixed
    end
    tree === nothing && throw(ArgumentError("phylogenetic corpair requires tree="))
    fixed = Dict{Symbol,Any}(rhs)
    for parameter in (:mu1, :mu2)
        term, marker = _split_bivariate_q4_rhs(rhs[parameter], parameter)
        marker == (:phylo, group, spec.block) ||
            throw(ArgumentError("phylogenetic corpair requires matching phylo(1 | block | group) mean terms"))
        fixed[parameter] = term
    end
    return fixed
end

# Retain the experimental keyword call only for corpair models.
function drm(form::BivariateDrmFormula; data, corpair, family=Gaussian(), REML=nothing, kwargs...)
    family isa Gaussian || throw(ArgumentError("corpair requires a bivariate Gaussian model"))
    corpair isa _CorpairSpec || throw(ArgumentError("supply a corpair specification"))
    if REML !== nothing
        REML === false || throw(ArgumentError("corpair requires maximum likelihood"))
        haskey(kwargs, :method) && throw(ArgumentError("supply only one of REML and method"))
    end
    return drm(form, family; data, corpair, kwargs...)
end

function _fit_corpair(form, spec, data, tree)
    spec isa _CorpairSpec || throw(ArgumentError("supply a corpair specification"))
    formulas = Dict(form.forms)
    group = _corpair_group(spec)
    Set(keys(formulas)) == Set((:mu1, :mu2, :sigma1, :sigma2, :rho12)) ||
        throw(ArgumentError("corpair fitting accepts only the Gaussian mean, scale, and correlation formulas"))
    rhs = _corpair_mean_formulas(formulas, spec, tree)
    any(_rhs_has_random_term, values(rhs)) &&
        throw(ArgumentError("corpair fitting supports only the selected pair of random intercepts"))
    any(_has_offset_term, values(rhs)) &&
        throw(ArgumentError("corpair fitting does not support offsets"))
    any(_rhs_has_meta_V, values(rhs)) &&
        throw(ArgumentError("corpair fitting does not support known sampling variances"))
    for (parameter, response) in ((:mu1, form.response1), (:mu2, form.response2))
        response in StatsModels.termvars(rhs[parameter]) &&
            throw(ArgumentError("corpair mean formulas require a distinct response and predictors"))
    end
    table = Tables.columntable(data)
    predictors = StatsModels.termvars(spec.formula.rhs)
    columns = union([form.response1, form.response2, group], predictors)
    for term in values(rhs)
        _formula_data_symbols!(columns, term)
    end
    unique!(columns)
    all(k -> hasproperty(table, k), columns) ||
        throw(ArgumentError("corpair data must contain every formula column"))
    labels = getproperty(table, group)
    n = length(labels)
    all(k -> length(getproperty(table, k)) == n, columns) ||
        throw(ArgumentError("corpair formula columns must have the same length"))
    n > 0 && all(k -> all(v -> !_is_missing_cell(v), getproperty(table, k)), columns) ||
        throw(ArgumentError("corpair currently requires complete response pairs and predictors"))
    gidx, ng = _group_index(labels; col=group)
    ng > 1 || throw(ArgumentError("corpair needs at least two observed groups"))
    rows = [Int[] for _ in 1:ng]
    for (i, g) in enumerate(gidx)
        push!(rows[g], i)
    end
    any(ix -> length(ix) > 1, rows) ||
        throw(ArgumentError("corpair needs repeated observations in at least one group"))
    d = _biv_residual_designs(form, rhs, table)
    for X in (d.Xs1, d.Xs2, d.Xr)
        all(isone, X) && size(X, 2) == 1 ||
            throw(ArgumentError("corpair fitting requires intercept-only sigma1, sigma2, and rho12"))
    end
    correlation_rhs = spec.formula.rhs
    (_rhs_has_random_term(correlation_rhs) || _has_offset_term(correlation_rhs) ||
     _rhs_has_meta_V(correlation_rhs)) &&
        throw(ArgumentError("corpair requires an ordinary group-level predictor formula"))
    design_response = gensym(:corpair_response)
    Zrows, correlation_names = _corpair_design(form, design_response, correlation_rhs, table, :corpair)
    first_rows = first.(rows)
    Z = Zrows[first_rows, :]
    size(Z, 2) > 0 || throw(ArgumentError("corpair needs at least one correlation coefficient"))
    all(enumerate(rows)) do (g, ix)
        all(i -> all(j -> isapprox(Zrows[i, j], Z[g, j]; atol=sqrt(eps()), rtol=0), axes(Z, 2)), ix)
    end || throw(ArgumentError("corpair predictors must be constant within each random-effect group"))
    X = (d.X1, d.X2)
    all(M -> rank(M) == size(M, 2), (X..., Z)) ||
        throw(ArgumentError("corpair requires full-rank mean and group-correlation designs"))
    y = hcat(d.y1, d.y2)
    β = (X[1] \ d.y1, X[2] \ d.y2)
    residual_sd = ntuple(k -> sqrt(mean(abs2, view(y, :, k) - X[k] * β[k])), 2)
    all(x -> isfinite(x) && x > 0, residual_sd) ||
        throw(ArgumentError("corpair needs positive residual variation in both responses"))
    group_labels = labels[first_rows]
    group_sd = residual_sd
    covariance = nothing
    if spec.level === :phylogenetic
        covariance = _corpair_phylo_tree_covariance(tree, group_labels)
        residual = hcat(view(y, :, 1) - X[1] * β[1], view(y, :, 2) - X[2] * β[2])
        averages = [mean(view(residual, ix, j)) for ix in rows, j in axes(residual, 2)]
        group_sd = ntuple(j -> std(view(averages, :, j)), 2)
        within = residual - averages[gidx, :]
        residual_sd = ntuple(j -> std(view(within, :, j)), 2)
        all(x -> isfinite(x) && x > 0, (group_sd..., residual_sd...)) ||
            throw(ArgumentError("phylogenetic corpair needs positive within-tip and between-tip variation"))
    end
    start = [β[1]; β[2]; log.(collect(residual_sd)); 0.0; log.(collect(group_sd)); zeros(size(Z, 2))]
    objective = if covariance === nothing
        theta -> _corpair_objective(theta, y, X, Z, rows)
    else
        theta -> _corpair_phylo_likelihood(theta, y, X, Z, rows, covariance)
    end
    grad!(g, theta) = ForwardDiff.gradient!(g, objective, theta)
    result = Optim.optimize(objective, grad!, start, Optim.BFGS(),
        Optim.Options(g_tol=2e-8, iterations=500))
    theta = Optim.minimizer(result)
    info = Symmetric(ForwardDiff.hessian(objective, theta))
    score = maximum(abs, ForwardDiff.gradient(objective, theta))
    value = objective(theta)
    isfinite(value) && value < 1e18 && score < 2e-6 && isposdef(info) ||
        throw(ArgumentError("corpair did not reach a stationary fit with positive-definite information"))
    n1, n2 = size(X[1], 2), size(X[2], 2)
    p = n1 + n2
    fixed = hcat(X[1] * view(theta, 1:n1), X[2] * view(theta, (n1+1):p))
    S = _corpair_residual_covariance(theta, p)
    link = Z * view(theta, (p+6):length(theta))
    modes = if covariance === nothing
        result = Matrix{Float64}(undef, ng, 2)
        for (g, ix) in enumerate(rows)
            G = _corpair_group_covariance(theta, p, link[g])
            centered = vec(mean(y[ix, :] - fixed[ix, :]; dims=1))
            result[g, :] = G * ((S / length(ix) + G) \ centered)
        end
        result
    else
        _corpair_phylo_modes(theta, p, link, covariance, y - fixed, rows)
    end
    # Ordinary groups follow factor order. Tree tips follow first occurrence.
    report_order = spec.level === :group ? sortperm(group_labels) : eachindex(group_labels)
    training = (; form, rhs, fixed, modes, group_index=gidx, labels=group_labels, report_order,
                link, mean_names=(d.nm1, d.nm2), correlation_names, design_response, p)
    return _CorpairGaussianFit(spec, training, theta, Matrix(inv(info)), -value)
end

nobs(fit::_CorpairGaussianFit) = size(fit.training.fixed, 1)
dof(fit::_CorpairGaussianFit) = length(fit.theta)
loglik(fit::_CorpairGaussianFit) = fit.loglik
loglikelihood(fit::_CorpairGaussianFit) = loglik(fit)
vcov(fit::_CorpairGaussianFit) = copy(fit.covariance)
convergence_status(::_CorpairGaussianFit) = :converged
is_converged(::_CorpairGaussianFit; include_hessian::Bool=false) = true

function Base.show(io::IO, ::MIME"text/plain", fit::_CorpairGaussianFit)
    println(io, "Bivariate Gaussian distributional regression")
    println(io, "  $(nobs(fit)) observation pairs in $(length(fit.training.labels)) groups")
    println(io, "  Maximum likelihood, converged")
    print(io, "  Log-likelihood: ", round(loglik(fit); digits=4))
end

function _corpair_selector(fit, dpar)
    return dpar isa Union{Symbol,AbstractString} && dpar in (:corpair, "corpair", _corpair_label(fit.spec))
end

function coef(fit::_CorpairGaussianFit; dpar=nothing)
    dpar === nothing && return copy(fit.theta)
    _corpair_selector(fit, dpar) || throw(ArgumentError("use dpar=:corpair to select the group-correlation coefficients"))
    return copy(fit.theta[(fit.training.p+6):end])
end

function coefnames(fit::_CorpairGaussianFit)
    return vcat(fit.training.mean_names..., ["log_sigma1", "log_sigma2", "rho12",
        "log_group_sd1", "log_group_sd2"], fit.training.correlation_names)
end

function fitted(fit::_CorpairGaussianFit; re::Symbol=:conditional, format=:native)
    _check_fitted_re(re, :fitted)
    training = fit.training
    means = re === :zero ? training.fixed : training.fixed + training.modes[training.group_index, :]
    format === :drmtmb && return copy(means)
    format === :native || throw(ArgumentError("fitted format must be :native or :drmtmb"))
    return Dict(:mu1 => means[:, 1], :mu2 => means[:, 2])
end

function ranef(fit::_CorpairGaussianFit)
    training = fit.training
    order = training.report_order
    return (; group=training.labels[order], mu1=training.modes[order, 1], mu2=training.modes[order, 2])
end

predict(fit::_CorpairGaussianFit; newdata=nothing, kwargs...) = predict(fit, newdata; kwargs...)

function predict(fit::_CorpairGaussianFit, data; dpar=nothing, type=:response)
    type in (:link, "link", :response, "response") ||
        throw(ArgumentError("corpair prediction supports link or response"))
    training = fit.training
    form = training.form
    if _corpair_selector(fit, dpar)
        link = if data === nothing
            training.link[training.report_order]
        else
            X, _ = _corpair_design(form, training.design_response, fit.spec.formula.rhs, data, :corpair; store_schema=false)
            X * coef(fit; dpar)
        end
        guard = fit.spec.level === :group ? RHO_GUARD : _CORPAIR_RHO_LIMIT
        return type in (:link, "link") ? link : guard .* tanh.(link)
    end
    if dpar isa Union{Symbol,AbstractString} && dpar in (:sigma1, "sigma1", :sigma2, "sigma2", :rho12, "rho12")
        parameter = Symbol(dpar)
        index = findfirst(==(parameter), (:sigma1, :sigma2, :rho12))
        coordinate = fit.theta[training.p + index]
        value = if type in (:link, "link")
            coordinate
        elseif parameter === :rho12
            _CORPAIR_RHO_LIMIT * tanh(coordinate)
        else
            exp(coordinate)
        end
        count = data === nothing ? nobs(fit) : _predict_table_nrows(Tables.columntable(data))
        return fill(value, count)
    end
    parameter = if dpar === nothing
        nothing
    elseif dpar isa Union{Symbol,AbstractString} && dpar in (:mu1, :mu2, "mu1", "mu2")
        Symbol(dpar)
    else
        throw(ArgumentError("unknown prediction parameter for this corpair fit"))
    end
    if data === nothing
        means = fitted(fit)
        return parameter === nothing ? means : means[parameter]
    end
    p1 = length(training.mean_names[1])
    function predict_mean(key, response, coordinates)
        X, _ = _corpair_design(form, response, training.rhs[key], data, key; store_schema=false)
        return X * view(fit.theta, coordinates)
    end
    parameter === :mu1 && return predict_mean(:mu1, form.response1, 1:p1)
    parameter === :mu2 && return predict_mean(:mu2, form.response2, (p1+1):training.p)
    return Dict(
        :mu1 => predict_mean(:mu1, form.response1, 1:p1),
        :mu2 => predict_mean(:mu2, form.response2, (p1+1):training.p),
    )
end

function confint(fit::_CorpairGaussianFit; parm=nothing, level=0.95, method=:wald)
    _corpair_selector(fit, parm) || throw(ArgumentError("corpair intervals require parm=:corpair"))
    method in (:wald, "wald") || throw(ArgumentError("corpair intervals currently use the Wald method"))
    level = _validate_ci_level(level; what="corpair confint")
    coordinates = (fit.training.p+6):length(fit.theta)
    estimates = fit.theta[coordinates]
    halfwidth = quantile(Normal(), (1 + level) / 2) .* sqrt.(diag(fit.covariance)[coordinates])
    n = length(coordinates)
    return (; parm=["fixef:$(_corpair_label(fit.spec)):$name" for name in fit.training.correlation_names],
        level=fill(level, n), lower=estimates-halfwidth, upper=estimates+halfwidth,
        scale=fill("link", n), method=fill("wald", n))
end

# The phylogenetic route observes a tip-specific mixture of two independent
# Brownian axes. The two mixture components have the same tree covariance.
function _corpair_phylo_covariance(theta, p, link, tree_covariance)
    rho = _CORPAIR_RHO_LIMIT .* tanh.(link)
    common = sqrt.((1 .+ rho) ./ 2)
    contrast = sqrt.((1 .- rho) ./ 2)
    a, b = exp(theta[p+4]), exp(theta[p+5])
    same = tree_covariance .* (common * common' + contrast * contrast')
    cross = tree_covariance .* (common * common' - contrast * contrast')
    return Symmetric([a*a .* same a*b .* cross; a*b .* cross b*b .* same])
end

# Within-tip contrasts use the residual covariance. For the tip means,
# residual covariance is scaled by the reciprocal measured replicate count.
function _corpair_phylo_likelihood(theta, y, X, Z, rows, tree_covariance)
    p1, p2 = size(X[1], 2), size(X[2], 2)
    p = p1 + p2
    S = _corpair_residual_covariance(theta, p)
    all(isfinite, S) && isposdef(S) || return oftype(theta[1], 1e18)
    W = inv(S)
    e1 = view(y, :, 1) - X[1] * view(theta, 1:p1)
    e2 = view(y, :, 2) - X[2] * view(theta, (p1+1):p)
    link = Z * view(theta, (p+6):length(theta))
    counts = length.(rows)
    G = _corpair_phylo_covariance(theta, p, link, tree_covariance)
    total = Symmetric(G + kron(S, Diagonal(1.0 ./ counts)))
    all(isfinite, total) || return oftype(theta[1], 1e18)
    factor = cholesky(total; check=false)
    issuccess(factor) || return oftype(theta[1], 1e18)
    m = length(rows)
    averaged = Vector{eltype(theta)}(undef, 2m)
    within = zero(eltype(theta))
    for (g, ix) in enumerate(rows)
        first_axis, second_axis = view(e1, ix), view(e2, ix)
        avg1, avg2 = mean(first_axis), mean(second_axis)
        averaged[g], averaged[g+m] = avg1, avg2
        a, b = first_axis .- avg1, second_axis .- avg2
        within += W[1, 1] * sum(abs2, a) + 2 * W[1, 2] * dot(a, b) + W[2, 2] * sum(abs2, b)
    end
    value = length(e1) * log(2π) + sum(log, counts) +
        0.5 * ((length(e1)-m) * logdet(S) + logdet(factor) + within + dot(averaged, factor \ averaged))
    return isfinite(value) ? value : oftype(theta[1], 1e18)
end

function _corpair_phylo_modes(theta, p, link, tree_covariance, residuals, rows)
    G = _corpair_phylo_covariance(theta, p, link, tree_covariance)
    S = _corpair_residual_covariance(theta, p)
    total = Symmetric(G + kron(S, Diagonal(1.0 ./ length.(rows))))
    averages = [mean(view(residuals, ix, j)) for ix in rows, j in axes(residuals, 2)]
    return reshape(G * (total \ vec(averages)), length(rows), 2)
end
