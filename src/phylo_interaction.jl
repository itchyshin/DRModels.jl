# Dense full-grid Gaussian kernel and observed-pair formula fits.
# An interaction effect between two phylogenies (e.g. host ×
# parasite) has covariance σ²·(C_A ⊗ C_B), the Kronecker product of the two
# trees' phylo correlations. With one observation per (host, parasite) cell the
# marginal stays exactly Gaussian:
#     y ~ N(Xβ, V),   V = σ²·(C_A ⊗ C_B) + σ_e²·I,
# fit by ML over θ = [βμ; log σ_e; log σ] (Cholesky of V each evaluation).
#
# The low-level Gaussian routine factors the dense n×n V (n = n_A·n_B),
# correctness first, intended for modest n (n_A·n_B ≲ 100). The single
# interaction SD σ is reported as a named variance component via `re_sd`.
#
# Only that full-grid routine requires standard Kronecker order: cell (a, b) → row
# (a−1)·n_B + b, so the residual-effect covariance is exactly kron(C_A, C_B).
# C_A (n_A×n_A) and C_B (n_B×n_B) are correlation matrices (unit diagonal); they
# come from a tree via `phylo_correlation` (reusing `sigma_phy_dense`) or are
# supplied directly.

using LinearAlgebra: cholesky, Symmetric, dot, logdet, kron, I, issuccess, diag
using Statistics: std
import StatsModels

"""
    phylo_correlation(tree) -> Matrix

Leaf **correlation** matrix from a phylogeny. `tree` is an `AugmentedPhy`
(e.g. from `random_balanced_tree` / `augmented_phy`) or a Newick string. The
phylo covariance is built with `sigma_phy_dense` and rescaled to unit diagonal.
"""
function phylo_correlation(tree)
    phy = tree isa AbstractString ? augmented_phy(tree) : tree
    C = sigma_phy_dense(phy; σ²_phy = 1.0)
    d = sqrt.(diag(C))
    return C ./ (d * d')
end

"""
    phylo_interaction_nll(θ, y, X, CAB; pμ) -> Real

Marginal negative log-likelihood of the bipartite two-tree interaction model at
parameters `θ = [βμ(pμ); log σ_e; log σ]`, with `CAB = C_A ⊗ C_B` (the dense
n×n interaction correlation) precomputed. The marginal is exactly Gaussian:
`V = σ²·CAB + σ_e²·I`. A non-PD step returns a large finite penalty (so a
line-search probe never throws / returns Inf). AD-safe (`eltype(θ)` generic).
"""
function phylo_interaction_nll(θ, y, X, CAB; pμ::Int)
    n = length(y)
    βμ = θ[1:pμ]
    lσe = θ[pμ+1]
    lσ = θ[pμ+2]
    σ² = exp(2 * lσ)
    σe² = exp(2 * lσe)
    T = eltype(θ)
    V = σ² .* CAB .+ σe² .* Matrix{T}(I, n, n)
    # `check = false` + finite penalty: a line-search step into a numerically
    # non-PD V must be rejected by backtracking, not throw a PosDefException
    # (Julia 1.12's line search asserts the objective stays finite).
    Vfac = cholesky(Symmetric(V); check = false)
    issuccess(Vfac) || return convert(T, 1e18)
    r = y .- X * βμ
    quad = dot(r, Vfac \ r)
    return 0.5 * (logdet(Vfac) + quad) + 0.5 * n * log(2π)
end

"""
    fit_phylo_interaction(y, X, C_A, C_B; pμ = size(X, 2),
                          munames = ["(Intercept)"], group = :interaction,
                          g_tol = 1e-8) -> DrmFit

Fit the Gaussian bipartite two-tree interaction model by maximum likelihood.
`C_A` (n_A×n_A) and `C_B` (n_B×n_B) are the host/parasite phylo correlation
matrices. Each partner clade needs at least two observed levels.
Observations are in Kronecker order (cell `(a, b)` at row
`(a−1)·n_B + b`), so `length(y) == n_A·n_B`. Returns a [`DrmFit`](@ref) whose
`loglik` is the marginal log-likelihood; the interaction SD σ and the residual
SD σ_e are recovered via `re_sd(fit)[group]` and `exp(coef(fit, :sigma)[1])`.

A dense n×n covariance is assembled and factored each evaluation — O(n³),
intended for modest n.
"""
function fit_phylo_interaction(y::AbstractVector, X::AbstractMatrix,
                               C_A::AbstractMatrix, C_B::AbstractMatrix;
                               pμ::Int = size(X, 2),
                               munames::Vector{String} = ["(Intercept)"],
                               group::Symbol = :interaction,
                               g_tol::Real = 1e-8)
    _require_finite_inputs(; response=(y, "y"), response_allow_missing=false,
                           context="fit_phylo_interaction")
    _require_finite_array(X, "X"; context="fit_phylo_interaction")
    _require_finite_array(C_A, "C_A"; context="fit_phylo_interaction")
    _require_finite_array(C_B, "C_B"; context="fit_phylo_interaction")
    nA = size(C_A, 1); nB = size(C_B, 1)
    n = nA * nB
    length(y) == n ||
        error("phylo_interaction: length(y) = $(length(y)) but n_A·n_B = $n " *
              "($nA × $nB); observations must cover the full host × parasite grid")
    size(X, 1) == n ||
        error("phylo_interaction: X has $(size(X, 1)) rows but needs n = $n")
    min(nA, nB) >= 2 ||
        error("phylo_interaction needs at least two observed levels in each partner clade " *
              "(got $nA × $nB)")
    CAB = kron(Matrix{Float64}(C_A), Matrix{Float64}(C_B))   # C_A ⊗ C_B, dense n×n

    nll(θ) = phylo_interaction_nll(θ, y, X, CAB; pμ = pμ)

    # Start: OLS mean, residual SD split evenly between residual and interaction.
    βμ0 = X \ y
    s0 = std(y .- X * βμ0)
    θ0 = zeros(pμ + 2)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(s0 / sqrt(2) + eps())     # log σ_e
    θ0[pμ+2] = log(s0 / sqrt(2) + eps())     # log σ
    res = Optim.optimize(nll, θ0, Optim.LBFGS(), Optim.Options(g_tol = g_tol);
                         autodiff = :forward)
    θ̂ = Optim.minimizer(res)
    H = try
        ForwardDiff.hessian(nll, θ̂)
    catch _e
        _e isa InterruptException && rethrow()
        fill(NaN, pμ + 2, pμ + 2)
    end
    V = try
        _vcov_from_hessian(H; context = "phylo interaction")
    catch _e
        _e isa InterruptException && rethrow()
        fill(NaN, pμ + 2, pμ + 2)
    end
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = all(isfinite, H) && !_optim_capped(res) &&
        _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))

    # Blocks: μ; residual log σ_e under :sigma; interaction log σ under :resd so
    # `re_sd` reports it as a named variance component for `group`.
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+1), :resd => (pμ+2):(pμ+2)]
    names = [:mu => munames, :sigma => ["(Intercept)"], :resd => [String(group)]]
    means = Dict(:mu => X * θ̂[1:pμ])
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:sigma => fill(exp(θ̂[pμ+1]), n))
    return _withnll(DrmFit(Gaussian(), blocks, names, θ̂, V, -nll(θ̂), n,
                           opt_converged, means, obs, scales), nll)
end

# Two-tree formulas need two providers. Dispatch on the marker at formula
# construction, before the ordinary single-tree fitters validate keywords.
# A grouped Binomial has a cbind response and keeps its own SD-regression path.
struct _PhyloInteractionFormula
    response::Symbol
    forms::Vector{Pair{Symbol,Any}}
end

_is_pair_marker(t) = t isa FunctionTerm && t.f === phylo_interaction

function bf(mu::FormulaTerm{Term,<:Union{Tuple,FunctionTerm}}, dpars::FormulaTerm...)
    f = invoke(bf, Tuple{FormulaTerm,Vararg{FormulaTerm}}, mu, dpars...)
    terms = mu.rhs isa Tuple ? mu.rhs : (mu.rhs,)
    any(_is_pair_marker, terms) && isempty(f.sd_targets) || return f
    return _PhyloInteractionFormula(f.response, f.forms)
end

# Julia parses 1 | a:b as (1 | a):b. Normalize it to 1 | (a & b)
# so that the existing two-partner grammar checks both spellings.
function _pair_term(t)
    _is_pair_marker(t) && length(t.args) == 1 || return t
    ab = only(t.args)
    ab isa FunctionTerm && ab.f isa Colon && length(ab.args) == 2 || return t
    bar, b = ab.args
    bar isa FunctionTerm && bar.f === (|) && length(bar.args) == 2 || return t
    lhs, a = bar.args
    partners = FunctionTerm(&, [a, b], ab.exorig)
    return FunctionTerm(phylo_interaction, [FunctionTerm(|, [lhs, partners], bar.exorig)], t.exorig)
end

function _pair_tree(tree, labels, group)
    phy = tree isa AbstractString ? augmented_phy(tree) : tree
    phy isa AugmentedPhy || throw(ArgumentError("supply a Newick tree or AugmentedPhy for $group"))
    _phylo_tree_is_ultrametric(phy) ||
        throw(ArgumentError("phylo_interaction needs an ultrametric tree for $group"))
    tips = Dict(s => i for (i, s) in enumerate(phy.leaf_names))
    length(tips) == length(phy.leaf_names) ||
        throw(ArgumentError("phylo_interaction needs unique tip labels for $group"))
    index = map(labels) do label
        get(tips, string(label)) do
            throw(ArgumentError("phylo_interaction: $group level '$label' is absent from its tree"))
        end
    end
    length(unique(index)) >= 2 || throw(ArgumentError(
        "phylo_interaction needs at least two observed levels in each partner clade ($group)"))
    return phylo_correlation(phy)[index, index]
end

# Index only the observed pairs, in first-observation order. Using tuples
# keeps labels containing delimiters distinct. No full Kronecker grid is needed.
function _pair_design(parts, data, tree1, tree2)
    a, b = parts.group1, parts.group2
    pairs = collect(zip(data[a], data[b]))
    levels = unique(pairs)
    index, _ = _group_index(pairs)
    K = _pair_tree(tree1, first.(levels), a) .* _pair_tree(tree2, last.(levels), b)
    loading = if parts.slope !== nothing
        x = data[parts.slope]
        all(v -> v isa Real && isfinite(v), x) ||
            throw(ArgumentError("phylo_interaction needs a finite numeric slope $(parts.slope)"))
        any(!iszero, x) || throw(ArgumentError("phylo_interaction slope is zero on all measured rows"))
        Float64.(x)
    else
        nothing
    end
    return (; group=Symbol(a, ":", b), levels, index, K, loading, slope=parts.slope)
end

# The Gaussian slope solver accepts a row loading, whereas the ordinary
# relmat parser only admits an intercept. Keep the fitted slope explicit
# and expose its fixed part to the usual population prediction machinery.
struct _PairSlope{R,F} <: StatsModels.AbstractTerm
    original::R
    fixed::F
    group::Symbol
    slope::Symbol
end
Base.show(io::IO, term::_PairSlope) = show(io, term.original)
StatsModels.termvars(term::_PairSlope) = StatsModels.termvars(term.original)
function _split_ranef(term::_PairSlope; kwargs...)
    return (term.fixed, Tuple{Any,Symbol}[], nothing, (:relmat, term.group),
            nothing, nothing, term.slope)
end

function _pair_formula(f, parts, group, mu, sigma)
    if parts.slope !== nothing
        slope = _PairSlope(mu, parts.fixed_rhs, group, parts.slope)
        return DrmFormula(f.response, Pair{Symbol,Any}[:mu => slope, :sigma => sigma])
    end
    pipe = FunctionTerm(|, [ConstantTerm(1), Term(group)], :(1 | $group))
    marker = FunctionTerm(relmat, [pipe], :(relmat($(pipe.exorig))))
    fixed = parts.fixed_rhs
    terms = fixed isa Tuple ? (fixed..., marker) : (fixed, marker)
    return DrmFormula(f.response, Pair{Symbol,Any}[:mu => terms, :sigma => sigma])
end

# The relmat count fit keeps population means only. Recover the conditional
# modes at the final parameters with the same sparse inner solves. Invert the
# correlation of the observed pairs, never a submatrix of the full precision.
function _pair_count_modes!(fit, design, X, off = nothing)
    y = fit.obs[:mu]
    eta = _eta_with_offset(X, coef(fit, :mu), off)
    Q = sparse(inv(cholesky(Symmetric(design.K))))
    logsd = only(coef(fit, :resd))
    b, _, _, ok = if fit.family isa Poisson
        _poisson_phylo_mode(y, eta, design.index, Q, logsd; tol=1e-11)
    else
        aux_from, _, _ = _nb2_laplace_setup(y, X)
        aux = aux_from(only(coef(fit, :sigma)))
        _phylo_mean_mode(Val(:nb2_fixed), aux, eta, design.index, Q, logsd; tol=1e-11)
    end
    if !ok || !all(isfinite, b)
        _mark_cond_failed!(fit.scales)
        return fit
    end
    shift = b[design.index]
    _record_cond_fit!(fit.scales, shift)
    _attach_conditional_structured!(fit.scales, shift, b)
    return _withranef(fit, Dict(design.group => b))
end

"""
    drm(form, family; data, tree1, tree2, g_tol=1e-8)

Fit a two-tree mean effect by maximum likelihood. The covariance between
pairs is the product of the two tip correlations times the interaction
variance. Repeated observations share the same pair effect. For a Gaussian
slope each row multiplies that effect by its own numeric loading.

Use `bf(@formula(y ~ x + phylo_interaction(1 | host:partner)))` with
`Gaussian()`, `Poisson()` or `NegBinomial2()`. Gaussian fits also allow
`@formula(sigma ~ z)` and `phylo_interaction(0 + x | host:partner)`.
`offset(...)` on the mean formula is supported for Gaussian, Poisson, and
NegBinomial2 fits. Supply the trees in partner order. `fitted(fit)` includes
the pair effects, while `predict(fit, newdata)` sets them to zero.
"""
function drm(f::_PhyloInteractionFormula, family; data, tree1=nothing, tree2=nothing,
             g_tol::Real=1e-8, method=:ML, REML=false, se::Bool=true, kwargs...)
    family isa Union{Gaussian,Poisson,NegBinomial2} ||
        throw(ArgumentError("phylo_interaction requires Gaussian, Poisson or NegBinomial2"))
    tree1 !== nothing && tree2 !== nothing ||
        throw(ArgumentError("supply tree1 and tree2 in phylo_interaction partner order"))
    method === :ML && REML === false ||
        throw(ArgumentError("phylo_interaction supports ML only"))
    !se && family isa Gaussian && throw(ArgumentError("se=false is available for count interactions only"))
    isfinite(g_tol) && g_tol > 0 || throw(ArgumentError("g_tol must be finite and positive"))
    isempty(kwargs) || throw(ArgumentError("unsupported phylo_interaction options: $(keys(kwargs))"))
    rhs = Dict(f.forms)
    all(k -> k in (:mu, :sigma), keys(rhs)) ||
        throw(ArgumentError("phylo_interaction supports mu and sigma formulas only"))
    mu = rhs[:mu]
    parts = _binomial_phylo_interaction_parts(mu isa Tuple ? map(_pair_term, mu) : _pair_term(mu))
    family isa Gaussian || parts.slope === nothing ||
        throw(ArgumentError("count phylo_interaction supports only an intercept"))
    sigma = rhs[:sigma]
    family isa Gaussian || sigma == ConstantTerm(1) ||
        throw(ArgumentError("count phylo_interaction requires a constant scale"))
    for term in (parts.fixed_rhs, sigma)
        _, re, meta, st = _split_ranef(term)
        isempty(re) && meta === nothing && st === nothing ||
            throw(ArgumentError("use a single phylo_interaction and fixed predictors"))
    end
    last(_extract_offset(sigma)) === nothing ||
        throw(ArgumentError("phylo_interaction does not support offsets on `sigma`"))
    fixed_no_off, offset_term = _extract_offset(parts.fixed_rhs)

    # Do all row selection before finding pair levels. A dropped row must
    # contribute neither a level nor a row to the fitted design.
    cols = Tables.columntable(data)
    groups = (Term(parts.group1), Term(parts.group2))
    extra = parts.slope === nothing ? groups : (groups..., Term(parts.slope))
    fixed = parts.fixed_rhs isa Tuple ? parts.fixed_rhs : (parts.fixed_rhs,)
    mask = DrmFormula(f.response, Pair{Symbol,Any}[:mu => (fixed..., extra...), :sigma => sigma])
    for name in _formula_column_symbols(mask)
        haskey(cols, name) || throw(ArgumentError("phylo_interaction needs column '$name' in data"))
    end
    _require_formula_column_lengths(mask, cols; context="phylo_interaction")
    cols = _drop_missing_response_rows(mask, _drop_missing_predictor_rows(mask, cols))
    design = _pair_design(parts, cols, tree1, tree2)
    (; group, index, K, loading) = design
    haskey(cols, group) && throw(ArgumentError("rename the input column '$group' used by phylo_interaction"))
    n_obs = length(cols[f.response])
    off = offset_term === nothing ? nothing : _offset_for_fit(family, offset_term, cols, n_obs)
    lowered = _pair_formula(f, parts, group, mu, sigma)
    fit = if loading === nothing
        pair_data = merge(cols, NamedTuple{(group,)}((index,)))
        if family isa Gaussian
            if off === nothing
                drm(lowered, family; data=pair_data, K, g_tol)
            else
                parts_no_off = merge(parts, (; fixed_rhs = fixed_no_off))
                lowered_no_off = _pair_formula(f, parts_no_off, group, mu, sigma)
                lowered_no_off = DrmFormula(lowered_no_off.response, lowered_no_off.forms,
                                            lowered_no_off.response2, lowered.schema_cache)
                y_raw = Float64.(cols[f.response])
                shifted_data = _replace_table_column(pair_data, f.response, y_raw .- off)
                res = drm(lowered_no_off, family; data=shifted_data, K, g_tol)
                res.means[:mu] = res.means[:mu] .+ off
                res.obs[:mu] = res.obs[:mu] .+ off
                _withformula(res, lowered)
            end
        else
            if off === nothing
                result = drm(lowered, family; data=pair_data, K, g_tol, se)
                _, X, _ = _design(f.response, fixed_no_off, cols)
                _pair_count_modes!(result, design, X)
            else
                cache = lowered.schema_cache
                y, X, nm = _design(f.response, fixed_no_off, cols; schema_cache=cache, schema_key=:mu, store_schema=true)
                all(yi -> yi >= 0 && isinteger(yi), y) ||
                    throw(ArgumentError("$(nameof(typeof(family)))() requires non-negative integer counts as the response"))
                result = if family isa Poisson
                    _fit_poisson_relmat_laplace(family, y, X, K, index, nm, group, g_tol;
                                                se=se, normalize=false, offset=off)
                else
                    _, S, ns = _design(f.response, sigma, cols; schema_cache=cache, schema_key=:sigma, store_schema=true)
                    _fit_nb2_relmat_laplace(family, y, X, S, K, index, nm, ns, group, g_tol;
                                            se=se, normalize=false, offset=off)
                end
                result = _withformula(result, lowered)
                _pair_count_modes!(result, design, X, off)
            end
        end
    else
        cache = lowered.schema_cache
        y, X, nm = _design(f.response, fixed_no_off, cols; schema_cache=cache, schema_key=:mu, store_schema=true)
        _, S, ns = _design(f.response, sigma, cols; schema_cache=cache, schema_key=:sigma, store_schema=true)
        _require_finite_inputs(; response=(y, "y"), response_allow_missing=false, context="phylo_interaction")
        _require_finite_array(X, "mu"; context="phylo_interaction")
        _require_finite_array(S, "sigma"; context="phylo_interaction")
        y_fit = off === nothing ? y : Float64.(y) .- off
        G = size(K, 1)
        result = _fit_structured_gaussian_lss(family, y_fit, X, S, ones(G, 1), index, G, K,
            nm, ns, [string(group)], group, g_tol; block=:resd, loading)
        if off !== nothing
            result.means[:mu] = result.means[:mu] .+ off
            result.obs[:mu] = result.obs[:mu] .+ off
        end
        _withformula(result, lowered)
    end
    fit.formula.schema_cache[][:phylo_interaction] = design
    return fit
end

drm(f::_PhyloInteractionFormula; family=Gaussian(), kwargs...) = drm(f, family; kwargs...)
