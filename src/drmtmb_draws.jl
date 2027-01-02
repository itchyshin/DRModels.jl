# R-compatible draws for the fitted rows of ordinary univariate models.
include("r_count_rng.jl")
include("r_gamma_rng.jl")

function _drmtmb_seed(seed, nsim; residuals=false)
    nsim isa Integer && !(nsim isa Bool) && 1 <= nsim <= typemax(Int32) ||
        throw(ArgumentError("`nsim` must be a positive integer in R's integer range"))
    seed === nothing && return nothing
    seed isa Real && !(seed isa Bool) && isfinite(seed) ||
        throw(ArgumentError("`seed` must be a finite number or nothing"))
    # R truncates before setting the seed. The minimum Int32 represents NA.
    limit = Int(typemax(Int32))
    value = trunc(seed)
    -limit <= value <= limit || throw(ArgumentError("`seed` is outside R's integer range"))
    # drmTMB evaluates as.integer(seed) + seq_len(nsim) before subtracting one.
    residuals && nsim > 1 && Int(value) > limit - Int(nsim) &&
        throw(ArgumentError("`seed` plus `nsim` exceeds R's integer range"))
    return Int(value)
end

const _SIMULATION_GROUP_INDEX_KEY = :__drmtmb_simulation_group_index__

# Save just the row indices needed for fresh group draws. The formula cache is
# private to this fit. In particular a reused bf() must not supply another fit's IDs.
function _record_simulation_groups!(f, data)
    f isa DrmFormula || return
    groups = get(f.schema_cache[], _GROUP_LEVELS_KEY, nothing)
    groups === nothing && return
    length(groups.complete) == 1 || return
    try
        _, terms, known, structured = _split_ranef(Dict(f.forms)[:mu])
        known === nothing && structured === nothing && length(terms) == 1 || return
        lhs, group = only(terms)
        lhs isa ConstantTerm && lhs.n == 1 || return
        cols = Tables.columntable(data)
        labels = cols[group][_used_row_masks(f, cols).complete]
        # Use the declared order for categorical groups, even if the first
        # observed row for a level was dropped.
        levels = if StatsModels.DataAPI.refpool(labels) === nothing
            sort!(unique(labels))
        else
            observed = Set(labels)
            filter(in(observed), collect(StatsModels.DataAPI.levels(labels)))
        end
        ids = Dict(label => i for (i, label) in enumerate(levels))
        f.schema_cache[][_SIMULATION_GROUP_INDEX_KEY] = [ids[label] for label in labels]
    catch err
        # Like _record_group_levels!, leave validation to the fitter.
        err isa InterruptException && rethrow()
    end
end

function _drmtmb_draw_rows(fit)
    fit.formula isa DrmFormula && fit.estim_method === :ML &&
        fit.family isa Union{Gaussian,LogNormal,Poisson,Binomial,Gamma,NegBinomial2} &&
        !_is_temporal_fit(fit) &&
        all(p -> first(p) in (:mu, :sigma, :resd), fit.blocks) ||
        throw(ArgumentError("`rule=:drmtmb` requires an ordinary univariate ML fit"))
    _, terms, known, structured = _split_ranef(Dict(fit.formula.forms)[:mu])
    known === nothing && structured === nothing && !_fit_sigma_has_random_term(fit) ||
        throw(ArgumentError("`rule=:drmtmb` does not support sampling covariance, structured effects or random scales"))
    grouped = _simulate_needs_marginal(fit)
    ids = grouped ? get(fit.formula.schema_cache[], _SIMULATION_GROUP_INDEX_KEY, nothing) : nothing
    if grouped
        length(terms) == 1 && ids !== nothing && length(_block_range(fit, :resd)) == 1 ||
            throw(ArgumentError("`rule=:drmtmb` requires one ordinary mean random intercept"))
    end
    rows = _used_rows_view(fit)
    n = length(rows.obs[:mu])
    ids === nothing || length(ids) == n || throw(ArgumentError("group indices do not align with fitted rows"))
    if fit.family isa Binomial
        all(>(0), rows.scales[:trials]) || throw(ArgumentError("drmTMB requires positive Binomial trials"))
    end
    w = _on_used_rows(fit, weights(fit))
    w === nothing || length(w) == n || throw(ArgumentError("weights do not align with fitted rows"))
    masked = w === nothing ? nothing : iszero.(w)
    return rows, ids, masked
end

_mask_drmtmb(values, mask) = mask === nothing || !any(mask) ? values : ifelse.(mask, missing, values)

function _drmtmb_residuals(fit, type, seed, nsim)
    type in (:response, :pearson, :quantile) || throw(ArgumentError("unknown residual type"))
    initial = _drmtmb_seed(seed, nsim; residuals=true)
    type === :quantile || (seed === nothing && nsim == 1) ||
        throw(ArgumentError("`seed` and `nsim` require quantile residuals"))
    rows, _, mask = _drmtmb_draw_rows(fit)
    type === :response && return residuals(fit)
    mu = _on_used_rows(fit, _fitted_component_mu(fit, :conditional, :residuals))
    y = rows.obs[:mu]
    laws = [_conditional_dist(rows.family, i; μ=mu, scales=rows.scales, obs=rows.obs) for i in eachindex(y)]
    if type === :pearson
        values = if rows.family isa Binomial
            (y .- mu) ./ sqrt.(max.(mu .* (1 .- mu) ./ rows.scales[:trials], eps()))
        elseif rows.family isa LogNormal
            (log.(y) .- log.(mu)) ./ rows.scales[:sigma]
        else
            (y .- mu) ./ std.(laws)
        end
        return _mask_drmtmb(values, mask)
    end
    observed = rows.family isa Binomial ? round.(y .* rows.scales[:trials]) : y
    upper = Distributions.cdf.(laws, observed)
    if _is_continuous_family(rows.family)
        values = _mask_drmtmb(Distributions.quantile.(Distributions.Normal(), upper), mask)
        return nsim == 1 ? values : repeat(values, 1, Int(nsim))
    end
    lower = Distributions.cdf.(laws, observed .- 1)
    function column(j)
        u = initial === nothing ? rand(length(y)) : _r_uniforms(initial + j - 1, length(y))
        z = Distributions.quantile.(Distributions.Normal(), lower .+ u .* (upper .- lower))
        return _mask_drmtmb(z, mask)
    end
    return nsim == 1 ? column(1) : reduce(hcat, map(column, 1:Int(nsim)))
end

_drmtmb_normal(stream) = stream === nothing ? randn() : _r_normal!(stream)

function _drmtmb_response(stream, rows, mu, i)
    fam, scales = rows.family, rows.scales
    if stream === nothing
        return rand(_conditional_dist(fam, i; μ=mu, scales, obs=rows.obs))
    elseif fam isa Poisson
        return _r_poisson!(stream, mu[i])
    elseif fam isa Binomial
        return _r_binomial!(stream, Int(scales[:trials][i]), mu[i])
    elseif fam isa Gamma
        v = abs2(scales[:sigma][i])
        return _r_gamma!(stream, inv(v), mu[i] * v)
    elseif fam isa NegBinomial2
        return _r_negative_binomial!(stream, mu[i], inv(abs2(scales[:sigma][i])))
    end
    noise = scales[:sigma][i] * _r_normal!(stream)
    return fam isa LogNormal ? exp(log(mu[i]) + noise) : mu[i] + noise
end

function _simulate_drmtmb(fit, nsim, seed)
    initial = _drmtmb_seed(seed, nsim)
    rows, ids, mask = _drmtmb_draw_rows(fit)
    stream = initial === nothing ? nothing : _RUniformStream(initial)
    base = _on_used_rows(fit, _fitted_component_mu(fit, :zero, :simulate))
    sd = ids === nothing ? 0.0 : exp(only(fit.theta[_block_range(fit, :resd)]))
    # Each replicate consumes group normals followed by all response draws,
    # including the draws that will be hidden by zero weights.
    columns = map(1:Int(nsim)) do _
        mu = if ids === nothing
            base
        else
            effects = [sd * _drmtmb_normal(stream) for _ in 1:maximum(ids)]
            link, inverse = _fitted_link(fit.family)
            inverse.(link.(base) .+ effects[ids])
        end
        _mask_drmtmb([_drmtmb_response(stream, rows, mu, i) for i in eachindex(mu)], mask)
    end
    names = Tuple(Symbol("sim_", i) for i in eachindex(columns))
    return NamedTuple{names}(Tuple(columns))
end
