# introspection.jl — A4d-2. Two post-fit inventories, the Julia twins of
# drmTMB's `profile_targets()` (R/profile.R) and `structured_effects()`
# (R/methods.R).
#
# Neither changes a fit. Both exist so downstream code does not have to re-parse
# formula text or guess what `confint(..., method = :profile)` will accept — and
# both are careful to report what is ACTUALLY available on THIS fit rather than
# what the package can do in general. A readiness column that always says "ready"
# would be worse than no column at all.

"""
    profile_targets(fit::DrmFit; ready_only = false) -> Vector{NamedTuple}

Every parameter [`profile_result`](@ref) / `confint(..., method = :profile)` can
be asked for on **this** fit, with an honest readiness flag — drmTMB's
`profile_targets()`.

Runs no optimisation: it walks the fitted object. One row per coefficient with

- `parm` — the coefficient name;
- `param` — its block (`:mu`, `:sigma`, `:resd`, …);
- `index` — its position in `fit.theta`;
- `estimate` — the fitted value **on the estimation scale**;
- `scale` — `:log` for a variance-component / scale coefficient (and the
  temporal OU decay), `:atanh` for the temporal AR1 persistence and the Toeplitz partial
  autocorrelations, `:identity` otherwise;
- `profile_ready` — whether a profile interval can actually be computed here;
- `profile_note` — why, when it cannot.

Pass `ready_only = true` to drop the unavailable rows.

# Example
```julia
tg = profile_targets(fit)
filter(r -> !r.profile_ready, tg)        # what will refuse, and why
```
"""
function profile_targets(fit::DrmFit; ready_only::Bool = false)
    jobs = _profile_jobs(fit, nothing)
    stored = _glsp_stored_profile_rows(fit)
    stored_params = Set(r.param for r in stored)

    # Mirror `profile_result`'s dispatch exactly — if the readiness rule and the
    # dispatch rule ever disagree, this inventory becomes a liar.
    route, note = if _is_fixed_prior_fit(fit) && fit.estim_method === :MAP
        (:none, "likelihood profiles are not qualified for $(_prior_kind_label(fit)) MAP fits")
    elseif fit.nll isa LocScaleObjective
        (:locscale, "")
    elseif fit.nll isa LocOnlyObjective && !isempty(jobs) && all(j -> j.param === :resd, jobs)
        (:loconly, "")
    elseif !isempty(stored)
        (:stored, "profile CI precomputed at fit time (σ-phylo route has no re-optimisable objective)")
    elseif fit.nll === nothing
        (:none, "the fitted objective was not stored on this fit; for the σ-phylo " *
                "location-scale route refit with `profile_ci = true`")
    else
        (:generic, "")
    end

    rows = NamedTuple[]
    for j in jobs
        ready, why = if route === :none
            (false, note)
        elseif route === :stored
            j.param in stored_params ? (true, note) :
                (false, "no precomputed profile row for block `$(j.param)` on this fit")
        else
            (true, note)
        end
        # homtoep (drmTMB #1449): mean-coefficient profiles only; σ and the
        # lag-correlation (PAC) intervals are deferred, as in drmTMB.
        if _wald_withheld(fit) && j.param !== :mu
            ready, why = (false, "temporal_homtoep_nonmean_intervals_deferred")
        end
        ready_only && !ready && continue
        push!(rows, (parm = j.coef, param = j.param, index = j.k,
                     estimate = fit.theta[j.k],
                     scale = _profile_target_scale(j.param),
                     profile_ready = ready, profile_note = why))
    end
    return rows
end

# Which coefficients live on a log scale in `theta`. The variance-component and
# residual-scale blocks are stored as logs; mean coefficients are not.
_profile_target_scale(param::Symbol) =
    param in (:sigma, :resd, :resd_mu, :resd_sigma, :recov, :sd, :sd_phylo, :temporal_decay) ? :log :
    param in (:temporal_phi, :temporal_pac) ? :atanh : :identity

"""
    structured_effects(fit::DrmFit; format = :markers)

One row per **structured marker** in the fitted formula — drmTMB's
`structured_effects()`. Fields `dpar`, `kind`, `grouping`.

`kind` is the marker (`:phylo`, `:relmat`, `:animal`, `:spatial`, `:temporal`), `grouping` the
factor it wraps, and `dpar` the distributional parameter whose formula carried
it. Exists so downstream code never has to grep or re-parse formula text.

Returns an empty vector for a model with no structured markers, and for a fit
whose formula was not retained.

Use `format = :table` for a Tables.jl row table with drmTMB's columns.
Each block has one row. For example, a phylogeny shared by the mean and
scale has `dpars = ["mu", "sigma"]`. The default still gives two markers.
Native fits know the argument slot (such as `tree` or `K`), but cannot
recover the R object's name. Its entry in `args`, `matrix_attachment`,
`matrix_source` and `matrix_id` are `missing`. The precision summary
(`matrix_digest`) is also `missing` when the fit did not retain it.

# Example
```julia
structured_effects(fit)
# 2-element Vector{NamedTuple}:
#  (dpar = :mu,    kind = :phylo, grouping = :species)
#  (dpar = :sigma, kind = :phylo, grouping = :species)
only(structured_effects(fit; format = :table)).endpoint_set  # "mu+sigma"
```
"""
function structured_effects(fit::DrmFit; format = :markers)
    format === :table && return _structured_effects_table(fit)
    format === :markers || throw(ArgumentError("structured_effects: use format = :markers or :table"))
    rows = NamedTuple[]
    f = fit.formula
    f === nothing && return rows
    forms = _structured_effects_forms(f)
    forms === nothing && return rows
    for (dpar, rhs) in forms
        for (kind, grp) in _collect_structured(rhs)
            push!(rows, (dpar = dpar, kind = kind, grouping = grp))
        end
        for tt in _collect_temporal(rhs)
            push!(rows, (dpar = dpar, kind = :temporal, grouping = tt.group))
        end
    end
    return rows
end

# Both formula bundles store a vector of parameter => right-hand side pairs.
function _structured_effects_forms(f)
    hasproperty(f, :forms) || return nothing
    fs = getproperty(f, :forms)
    fs isa AbstractVector || return nothing
    return fs
end

# Keep a concrete schema even when there are no rows. R list columns are
# vectors, except args, which is a named tuple keyed by the provider slot.
const _StructuredRow = @NamedTuple begin
    marker::String
    provider::String
    grouping_variable::String
    matrix_attachment::Union{String,Missing}
    matrix_id::Union{String,Missing}
    matrix_slot::String
    matrix_source::Union{String,Missing}
    matrix_role::String
    matrix_digest::Union{String,Missing}
    input_scale::String
    level_alignment::String
    missing_level_policy::String
    bridge_marshalling::String
    provenance_contract::String
    structure::String
    group1::Union{String,Missing}
    group2::Union{String,Missing}
    label::String
    block::String
    block_label::String
    covariance_layout::String
    endpoint_set::String
    coefficient_set::String
    endpoint_member_set::String
    endpoint_member_count::Int
    q::Int
    n_re::Union{Int,Missing}
    member_count::Int
    provider_level_count::Int
    observed_level_count::Int
    random_effect_block::String
    correlation_level::String
    dpars::Vector{String}
    coef_names::Vector{String}
    endpoint_members::Vector{String}
    member_levels::Vector{String}
    provider_levels::Vector{String}
    observed_levels::Vector{String}
    endpoint_blocks::Vector{String}
    endpoint_covariance_labels::Vector{Union{String,Missing}}
    args::NamedTuple
end

# Capture only what the fitted formula and its training group levels lose.
# Newick strings are immutable and can be parsed on demand. For a caller's
# mutable AugmentedPhy, snapshot the labels and precision summary.
function _record_structured_inputs!(f, kw)
    tree = get(kw, :tree, nothing)
    ainv = get(kw, :Ainv, nothing) !== nothing
    spatial_k = get(kw, :K, nothing) !== nothing && get(kw, :coords, nothing) === nothing
    tree === nothing && !ainv && !spatial_k && return
    cache = f.schema_cache[]
    haskey(cache, :__structured_inputs__) && return
    phy = tree isa AugmentedPhy ? _structured_tree_info(tree) :
          tree isa AbstractString ? String(tree) : nothing
    cache[:__structured_inputs__] = (; phy, ainv, spatial_k)
end

# The summary describes the fixed precision, before multiplying by a fitted
# variance. Reuse an existing inverse and determinant, never invert for display.
_digest_number(x) = iszero(x) ? "0" : @sprintf("%13.12g", x)
function _structured_digest(Q, ld)
    n = size(Q, 1)
    entries = Q isa SparseMatrixCSC ? nonzeros(Q) : Q
    return "precision:$(n)x$(n);nnzero=$(count(!iszero, entries));" *
           "sum=$(_digest_number(sum(entries)));diag_sum=$(_digest_number(sum(diag(Q))));" *
           "logdet=$(_digest_number(ld))"
end

function _record_structured_precision!(grp, Q, ld)
    f = get(task_local_storage(), _FIT_FORMULA_KEY, nothing)
    f isa DrmFormula || return
    f.schema_cache[][:__structured_precision__] = (group = grp, digest = _structured_digest(Q, ld))
end

function _structured_tree_info(phy)
    # drmTMB fixes the root. The determinant of the remaining precision
    # is the product of inverse branch lengths (unit triangular contrasts).
    tree, scale = _phylo_mean_correlation_tree(phy)
    keep = filter(!=(tree.root_index), 1:tree.n_total)
    digest = _structured_digest(tree.Q_topology[keep, keep], -sum(log, tree.branch_lengths))
    return (; levels = copy(tree.leaf_names), n_re = length(keep), digest, scale)
end

# These strings describe drmTMB's input and bridge conventions for each slot.
const _MATRIX_LEVEL_POLICY = "error_if_observed_id_absent_from_matrix;extra_matrix_levels_allowed"
const _STRUCTURED_PROVIDERS = (
    tree = ("tree_precision", "ultrametric_tree_branch_lengths",
            "error_if_observed_species_absent_from_tree;extra_tree_tips_allowed",
            "tree_serialized_by_phylo_bridge_fixture"),
    coords = ("coordinate_covariance", "coordinates_to_fixed_range_covariance",
              "error_if_coords_missing_observed_group_or_vary_within_group;extra_coordinate_rows_not_supported",
              "gaussian_bridge_converts_coords_to_fixed_covariance_K;range_estimating_spatial_not_promoted"),
    A = ("covariance", "additive_covariance", _MATRIX_LEVEL_POLICY,
         "bridge_marshals_A_covariance_fixture_only"),
    Ainv = ("precision", "additive_precision", _MATRIX_LEVEL_POLICY,
            "not_marshaled_by_bridge;Ainv_precision_native_tmb_only"),
    K = ("covariance", "user_covariance", _MATRIX_LEVEL_POLICY,
         "bridge_marshals_K_covariance_fixture_only"),
)

function _structured_effects_table(fit)
    rows = _StructuredRow[]
    forms = _structured_effects_forms(fit.formula)
    forms === nothing && return rows
    # Preserve formula order. An intercept and slope belong to one marker,
    # and a shared provider on several parameters belongs to one block.
    blocks = NamedTuple[]
    for (p, rhs) in forms, t in _rhs_terms(rhs)
        t isa FunctionTerm && _is_structured_or_temporal_marker(t) || continue
        kind = _structured_marker_kind(t)
        lhs, group = t.args[1].args
        grp = group.sym
        labelled = _structured_lhs_label(lhs)
        label = labelled === nothing ? missing : string(labelled.label)
        labelled === nothing || (lhs = labelled.inner)
        k = findfirst(b -> b.kind === kind && b.grp === grp, blocks)
        if k === nothing
            bar = ismissing(label) ? " | " : " | $label | "
            text = kind === :temporal ? _temporal_label(_parse_temporal_term(t)) :
                   "$kind($(_structured_re_lhs_text(lhs))$bar$grp)"
            push!(blocks, (; kind, grp, text, dpars = String[], coefs = String[],
                           members = String[], labels = Union{String,Missing}[]))
            k = length(blocks)
        end
        b = blocks[k]
        if kind === :temporal
            push!(b.dpars, string(p))
            push!(b.labels, missing)
        else
            for coef in _re_coefficients(lhs)
                push!(b.dpars, string(p))
                push!(b.coefs, coef)
                push!(b.members, "$p:$coef")
                push!(b.labels, label)
            end
        end
    end
    for b in blocks
        # A single-axis slope has one dpar. Shared axes list one per coefficient.
        all(==(first(b.dpars)), b.dpars) && resize!(b.dpars, 1)
        push!(rows, _structured_table_row(fit, b))
    end
    return rows
end

function _structured_table_row(fit, b)
    (; kind, grp, text, dpars, coefs, members, labels) = b
    cache = fit.formula.schema_cache[]
    inputs = get(cache, :__structured_inputs__, (; phy = nothing, ainv = false, spatial_k = false))
    groups = get(cache, _GROUP_LEVELS_KEY, nothing)
    levels = groups === nothing ? nothing : _partly_observed_fit(fit) ? groups.partial : groups.complete
    raw = levels === nothing ? Any[] : get(levels, grp, Any[])
    observed = string.(raw)
    provider = copy(observed)
    member = copy(observed)
    n_re = isempty(provider) ? missing : length(provider)
    precision = get(cache, :__structured_precision__, nothing)
    digest = precision !== nothing && precision.group === grp ? precision.digest : missing
    slot = if kind === :phylo
        info = inputs.phy isa String ? _structured_tree_info(augmented_phy(inputs.phy)) : inputs.phy
        if info === nothing
            provider = String[]
            n_re = missing
        else
            provider = copy(info.levels)
            n_re = info.n_re
            digest = info.digest
            if all(x -> x isa Real && isinteger(x) && 1 <= x <= length(provider), raw) &&
                    !issubset(observed, provider)
                observed = provider[Int.(raw)]
                member = copy(observed)
            end
        end
        :tree
    elseif kind === :animal
        inputs.ainv ? :Ainv : :A
    elseif kind === :temporal
        info = fit.ranef.temporal
        observed = String[]
        times = get(cache, :__temporal_times__, nothing)
        member = times === nothing ? String[] :
                 [string(id, ":", @sprintf("%.15g", times[j]))
                  for (id, rows) in zip(info.levels, info.rows) for j in rows]
        provider = copy(member)
        n_re = sum(length, info.rows)
        info.structure
    elseif kind === :spatial && !inputs.spatial_k
        :coords
    else
        :K
    end
    role, scale, policy, bridge = get(_STRUCTURED_PROVIDERS, slot, ntuple(_ -> "unknown", 4))
    if kind === :phylo && info !== nothing && info.scale === :covariance
        scale = "tree_branch_lengths"
    end
    alignment = if isempty(provider) || isempty(observed)
        "not_available"
    elseif issetequal(observed, provider)
        "observed_levels_equal_provider_levels"
    elseif issubset(observed, provider)
        "observed_levels_subset_of_provider_levels"
    else
        "observed_levels_missing_from_provider"
    end
    marker = string(kind)
    base = kind === :temporal ? "phylo" : marker
    blocks = coalesce.(labels, base)
    block = first(blocks)
    axes = unique(dpars)
    # The four bivariate axes share one provider even when labels split
    # their covariance into independent submatrices.
    layout = if length(unique(blocks)) > 1
        "block_diagonal"
    elseif length(axes) == 4
        "unstructured"
    else
        "scalar"
    end
    suffix = fit.family isa Gaussian || length(axes) != 1 ? "mu" : only(axes)
    return (; marker, provider = marker, grouping_variable = string(grp),
        matrix_attachment = missing, matrix_id = missing, matrix_slot = string(slot),
        matrix_source = missing, matrix_role = role, matrix_digest = digest,
        input_scale = scale, level_alignment = alignment, missing_level_policy = policy,
        bridge_marshalling = bridge,
        provenance_contract = "provider;matrix_slot;matrix_source;matrix_role;matrix_digest;provider_levels;observed_levels;level_alignment",
        structure = string(slot), group1 = missing, group2 = missing, label = text,
        block, block_label = block, covariance_layout = layout,
        endpoint_set = join(axes, "+"), coefficient_set = join(coefs, "+"),
        endpoint_member_set = join(members, "+"), endpoint_member_count = length(members),
        q = length(labels), n_re, member_count = length(member),
        provider_level_count = length(provider), observed_level_count = length(observed),
        random_effect_block = base * "_" * suffix,
        correlation_level = kind === :phylo ? "phylogenetic" : marker,
        dpars, coef_names = coefs, endpoint_members = members, member_levels = member,
        provider_levels = provider, observed_levels = observed, endpoint_blocks = blocks,
        endpoint_covariance_labels = labels, args = NamedTuple{(slot,)}((missing,)))
end

function _bridge_optimizer_string(actual::Symbol)
    actual === :lbfgs && return "Optim.LBFGS"
    actual === :bfgs && return "Optim.BFGS"
    actual === :newton && return "Optim.Newton"
    return missing
end

function _block_names(fit::DrmFit, p::Symbol)
    for (q, ns) in fit.coefnames
        q === p && return ns
    end
    return String[]
end

# Counted fitters that start at BFGS (and may restart on LBFGS) and never
# record a method. Independently confirmed: `indep_slopes_laplace.jl` (Gamma /
# Student `(1 | g) + (0 + x | g)`) and `gaussian_rs_sigma_ranef.jl` (Gaussian
# `(1 + x | g)` mean + `sigma ~ (1 | g)`). A nonnegative `niterations` on these
# routes is not LBFGS-origin.
function _unrecorded_mixed_method_route(fit::DrmFit)
    nms = _block_names(fit, :resd)
    if fit.family isa Gaussian && fit.marginal === :Laplace &&
            any(p -> first(p) === :recov, fit.blocks) &&
            any(n -> endswith(n, "_logsigma"), nms)
        return true
    end
    if fit.family isa Union{Gamma, Student} && fit.marginal === :Laplace &&
            any(n -> occursin(':', n), nms)
        return true
    end
    return false
end

# Recorded selected-stage identity when `control_info` has one. Unrecorded
# counted LBFGS is labelled only after excluding Beta (unrecorded Newton polish)
# and the BFGS-first counted routes above — not from a nonnegative count alone.
function _bridge_optimizer_label(fit::DrmFit)
    # The correlated Binomial boundary retry explicitly keeps a BFGS result;
    # its selected method is known even when there is no control report.
    retry = get(fit.scales, :corr_boundary_retry, nothing)
    retry !== nothing && length(retry) >= 2 && retry[2] == 1.0 && return "Optim.BFGS"
    info = fit.control_info
    if info isa DRMControlReport
        actual = info.actual_optimizer
        actual === :unrecorded && return missing
        # Polish is skipped only when the user took optimiser control; otherwise
        # the stored `:lbfgs` may describe a superseded primary stage.
        if fit.family isa Beta && actual === :lbfgs && !_ctl_optim_requested(info.control)
            return missing
        end
        return _bridge_optimizer_string(actual)
    end
    niterations(fit) < 0 && return missing
    fit.family isa Beta && return missing
    _unrecorded_mixed_method_route(fit) && return missing
    return "Optim.LBFGS"
end

"""
    bridge_diagnostics(fit::DrmFit) -> NamedTuple

Route-aware convergence diagnostics for the `engine = "julia"` R bridge (#569)
— the Julia twin of [`check_drm`](@ref), reshaped for `drm_bridge`'s payload
plus the two quantities `check_drm` does not itself report: which internal
route produced this fit and which integrator/optimiser it used.

Every field is read straight off `fit`, or computed by the SAME logic
[`check_drm`](@ref) uses (`_check_max_abs_grad`, the covariance
finiteness/positive-definiteness check) — deliberately NOT by calling
`check_drm(fit)` itself, which additionally `@info`/`@warn`-logs a report on
every call. `drm_bridge` calls this for every bridged fit, and a bridge
boundary that writes to stderr on every ordinary fit is a regression in its
own right (an R caller doing `@test_nowarn drm_bridge(...)`-equivalent
checking, or just tailing its own logs, would see one `check_drm` report per
`engine = "julia"` fit that nobody asked to be told about). Nothing here is
fabricated. A quantity a route does not record is `missing`, never a
fabricated zero or `NaN` standing in for it:

- `route` — the fitted objective's Julia type name (`fit.nll === nothing`
  reports `"none"`); the honest, ungeneralised answer to "which internal
  objective fitted this model".
- `integrator` — `fit.marginal` (`:LA`, `:Laplace`, `:VA`, `:AGHQ`).
- `optimizer` — a recorded Optim.jl method label, never inferred as LBFGS
  merely because [`niterations`](@ref) is nonnegative. When
  [`control_info`](@ref) stored `:lbfgs`, `:bfgs`, or `:newton` for the
  **kept** selected stage (`actual_optimizer`, not the last `optimizer_runs`
  entry), the label is `"Optim.LBFGS"` / `"Optim.BFGS"` / `"Optim.Newton"`.
  `:unrecorded` reports stay `missing`. A `-1` count stays `missing` only when
  no method was recorded. With no report, a nonnegative count labels default
  LBFGS only on fitters known to run LBFGS (or `Fminbox(LBFGS)`, reported as
  `"Optim.LBFGS"`) when unrecorded. It stays `missing` on `Beta` (unrecorded
  Newton polish) and on counted BFGS-first routes: Gamma/Student independent
  slopes Laplace and Gaussian random-slope mean plus sigma random intercept.
- `converged` — the optimiser flag AND the degeneracy bar, the same value as
  the top-level bridge `converged` (#949). Since FX3b this is not
  [`is_converged`](@ref), which is also `false` at a `:boundary` optimum; the
  bridge sends [`convergence_status`](@ref) as its own key.
- `iterations` — `niterations(fit)` (accepted final stage, not total work
  across preceding stages); `missing` when unrecorded (`niterations` returns
  `-1`).
- `max_abs_grad`, `grad_source` — the same `(magnitude, source)` pair
  `check_drm` reports as `max_abs_grad`/`grad_source` (`_check_max_abs_grad`);
  `max_abs_grad` is `missing` (not `NaN`) when `grad_source` is `:none` or
  `:unavailable`, i.e. no gradient was actually produced.
- `vcov_complete` — whether `fit.vcov` is finite throughout (`check_drm`'s
  `vcov_complete`).
- `vcov_posdef`, `min_eigval`, `cond` — `check_drm`'s positive-definiteness /
  eigenvalue / condition-number trio, but `missing` (not `check_drm`'s
  documented `false`/`NaN`/`Inf` placeholders) whenever `vcov_complete` is
  `false`, since those three cannot actually be computed then.
- `penalized_map` — `fit.estim_method === :MAP` (`check_drm`'s
  `penalized_map`).
- `boundary` — 1-based indices into `fit.theta`/`diag(fit.vcov)` whose stored
  variance is non-finite or negative (NaN at a coordinate the Hessian guard flagged):
  the coordinates [`stderror`](@ref) reports as `Inf`, or `NaN` at a flagged one. Empty (not `missing`) when
  none are.

# Example
```julia
d = bridge_diagnostics(fit)
d.route        # e.g. "LocScaleObjective"
d.grad_source  # e.g. :stored
```
"""
function bridge_diagnostics(fit::DrmFit)
    grad = _check_max_abs_grad(fit)
    iters = niterations(fit)
    V = fit.vcov
    vcov_complete = all(isfinite, V)
    vcov_posdef, min_eigval, cond_num = if vcov_complete
        S = Symmetric(_status_vcov(fit))   # as `check_drm` (#936)
        ev = eigvals(S)
        mineig = minimum(ev)
        (isposdef(S), mineig, mineig > 0 ? maximum(ev) / mineig : Inf)
    else
        (false, NaN, Inf)
    end
    d = diag(V)
    boundary = findall(i -> !isfinite(d[i]) || d[i] < 0, eachindex(d))
    no_gradient = grad.source in (:none, :unavailable)
    return (
        route = fit.nll === nothing ? "none" : String(nameof(typeof(fit.nll))),
        integrator = fit.marginal,
        optimizer = _bridge_optimizer_label(fit),
        converged = _converged_nondegenerate(fit),
        iterations = iters >= 0 ? iters : missing,
        max_abs_grad = no_gradient ? missing : grad.magnitude,
        grad_source = grad.source,
        vcov_complete = vcov_complete,
        vcov_posdef = vcov_complete ? vcov_posdef : missing,
        min_eigval = vcov_complete ? min_eigval : missing,
        cond = vcov_complete ? cond_num : missing,
        penalized_map = fit.estim_method === :MAP,
        boundary = boundary,
    )
end
