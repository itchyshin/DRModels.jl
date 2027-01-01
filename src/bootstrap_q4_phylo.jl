# Parametric bootstrap of the q=4 phylogenetic location–scale among-axis SDs.
#
# The single-tree complement to Ayumi's across-tree sweep. A bivariate q=4
# σ-phylo fit reports the 4×4 among-axis covariance Σ_a; its diagonal SDs
# sqrt.(diag(Σ_a)) for axes (μ1, μ2, σ1, σ2) are the quantities of interest
# ("is there phylogenetic signal in this trait's mean / in its variance?").
# When an axis collapses the boundary makes a Wald SE or a profile singular
# (profile_result → SingularException) — so neither gives an honest interval.
#
# This bootstrap does: each replicate redraws tip random effects from the fitted
# N(0, Q_cond⁻¹ ⊗ Σ̂_a) on the SAME tree (the exact precision-Cholesky draw the
# verified `simulate_coevolution` uses), adds them to the fitted fixed effects on
# all four axes, regenerates (y1, y2) with the fitted residual ρ12, refits the
# verified q=4 engine with the original estimator (ML or REML), and records
# sqrt.(diag(Σ̂_a)). Percentile CIs respect the
# SD ≥ 0 boundary automatically: a collapsing axis yields an interval whose lower
# end sits at ~0 — the honest "no detectable phylogenetic signal in that axis".

"""
    bootstrap_sigma_a(fit; data, B = 300, level = 0.95, rng = default_rng(),
                      failures = :warn, check_converged = true,
                      q4_g_tol = 1e-4, q4_iterations = 300) -> NamedTuple

Parametric bootstrap of the among-axis standard deviations `sqrt.(diag(Σ_a))`
for a bivariate q=4 phylogenetic location–scale fit
(`drm(bf(mu1=…, mu2=…, sigma1=…, sigma2=…, rho12=…), Gaussian(); tree = …)`).

Returns a `NamedTuple` with

- `summary` — a vector of rows `(param, coef, estimate, std_error, lower, upper)`
  for `param ∈ (:sd_mu1, :sd_mu2, :sd_sigma1, :sd_sigma2)`. `estimate` is the
  fitted SD; `lower`/`upper` are the `level` percentile interval over the
  successful replicates.
- `cor_summary` — the same rows for the 6 among-axis **correlations**
  `(:cor_mu1_mu2, :cor_mu1_sigma1, :cor_mu1_sigma2, :cor_mu2_sigma1,
  :cor_mu2_sigma2, :cor_sigma1_sigma2)` — the coevolutionary correlations of
  `coevolution_cor`, now with CIs. A correlation whose axis collapses is
  unidentified and comes back with a wide interval (e.g. ρ_a(μ1,μ2) spanning the
  sign when a σ-axis pins).
- `status` — `"bootstrap"` when every replicate is kept, `"bootstrap_incomplete"`
  when some are dropped, `"bootstrap_at_boundary"` when the retained draws also sit
  on an SD or correlation bound, or `"bootstrap_unavailable"` when fewer than
  `max(10, attempted ÷ 2)` remain. In that last case every `lower` and `upper` is
  `NaN` and a warning gives the counts. A dropped replicate warns.
- `estimate_outside_interval` — names of the SDs whose estimate lies outside its own
  interval or is below 1e-4. A warning names them; the interval and `status` are not changed.
- `attempted`, `used`, `failed`, `failures`, `level`, `draws` (the `used × 4`
  matrix of replicate SDs), `cor_draws` (`used × 6`), `axes`, `cor_pairs`, `elapsed`.
- `prior_ridge` — the absolute ridge added to `Σ_a` before the replicate random
  effects are drawn: `0.0` unless `Σ_a` is numerically singular, in which case a
  warning names it. A correlation draw whose axis SD is exactly 0 is `NaN` and
  is left out of that correlation's interval, whose limits are `NaN` when fewer than
  `max(10, attempted ÷ 2)` draws are left.

The interval is the honest report at a boundary: when a scale axis carries no
phylogenetic signal its SD collapses and the percentile interval includes ~0,
where the Hessian-based SE / profile is undefined.

A bivariate fit with one structured intercept on `mu1` and `mu2` only (`phylo`, `relmat`,
`animal` or `spatial`, constant `sigma1`, `sigma2` and `rho12`; ML or REML) is covered too. It
has two axes, so `summary` has the rows `:sd_mu1` and `:sd_mu2`, `cor_summary` has
`:cor_mu1_mu2`, and `coef_summary` adds the rows of the means, log residual SDs and
atanh `rho12` on the scale of `coef(fit)`. The tree or matrix is read from the fit, no ridge is
used, and the `q4_*` controls do not apply.

`data` must be the table the
fit was estimated on (the covariate / grouping columns are reused; the two
response columns are overwritten per replicate). If `drm` (or `drm_listwise`)
dropped rows with missing values when fitting the model, passing the original
table works and drops the same rows to match `fit`.

Refits stop at `q4_g_tol = 1e-4` and `q4_f_reltol = 1e-7`, looser than an ML [`drm`](@ref) fit:
what is left to go is small beside the spread of the draws, and a tight rule takes longer.

With `failures = :warn` (default) failed refits are dropped and reported in
`failures`; `failures = :error` rethrows on the first failure.
"""
function bootstrap_sigma_a(fit::DrmFit; data = nothing, B::Real = 300, level::Real = 0.95,
                           rng = Random.default_rng(), failures::Symbol = :warn,
                           check_converged::Bool = true,
                           q4_g_tol::Real = 1e-4, q4_iterations::Int = 300)
    data === nothing && throw(ArgumentError(
        "bootstrap_sigma_a: pass `data =` with the table used to fit the model. " *
        "The fit object does not retain observations."))
    B = _validate_bootstrap_B(B)
    _inform_small_bootstrap(B)
    (failures === :warn || failures === :error) ||
        throw(ArgumentError("failures must be :warn or :error"))
    level = _validate_ci_level(level; what="bootstrap_sigma_a")
    re = fit.ranef
    if re isa NamedTuple && haskey(re, :axes) && re.axes == (:mu1, :mu2) &&
       haskey(re, :structured_type) && fit.formula isa BivariateDrmFormula
        return _bootstrap_sigma_a_q2(fit, data, B, level, rng, failures, check_converged)
    end
    (re isa NamedTuple && haskey(re, :Sigma_a) && haskey(re, :Q_cond) &&
     haskey(re, :phy) && re.phy isa AugmentedPhy && haskey(re, :species) &&
     !isempty(re.species)) || throw(ArgumentError(
        "bootstrap_sigma_a currently supports only tree-driven q=4 phylo fits " *
        "(fit.ranef with Sigma_a / Q_cond / AugmentedPhy phy / species) and q=2 structured fits. " *
        "Non-tree structured providers (spatial / relmat / animal; issue #189) " *
        "do not yet have a bootstrap path."))
    fit.formula isa BivariateDrmFormula || throw(ArgumentError(
        "bootstrap_sigma_a requires a BivariateDrmFormula fit created by drm"))

    Σa = Matrix{Float64}(re.Sigma_a)
    Q_cond = re.Q_cond
    phy = re.phy
    species = collect(Int, re.species)
    form = fit.formula
    fam = fit.family

    # Fixed (RE-free) parts per observation. fit.means/scales hold Xβ only (no
    # BLUP); log σ axes are recovered as log of the reported σ.
    μ1f = Vector{Float64}(fit.means[:mu1])
    μ2f = Vector{Float64}(fit.means[:mu2])
    logσ1f = log.(Vector{Float64}(fit.scales[:sigma1]))
    logσ2f = log.(Vector{Float64}(fit.scales[:sigma2]))
    ρ = Vector{Float64}(fit.scales[:rho12])
    n = length(μ1f)

    obs1 = hasproperty(re, :prob) ? BitVector(re.prob.obs1) : BitVector(.!isnan.(fit.obs[:mu1]))
    obs2 = hasproperty(re, :prob) ? BitVector(re.prob.obs2) : BitVector(.!isnan.(fit.obs[:mu2]))
    fit_has_partial = !(all(obs1) && all(obs2))
    cols0 = _q4_bootstrap_align_data(fit, form, data, obs1, obs2)
    refit_missing = fit_has_partial ? miss_control(response = "include") : nothing

    # leaf → augmented-node position, EXACTLY as the fit extracted its BLUPs
    # (gaussian_bivariate.jl) — guarantees consistency with this re.Q_cond.
    keep = setdiff(1:phy.n_total, [phy.root_index])
    node_pos = Dict(node => i for (i, node) in enumerate(keep))
    leaf_pos = [node_pos[phy.leaf_indices[k]] for k in 1:phy.n_leaves]

    Fchol, prior_ridge = _q4_re_prior_chol(Q_cond, Σa)
    # #1004: the ridge perturbs the simulated truth on an absolute scale, so a
    # nonzero one is reported (and returned) rather than applied silently.
    prior_ridge > 0 && @warn "bootstrap_sigma_a: the fitted Σ_a is numerically singular " *
        "(an axis has collapsed), so the replicate random effects are drawn from " *
        "Σ_a + $(prior_ridge)·I. The added ridge is absolute, not relative to the " *
        "scale of the data; it is returned as `prior_ridge`."

    axes = (:sd_mu1, :sd_mu2, :sd_sigma1, :sd_sigma2)
    # the 6 unique among-axis correlations (axis order mu1=1, mu2=2, σ1=3, σ2=4)
    cor_pairs = ((1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4))
    cor_names = (:cor_mu1_mu2, :cor_mu1_sigma1, :cor_mu1_sigma2,
                 :cor_mu2_sigma1, :cor_mu2_sigma2, :cor_sigma1_sigma2)
    est = sqrt.(max.(diag(Σa), 0.0))
    cor_est = _q4_cor_offdiag(Σa, cor_pairs)
    sd_draws = Matrix{Float64}(undef, B, 4)
    cor_draws = Matrix{Float64}(undef, B, 6)
    ok = falses(B)
    messages = Vector{Union{Nothing,String}}(nothing, B)
    refit_error = fill(false, B)
    seeds = rand(rng, UInt, B)

    function run_one!(b)
        rr = Random.MersenneTwister(seeds[b])
        try
            u = Fchol.UP \ randn(rr, size(Fchol, 1))
            U = reshape(u, 4, :)            # 4 × length(keep), axis-inner
            Uleaf = U[:, leaf_pos]          # 4 × n_leaves
            μ1 = μ1f .+ Uleaf[1, species]
            μ2 = μ2f .+ Uleaf[2, species]
            σ1 = exp.(logσ1f .+ Uleaf[3, species])
            σ2 = exp.(logσ2f .+ Uleaf[4, species])
            e1 = randn(rr, n)
            e2 = randn(rr, n)
            y1 = μ1 .+ σ1 .* e1
            y2 = μ2 .+ σ2 .* (ρ .* e1 .+ sqrt.(max.(1 .- ρ .^ 2, 0.0)) .* e2)
            if fit_has_partial
                for i in 1:n
                    obs1[i] || (y1[i] = NaN)
                    obs2[i] || (y2[i] = NaN)
                end
            end
            datab = merge(cols0,
                          NamedTuple{(form.response1, form.response2)}((y1, y2)))
            fitb = drm(form, fam; data = datab, tree = phy,
                       q4_g_tol = q4_g_tol, q4_f_reltol = 1e-7, q4_iterations = q4_iterations,
                       q4_vcov = false, method = fit.estim_method,
                       missing = refit_missing)
            # FX3b: keep boundary draws; #1570 binomial separation geometry
            if check_converged && !_bootstrap_refit_ok(fitb)
                messages[b] = _BOOTSTRAP_UNCONVERGED
                return nothing
            end
            Σb = Matrix{Float64}(fitb.ranef.Sigma_a)
            sd_draws[b, :] = sqrt.(max.(diag(Σb), 0.0))
            cor_draws[b, :] = _q4_cor_offdiag(Σb, cor_pairs)
            ok[b] = true
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the bootstrap (#1705)
            messages[b] = sprint(showerror, err)
            refit_error[b] = true
        end
        return nothing
    end

    elapsed = @elapsed for b in 1:B
        run_one!(b)
    end

    failure_rows = NamedTuple{(:replicate, :seed, :message),Tuple{Int,UInt,String}}[]
    for b in 1:B
        messages[b] === nothing && continue
        push!(failure_rows, (replicate = b, seed = seeds[b], message = messages[b]::String))
    end
    if failures === :error && any(refit_error)
        first_b = findfirst(refit_error)
        throw(ErrorException("bootstrap_sigma_a failed in $(count(refit_error)) of " *
            "$B replicates; first failure replicate $(first_b), seed $(seeds[first_b]): $(messages[first_b])"))
    end
    used = count(ok)
    if used == 0
        detail = isempty(failure_rows) ? "" : begin
            f = first(failure_rows)
            "; first failure replicate $(f.replicate), seed $(f.seed): $(f.message)"
        end
        throw(ErrorException("all $B bootstrap_sigma_a replicates failed$detail"))
    end

    used_sd = sd_draws[ok, :]
    used_cor = cor_draws[ok, :]
    α = (1 - level) / 2
    RowT = NamedTuple{(:param, :coef, :estimate, :std_error, :lower, :upper),
                      Tuple{Symbol,String,Float64,Float64,Float64,Float64}}
    summary = RowT[]
    for a in 1:4
        push!(summary, _q4_boot_row(axes[a], est[a], @view(used_sd[:, a]), α, B))
    end
    cor_summary = RowT[]
    for c in 1:6
        push!(cor_summary, _q4_boot_row(cor_names[c], cor_est[c], @view(used_cor[:, c]), α, B))
    end

    boundary_params = String[]
    if used >= _BOOTSTRAP_BOUNDARY_MIN_DRAWS
        for a in 1:4
            _bootstrap_param_at_boundary(axes[a], @view used_sd[:, a]) || continue
            push!(boundary_params, String(axes[a]))
        end
        for c in 1:6
            # An undefined correlation (NaN: an axis SD of exactly 0 in that
            # draw) counts as a draw on the bound, not as a missing draw.
            col = map(v -> isfinite(v) ? v : 1.0, @view used_cor[:, c])
            _bootstrap_param_at_boundary(cor_names[c], col) || continue
            push!(boundary_params, String(cor_names[c]))
        end
    end
    failed_n = length(failure_rows)
    status = _finish_bootstrap_status(used, failed_n, boundary_params)
    estimate_outside_interval = String[String(r.param) for r in summary
                                       if _bootstrap_estimate_outside(r, identity)]
    _warn_bootstrap_estimate_outside(estimate_outside_interval)

    return (summary = summary, cor_summary = cor_summary, failures = failure_rows,
            attempted = B, used = used, failed = failed_n, seeds = seeds,
            level = level, draws = used_sd, cor_draws = used_cor, axes = axes,
            cor_pairs = cor_names, elapsed = elapsed, status = status,
            boundary_params = boundary_params,
            estimate_outside_interval = estimate_outside_interval,
            check_converged = check_converged,
            prior_ridge = prior_ridge)
end

# One percentile row over the finite draws of a column. A correlation draw is
# NaN when an axis SD is exactly 0 in that replicate (#1004); those draws are
# left out of the interval instead of entering as fake zeros. Fewer finite draws
# than `_bootstrap_floor(attempted)` give NaN limits, whatever the run's own status.
function _q4_boot_row(param::Symbol, estimate::Real, col::AbstractVector, α::Real,
                      attempted::Integer = length(col))
    v = filter(isfinite, col)
    ok = length(v) >= _bootstrap_floor(attempted)
    return (param = param, coef = String(param), estimate = Float64(estimate),
            std_error = length(v) >= 2 ? (allequal(v) ? 0.0 : Statistics.std(v)) : NaN,
            lower = ok ? _bootstrap_percentile(v, α) : NaN,
            upper = ok ? _bootstrap_percentile(v, 1 - α) : NaN)
end

# The 6 unique among-axis correlations from a 4×4 Σ_a, in `pairs` order. A
# collapsed axis (SD ≈ 0) makes its correlations unidentified — they come back
# wide under the bootstrap: the honest "this coevolution correlation isn't
# estimable here" report (e.g. ρ_a(μ1,μ2) riding toward ±1 when a σ-axis pins).
# An axis SD of exactly 0 leaves the correlation undefined: NaN, not 0.0. A
# substituted 0.0 entered the percentile interval as a real draw and pulled an
# unidentified correlation toward "estimated near 0" (#1004).
function _q4_cor_offdiag(Σ::AbstractMatrix, pairs)
    sd = sqrt.(max.(diag(Σ), 0.0))
    return Float64[(sd[i] > 0 && sd[j] > 0) ?
                   clamp(Σ[i, j] / (sd[i] * sd[j]), -1.0, 1.0) : NaN
                   for (i, j) in pairs]
end

# Cholesky of the tip-RE prior precision kron(Q_cond, Σ_a⁻¹). Σ_a may be near
# singular at a σ-collapse; add a vanishing ridge only if the bare inverse fails,
# so the common path is byte-identical to the engine's own prior_precision draw.
# Returns `(chol, ridge)`; the caller reports a nonzero ridge (#1004).
function _q4_re_prior_chol(Q_cond, Σa::AbstractMatrix)
    Σ = Matrix{Float64}(Σa)
    for ridge in (0.0, 1e-10, 1e-8, 1e-6)
        Σr = ridge == 0.0 ? Σ : Σ + ridge * I
        try
            P = prior_precision(Q_cond, inv(Symmetric(Σr)))
            return cholesky(Symmetric(P)), ridge
        catch err
            err isa InterruptException && rethrow()
            continue
        end
    end
    error("bootstrap_sigma_a: could not form a positive-definite tip-RE prior " *
          "precision from Σ_a (an axis is fully collapsed); try fewer axes")
end

# Align `data` to the rows `fit` was estimated on (#1932). When `drm` (or
# `drm_listwise`) dropped rows with missing responses, predictors, or grouping
# labels, passing the original table to `bootstrap_sigma_a` previously left
# `cols0` longer than the simulated `y1`/`y2` (length `n`), producing a ragged
# table that made every replicate refit fail.
function _q4_bootstrap_align_data(fit::DrmFit, form::BivariateDrmFormula, data,
                                  obs1::AbstractVector{Bool}, obs2::AbstractVector{Bool})
    Tables.istable(data) || throw(ArgumentError(
        "bootstrap_sigma_a: `data` must be a Tables.jl-compatible column table " *
        "(e.g. a NamedTuple of vectors or a DataFrame)."))
    cols = Tables.columntable(data)
    _require_formula_column_lengths(form, cols; context = "bootstrap_sigma_a")

    re = fit.ranef
    phy = re.phy
    species = collect(Int, re.species)
    n = length(species)
    grp = hasproperty(re, :group) ? Symbol(re.group) : nothing
    preds = _predictor_columns(form)

    n_data = if haskey(cols, form.response1)
        length(cols[form.response1])
    elseif haskey(cols, form.response2)
        length(cols[form.response2])
    elseif grp !== nothing && haskey(cols, grp)
        length(cols[grp])
    elseif !isempty(cols)
        length(first(cols))
    else
        0
    end

    if n_data < n
        throw(ArgumentError(
            "bootstrap_sigma_a: `data` has $n_data rows, but `fit` was estimated on $n rows; " *
            "pass the same `data` table used to fit the model."))
    end

    # When the fit kept partially observed response rows (`miss_control(response = "include")`),
    # only rows with missing predictors or grouping labels were dropped; otherwise incomplete
    # response rows were dropped too (default `miss_control(response = "drop")` / `drm_listwise`).
    fit_has_partial = !(all(obs1) && all(obs2))
    check_cols = Symbol[]
    append!(check_cols, preds)
    grp !== nothing && push!(check_cols, grp)
    # A table with exactly `n` rows needs no row drop on the responses: every
    # replicate overwrites both, so holes in them are harmless.
    if !fit_has_partial && n_data > n
        push!(check_cols, form.response1, form.response2)
    end
    unique!(check_cols)

    for c in check_cols
        haskey(cols, c) || continue
        col = cols[c]
        col isa AbstractVector || continue
        length(col) == n_data || throw(ArgumentError(
            "bootstrap_sigma_a: column `$c` has $(length(col)) value(s), expected $n_data; " *
            "every column the formula uses must have one value per row."))
    end

    keep = trues(n_data)
    for c in check_cols
        haskey(cols, c) || continue
        col = cols[c]
        col isa AbstractVector || continue
        for (i, v) in enumerate(col)
            _is_missing_cell(v) && (keep[i] = false)
        end
    end

    n_keep = count(keep)
    if n_keep != n
        kind = fit_has_partial ? "rows with complete predictors/grouping" : "complete rows"
        throw(ArgumentError(
            "bootstrap_sigma_a: `data` has $n_data rows ($n_keep $kind for this formula), " *
            "but `fit` was estimated on $n rows; pass the same `data` table used to fit the model."))
    end

    cols0 = n_keep == n_data ?
        NamedTuple{keys(cols)}(map(_narrow_nomissing, values(cols))) :
        _subset_rows_narrowed(cols, keep)

    if grp !== nothing
        haskey(cols0, grp) || throw(ArgumentError(
            "bootstrap_sigma_a: grouping column `$grp` is not in `data`."))
        sp_data = _phylo_species_index(phy, cols0[grp])
        sp_data == species || throw(ArgumentError(
            "bootstrap_sigma_a: the grouping column `$grp` in `data` does not match the " *
            "species sequence `fit` was estimated on; pass the same `data` table used to " *
            "fit the model."))
    end

    return cols0
end

# The same bootstrap for a q=2 structured fit: one `phylo` / `relmat` / `animal` / `spatial`
# intercept shared by mu1 and mu2, with constant residual SDs and correlation. The refit calls
# the route's own fitter with the tree or covariance stored on the fit, so the caller need not
# supply `K` / `A` / `coords` again.
function _bootstrap_sigma_a_q2(fit::DrmFit, data, B::Int, level::Real, rng, failures::Symbol,
                               check_converged::Bool)
    re = fit.ranef
    form = fit.formula
    # the rows the fit used, as `drm` selects them (the fit has already reported any it dropped)
    cols0 = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        d = _drop_missing_predictor_rows(form, Tables.columntable(data))
        Tables.columntable(_apply_bivariate_response_policy(form, d, nothing))
    end
    n = length(fit.means[:mu1])
    length(getproperty(cols0, form.response1)) == n || throw(ArgumentError(
        "bootstrap_sigma_a: `data` gives $(length(getproperty(cols0, form.response1))) usable rows but " *
        "the fit used $n; pass the table the model was fitted to"))
    fixed, _ = _bivariate_q4_marker(Dict(form.forms))
    is_tree = re.structured_type === :phylo
    marker = (:structured_q2, is_tree ? :phylo : :relmat, re.group)
    tree = is_tree ? re.phy : nothing
    C = is_tree ? nothing : Matrix(Symmetric(inv(cholesky(Symmetric(Matrix{Float64}(re.Q_cond))))))
    refit(datab) = _fit_bivariate_q2_structured(form, fit.family, datab, fixed, marker, tree, C,
                                                nothing, nothing; g_tol = 1e-8, method = fit.estim_method)

    Λ = Matrix{Float64}(re.Sigma_a)
    E = eigen(Symmetric(Λ))
    root = E.vectors * Diagonal(sqrt.(max.(E.values, 0.0)))   # root * root' = Λ, also when singular
    chQ = cholesky(Symmetric(SparseMatrixCSC{Float64,Int}(sparse(re.Q_cond))))
    node = if is_tree
        keep = setdiff(1:re.phy.n_total, [re.phy.root_index])
        pos = Dict(v => i for (i, v) in enumerate(keep))
        [pos[re.phy.leaf_indices[s]] for s in re.species]
    else
        collect(Int, re.group_index)
    end
    σ1, σ2, ρ = first(fit.scales[:sigma1]), first(fit.scales[:sigma2]), first(fit.scales[:rho12])

    est = coef(fit)
    sd_draws = Matrix{Float64}(undef, B, 2)
    cor_draws = Matrix{Float64}(undef, B, 1)
    coef_draws = Matrix{Float64}(undef, B, length(est))
    ok = fill(false, B)
    messages = Vector{Union{Nothing,String}}(nothing, B)
    refit_error = fill(false, B)
    seeds = rand(rng, UInt, B)
    elapsed = @elapsed for b in 1:B
        rr = Random.MersenneTwister(seeds[b])
        try
            U = (chQ.UP \ randn(rr, size(chQ, 1), 2)) * root'
            e1, e2 = randn(rr, n), randn(rr, n)
            y1 = fit.means[:mu1] .+ U[node, 1] .+ σ1 .* e1
            y2 = fit.means[:mu2] .+ U[node, 2] .+ σ2 .* (ρ .* e1 .+ sqrt(1 - ρ^2) .* e2)
            datab = merge(cols0, NamedTuple{(form.response1, form.response2)}((y1, y2)))
            fitb = _without_boundary_warnings(() -> refit(datab))
            if check_converged && !_bootstrap_refit_ok(fitb)
                messages[b] = _BOOTSTRAP_UNCONVERGED
                continue
            end
            Λb = Matrix{Float64}(fitb.ranef.Sigma_a)
            sd_draws[b, :] = sqrt.(max.(diag(Λb), 0.0))
            cor_draws[b, :] = _q4_cor_offdiag(Λb, ((1, 2),))
            coef_draws[b, :] = coef(fitb)
            ok[b] = true
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the bootstrap (#1705)
            messages[b] = sprint(showerror, err)
            refit_error[b] = true
        end
    end

    failure_rows = NamedTuple{(:replicate, :seed, :message),Tuple{Int,UInt,String}}[
        (replicate = b, seed = seeds[b], message = messages[b]) for b in 1:B if messages[b] !== nothing]
    if failures === :error && any(refit_error)
        b = findfirst(refit_error)
        throw(ErrorException("bootstrap_sigma_a failed in $(count(refit_error)) of $B replicates; " *
            "first failure replicate $b, seed $(seeds[b]): $(messages[b])"))
    end
    used = count(ok)
    used == 0 && throw(ErrorException("all $B bootstrap_sigma_a replicates failed; first failure " *
        "replicate 1, seed $(seeds[1]): $(messages[1])"))
    used_sd, used_cor = sd_draws[ok, :], cor_draws[ok, :]
    α = (1 - level) / 2
    axes = (:sd_mu1, :sd_mu2)
    cor_names = (:cor_mu1_mu2,)
    summary = [_q4_boot_row(axes[a], sqrt(max(Λ[a, a], 0.0)), used_sd[:, a], α, B) for a in 1:2]
    cor_summary = [_q4_boot_row(cor_names[1], _q4_cor_offdiag(Λ, ((1, 2),))[1], used_cor[:, 1], α, B)]
    coef_summary = filter(r -> r.param !== :phylocov,
                          _bootstrap_summary_rows(fit, coef_draws[ok, :], est, level, B))
    boundary_params = String[]
    if used >= _BOOTSTRAP_BOUNDARY_MIN_DRAWS
        for (nm, col) in ((axes[1], used_sd[:, 1]), (axes[2], used_sd[:, 2]),
                          (cor_names[1], map(v -> isfinite(v) ? v : 1.0, used_cor[:, 1])))
            _bootstrap_param_at_boundary(nm, col) && push!(boundary_params, String(nm))
        end
    end
    status = _finish_bootstrap_status(used, length(failure_rows), boundary_params)
    estimate_outside_interval = String[String(r.param) for r in summary
                                       if _bootstrap_estimate_outside(r, identity)]
    _warn_bootstrap_estimate_outside(estimate_outside_interval)
    return (summary = summary, cor_summary = cor_summary, coef_summary = coef_summary,
            failures = failure_rows, attempted = B, used = used, failed = length(failure_rows),
            seeds = seeds, level = level, draws = used_sd, cor_draws = used_cor, axes = axes,
            cor_pairs = cor_names, elapsed = elapsed, status = status,
            boundary_params = boundary_params,
            estimate_outside_interval = estimate_outside_interval,
            check_converged = check_converged, prior_ridge = 0.0)
end
