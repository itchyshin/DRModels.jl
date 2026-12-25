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
where the Hessian-based SE / profile is undefined. `data` must be the table the
fit was estimated on (the covariate / grouping columns are reused; the two
response columns are overwritten per replicate).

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
    _q4_boot_controls(q4_g_tol, q4_iterations)
    B = _validate_bootstrap_B(B)
    _inform_small_bootstrap(B)
    (failures === :warn || failures === :error) ||
        throw(ArgumentError("failures must be :warn or :error"))
    level = _validate_ci_level(level; what="bootstrap_sigma_a")
    re = fit.ranef
    (re isa NamedTuple && haskey(re, :Sigma_a) && haskey(re, :Q_cond) &&
     haskey(re, :phy) && re.phy isa AugmentedPhy && haskey(re, :species) &&
     re.species isa AbstractVector && !isempty(re.species)) || throw(ArgumentError(
        "bootstrap_sigma_a currently supports only tree-driven q=4 phylo fits " *
        "(fit.ranef with Sigma_a / Q_cond / AugmentedPhy phy / species). " *
        "Non-tree structured providers (spatial / relmat / animal; issue #189) " *
        "do not yet have a bootstrap path."))
    fit.formula isa BivariateDrmFormula || throw(ArgumentError(
        "bootstrap_sigma_a requires a BivariateDrmFormula fit created by drm"))

    _q4_boot_covariance(re.Sigma_a)
    Σa = Matrix{Float64}(re.Sigma_a)
    Q_cond = re.Q_cond
    phy = re.phy
    _q4_boot_tree(Q_cond, phy.n_total, phy.root_index, phy.n_leaves, phy.leaf_indices)
    _q4_boot_species(re.species, phy.n_leaves)
    species = collect(Int, re.species)
    form = fit.formula
    fam = fit.family

    # Fixed (RE-free) parts per observation. fit.means/scales hold Xβ only (no
    # BLUP); log σ axes are recovered as log of the reported σ.
    n = length(species)
    _q4_boot_predictors(fit.means, fit.scales, n)
    μ1f = Vector{Float64}(fit.means[:mu1])
    μ2f = Vector{Float64}(fit.means[:mu2])
    logσ1f = log.(Vector{Float64}(fit.scales[:sigma1]))
    logσ2f = log.(Vector{Float64}(fit.scales[:sigma2]))
    ρ = Vector{Float64}(fit.scales[:rho12])
    cols0 = Tables.columntable(data)
    _q4_boot_table(cols0, n)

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
            datab = merge(cols0,
                          NamedTuple{(form.response1, form.response2)}((y1, y2)))
            fitb = drm(form, fam; data = datab, tree = phy,
                       q4_g_tol = q4_g_tol, q4_iterations = q4_iterations,
                       q4_vcov = false, method = fit.estim_method)
            # FX3b: keep boundary draws; #1570 binomial separation geometry
            if check_converged && !_bootstrap_refit_ok(fitb)
                messages[b] = _BOOTSTRAP_UNCONVERGED
                return nothing
            end
            Σb = Matrix{Float64}(fitb.ranef.Sigma_a)
            _q4_boot_covariance(Σb)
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

function _q4_boot_controls(q4_g_tol, q4_iterations)
    (q4_g_tol isa Real && isfinite(q4_g_tol) && q4_g_tol > 0) ||
        throw(ArgumentError("q4_g_tol must be finite and positive"))
    (q4_iterations isa Real && isfinite(q4_iterations) && isinteger(q4_iterations) &&
     1 <= q4_iterations <= typemax(Int)) ||
        throw(ArgumentError("q4_iterations must be a positive integer representable as Int"))
    return nothing
end

function _q4_boot_covariance(Σ)
    (Σ isa AbstractMatrix && size(Σ) == (4, 4)) ||
        throw(ArgumentError("Sigma_a must be a 4 by 4 covariance matrix"))
    all(x -> x isa Real && isfinite(x), Σ) ||
        throw(ArgumentError("Sigma_a must contain only finite real values"))
    isapprox(Σ, transpose(Σ)) || throw(ArgumentError("Sigma_a must be symmetric"))
    all(i -> Σ[i, i] >= 0, 1:4) ||
        throw(ArgumentError("Sigma_a diagonal variances must be nonnegative"))
    return nothing
end

function _q4_boot_precision(Q_cond)
    (Q_cond isa AbstractMatrix && size(Q_cond, 1) > 0 &&
     size(Q_cond, 1) == size(Q_cond, 2)) ||
        throw(ArgumentError("Q_cond must be a nonempty square precision matrix"))
    entries = Q_cond isa SparseMatrixCSC ? nonzeros(Q_cond) : Q_cond
    all(x -> x isa Real && isfinite(x), entries) ||
        throw(ArgumentError("Q_cond must contain only finite real values"))
    return nothing
end

function _q4_boot_tree(Q_cond, n_total, root_index, n_leaves, leaf_indices)
    _q4_boot_precision(Q_cond)
    (n_total >= 2 && size(Q_cond, 1) == n_total - 1) ||
        throw(ArgumentError("Q_cond must have n_total - 1 rows after conditioning on the root"))
    1 <= root_index <= n_total || throw(ArgumentError("root_index must be in 1:n_total"))
    (n_leaves > 0 && length(leaf_indices) == n_leaves) ||
        throw(ArgumentError("leaf_indices must have positive length n_leaves"))
    all(i -> i isa Integer && 1 <= i <= n_total && i != root_index, leaf_indices) ||
        throw(ArgumentError("leaf_indices must refer to non-root nodes in 1:n_total"))
    allunique(leaf_indices) || throw(ArgumentError("leaf_indices must be unique"))
    return nothing
end

function _q4_boot_species(species, n_leaves)
    (species isa AbstractVector && !isempty(species) &&
     all(i -> i isa Integer && 1 <= i <= n_leaves, species)) ||
        throw(ArgumentError("species must be a nonempty vector of integer indices in 1:n_leaves"))
    return nothing
end

function _q4_boot_predictors(means, scales, n)
    n > 0 || throw(ArgumentError("species must contain at least one observation"))
    for (source, key) in ((means, :mu1), (means, :mu2), (scales, :sigma1),
                          (scales, :sigma2), (scales, :rho12))
        haskey(source, key) || throw(ArgumentError("fit must contain $key"))
        x = source[key]
        (x isa AbstractVector && length(x) == n) ||
            throw(ArgumentError("$key must have the same length as species ($n)"))
        all(t -> t isa Real && isfinite(t), x) ||
            throw(ArgumentError("$key must contain only finite real values"))
        if key === :sigma1 || key === :sigma2
            all(>(0), x) || throw(ArgumentError("$key must be strictly positive"))
        elseif key === :rho12
            all(t -> abs(t) <= 1, x) || throw(ArgumentError("rho12 must lie in [-1, 1]"))
        end
    end
    return nothing
end

function _q4_boot_table(cols, n)
    (!isempty(cols) && all(col -> length(col) == n, values(cols))) ||
        throw(ArgumentError("data must contain columns with exactly $n fitted observation rows"))
    return nothing
end

# One percentile row over the finite draws of a column. A correlation draw is
# NaN when an axis SD is exactly 0 in that replicate (#1004); those draws are
# left out of the interval instead of entering as fake zeros. Fewer finite draws
# than `_bootstrap_floor(attempted)` give NaN limits, whatever the run's own status.
function _q4_boot_row(param::Symbol, estimate::Real, col::AbstractVector, α::Real,
                      attempted::Integer = length(col))
    (isfinite(α) && 0 < α < 0.5) ||
        throw(ArgumentError("α must be finite and strictly between 0 and 0.5"))
    attempted >= 1 || throw(ArgumentError("attempted must be at least 1"))
    length(col) <= attempted || throw(ArgumentError("col cannot contain more draws than attempted"))
    # Undefined correlations are intentional NaNs, not infinite estimates.
    (isfinite(estimate) || (isnan(estimate) && !startswith(String(param), "sd_"))) ||
        throw(ArgumentError("estimate must be finite except for an unidentified correlation"))
    all(x -> x isa Real && !isinf(x), col) ||
        throw(ArgumentError("col must contain real draws without infinite values"))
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
    _q4_boot_covariance(Σ)
    sd = sqrt.(max.(diag(Σ), 0.0))
    result = Float64[]
    for pair in pairs
        ((pair isa Tuple || pair isa AbstractVector || pair isa Pair) && length(pair) == 2) ||
            throw(ArgumentError("pairs must contain two axis indices per entry"))
        i, j = pair
        (i isa Integer && !(i isa Bool) && j isa Integer && !(j isa Bool) &&
         1 <= i <= 4 && 1 <= j <= 4 && i != j) ||
            throw(ArgumentError("pairs must contain distinct integer axis indices in 1:4"))
        push!(result, (sd[i] > 0 && sd[j] > 0) ?
              clamp(Σ[i, j] / (sd[i] * sd[j]), -1.0, 1.0) : NaN)
    end
    return result
end

# Cholesky of the tip-RE prior precision kron(Q_cond, Σ_a⁻¹). Σ_a may be near
# singular at a σ-collapse; add a vanishing ridge only if the bare inverse fails,
# so the common path is byte-identical to the engine's own prior_precision draw.
# Returns `(chol, ridge)`; the caller reports a nonzero ridge (#1004).
function _q4_re_prior_chol(Q_cond, Σa::AbstractMatrix)
    _q4_boot_precision(Q_cond)
    _q4_boot_covariance(Σa)
    Σ = Matrix{Float64}(Σa)
    all(isfinite, Σ) || throw(ArgumentError("Sigma_a must be representable by finite Float64 values"))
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
    throw(ArgumentError("bootstrap_sigma_a: Q_cond and Sigma_a must yield a positive-definite " *
                        "tip-RE prior precision after the permitted covariance ridges"))
end
