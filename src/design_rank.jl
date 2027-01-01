# design_rank.jl: rank check of each parameter's fixed-effect design (#1110).
#
# A design with an aliased column (`sigma ~ 1 + x + z` with `z = 2x + 1`, or a
# duplicated column) leaves the likelihood flat along the alias direction. The
# optimiser still "converges", the Hessian is singular, and the guarded
# pseudo-inverse in `_vcov_from_hessian` reports finite SEs for coefficients
# that are not identified. drmTMB reports `is_converged` FALSE and a
# `fixed_effect_rank_deficiency` warning; this file does the same here.
#
# Scope: the check runs once per fit. The Gaussian location-scale route calls it
# itself (`_drm_gaussian_fit`). Every other univariate route gets it from the
# `@drm_entry` wrapper (`_precheck_design_rank`, which builds the fixed-effect
# designs of the formula once, and `_apply_design_rank` on the finished fit).
# The pseudo-inverse itself is unchanged: only the aliased coordinates'
# covariance rows/columns are set to NaN, and the fit is flagged.

# Relative tolerance on a column's residual after projecting out the columns
# before it. An exact alias leaves ~1e-16; a merely near-collinear pair
# (r = 0.9999 gives ~1e-2) is far above this.
const _DESIGN_RANK_RTOL = 1e-10

"""
    _design_rank(X, names) -> Union{Nothing, NamedTuple}

`nothing` when `X` has full column rank. Otherwise `(rank, ncol, aliased)`:
`rank` comes from a column-pivoted QR (`|R[i,i]| > rtol * |R[1,1]|`) and
`aliased` names the columns that are linear combinations of the columns before
them, so the reported name is the later duplicate (`z`, not the intercept).
"""
function _design_rank(X::AbstractMatrix{<:Union{Missing,Real}}, names::AbstractVector{<:AbstractString})
    n, p = size(X)
    length(names) == p || throw(DimensionMismatch("design has $p columns but $(length(names)) coefficient names"))
    (p == 0 || n == 0 || !all(x -> !ismissing(x) && isfinite(x), X)) && return nothing
    # W7D-W16-F1: normalise before taking norms. In particular, do not lose
    # an entire finite BigFloat column when converting it to Float64.
    Xn = Matrix{Float64}(X)
    for (j, srcj) in enumerate(axes(X, 2))
        col = view(Xn, :, j)
        mj = maximum(abs, col)
        if !isfinite(mj) || (mj < floatmin(Float64) && any(!iszero, view(X, :, srcj)))
            # Only unusual, wider-than-Float64 inputs need the wider arithmetic.
            # Convert before abs so typemin of a signed integer is safe too.
            wide = BigFloat.(view(X, :, srcj))
            m = maximum(abs, wide)
            (isfinite(m) && m > 0) || return nothing
            for (i, x) in enumerate(wide)
                col[i] = Float64(x / m)
            end
        else
            iszero(mj) && continue
            col ./= mj
        end
        d = norm(col)
        (isfinite(d) && d > 0) || return nothing
        col ./= d
    end
    F = qr(Xn, ColumnNorm())
    R = abs.(diag(F.R))
    rk = count(>(_DESIGN_RANK_RTOL * R[1]), R)
    rk >= p && return nothing
    # Reorthogonalise in column order: a nearly dependent earlier column
    # can otherwise leave a spurious residual on a later exact alias.
    Q = Vector{Vector{Float64}}()
    aliased = String[]
    labels = collect(names)
    for j in 1:p
        v = Xn[:, j]; nv = norm(v)
        for _ in 1:2
            for q in Q
                v .-= dot(q, v) .* q
            end
        end
        residual = norm(v)
        if residual <= _DESIGN_RANK_RTOL * nv || iszero(nv)
            push!(aliased, String(labels[j]))
        else
            push!(Q, v ./ residual)
        end
    end
    # Keep the pivoted QR authoritative at the numerical rank threshold.
    if length(aliased) != p - rk
        aliased = String.(labels[sort(F.p[rk+1:end])])
    end
    return (rank = rk, ncol = p, aliased = aliased)
end

# Per-fit findings travel from the design hook to the `drm` entry wrapper through
# task-local storage, so no fitter signature changes.
const _DESIGN_RANK_KEY = :drm_design_rank_findings
const _DESIGN_RANK_SKIP_KEY = :drm_design_rank_skip_precheck

_design_rank_pending() = get(task_local_storage(), _DESIGN_RANK_KEY, nothing) !== nothing

# The aliased columns that take one value on every row: a predictor that never varies (next
# to an intercept) or is zero throughout. A constant column that is not aliased, as in
# `0 + z`, is estimable and is not listed.
_never_varying(X, names, aliased) =
    String[String(names[j]) for j in axes(X, 2)
           if String(names[j]) in aliased && allequal(view(X, :, j))]

_never_varies_message(cols) = join(("`$c`" for c in cols), ", ") *
    (length(cols) == 1 ? " never varies, so its effect cannot be estimated" :
     " never vary, so their effects cannot be estimated") *
    " (one value on every row used in the fit)"

# An `sd()` formula with such a predictor is refused, like any other rank-deficient
# group-level design. `X` holds the rows used in the fit.
function _refuse_never_varying_sd(X, names, grp)
    r = _design_rank(X, names)
    r === nothing && return nothing
    cols = _never_varying(X, names, r.aliased)
    isempty(cols) || throw(ArgumentError("drm: sd($grp): " * _never_varies_message(cols) *
        ". Remove it from the `sd()` formula, or check the data."))
    return nothing
end

function _design_rank_message(f)
    parts = ["`$(b.param)` block: $(join(b.aliased, ", ")) (design rank $(b.rank) of $(b.ncol) columns)" *
             (isempty(get(b, :constant, ())) ? "" : "; " * _never_varies_message(b.constant))
             for b in f]
    return "fixed_effect_rank_deficiency: a fixed-effect design is rank-deficient, so some " *
           "coefficients are not identified. Aliased coefficient(s): " * join(parts, "; ") *
           ". Drop or recode the aliased column(s). Wald SEs for the aliased coefficient(s) are " *
           "reported NaN and the fit is flagged not converged (`is_converged`); the " *
           "log-likelihood and the other estimates are unaffected."
end

"""
    _check_fixed_design_rank(designs...)

Hook called once after the designs are built. Each argument is
`(param::Symbol, X, names)`. Records the rank-deficient blocks for the `drm`
entry wrapper (`_apply_design_rank`) and warns once. Clears any stale record
from an earlier fit on the same task first.
"""
function _check_fixed_design_rank(designs...)
    # Clear before inspecting any design, including when validation throws.
    delete!(task_local_storage(), _DESIGN_RANK_KEY)
    found = NamedTuple[]
    for (param, X, nms) in designs
        r = _design_rank(X, nms)
        r === nothing ||
            push!(found, (param = param, r..., constant = _never_varying(X, nms, r.aliased)))
    end
    if !isempty(found)
        task_local_storage(_DESIGN_RANK_KEY, found)
        @warn _design_rank_message(found) aliased_blocks = found
    end
    return nothing
end

# The check for every univariate route except the Gaussian one, which makes its own call. It
# rebuilds each fixed-effect design from the formula (random, structured and offset terms
# stripped) and hands them to `_check_fixed_design_rank`. It is advisory: a formula or data
# the design builder cannot read is left for the route to refuse in its own words, and so is
# a response with missing values (the route refits on the observed rows and checks them).
# A full-rank design changes nothing: the pending record is only cleared.
function _precheck_design_rank(f, fam, data)
    # A route that calls `drm` again for the same data (LogNormal `marginal = :Laplace`) has
    # already run the check in the outer call: the inner call leaves the pending record alone,
    # so the warning is printed once and the inner fit consumes the record.
    get(task_local_storage(), _DESIGN_RANK_SKIP_KEY, false) === true && return nothing
    delete!(task_local_storage(), _DESIGN_RANK_KEY)
    f isa BivariateDrmFormula && return _precheck_bivariate_design_rank(f, data)
    (f isa DrmFormula && !(fam isa Gaussian)) || return nothing
    designs = Tuple{Symbol,Matrix{Float64},Vector{String}}[]
    try
        raw = _table_column(data, f.response)
        any(v -> ismissing(v) || (v isa AbstractFloat && isnan(v)), raw) && return nothing
        for (p, rhs) in f.forms
            startswith(String(p), "sd") && continue          # sd(group) ~ ..., sd_phylo, sdtarget_*
            fixed = first(_split_ranef(rhs; allow_phylo_slope = true, allow_temporal = true,
                allow_animal_slope = true, allow_animal_intercept_slope = true,
                allow_relmat_slope = true, allow_relmat_intercept_slope = true,
                allow_spatial_slope = true, allow_spatial_intercept_slope = true,
                allow_labelled_intercept_slope = true))
            fixed, _ = _extract_offset(fixed)
            _, X, nms = _design(f.response, fixed, data)
            length(nms) == size(X, 2) || return nothing
            push!(designs, (p, Matrix{Float64}(X), String.(nms)))
        end
    catch err
        err isa InterruptException && rethrow()
        return nothing
    end
    isempty(designs) || _check_fixed_design_rank(designs...)
    return nothing
end

# The same advisory check for a two-response formula, on the rows that inform each parameter:
# its own response for `mu1`/`sigma1` and `mu2`/`sigma2`, both for `rho12`, either otherwise.
function _precheck_bivariate_design_rank(f, data)
    designs = Tuple{Symbol,Matrix{Float64},Vector{String}}[]
    try
        obs1, obs2 = map((f.response1, f.response2)) do resp
            last(_coerce_response_column(_table_column(data, resp); name = String(resp)))
        end
        for (p, rhs) in f.forms
            p in (:mu1, :sigma1, :mu2, :sigma2, :rho12, :nu) || continue
            fixed = first(_split_ranef(rhs; allow_phylo_slope = true, allow_temporal = true,
                allow_animal_slope = true, allow_animal_intercept_slope = true,
                allow_relmat_slope = true, allow_relmat_intercept_slope = true,
                allow_spatial_slope = true, allow_spatial_intercept_slope = true,
                allow_labelled_intercept_slope = true))
            fixed, _ = _extract_offset(fixed)
            rows = p in (:mu1, :sigma1) ? obs1 : p in (:mu2, :sigma2) ? obs2 :
                   p === :rho12 ? obs1 .& obs2 : obs1 .| obs2
            resp = p in (:mu2, :sigma2) ? f.response2 : f.response1
            _, X, nms = _design(resp, fixed, data)
            push!(designs, (p, Matrix{Float64}(X[rows, :]), String.(nms)))
        end
    catch err
        err isa InterruptException && rethrow()
        return nothing
    end
    isempty(designs) || _check_fixed_design_rank(designs...)
    return nothing
end

# fit -> findings. Keyed by the identity of `fit.theta`, which every `_with*`
# rebuilder of `DrmFit` passes through unchanged; a WeakRef guards against an
# `objectid` being reused after the fit is collected.
const _DESIGN_RANK_FITS = Dict{UInt,Tuple{WeakRef,Vector{NamedTuple}}}()
const _DESIGN_RANK_LOCK = ReentrantLock()

function _design_rank_findings(fit)
    lock(_DESIGN_RANK_LOCK) do
        e = get(_DESIGN_RANK_FITS, objectid(fit.theta), nothing)
        (e === nothing || e[1].value !== fit.theta) ? nothing : e[2]
    end
end

"""
    _design_rank_deficient(fit) -> Bool

Whether the fit was built from a rank-deficient fixed-effect design. Read by
`_nondegenerate_fit` (so `is_converged` is false) and by `check_drm`.
"""
_design_rank_deficient(fit) = _design_rank_findings(fit) !== nothing

"""
    _apply_design_rank(fit) -> DrmFit

Called by the `drm` entry on the finished fit. With no pending finding it
returns `fit` untouched. Otherwise it sets the covariance rows/columns of every
aliased coefficient to `NaN` (the pseudo-inverse of the rest is unchanged),
registers the fit as rank-deficient and clears the pending record.
"""
function _apply_design_rank(fit)
    found = get(task_local_storage(), _DESIGN_RANK_KEY, nothing)
    delete!(task_local_storage(), _DESIGN_RANK_KEY)
    (found === nothing || !(fit isa DrmFit)) && return fit
    V = copy(fit.vcov)
    for c in _aliased_coords(fit, found)
        V[c, :] .= NaN
        V[:, c] .= NaN
    end
    out = _withcontrolinfo(fit, V, fit.control_info)
    _register_design_rank!(out, found)
    return out
end

function _register_design_rank!(fit, found)
    lock(_DESIGN_RANK_LOCK) do
        filter!(kv -> kv[2][1].value !== nothing, _DESIGN_RANK_FITS)
        _DESIGN_RANK_FITS[objectid(fit.theta)] = (WeakRef(fit.theta), found)
    end
    return nothing
end

# Indices into `fit.theta` of the aliased coefficients named by `found`.
function _aliased_coords(fit, found)
    idx = Int[]
    V = fit.vcov
    names = Dict(fit.coefnames)
    for (p, rng) in fit.blocks
        i = findfirst(b -> b.param === p, found)
        (i === nothing || !haskey(names, p)) && continue
        for (k, nm) in enumerate(names[p])
            if nm in found[i].aliased && k <= length(rng) &&
               last(rng) <= size(V, 1) && checkbounds(Bool, V, rng[k], rng[k])
                push!(idx, rng[k])
            end
        end
    end
    return idx
end

# The aliased coordinates of a finished fit (empty when its design had full rank).
function _aliased_coords(fit)
    found = _design_rank_findings(fit)
    return found === nothing ? Int[] : _aliased_coords(fit, found)
end

# check_drm field: `nothing` unless the fit's design was rank-deficient.
function _fixed_effect_rank_deficiency(fit)
    f = _design_rank_findings(fit)
    f === nothing && return nothing
    return (deficient = true, blocks = f)
end
