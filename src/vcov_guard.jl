# vcov_guard.jl — one guarded Hessian→covariance step for every fitter.
#
# Every family fitter used to end with a bare `V = inv(ForwardDiff.hessian(nll, θ̂))`. That is
# unsafe whenever the MLE sits on a variance/dispersion boundary, where the
# corresponding coordinate is unidentified and the Hessian is singular *by
# construction* — e.g. fitting NB2 to Poisson-generated data drives the size
# parameter to r → ∞, leaving that row/column numerically zero.
#
# Relying on `inv` to throw is not enough, and this is the bug it caused: on
# 2026-08-14 the `anchor (c)` VA test (test/test_variational.jl:105) threw
# SingularException(3) on CI Julia 1.10.11 and passed on 1.10.0 locally and on
# 1.11 in CI — same seeded data, same code. At the optimum θ̂[3] = −19.06
# (r = 3.6e16), diag(H)[3] = 9.9e-16 and cond(H) = 9.1e16: exactly the knife
# edge where LAPACK either reports a zero pivot or returns a finite but
# meaningless inverse. A try/inv/catch/pinv guard makes the *crash* go away but
# keeps the outcome platform-dependent and, worse, silently reports SE ≈ 0 for a
# parameter that is not estimable.
#
# So decide on the conditioning explicitly, identically on every platform, and
# say so out loud when the fit is at a boundary.

"""
Relative tolerance below which a Hessian eigenvalue counts as numerically zero.
"""
# CALIBRATED 2026-08-26 against the measured distribution, not chosen by feel.
# Was 1e-12, which only caught Hessians singular to MACHINE PRECISION and missed
# merely catastrophic ones -- a fit with a variance of 1.5e+07 in one direction
# reported an SE of ~3937 with no warning at all.
#
# Instrumented every _vcov_from_hessian call in the full suite (1,970 calls) on
# Linux, under both inner-solve tolerances. The distribution is BIMODAL below
# ~1e-7 and a smooth continuum of ordinary condition numbers above it:
#
#   arm            non-singular degenerate cluster    next point    empty gap
#   newton_tol 1e-8    9.84e-09 .. 1.62e-08           1.09e-07      0.83 orders
#   newton_tol 1e-10   4.14e-12 .. 5.53e-09           1.09e-07      1.30 orders
#
# 3e-8 splits that confirmed-empty gap: +0.73 orders above the degenerate cluster
# and +0.56 below the nearest other point. ZERO healthy fits are newly warned on
# in either arm -- the 38 calls that newly fire are 23 fixtures across three
# sparse-Laplace routes, every one with an implied SE of 2,192-6,136.
#
# NOTE this threshold is a fix for a specific hole, NOT a general boundary
# detector: above ~1e-7 the distribution is continuous, so no relative-ratio
# threshold up there could be principled.
#
# ALSO NOTE the hole is PRE-EXISTING, not introduced by tightening newton_tol:
# 6 calls already sit in the missed zone at the OLD tolerance. Tightening the
# inner solve widened it from 6 to 38 by moving fits off exact float zero onto
# the solver's own noise floor -- it made a latent weakness visible.
#
# Falsified by: a genuinely healthy fixture measuring <= ~1e-7; or this cluster's
# top (5.53e-9) creeping toward 3e-8 on another BLAS/LAPACK build -- the margin
# is 0.73 orders, comfortable but not enormous.
const _VCOV_RTOL = 3e-8

# Check before symmetrising: broadcasting a singleton row against its transpose
# can manufacture a square matrix from a nonsquare input.
function _require_square_vcov_block(M::AbstractMatrix, label::AbstractString,
                                    context::AbstractString = "")
    m, n = size(M)
    m == n && return nothing
    ctx = isempty(context) ? "" : " ($(context))"
    throw(DimensionMismatch("$label$ctx must be square; got a $(m)×$(n) matrix."))
end

"""
    _vcov_from_hessian(H; context = "")

Covariance matrix from an observed-information (Hessian) matrix, guarded against
boundary degeneracy.

Symmetrises `H`, then inverts it, unless it is numerically singular or not
positive definite. A clearly negative eigenvalue means the point is not a
minimum: the function warns and returns a `NaN` covariance rather than
`inv(H)` or a pseudo-inverse. A numerically zero eigenvalue of the Hessian scaled
to unit diagonal, so that the units of y and X do not decide it (the raw Hessian
when a diagonal entry is non-positive or vanished), is a variance boundary and warns, naming the flat coordinates; those flagged coordinates are
dropped from the Hessian before the rest is inverted, and their rows and columns of
the result are `NaN`. If no single coordinate is flagged (the singular direction is
a combination of several), the Hessian scaled to a unit diagonal decides: when that is
well conditioned, only the units of a predictor made `H` look singular, and
the ordinary inverse is returned without a warning. Otherwise the guard uses the
Moore-Penrose pseudo-inverse and warns. A bare matrix does not say where the origin of a
predictor is, so while a `drm` fit is being built that warning waits for the `drm` entry,
which judges the Hessian of the same model with every numeric predictor centred (see
`_centring_map`) and warns only if that one is singular too (#1649; `year` in
{2023, 2024} is not, `year` beside a copy of itself is). The
decision is made from the eigenvalues rather than from whether `inv` happens to throw,
so the result does not depend on the LAPACK build or CPU.

Standard errors for flagged coordinates are withheld (`NaN`) because at a variance
boundary the sampling distribution is not the usual normal approximation. Use
`method = :profile` or the bootstrap entry points for those targets (see
`src/inference.jl`), or the χ̄² boundary machinery in `src/chibar.jl`.

Called on a bare matrix, the guard compares each curvature with the largest one, which
treats every coordinate as dimensionless. Called while a `drm` fit is being built, it
records the flag, and the `drm` entry re-judges it once the coordinates are named: a
coefficient on a covariate (or an identity-link location coefficient) is not flagged
for being small next to another coordinate, because its curvature depends on the units
of the data (see `_flat_units_free`). That step can only remove flags and warnings. With
`flag_flat = false` no coordinate is dropped and the pseudo-inverse is used.
"""
function _vcov_from_hessian(H::AbstractMatrix; context::AbstractString = "",
                            flag_flat::Bool = true)
    _require_square_vcov_block(H, "Hessian", context)
    Hs = Matrix(H)
    Hs = Matrix(Symmetric(_sym_mid.(Hs, Hs')))
    isempty(Hs) && return Hs

    # #1220: `eigvals` on a non-finite matrix raises LAPACK's bare "matrix contains
    # Infs or NaNs". Throw the same exception type (callers and owner decision 14
    # rely on it) but say what went wrong and what the user can do.
    if !all(isfinite, Hs)
        bad = sort!(unique!([i[1] for i in findall(!isfinite, Hs)]))
        ctx = isempty(context) ? "" : " ($(context))"
        throw(ArgumentError(
            "The Hessian of the negative log-likelihood at the optimum$(ctx) contains " *
            "Inf or NaN entries (parameter indices $(bad)), so the covariance matrix and " *
            "Wald standard errors cannot be computed. Likely causes: missing or non-finite " *
            "values (NaN/Inf) in the response or predictors, or a fit whose maximum " *
            "likelihood estimate does not exist, e.g. (quasi-)complete separation in a " *
            "binomial-type response, where a coefficient runs off towards ±Inf. What to do: " *
            "check the data for NaN/Inf; check whether a predictor perfectly separates " *
            "successes from failures (tabulate the response against it); simplify the model " *
            "or rescale predictors. `se = false` skips this step, but point estimates from " *
            "such a fit are not meaningful."))
    end

    ev = eigvals(Symmetric(Hs))
    scale = maximum(abs, ev)
    # A negative eigenvalue is a saddle or a ridge, not a variance boundary.
    # `minimum(abs, ev)` cannot see it, and `inv` of that matrix has a negative
    # diagonal (DRModels.jl#972). Do not pseudo-invert it either.
    if scale != 0 && minimum(ev) < -_VCOV_RTOL * scale
        neg = findall(<( -_VCOV_RTOL * scale), ev)
        @warn """
              Hessian is not positive definite at the optimum. Wald standard errors are withheld.
              A negative eigenvalue means this point is not a minimum, so inv(H) is not a covariance.
              """ context negative_eigenvalue_indices = neg
        return fill(NaN, size(Hs))
    end

    # #936: the ratio of the raw eigenvalues depends on the units of y and X (an
    # uncentred `year` near 2000 gives about 1e-12 in an identified fit), so
    # singularity is judged on the Hessian scaled to unit diagonal. Not when a
    # diagonal is non-positive or vanished next to the largest one: scaling would
    # turn that flat direction into ±1 and hide it.
    d = diag(Hs)
    dmax = maximum(abs, d)
    if dmax > 0 && all(>(_VCOV_RTOL * dmax), d)
        s = 1 ./ sqrt.(d)
        ev = eigvals(Symmetric(Hs .* s .* s'))
        scale = maximum(abs, ev)
        # A saddle that the raw units hid.
        if minimum(ev) < -_VCOV_RTOL * scale
            neg = findall(<( -_VCOV_RTOL * scale), ev)
            @warn """
                  Hessian is not positive definite at the optimum. Wald standard errors are withheld.
                  A negative eigenvalue means this point is not a minimum, so inv(H) is not a covariance.
                  """ context negative_eigenvalue_indices = neg
            return fill(NaN, size(Hs))
        end
    end

    flagged_here = Int[]
    warn_here = false
    defer_here = false
    rcond_here = 0.0
    if scale == 0 || minimum(abs, ev) <= _VCOV_RTOL * scale
        d = abs.(diag(Hs))
        dmax = maximum(d)
        flat = dmax == 0 ? collect(eachindex(d)) : findall(<=(_VCOV_RTOL * dmax), d)
        # #1110: an aliased design column explains the singularity and was already
        # warned about by name; do not also blame a variance boundary.
        warn_singular = !_design_rank_pending()
        rcond = scale == 0 ? 0.0 : minimum(abs, ev) / scale
        # #936: with no flat coordinate, the ratio above can be small only because of the
        # units and origin of a predictor (`year` near 2000, not centred, gives 1e-11).
        # The unit-diagonal Hessian decides: singular there is singular in any units.
        V_units = isempty(flat) ? _inverse_if_unit_diagonal_regular(Hs) : nothing
        if V_units !== nothing
            V0 = V_units
        elseif isempty(flat)
            # #1649: unit diagonal removes the units of a predictor but not its origin, and
            # only the designs say what the centred model is. Inside a `drm` call the
            # verdict is therefore left to `_reconcile_guard_flags`; elsewhere
            # `_note_guard_flag!` warns at once.
            V0 = pinv(Hs)
            defer_here = warn_singular
            rcond_here = rcond
        elseif !flag_flat
            V0 = pinv(Hs)
            warn_singular && _warn_singular_hessian(context, flat, rcond)
        else
            # Drop the flagged coordinates BEFORE inverting, so finite-difference
            # noise on a flat coordinate (1e-8 of either sign) cannot contaminate the
            # covariances of the others, and report the flagged rows and columns as
            # NaN: a variance for a coordinate whose curvature cannot be told from zero
            # is not a number the data support (DRModels.jl#1383).
            V0 = _vcov_drop_flagged(Hs, flat)
            flagged_here = flat
            warn_here = warn_singular
            rcond_here = rcond
        end
    else
        V0 = inv(Hs)
    end

    V = Matrix(Symmetric(_sym_mid.(V0, V0')))
    isempty(flagged_here) || _note_guard_flag!(Hs, V, flagged_here, context, rcond_here, warn_here)
    defer_here && _note_guard_flag!(Hs, V, Int[], context, rcond_here, true)
    return V
end

# Inverse of `Hs` computed on its unit-diagonal form `D Hs D`, `D = diag(Hs)^(-1/2)`, or
# `nothing` when that form is not clearly positive definite (or a curvature is not positive).
function _inverse_if_unit_diagonal_regular(Hs::AbstractMatrix)
    d = diag(Hs)
    all(>(0), d) || return nothing
    s = 1 ./ sqrt.(d)
    C = Symmetric(Hs .* s .* s')
    ev = eigvals(C)
    minimum(ev) > _VCOV_RTOL * maximum(ev) || return nothing
    return Matrix(Symmetric(inv(C) .* s .* s'))
end

# ---------------------------------------------------------------------------
# The origin of a predictor (#1649)
# ---------------------------------------------------------------------------
#
# Unit diagonal removes the units of a predictor but not its origin: `year` in {2023, 2024},
# or `Dates.value` over one year, is nearly proportional to the intercept column (sd / mean
# below about 3.5e-4 puts the smallest eigenvalue of the unit-diagonal form under
# `_VCOV_RTOL`), in a fit whose standard errors are those of the centred fit. The rule is:
# the verdict for a model is the verdict for the same model with every numeric predictor
# centred. It is applied to the designs, not to the names of the coefficients.
#
# `_design` records each design `X` of the call with a way to build `Xc`, the design of the
# same terms from data in which every numeric predictor that can be centred is replaced by
# itself minus its mean (`_centring_of_design`). When `Xc = X * B` (`_centring_block`), a coefficient vector `b` of
# the centred model is `B * b` in the fitted one, so with `A` made of these blocks
# (`_centring_map`) the Hessian of the centred model is `A' H A`. That one is judged at unit
# diagonal, and when it is regular the covariance is `A * inv(A' H A) * A'`
# (`_inverse_if_centred_regular`). This holds for interactions, for `I(t^2)`, for a factor
# with any level names and for cell means or a factor without an intercept, and it leaves a
# column that is nearly a combination of the others as singular as it is in the centred
# model. A predictor that has no centred form in the columns of `X` stays as it is
# (`mass` in `log(mass) + year`; `t` in `y ~ 0 + t`, in `log(t)` and in `t + t & x` without
# `x`), and a block in which no predictor has one is judged as it is.

# Largest residual of `Xc = X * B`, relative to the size of the terms that are added, at
# which `B` is accepted: rounding only.
const _CENTRING_RTOL = 1e-10

# Smallest share of a curvature that may be left in `A' H A` (see
# `_inverse_if_centred_regular`): below it fewer than four digits survive.
const _CENTRING_MIN_SHARE = 1e-12

# The same share for reading the status only (`_centred_vcov_usable`): rounding is then at most 2% of
# a curvature. Measured on `year + year^2` near 2000: about 4e-15 over three years (covariance wrong
# by 60% or more), 3e-14 over five (by up to 17%) and 1e-13 over seven (by up to 3%).
const _STATUS_MIN_SHARE = 1e-14

# The numeric predictors of the terms `ft.rhs` in `data`: the candidates for centring. `skip`
# are columns that are left as they are: the response, and the argument of `poly`, whose
# stored basis does not depend on the origin.
function _centring_candidates(ft, sch, data, skip)
    vars = _rhs_columns(ft.rhs)
    vars === nothing && return Symbol[]
    cols = Tables.columntable(data)
    out = Symbol[]
    for v in vars
        (v in skip || !haskey(cols, v)) && continue
        col = getproperty(cols, v)
        (col isa AbstractVector{<:Real} && !(col isa AbstractVector{Bool})) || continue
        (sch isa Schema && get(sch.schema, Term(v), nothing) isa CategoricalTerm) && continue
        push!(out, v)
    end
    return out
end

# The design of the terms `ft.rhs` from `data` with each predictor in `vars` replaced by
# itself minus its mean over the rows `used` (the rows the fit keeps), or `nothing` when the
# terms cannot be evaluated there (`log(mass)` with `mass` centred). For a pair `(v, w)` in
# `squares`, `w` is replaced by the square of the centred `v` instead (#936).
function _centred_design(ft, data, vars, used, squares = Tuple{Symbol,Symbol}[])
    try
        cols = Tables.columntable(data)
        shifted = Dict{Symbol,Vector{Float64}}()
        for v in vars
            x = Float64.(getproperty(cols, v))
            ok = [x[i] for i in eachindex(x) if used[i] && isfinite(x[i])]
            isempty(ok) && return nothing
            shifted[v] = x .- sum(ok) / length(ok)
        end
        for (v, w) in squares
            shifted[w] = shifted[v] .^ 2
        end
        nms = keys(cols)
        X = modelcols(ft.rhs, NamedTuple{nms}(Tuple(get(shifted, k, getproperty(cols, k)) for k in nms)))
        return X isa AbstractMatrix ? Matrix{Float64}(X) : reshape(Float64.(collect(X)), :, 1)
    catch err
        err isa InterruptException && rethrow()
        return nothing
    end
end

# The pairs `(v, w)` of the predictors `vars` in which the column `w` holds the square of `v`
# (`year2 = year .^ 2`) in every row the fit keeps (#936).
function _square_pairs(data, vars, used)
    cols = Tables.columntable(data)
    holds_square(z, x) = all(i -> !used[i] || z[i] == x[i]^2 || !(isfinite(x[i]) && isfinite(z[i])), eachindex(x))
    return [(v, w) for v in vars for w in vars if v !== w &&
            holds_square(Float64.(getproperty(cols, w)), Float64.(getproperty(cols, v)))]
end

# `B` with `Xc = X * B`, by least squares on the columns of `X` scaled to unit length, or
# `nothing` when `Xc` is not such a combination or has dependent columns, so that `B` could
# not be inverted. With `constant = true` a constant column
# is added to `X` as its last column (the cutpoints of an ordinal model supply it), and the
# last row of `B` belongs to it.
function _centring_block(X::AbstractMatrix, Xc::AbstractMatrix, constant::Bool)
    size(X) == size(Xc) || return nothing
    rows = [i for i in axes(X, 1) if all(isfinite, view(X, i, :))]
    (isempty(rows) || size(X, 2) == 0) && return nothing
    all(isfinite, view(Xc, rows, :)) || return nothing
    M = constant ? hcat(X[rows, :], ones(length(rows))) : X[rows, :]
    C = Xc[rows, :]
    s = [norm(view(M, :, k)) for k in axes(M, 2)]
    s[s .== 0] .= 1
    B = (qr(M ./ s', ColumnNorm()) \ C) ./ s
    R = M * B .- C
    for j in axes(C, 2)
        terms = sum(abs(B[k, j]) * s[k] for k in axes(M, 2)) + norm(view(C, :, j))
        norm(view(R, :, j)) <= _CENTRING_RTOL * terms || return nothing
    end
    _full_column_rank(constant ? hcat(C, ones(length(rows))) : C) || return nothing
    return B
end

# Whether the columns of `C`, at unit length, are linearly independent up to rounding.
# Centring can lose a column: with `temp` centred, `temp > 20` may be false in every row.
function _full_column_rank(C::AbstractMatrix)
    size(C, 1) >= size(C, 2) || return false
    s = [norm(view(C, :, k)) for k in axes(C, 2)]
    all(>(0), s) || return false
    return minimum(abs, diag(qr(C ./ s', ColumnNorm()).R)) > _CENTRING_RTOL
end

# `A` with (coordinates of the fit) = `A` * (coordinates of the same model with every numeric
# predictor centred), in the coordinates of a guard record whose coordinates are `idx` in
# `fit.theta`; `nothing` when no block of coefficients has a centred form. A block is paired
# with the design of the call that has its coefficient names. `CumulativeLogit` drops the
# intercept column of the `mu` design and its first cutpoint takes that place, with the
# opposite sign (`cutpoint - eta`), so the two blocks are solved together. `squares` is
# passed on to `_centring_of_design`.
function _centring_map(fit, idx::AbstractVector{<:Integer}, recs; squares::Bool = false)
    A = Matrix{Float64}(I, length(idx), length(idx))
    found = false
    designs = lock(() -> copy(recs.designs), recs.lock)
    for ((p, rng), (_, nms)) in zip(fit.blocks, fit.coefnames)
        (p in _COEF_BLOCKS || _is_sd_regression_block(p)) || continue
        coords = [findfirst(==(i), idx) for i in rng]
        (isempty(coords) || any(isnothing, coords) || length(nms) != length(rng)) && continue
        names = [String(nm) for nm in nms]
        cut = nothing
        if fit.family isa CumulativeLogit && p === :mu
            b = findfirst(blk -> first(blk) === :cutpoints, fit.blocks)
            b === nothing || (cut = findfirst(==(first(last(fit.blocks[b]))), idx))
        end
        for D in Iterators.reverse(designs)
            keep = cut === nothing ? collect(eachindex(D.names)) : findall(!=("(Intercept)"), D.names)
            D.names[keep] == names || continue
            B = _centring_of_design(D, keep, cut !== nothing; squares)
            B === nothing && break
            A[coords, coords] = B[1:length(coords), :]
            cut === nothing || (A[cut, coords] = -B[end, :])
            found = true
            break
        end
    end
    return found ? A : nothing
end

# `B` with `Xc = X * B` for the columns `keep` of the recorded design `D`, where `Xc` has
# every numeric predictor centred that can be. The predictors are decided one by one, each
# against `X` alone, so the order does not matter: one whose centred form cannot be
# evaluated (`log(mass)`), is not finite, leaves the columns of `X` (`x^2` without `x`) or
# loses one of them (`temp > 20`) stays as it is. Those that pass are centred together, and `B` is solved once more for
# that design; `nothing` when none passes or the joint design leaves the columns of `X`.
#
# With `squares = true`, asked for by the status only (`_note_status_centring`), a column that
# holds the square of another predictor becomes the square of the centred one, as `year^2` does
# (#936). The terms must allow it: with `tr & year2` but no `tr & year`, `tr & (year - m)^2` is not in
# the columns of `X`. So each such pair is tried in turn and kept only if the joint design stays
# in the columns of `X`; otherwise the column is itself minus its mean, like any other predictor.
function _centring_of_design(D, keep::AbstractVector{Int}, constant::Bool; squares::Bool = false)
    X = D.X[:, keep]
    passed = Symbol[]
    for v in D.candidates()
        Xv = D.centred([v])
        (Xv === nothing || size(Xv) != size(D.X)) && continue
        _centring_block(X, Xv[:, keep], constant) === nothing || push!(passed, v)
    end
    isempty(passed) && return nothing
    function joint(pairs)
        Xc = D.centred(passed, pairs)
        (Xc === nothing || size(Xc) != size(D.X)) && return nothing
        return _centring_block(X, Xc[:, keep], constant)
    end
    kept = Tuple{Symbol,Symbol}[]
    B = joint(kept)
    squares || return B
    for pair in D.squares(passed)
        Bs = joint([kept; pair])
        Bs === nothing || (push!(kept, pair); B = Bs)
    end
    return B
end

# #936: `convergence_status` reads the size of standard errors, the positive definiteness of
# the covariance and the size of the gradient, and all three depend on the origin of the
# predictors: with `year` near 2000 and `year^2` the intercept, 2000 years from the data, has a
# standard error near 1e4 in a fit whose curve is estimated as well as with a centred `year`.
# And because the inflated-SE rule compares with the median, that intercept can hide two
# predictors that are nearly the same. When a standard error is above the floor of that rule, or
# the covariance is not positive definite as it is, the map to the coordinates of the same
# model with every numeric predictor centred is kept with the fit, and the status is read there
# (`_status_centring`). No standard error above the floor means no inflated one, so an ordinary
# fit keeps nothing. Estimates, covariance and log-likelihood are not changed.
function _note_status_centring(fit, recs, guard_vcov)
    (fit isa DrmFit && fit.nll !== nothing) || return fit
    V = fit.vcov
    (size(V, 1) == size(V, 2) == length(fit.theta) && all(isfinite, V)) || return fit
    needed = !_twin_vcov_positive_definite(_twin_vcov_for_pd_test(fit, V)) ||
        any(>=(_TWIN_INFLATED_SE_FLOOR), _twin_standard_errors(V) ./ _twin_se_scales(fit))
    needed || !fit.converged || return fit
    A = _centring_map(fit, eachindex(fit.theta), recs; squares = true)
    A === nothing && return fit
    Vc = _centred_vcov(V, A)
    # Rounding can use up the digits of `Vc`; the covariance is then judged as it is.
    _twin_vcov_positive_definite(_twin_vcov_for_pd_test(fit, Vc)) || return fit
    # An inflated error in the centred model is reported whatever its digits.
    _twin_inflated_se(_twin_standard_errors(Vc) ./ _twin_se_scales(fit)) ||
        _centred_vcov_usable(fit, A, recs, guard_vcov) || return fit
    stalled = _stalled_at_optimum(fit, A, Vc)
    needed || stalled || return fit
    fit.scales[:centring_map] = vec(A)
    return stalled ? _withoptimflag(fit, true) : fit
end

# With a column like `year^2` (4e6) rounding alone keeps the gradient above the optimiser's
# absolute limit of 1e-8. At the optimum the line search then finds no better point, or the
# default iteration limit is reached, and the route reports the fit as not converged. True when
# the origin of a predictor is the likely cause (some standard error is at least 100 times that
# of the centred model) and the Newton step of the centred model is within the tolerance of
# `_unitfree_converged`. A limit the user set (`maxit`) and a scale that ran off are left alone.
function _stalled_at_optimum(fit, A::AbstractMatrix, Vc::AbstractMatrix)
    (fit.converged || fit.failed || fit.estim_method !== :ML || _scale_runoff(fit.scales)) && return false
    report = fit.control_info
    report isa DRMControlReport && report.control.maxit !== nothing && return false
    se = sqrt.(diag(Vc))
    any(sqrt.(diag(fit.vcov)) .>= 100 .* se) || return false
    g = _fit_objective_gradient(fit)
    g === nothing && return false
    return all(abs.(Vc * (A' * g)) .<= _UNITFREE_SE_TOL .* se)
end

_withoptimflag(fit, converged::Bool) = DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta,
    fit.vcov, fit.loglik, fit.nobs, converged, fit.means, fit.obs, fit.scales, fit.formula, fit.nll,
    fit.nllgrad, fit.ranef, fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal,
    fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale, fit.control_info,
    fit.uncertainty, fit.geometry)

# Covariance of the coefficients of the centred model, `b = A \ theta`.
function _centred_vcov(V::AbstractMatrix, A::AbstractMatrix)
    F = lu(A)
    Vc = F \ V
    Vc = Matrix((F \ Vc')')
    return _sym_mid.(Vc, Vc')
end

# Whether the covariance of the fit can be judged in the centred coordinates `A`. The guard warns
# and uses a pseudo-inverse when rounding leaves too few digits in the Hessian. With `year^2` over
# seven years near 2000 that is within a few percent of the covariance; over three years it is
# wrong by any factor, and such a fit must not read `:converged`. So a share `_STATUS_MIN_SHARE` of
# each curvature must be left after centring, and the stored covariance must agree to 10% with the
# inverse taken there. `guard_vcov` is the covariance before `_reconcile_guard_flags`, by which
# the record is found; with no record the covariance is an ordinary inverse.
function _centred_vcov_usable(fit, A, recs, guard_vcov)
    rec, idx, builds = lock(() -> _find_guard_record(recs, guard_vcov, Int[]), recs.lock)
    rec === nothing && return true
    Ai = _centring_map(fit, idx, recs; squares = true)
    V = Ai === nothing ? nothing :
        _inverse_if_centred_regular(rec.H, Ai; min_share = _STATUS_MIN_SHARE, noise = 1)
    V === nothing && return false
    ref = _centred_vcov(foldl((v, build) -> build(v), builds; init = V), A)
    s = sqrt.(abs.(diag(ref)))
    return all(abs.(_centred_vcov(fit.vcov, A) .- ref) .<= 0.1 .* s .* s')
end

# The map kept by `_note_status_centring`, or `nothing`.
function _status_centring(fit)
    a = get(fit.scales, :centring_map, nothing)
    a === nothing && return nothing
    p = length(fit.theta)
    return length(a) == p^2 ? reshape(a, p, p) : nothing
end

# The covariance that the status is read from: that of the centred model when the fit keeps the map,
# else `fit.vcov`. The printout and `check_drm` read positive definiteness here too, so that they
# do not contradict the status: the raw covariance of `year + year^2` can miss it by rounding alone.
function _status_vcov(fit)
    A = _status_centring(fit)
    return A === nothing ? fit.vcov : _centred_vcov(fit.vcov, A)
end

# Inverse of `Hs` computed on `A' Hs A` at unit diagonal, the Hessian of the model with
# every numeric predictor centred (`A` from `_centring_map`), or `nothing` when that one is
# not clearly positive definite: singular there is singular for any units and any origin.
#
# `A' Hs A` subtracts nearly equal numbers. `r`, the smallest share of the terms of a
# curvature that is left, says how many digits survived: at most `_CENTRING_MIN_SHARE`
# means none worth judging, and the rounding error that is left, about `eps / r` on the
# unit-diagonal form, raises the tolerance so that noise is not read as a regular matrix.
# `min_share` and `noise` are looser for the status (`_centred_vcov_usable`).
function _inverse_if_centred_regular(Hs::AbstractMatrix, A::AbstractMatrix;
                                     min_share::Real = _CENTRING_MIN_SHARE, noise::Real = 1e3)
    Hc = A' * Hs * A
    Hc = Matrix(Symmetric(_sym_mid.(Hc, Hc')))
    dc = diag(Hc)
    all(>(0), dc) || return nothing
    Aa = abs.(A)
    r = minimum(dc ./ diag(Aa' * abs.(Hs) * Aa))
    r > min_share || return nothing
    sc = 1 ./ sqrt.(dc)
    Cc = Symmetric(Hc .* sc .* sc')
    ev = eigvals(Cc)
    minimum(ev) > max(_VCOV_RTOL, noise * eps() / r) * maximum(ev) || return nothing
    V = A * (inv(Cc) .* sc .* sc') * A'
    return Matrix(Symmetric(_sym_mid.(V, V')))
end

# Covariance of the unflagged block of `Hs`; flagged rows and columns are NaN.
# The block is inverted directly when it is well conditioned and by pseudo-inverse
# otherwise (the behaviour the whole matrix had before), without a second warning.
function _vcov_drop_flagged(Hs::AbstractMatrix, flat::AbstractVector{<:Integer})
    n = size(Hs, 1)
    V = fill(NaN, n, n)
    keep = setdiff(1:n, flat)
    isempty(keep) && return V
    Hk = Hs[keep, keep]
    ev = eigvals(Symmetric(Hk))
    scale = maximum(abs, ev)
    V[keep, keep] = (scale != 0 && minimum(abs, ev) > _VCOV_RTOL * scale) ? inv(Hk) : pinv(Hk)
    return V
end

# Coordinates whose variance in `V` is NaN: the ones the guard flagged (#1383).
_flagged_coords(V::AbstractMatrix) = [i for i in axes(V, 1) if isnan(V[i, i])]

# ---------------------------------------------------------------------------
# Units-free judgement of the flag (#1383)
# ---------------------------------------------------------------------------
#
# `_vcov_from_hessian` sees only a matrix. It compares each diagonal curvature with
# the largest one, which is right when every coordinate is dimensionless (a log SD, a
# log size, an atanh correlation) but wrong for a coefficient on a covariate: its
# curvature scales with the squared units of that covariate. A covariate in units of
# 1e5 makes every other coordinate look flat, and one in units of 1e-5 makes its own
# coefficient look flat, in a well identified fit.
#
# A matrix alone cannot tell a flat coordinate from one in small units (the same
# diagonal in both cases), so the judgement is finished where the coordinates are
# named, once the fit exists: `_reconcile_guard_flags` (called by every `drm` entry)
# re-judges the flags with the criterion below. It can only remove flags.
#
#   * A coordinate that carries units (`_unit_bearing_coords`) is never flagged for being
#     small next to another coordinate.
#       - A coefficient on a covariate in a block with a log or logit link is judged per
#         unit of its own design column: its curvature divided by the squared norm of the
#         column (the mean per-observation weight) is flagged when it is at most
#         `_VCOV_RTOL`. Multiplying the column by c multiplies both by c^2, so the verdict
#         does not change.
#       - Any other such coordinate (a location coefficient of a Gaussian, Student or
#         skew-normal fit, whose weight carries the units of the response; an
#         off-diagonal covariance entry; a column that was not recorded) is flagged only
#         when its curvature is exactly zero.
#   * Every other coordinate (a log SD, a log size, a correlation, an intercept of a
#     log or logit block, a threshold) is flagged when its curvature is at most
#     `_VCOV_RTOL` times the number of observations. The reference does not come from
#     the other coordinates: a location intercept has curvature n / sigma^2 and a log
#     sigma has 2n, so comparing them would judge the signal to noise ratio, not
#     flatness. The curvature of a dimensionless coordinate that carries information
#     is of the order of the number of observations that inform it, and that does not
#     change with the units of any design column, with the units of the response, or
#     with the size of sigma. A flat coordinate is far below it. It must also be small
#     next to another coordinate on that scale (a dimensionless one, or a coefficient per
#     unit of its own column), when there is one, so that the units of a covariate do not
#     decide the verdict through the intersection below.
#   * A random-effect log SD (an SD block or a diagonal Cholesky entry) at or below
#     `_RE_LOGSD_FLOOR` = -8 keeps the flag the matrix set, whatever its curvature (P48 j),
#     except in a Gaussian, Student or skew-normal fit, whose SDs carry the response units.
#   * The result can only remove flags the matrix alone set: it is intersected with them.
#
# Known limits: weights or frequencies that are very small make every curvature small
# and are read as flatness; a flat slope in a block whose intercept is at the boundary
# is caught only when its design column was recorded.

const _GUARD_RECORDS_KEY = :drm_vcov_guard_records

const _GuardItem = NamedTuple{(:H, :V, :flat, :context, :rcond, :warn),
    Tuple{Matrix{Float64},Matrix{Float64},Vector{Int},String,Float64,Bool}}

# A covariance a route built from another one after the guard ran (a rescaled response, a
# REML mean block added to the scale block, a block embedded in a larger matrix). `idx` are
# the coordinates of `from` in `to`, and `build(from)` gives `to`.
const _GuardLink = NamedTuple{(:from, :to, :idx, :build),
    Tuple{Matrix{Float64},Matrix{Float64},Vector{Int},Function}}

const _GuardDesign = NamedTuple{(:names, :X, :candidates, :centred, :squares),
    Tuple{Vector{String},Matrix{Float64},Function,Function,Function}}

mutable struct _GuardRecords
    lock::ReentrantLock
    items::Vector{_GuardItem}
    links::Vector{_GuardLink}
    # Squared norm of each design column built during the call, by coefficient name
    # (the smallest when a name occurs more than once); see `_note_design_norms!`.
    norms::Dict{String,Float64}
    # The designs built during the call: coefficient names, the matrix, `candidates()`, its
    # numeric predictors, `centred(vars, squares)`, the design of the same terms with the
    # predictors `vars` centred, and `squares(vars)`, the pairs in which one predictor holds the
    # square of another (`_centring_of_design`).
    designs::Vector{_GuardDesign}
end
_GuardRecords() = _GuardRecords(ReentrantLock(), _GuardItem[], _GuardLink[], Dict{String,Float64}(),
                                _GuardDesign[])

# `build(V)`, noted so that a flag the guard recorded for `V` is found again on the
# covariance the route finally stores. Outside a `drm` call, or when nothing was flagged,
# it only computes `build(V)`.
function _derived_vcov(build::Function, V::AbstractMatrix, idx::AbstractVector{<:Integer})
    out = build(V)
    r = get(task_local_storage(), _GUARD_RECORDS_KEY, nothing)
    r isa _GuardRecords || return out
    lock(r.lock) do
        isempty(r.items) || push!(r.links, (from = Matrix{Float64}(V), to = Matrix{Float64}(out),
                                            idx = Vector{Int}(idx), build = build))
    end
    return out
end

# Covariance of (β̂, θ̂) when β̂ is profiled out: `Vβ` is its covariance at fixed θ, `J` is
# dβ̂/dθ and `Vθ` the covariance of θ̂. A coordinate of θ flagged at a boundary (NaN in `Vθ`)
# is held fixed: it adds nothing to the covariance of β̂, and its own row stays NaN.
function _joint_vcov(Vβ::AbstractMatrix, J::AbstractMatrix, Vθ::AbstractMatrix)
    p, k = size(J)
    # Singleton covariance blocks would otherwise broadcast across parameters.
    size(Vβ) == (p, p) || throw(DimensionMismatch(
        "Vβ must be $(p)×$(p) for a Jacobian with $p rows; got $(size(Vβ))."))
    size(Vθ) == (k, k) || throw(DimensionMismatch(
        "Vθ must be $(k)×$(k) for a Jacobian with $k columns; got $(size(Vθ))."))
    keep = setdiff(1:k, _flagged_coords(Vθ))
    all(isfinite, @view Vθ[keep, keep]) || (keep = collect(1:k))
    Jk = J[:, keep]
    JV = Jk * Vθ[keep, keep]
    V = fill(NaN, p + k, p + k)
    V[1:p, 1:p] .= Vβ .+ JV * Jk'
    V[1:p, p .+ keep] .= JV
    V[p .+ keep, 1:p] .= JV'
    V[(p + 1):(p + k), (p + 1):(p + k)] .= Vθ
    return V
end

# Called by `_design` for every design matrix it builds. Inside a `drm` call the squared
# norm of each column is kept, so that the coefficient on a covariate can be judged
# per unit of that covariate (`_flat_units_free`), and so is the design itself with
# `candidates`, `centred` and `squares`, which build its centred form when that is asked for
# (`_centring_of_design`). Elsewhere it does nothing.
function _note_design_norms!(names, X::AbstractMatrix, candidates::Function = () -> Symbol[],
                             centred::Function = (vars, squares = nothing) -> nothing,
                             squares::Function = vars -> Tuple{Symbol,Symbol}[])
    r = get(task_local_storage(), _GUARD_RECORDS_KEY, nothing)
    r isa _GuardRecords || return nothing
    lock(r.lock) do
        for (j, nm) in enumerate(names)
            j <= size(X, 2) || break
            v = sum(abs2, view(X, :, j))
            key = String(nm)
            r.norms[key] = haskey(r.norms, key) ? min(r.norms[key], v) : v
        end
        length(names) == size(X, 2) && X isa Matrix{Float64} &&
            push!(r.designs, (names = [String(nm) for nm in names], X = X,
                              candidates = candidates, centred = centred, squares = squares))
    end
    return nothing
end

function _warn_singular_hessian(context, flat, rcond)
    @warn """
          Hessian is numerically singular at the optimum — using a pseudo-inverse.
          The fit is at a variance/dispersion boundary, so standard errors for the
          flagged coordinates are NOT trustworthy. Prefer `confint(fit, method = :profile)`
          or the bootstrap entry points for those targets.
          """ context flat_coordinates = flat rcond
    return nothing
end

# Called by the guard when it flagged coordinates. Inside a `drm` call the record is
# kept and the warning is left to `_reconcile_guard_flags`, which knows the final flag;
# anywhere else the warning is given at once.
function _note_guard_flag!(H::AbstractMatrix, V::AbstractMatrix, flat::AbstractVector{<:Integer},
                           context, rcond::Real, warn::Bool)
    r = get(task_local_storage(), _GUARD_RECORDS_KEY, nothing)
    if !(r isa _GuardRecords)
        warn && _warn_singular_hessian(context, collect(Int, flat), rcond)
        return nothing
    end
    lock(r.lock) do
        push!(r.items, (H = Matrix{Float64}(H), V = Matrix{Float64}(V), flat = Vector{Int}(flat),
                        context = String(context), rcond = Float64(rcond), warn = warn))
    end
    return nothing
end

# Run a fit that only supplies starting values. What the guard flags in its covariance is
# dropped: nobody sees that covariance, the final fit is judged on its own, and the units of
# a predictor (`year`, not centred) could flag a coordinate of the start alone (#936).
_starting_fit(body::Function) = task_local_storage(body, _GUARD_RECORDS_KEY, _GuardRecords())

# Run `body` with its own guard records inside a `drm` call; outside one, the guard warns
# at once as before.
_with_own_guard_records(body::Function, recs::_GuardRecords) =
    get(task_local_storage(), _GUARD_RECORDS_KEY, nothing) isa _GuardRecords ?
        task_local_storage(body, _GUARD_RECORDS_KEY, recs) : body()

# Add the records of a fit that ran under its own `_GuardRecords` and was then kept to
# the records of the enclosing `drm` call.
function _keep_guard_records!(recs::_GuardRecords)
    r = get(task_local_storage(), _GUARD_RECORDS_KEY, nothing)
    r isa _GuardRecords || return nothing
    lock(r.lock) do
        append!(r.items, recs.items)
        append!(r.links, recs.links)
        mergewith!(min, r.norms, recs.norms)
        append!(r.designs, recs.designs)
    end
    return nothing
end

_identity_location_family(fam) = fam isa Gaussian || fam isa Student || fam isa SkewNormal

# Blocks whose non-intercept columns are design columns of a covariate.
const _COEF_BLOCKS = (:mu, :mu1, :mu2, :sigma, :sigma1, :sigma2, :nu, :zi, :hu, :zoi, :coi, :rho12)

# Blocks of `sd(g) ~ x`: coefficients of a linear predictor for a log SD.
_is_sd_regression_block(p::Symbol) =
    p === :sd || startswith(String(p), "sd_") || startswith(String(p), "sdtarget_")

# Off-diagonal entry of a Cholesky factor of a covariance (`g:L21`): in response units.
_is_offdiag_chol_name(nm::AbstractString) =
    (m = match(r":L(\d)(\d)$", nm)) !== nothing && m.captures[1] != m.captures[2]

# Diagonal entry of a covariance Cholesky factor (`g:L11`, `Sigma_a:L22`): a log SD.
_is_diag_chol_name(nm::AbstractString) =
    (m = match(r":L(\d)(\d)$", nm)) !== nothing && m.captures[1] == m.captures[2]

# A log SD at or below this is an SD below exp(-8) = 3.4e-4 of the scale it is judged
# against: practically zero, whatever the curvature of the likelihood in that direction
# (P48 j). It keeps a flag the matrix alone set; it never adds one.
const _RE_LOGSD_FLOOR = -8.0

# Coordinates of `fit.theta` that are random-effect log SDs: the SD blocks (`:resd`,
# `:sd`, `:sd_*` with one coefficient; the coefficients of `sd(g) ~ x` are not log SDs) and
# the diagonal entries of a covariance Cholesky factor. Empty for a
# Gaussian, Student or skew-normal fit: there the SD is in the units of the response, so
# a log SD below -8 is a response spread of 3e-4, not a boundary, and the floor would
# undo the unit-free flag (a response with a spread of 1e-6 has log SDs near -14).
function _re_logsd_coords(fit)
    out = Int[]
    _identity_location_family(fit.family) && return out
    for ((p, rng), (_, nms)) in zip(fit.blocks, fit.coefnames)
        sdblock = p === :resd || (_is_sd_regression_block(p) && length(rng) == 1)
        for (k, i) in enumerate(rng)
            (1 <= i <= length(fit.theta)) || continue
            nm = k <= length(nms) ? String(nms[k]) : ""
            if sdblock || _is_diag_chol_name(nm)
                push!(out, i)
            end
        end
    end
    return out
end

"""
    _unit_bearing_coords(fit) -> BitVector

Coordinates of `fit.theta` whose curvature depends on the units of the data: every
coefficient of an identity-link location block (units of the response), every other
coefficient on a design column that is not the intercept, and an off-diagonal
covariance Cholesky entry. Everything else (intercepts of log and logit blocks, log
SDs, log sizes, correlations, thresholds) is dimensionless.
"""
function _unit_bearing_coords(fit)
    unit = falses(length(fit.theta))
    idloc = _identity_location_family(fit.family)
    for ((p, rng), (_, nms)) in zip(fit.blocks, fit.coefnames)
        for (k, i) in enumerate(rng)
            (1 <= i <= length(unit)) || continue
            nm = k <= length(nms) ? String(nms[k]) : ""
            if idloc && p in (:mu, :mu1, :mu2)
                unit[i] = true
            elseif (p in _COEF_BLOCKS || _is_sd_regression_block(p)) && !endswith(nm, "(Intercept)")
                unit[i] = true
            elseif _is_offdiag_chol_name(nm)
                unit[i] = true
            end
        end
    end
    return unit
end

# Squared norm of the design column behind each coordinate of `fit.theta` that carries
# units but whose per-observation weight does not: a coefficient on a covariate in a
# block with a log or logit link (not an identity-link location block, whose weight
# carries the units of the response, and not a covariance Cholesky entry). `NaN` for
# every other coordinate, and for a column that was not recorded.
function _column_norms2(fit, recs::_GuardRecords, unit::AbstractVector{Bool})
    cn2 = fill(NaN, length(fit.theta))
    idloc = _identity_location_family(fit.family)
    for ((p, rng), (_, nms)) in zip(fit.blocks, fit.coefnames)
        (idloc && p in (:mu, :mu1, :mu2)) && continue
        for (k, i) in enumerate(rng)
            (1 <= i <= length(cn2) && unit[i] && k <= length(nms)) || continue
            _is_offdiag_chol_name(String(nms[k])) && continue
            cn2[i] = lock(() -> get(recs.norms, String(nms[k]), NaN), recs.lock)
        end
    end
    return cn2
end

# The flagged coordinates under the units-free criterion above. `colnorm2` (see
# `_column_norms2`) lets a coefficient on a covariate be judged per unit of its own
# column: its curvature divided by the squared norm of the column is the mean
# per-observation weight, a dimensionless number that does not change when the column
# is multiplied by a constant.
function _flat_units_free(H::AbstractMatrix, unit::AbstractVector{Bool}, nobs::Real;
                          colnorm2::Union{Nothing,AbstractVector{<:Real}} = nothing)
    d = abs.(diag(H))
    dmax = maximum(d)
    flat = Int[]
    # Curvature on the dimensionless scale: per unit of its own column for a coefficient
    # whose column is known, NaN (not comparable) for any other coordinate with units.
    e = [!unit[i] ? d[i] : colnorm2 !== nothing && colnorm2[i] > 0 ? d[i] / colnorm2[i] * nobs : NaN
         for i in eachindex(d)]
    for i in eachindex(d)
        if !unit[i]
            others = [e[j] for j in eachindex(d) if j != i && isfinite(e[j])]
            ref = isempty(others) ? Float64(nobs) : min(Float64(nobs), max(maximum(others), d[i]))
            d[i] <= _VCOV_RTOL * ref && push!(flat, i)
        elseif colnorm2 !== nothing && isfinite(colnorm2[i]) && colnorm2[i] > 0
            d[i] <= _VCOV_RTOL * colnorm2[i] && push!(flat, i)
        else
            (dmax == 0 || d[i] == 0) && push!(flat, i)
        end
    end
    return flat
end

# Inverse of a symmetric positive definite block, computed on its unit-diagonal form
# so that coordinates in very different units do not spoil the conditioning; the
# pseudo-inverse of that form (or of the block, when a diagonal entry is not positive)
# otherwise.
function _inverse_units_free(Hk::AbstractMatrix)
    d = diag(Hk)
    # A clearly negative curvature means the point is not a minimum there: `inv` or `pinv`
    # of it has a negative variance, so, as in `_vcov_from_hessian`, return NaN.
    any(<(0), d) && return fill(NaN, size(Hk))
    if all(>(0), d)
        s = 1 ./ sqrt.(d)
        C = Hk .* s .* s'
        ev = eigvals(Symmetric(C))
        minimum(ev) < -_VCOV_RTOL * maximum(ev) && return fill(NaN, size(Hk))
        if minimum(ev) > _VCOV_RTOL * maximum(ev)
            return Matrix(Symmetric(inv(Symmetric(C)) .* s .* s'))
        end
        return Matrix(Symmetric(pinv(Symmetric(C)) .* s .* s'))
    end
    return pinv(Hk)
end

function _vcov_units_free(H::AbstractMatrix, flat::AbstractVector{<:Integer})
    n = size(H, 1)
    V = fill(NaN, n, n)
    keep = setdiff(1:n, flat)
    isempty(keep) && return V
    V[keep, keep] = _inverse_units_free(H[keep, keep])
    return Matrix(Symmetric(_sym_mid.(V, V')))
end

# The model named in a deferred warning when the route that built the covariance passed none
# (#2157): the family and the grouping factors of its random-effect SD blocks.
function _guard_context(fit, context::AbstractString)
    (isempty(context) && fit isa DrmFit) || return context
    groups = String[String(nm) for (p, nms) in fit.coefnames if p in (:resd, :recov) for nm in nms]
    family = string(nameof(typeof(fit.family)))
    return isempty(groups) ? "$family fit" : "$family fit, random effects $(join(groups, ", "))"
end

# Finish the flag of a finished fit (see the comment above). `recs` holds what the
# guard flagged while the fit was being built. The covariance of a fit with an aliased
# design column was rewritten after the guard (`_apply_design_rank` sets the aliased
# rows and columns to NaN), so the record is matched ignoring those rows and columns,
# and they are set to NaN again. A route that builds the covariance it stores from the one
# the guard returned notes the step (`_derived_vcov`); it is followed back here and
# repeated on the re-judged covariance. Any other covariance is left alone.
function _reconcile_guard_flags(fit, recs::_GuardRecords)
    isempty(recs.items) && return fit
    alias = fit isa DrmFit ? _aliased_coords(fit) : Int[]
    rec, idx, builds = fit isa DrmFit ?
        lock(() -> _find_guard_record(recs, fit.vcov, alias), recs.lock) : (nothing, Int[], Function[])
    # Warnings the guard deferred: the ones of covariances that were not kept as they are.
    for r in recs.items
        (r.warn && r !== rec) && _warn_singular_hessian(_guard_context(fit, r.context), r.flat, r.rcond)
    end
    rec === nothing && return fit
    # The units-free flag can only remove flags the matrix alone set.
    # `idx` are the coordinates of the record in `fit.theta`; `flat` is in those of the record.
    unit = _unit_bearing_coords(fit)
    flat = intersect(_flat_units_free(rec.H, unit[idx], fit.nobs;
                                      colnorm2 = _column_norms2(fit, recs, unit)[idx]), rec.flat)
    # P48 j: keep the matrix's flag on a random-effect log SD at or below the floor.
    relog = _re_logsd_coords(fit)
    re_floor = [i for i in rec.flat if idx[i] in relog && fit.theta[idx[i]] <= _RE_LOGSD_FLOOR]
    flat = sort!(union(flat, re_floor))
    # With every flag removed, a Hessian that is singular in any units and for any origin of
    # the predictors still warns: two nearly equal predictors in large units, for example.
    # One that only looked singular (#1649: `year` in {2023, 2024}, not centred) does not,
    # and its covariance is the ordinary inverse.
    # The centred model is built only when the Hessian is not regular as it is.
    Vplain = isempty(flat) ? _inverse_if_unit_diagonal_regular(rec.H) : nothing
    Vreg = Vplain
    if isempty(flat) && Vplain === nothing
        A = _centring_map(fit, idx, recs)
        A === nothing || (Vreg = _inverse_if_centred_regular(rec.H, A))
    end
    rec.warn && Vreg === nothing &&
        _warn_singular_hessian(_guard_context(fit, rec.context), idx[flat], rec.rcond)
    # The stored covariance is replaced when a flag was removed, and when the guard used a
    # pseudo-inverse for a Hessian that is regular once the origin is removed.
    rebuilt = flat != rec.flat || (Vreg !== nothing && Vplain === nothing)
    V = if rebuilt
        Vn = foldl((v, build) -> build(v), builds;
                   init = Vreg !== nothing ? Vreg : _vcov_units_free(rec.H, flat))
        for c in alias
            Vn[c, :] .= NaN
            Vn[:, c] .= NaN
        end
        Vn
    else
        fit.vcov
    end
    # One stored flag, for the case the covariance cannot show: every coordinate flagged
    # gives an all-NaN matrix, which is otherwise the same as a failed covariance.
    uncertainty = (length(flat) == length(fit.theta) && fit.uncertainty === :ok) ?
        :boundary_all : fit.uncertainty
    (!rebuilt && uncertainty === fit.uncertainty) && return fit
    return _withvcov(fit, V, uncertainty)
end

# The record behind the stored covariance `V`: `(record, idx, builds)`, where `idx` are the
# coordinates of the record in `V` and `builds` the steps from its covariance to `V`.
# `record` is `nothing` when there is none.
function _find_guard_record(recs::_GuardRecords, V::AbstractMatrix, alias::AbstractVector{<:Integer})
    idx = collect(axes(V, 1))
    builds = Function[]
    # Each step is followed once, before the record is looked for: a step that rescales only
    # withheld (NaN) rows gives the same matrix back, and must still be repeated.
    links = recs.links
    while (l = findlast(r -> _same_except(r.to, V, alias), links)) !== nothing
        link = links[l]
        V = link.from
        alias = [j for j in eachindex(link.idx) if link.idx[j] in alias]
        idx = idx[link.idx]
        pushfirst!(builds, link.build)
        links = links[1:(l - 1)]
    end
    k = findlast(r -> _same_except(r.V, V, alias), recs.items)
    k === nothing || return recs.items[k], idx, builds
    return nothing, Int[], Function[]
end

# `a` and `b` agree (NaN equal to NaN) outside the rows and columns `skip`, and `b` is NaN
# on them.
function _same_except(a::AbstractMatrix, b::AbstractMatrix, skip::AbstractVector{<:Integer})
    size(a) == size(b) || return false
    isempty(skip) && return isequal(a, b)
    n = size(a, 1)
    for j in 1:n, i in 1:n
        if i in skip || j in skip
            isnan(b[i, j]) || return false
        elseif !isequal(a[i, j], b[i, j])
            return false
        end
    end
    return true
end

# Row-wise delta-method variances `xᵢ' V xᵢ` for the rows of `X`. A row that puts weight
# on a flagged coordinate gets NaN; a row that does not keeps its variance, because
# `0 * NaN` must not remove it. With no flagged coordinate this is the plain product.
function _delta_variances(X::AbstractMatrix, V::AbstractMatrix)
    _require_square_vcov_block(V, "Delta-method covariance V")
    size(X, 2) == size(V, 1) || throw(DimensionMismatch(
        "Delta-method design X has $(size(X, 2)) columns but covariance V has $(size(V, 1)) coordinates."))
    flagged = _flagged_coords(V)
    isempty(flagged) && return vec(sum((X * V) .* X; dims = 2))
    keep = setdiff(axes(V, 1), flagged)
    Xk = X[:, keep]
    out = vec(sum((Xk * V[keep, keep]) .* Xk; dims = 2))
    for i in axes(X, 1)
        any(!iszero, view(X, i, flagged)) && (out[i] = NaN)
    end
    return out
end

"""
    _vcov_from_hessian_checked(H, data_finite; context = "") -> (V, hessian_finite)

[`_vcov_from_hessian`](@ref) for a ForwardDiff Hessian at an optimum whose
objective may have run off to a degenerate limit (#968, #961): a residual scale
collapsing towards 0 overflows the curvature to `Inf`/`NaN`. When the DATA are
finite that is a degenerate fit, not a NaN input, so it warns and returns an
all-`NaN` covariance plus `hessian_finite = false` (callers report
`converged = false`) instead of the LAPACK `ArgumentError` the guard raises on a
non-finite matrix. With non-finite data the guard is called unchanged and keeps
throwing (owner decision 14: NaN-predictor fits rely on it).
"""
function _vcov_from_hessian_checked(H::AbstractMatrix, data_finite::Bool;
                                    context::AbstractString = "")
    # A malformed block is not a degenerate optimum, even when it contains NaN.
    _require_square_vcov_block(H, "Hessian", context)
    hf = all(isfinite, H)
    (hf || !data_finite) && return (_vcov_from_hessian(H; context = context), hf)
    @warn "The Hessian is not finite at the optimum (a scale parameter has run off " *
          "towards a degenerate limit, e.g. a constant or badly scaled response). Wald " *
          "standard errors are withheld and the fit is reported as not converged." context
    return (fill(NaN, size(H)), false)
end

"""
    _vcov_from_gram(G; context = "")

Inverse of a design Gram / GLS information block `X'WX`. Its eigenvalue ratio
reflects the units of the predictors (an uncentred `year ≈ 2000` gives ~1e-11),
which says nothing about identifiability, so a positive-definite Gram is inverted
directly and silently (as before the REML sites went through the guard, #956).
Only a matrix that is not numerically positive definite is passed to
[`_vcov_from_hessian`](@ref), which warns and falls back.
"""
function _vcov_from_gram(G::AbstractMatrix; context::AbstractString = "")
    _require_square_vcov_block(G, "Gram matrix", context)
    Gm = Matrix(G); Gs = Matrix(Symmetric(_sym_mid.(Gm, Gm')))
    all(isfinite, Gs) || return _vcov_from_hessian(Gs; context = context)
    F = cholesky(Symmetric(Gs); check = false)
    # `flag_flat = false`: a small diagonal entry of a Gram is a predictor in small units, not
    # a flat coordinate, so the pseudo-inverse is used and no row is withheld (#1383).
    return issuccess(F) ? Matrix(Symmetric(inv(F))) :
           _vcov_from_hessian(Gs; context = context, flag_flat = false)
end

_all_finite(xs...) = all(x -> all(isfinite, x), xs)

"""
    _fd_hessian_from_grad(grad_at, θ̂; hstep = 1e-6, retry_step = 1e-4) -> (H, ok)

Central finite-difference Hessian of an analytic gradient `grad_at(θ)`.
The sparse LSS `eval_core` / `_lss_sparse_multi_objective_and_grad` return an
EMPTY gradient when the nll or gradient is not finite at a probe point. Each
column is retried once with `retry_step`; if the retry also fails (empty,
wrong length, or non-finite), `ok = false` is returned instead of throwing a
`DimensionMismatch`. `scaled = false` uses `hstep` as an absolute step (no
`max(|θ̂ₖ|, 1)` scaling). Callers report the NaN-vcov convention when `!ok`.
"""
function _fd_hessian_from_grad(grad_at, θ̂::AbstractVector; hstep::Real = 1e-6,
                               retry_step::Real = 1e-4, scaled::Bool = true)
    np = length(θ̂)
    H = zeros(np, np)
    usable(g) = length(g) == np && all(isfinite, g)
    for k in 1:np
        gp = gm = Float64[]
        step = scaled ? hstep * max(abs(θ̂[k]), 1.0) : Float64(hstep)
        for (attempt, s) in enumerate((step, Float64(retry_step)))
            step = s
            θp = collect(Float64, θ̂); θm = collect(Float64, θ̂)
            θp[k] += step; θm[k] -= step
            gp = grad_at(θp); gm = grad_at(θm)
            usable(gp) && usable(gm) && break
        end
        (usable(gp) && usable(gm)) || return (H, false)
        H[:, k] .= (gp .- gm) ./ (2 * step)
    end
    H .= 0.5 .* (H .+ H')
    return (H, true)
end

"""
    _fd_hessian_from_values(f, θ̂; hstep = 1e-5, sentinel = 1e16) -> (H, ok)

Central finite-difference Hessian of an objective VALUE `f(θ)` (4-point mixed
differences, upper triangle mirrored). Value-based sibling of
[`_fd_hessian_from_grad`](@ref). Several objectives signal a failed evaluation
(non-PD factor, non-finite nll) with a finite `1e18` penalty rather than `NaN`;
differencing that sentinel yields a huge but finite garbage Hessian that then
passes the eigenvalue guard. Any probe that is non-finite or `≥ sentinel`
returns `ok = false` at once, and the caller reports the NaN-vcov convention.
"""
function _fd_hessian_from_values(f, θ̂::AbstractVector; hstep::Real = 1e-5,
                                 sentinel::Real = 1e16)
    np = length(θ̂)
    H = zeros(np, np)
    usable(v) = isfinite(v) && v < sentinel
    for k in 1:np, j in k:np
        sk = hstep * max(abs(θ̂[k]), 1.0)
        sj = hstep * max(abs(θ̂[j]), 1.0)
        θpp = collect(Float64, θ̂); θpm = copy(θpp); θmp = copy(θpp); θmm = copy(θpp)
        θpp[k] += sk; θpp[j] += sj
        θpm[k] += sk; θpm[j] -= sj
        θmp[k] -= sk; θmp[j] += sj
        θmm[k] -= sk; θmm[j] -= sj
        vpp, vpm, vmp, vmm = f(θpp), f(θpm), f(θmp), f(θmm)
        (usable(vpp) && usable(vpm) && usable(vmp) && usable(vmm)) || return (H, false)
        H[k, j] = (vpp - vpm - vmp + vmm) / (4 * sk * sj)
        H[j, k] = H[k, j]
    end
    return (H, true)
end

"""
    _vcov_from_fd_hessian(H; context = "")

[`_vcov_from_hessian`](@ref) for a Hessian from `_finite_hessian`, which signals a
failed stencil (non-finite probe or the failed-fit sentinel) with an all-NaN
matrix and a warning. That failure is reported as the same-shape all-NaN vcov (the
NaN-vcov convention of the other guarded Hessian helpers) rather than crashing in
`eigvals`. Deliberately NOT folded into `_vcov_from_hessian`: elsewhere a NaN
Hessian (e.g. NaN in a predictor) must keep throwing.
"""
function _vcov_from_fd_hessian(H::AbstractMatrix; context::AbstractString = "")
    _require_square_vcov_block(H, "Finite-difference Hessian", context)
    all(isfinite, H) || return fill(NaN, size(H)...)
    return _vcov_from_hessian(H; context = context)
end
