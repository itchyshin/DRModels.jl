# gaussian_bivariate_re.jl -- bivariate Gaussian with an ORDINARY correlated
# random intercept `(1 | p | g)` on mu1 and mu2 (drmTMB's `biv_gaussian()` with a
# 2x2 group-level covariance, separate from the residual `rho12`).
#
# Model.  Row i of group g: y_i = X_i b + u_g + e_i, u_g ~ N(0, Lam),
# e_i ~ N(0, S_i), S_i = [s1^2, rho s1 s2; rho s1 s2, s2^2] with log s1, log s2 and
# atanh(rho / RHO_GUARD) linear in their own designs (the residual route's links).
# mu1 and mu2 may have DIFFERENT fixed-effect designs. Groups are independent, and
# within a group the 2n_g-vector has covariance D + Z Lam Z', D = blockdiag(S_i),
# Z = 1_n (x) I_2. Woodbury with Lam = L L' (never Lam^-1, so a boundary Lam is
# fine): with A = sum_i S_i^-1, s = sum_i S_i^-1 r_i, W = (I + L'AL)^-1,
#   logdet V_g = sum_i logdet S_i + logdet(I + L'AL)
#   r'V_g^-1 r = sum_i r_i'S_i^-1 r_i - (L's)' W (L's).
# Everything is a sum of 2x2 pieces, so the objective is ForwardDiff-friendly.
#
# Not the structured q=2 route: that one shares one design and an intercept-only
# sigma/rho, and builds a sparse Laplace problem. This route is dense per group.
#
# Post-fit conventions. `fit.means` holds X b only (population level, no BLUPs). `fitted(fit)` and
# `residuals(fit)` are conditional, as drmTMB's: X b + u_g, with the BLUPs below (`_biv_ordinary_re_fitted`);
# `re = :zero` gives X b and y - X b. `predict(fit)` is `fitted(fit)`. The BLUPs are in `ranef(fit)` and
# Sigma_g in `vc(fit)`; the R bridge ships both as `group_covariance` (`_bridge_biv_ordinary_re_export`). `simulate(fit; data)`
# and the parametric bootstrap draw fresh group effects from `fit.ranef.Sigma_g`
# (`_biv_ordinary_re_simulator`).
#
# REML integrates out the mu1/mu2 fixed effects: -loglik_REML = -loglik_ML(beta_hat)
# + 0.5 logdet(X'V^-1 X) - 0.5 p log(2 pi), the same convention (and the same
# vcov assembly) as `_fit_bivariate_residual_reml`.

# Coefficient names of the 2x2 group covariance (log-Cholesky). `Sigma_g`, not `Sigma_a`:
# `Sigma_a` belongs to the structured (phylo / relmat / animal / spatial) routes, and the
# bridge and bootstrap code keys on it; keeping the names apart stops this fit being read as one.
# The block is named by `_BIV_RE_GROUP_BLOCK` (below), not `:phylocov`: nothing here is
# phylogenetic, and `:phylocov` stays the name on the truly phylogenetic bivariate routes.

# THE ONE PLACE that names the group-covariance coefficient block of this route (owner answer P15 = b,
# 10 Nov 2026: rename on this route only; the name was left to the lane). To rename, edit this line.
# `:recov` was not reused: on the univariate routes it holds [logL11, logL22, L21] named "g:L11" and
# the shared extractors (vc, ranef, profile, simulate) parse it in that layout, not this one.
const _BIV_RE_GROUP_BLOCK = :groupcov
_biv_re_group_names() = ["Sigma_g:L11", "Sigma_g:L21", "Sigma_g:L22"]

# Pull one `(1 | tag | group)` term out of the two `axes` (mu1 and mu2, or sigma1 and sigma2). Returns `(rhs', spec)` with
# `spec = (tag, group)` or `nothing` (no ordinary term on either side). Anything
# not exactly this shape is left in place so the existing refusal still fires.
function _extract_ordinary_biv_re(rhs, axes::Tuple{Symbol,Symbol} = (:mu1, :mu2))
    spec = Dict{Symbol,Any}()
    rhs2 = Dict{Symbol,Any}(rhs)
    for p in axes
        terms = rhs[p] isa Tuple ? collect(rhs[p]) : Any[rhs[p]]
        keep = Any[]
        for t in terms
            inner = t isa FunctionTerm && t.f === (|) ? t.args[1] : nothing
            if !haskey(spec, p) && inner isa FunctionTerm && inner.f === (|) &&
               inner.args[1] isa ConstantTerm && inner.args[1].n == 1 &&
               inner.args[2] isa Term && t.args[2] isa Term
                label = inner.args[2].sym
                # Match drmTMB's validate_random_mu_covariance_label for both mean and scale pairs.
                label in (:mu, :mu1, :mu2, :sigma, :sigma1, :sigma2, :rho, :rho12, :nu,
                          :skew, :kurtosis, :shape, :zi, :hu, :zoi, :coi, :phi) && throw(ArgumentError(
                    "drm: covariance-block label `$label` is reserved for a model parameter. " *
                    "Use a neutral label such as `p` or `q`."))
                spec[p] = (label, t.args[2].sym)
            else
                push!(keep, t)
            end
        end
        haskey(spec, p) &&
            (rhs2[p] = isempty(keep) ? ConstantTerm(1) : length(keep) == 1 ? keep[1] : Tuple(keep))
    end
    isempty(spec) && return rhs, nothing
    length(spec) == 2 && spec[axes[1]] == spec[axes[2]] || throw(ArgumentError(
        "drm: the bivariate ordinary random effect must be written `(1 | p | g)` in BOTH $(axes[1]) and $(axes[2]) " *
        "with the same label `p` and grouping factor `g` (a 2x2 group covariance). " *
        "One-sided or unlabelled `(1 | g)` terms are not supported in DRModels.jl yet."))
    return rhs2, spec[axes[1]]
end

# Does `f` have the one latent shape whose bivariate fitter reads prior `weights`: a labelled ordinary
# `(1 | p | g)` pair on mu1 and mu2 and no other latent term? Used by `_ctl_preflight`; `_ctl_finish`
# still refuses a fit that did not read them.
function _ctl_weights_biv_re_ok(f, fam)
    f isa BivariateDrmFormula && fam isa Gaussian || return false
    try
        rhs, spec = _extract_ordinary_biv_re(Dict(f.forms))
        spec === nothing && return false
        for (_, form) in rhs
            _, re, mv, st = _split_ranef(form; allow_phylo_slope = true, allow_temporal = true)
            (isempty(re) && mv === nothing && st === nothing) || return false
        end
        return true
    catch err
        err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
        return false
    end
end

# Starting points for the group covariance, in the route's internal units (each response divided by the
# root mean square of its seed-regression residuals, see `_fit_bivariate_ordinary_re`), so the same starts
# are tried whatever the units of the data. The default start (group SD 0.5, covariance 0.02) can slide to
# Sigma_g = 0, a local optimum where the gradient in the log SD vanishes, while drmTMB finds a higher mode
# with the group SDs away from 0 (about 3 percent of small data sets; reviewed on 240 + 100 data sets). Two
# more starts with group SD 0.2 and a strongly correlated pair (+0.99, -0.99) reach that mode. This is not a
# global search: a better optimum can exist that none of the three starts finds.
const _BIV_RE_EXTRA_STARTS = ((0.2, 0.99), (0.2, -0.99))
# An extra start replaces the default result only when it converged and its objective is lower by more than
# this. The package has no multi-start threshold of its own (`DRMControl(multi_start)` keeps any lower
# objective), so 1e-6 is used: far above optimiser noise, far below the gaps seen between modes (1.6e-4 and up).
const _BIV_RE_START_GAIN = 1e-6
# The one value every rejected trial point of this route's objectives returns (`nll_full`, `nll_reml`).
const _BIV_RE_REJECT = 1e18

# Errors that a start may raise from a wild line-search trial: they cost that start, not the fit.
_biv_re_start_failure(err) =
    err isa Union{AssertionError,ArgumentError,DomainError,LinearAlgebra.SingularException,
                  LinearAlgebra.PosDefException,LinearAlgebra.LAPACKException}

# Run the default start, then the extra starts (deterministic, in this order), and return the Optim result
# to keep. `run(x)` optimises from `x`; the last three entries of `x0` are the log-Cholesky of Sigma_g.
# Starts are compared on `obj` evaluated in Float64 at the returned minimiser, the value that is reported as
# the log-likelihood, not on Optim's own minimum (computed with dual numbers, which can differ from the
# Float64 value at a nearly singular point).
# The default result is kept unless an extra start converged and is lower by more than `_BIV_RE_START_GAIN`,
# so a fit already at its best optimum is returned unchanged. A start that fails is skipped. If the default
# start fails, the best converged extra start is used (any usable one if none converged); if every start
# fails, the default start's error is rethrown, as before.
# A start that ends on the rejection value (`_BIV_RE_REJECT`, a trial the objective refused) or on a
# non-finite value has not found a likelihood: it counts as a failed start, whatever Optim's flag says
# (the flat rejection plateau has a zero gradient, so Optim reports it as converged). When no start
# is left, the fit throws rather than return that point.
function _biv_re_best_start(run, obj, x0::AbstractVector)
    value(r) = obj(Optim.minimizer(r))
    usable(v) = isfinite(v) && v < _BIV_RE_REJECT
    res0 = nothing; err0 = nothing; v0 = NaN
    try
        res0 = run(x0); v0 = value(res0)
    catch err
        _biv_re_start_failure(err) || rethrow()
        res0 = nothing; err0 = err
    end
    if res0 !== nothing && !usable(v0)
        res0 = nothing
        err0 = ArgumentError(
            "drm: the bivariate ordinary `(1 | p | g)` fit found no usable optimum: every start ended at a " *
            "point where the likelihood could not be evaluated (objective $(v0)). Check the scale of the " *
            "responses and predictors, or simplify the model.")
    end
    conv = nothing; vconv = NaN; anyfinite = nothing; vany = NaN
    for (sd0, cr0) in _BIV_RE_EXTRA_STARTS
        xs = copy(x0)
        xs[(end-2):end] .= cov_to_lc(Matrix(Symmetric(sd0^2 .* [1.0 cr0; cr0 1.0])))
        r = nothing; v = NaN
        try
            r = run(xs); v = value(r)
        catch err
            _biv_re_start_failure(err) || rethrow()
            continue
        end
        usable(v) || continue
        (anyfinite === nothing || v < vany) && (anyfinite = r; vany = v)
        Optim.converged(r) || continue
        (conv === nothing || v < vconv) && (conv = r; vconv = v)
    end
    if res0 === nothing
        best = conv !== nothing ? conv : anyfinite
        best === nothing && throw(err0)
        return best
    end
    conv !== nothing && vconv < v0 - _BIV_RE_START_GAIN && return conv
    return res0
end

# The unit of one response in the `(1 | p | g)` routes: the root mean square `s` of its seed-regression
# residuals, with the coefficients `c` that put a constant on every row of its `sigma` design
# (`Xs * c = 1`), so that log(s) can move between the unit and the log sigma coefficients.
# Unit 1 when the design cannot hold a constant.
_biv_re_rms(r) = sqrt(sum(abs2, r) / max(length(r), 1))
function _biv_re_unit(resid, Xs)
    s = _biv_re_rms(resid)
    isfinite(s) && s > 0 || return 1.0, zeros(size(Xs, 2))
    c = Xs \ ones(size(Xs, 1))
    maximum(abs, Xs * c .- 1) <= 1e-8 || return 1.0, zeros(size(Xs, 2))
    return s, c
end

function _biv_re_refuse_exact(resp, y, resid, (tag, grp))
    _biv_re_rms(resid) <= 1e-12 * _biv_re_rms(y) || return nothing
    throw(ArgumentError(
        "drm: the mean model fits the response `$resp` exactly (its least-squares residuals are " *
        "rounding error, as for a constant response), so the bivariate `(1 | $tag | $grp)` model has " *
        "no residual or group variance to estimate for it. Check that column of the data."))
end

# Precision of the OBSERVED coordinates of one row, from 1 / sigma1, 1 / sigma2 and rho. A row with one
# response missing (`miss_control(response = "include")`) gives the marginal precision of the other
# response and zeros elsewhere; a row with neither gives zeros.
function _biv_re_rowprec(o1::Bool, o2::Bool, e1::T, e2::T, ρ::T) where {T}
    o1 && o2 && return [e1*e1 -ρ*e1*e2; -ρ*e1*e2 e2*e2] ./ (1 - ρ * ρ)
    return [(o1 ? e1 * e1 : zero(T)) zero(T); zero(T) (o2 ? e2 * e2 : zero(T))]
end

# REML integrates the fixed effects out of the likelihood of the used cells, so it needs X_o, the
# fixed-effect design on the rows that carry an observed, positively weighted cell of this response,
# to have full column rank (the restricted likelihood contains logdet(X_o' V^-1 X_o)). X_o can lose rank
# when a column is constant or aliased on those rows only (a covariate that varies only in rows whose
# response is missing but kept by `miss_control(response = "include")`, or a factor level present
# only in rows with weight 0). Refuse by name instead of failing in a factorisation. A response with
# fewer observed cells than columns is refused earlier, for ML as well, in `_biv_residual_designs`.
# The rank is judged after scaling every column to unit norm, so columns on very different scales
# (1e9 next to 1e-9) are not mistaken for aliased ones; a zero column stays zero and is refused.
function _unit_columns(M::AbstractMatrix)
    S = Matrix{Float64}(M)
    for j in axes(S, 2)
        nj = norm(@view S[:, j])
        nj > 0 && (S[:, j] ./= nj)
    end
    return S
end
_scaled_rank(M::AbstractMatrix) = size(M, 2) == 0 ? 0 : rank(_unit_columns(M))

function _lost_index(M::AbstractMatrix)
    S = _unit_columns(M)
    return [j for j in 1:size(S, 2) if rank(S[:, 1:j]) == (j == 1 ? 0 : rank(S[:, 1:(j-1)]))]
end

_join_names(v) = join(string.("`", v, "`"), ", ")

function _check_reml_observed_design(X::AbstractMatrix, names, obs, pw, resp::Symbol, yname)
    # A row whose level of a factor occurs in no observed row has a NaN design row; it is not observed.
    known = [all(isfinite, x) for x in eachrow(X)]
    X, obs, pw = X[known, :], obs[known], pw[known]
    used = obs .& (pw .> 0)
    Xo = X[used, :]
    p = size(Xo, 2)
    r = _scaled_rank(Xo)
    r == p && return nothing
    kept = count(!, obs)
    zero_w = count(obs .& (pw .<= 0))
    full_deficient = _scaled_rank(X) < p            # rank already lost on every row used in the fit
    obs_deficient = _scaled_rank(X[obs, :]) < p      # rank lost among the observed rows, whatever their weight
    M = full_deficient ? X : Xo
    lostj = _lost_index(M)
    lost = names[lostj]
    allzero(j, rows) = all(iszero, @view X[rows, j])
    why, advice = if full_deficient
        # Rank is already lost on every row, so removing rows with a missing response cannot help.
        empty = [names[j] for j in lostj if allzero(j, :)]
        const_ = [names[j] for j in lostj if !allzero(j, :) && allequal(@view X[:, j])]
        alias = [names[j] for j in lostj if !allzero(j, :) && !allequal(@view X[:, j])]
        parts = String[]
        isempty(empty) || push!(parts, "$(_join_names(empty)) is zero on every row (a column of zeros, for example a " *
                                       "covariate that is 0 everywhere or an interaction between factors with an empty cell)")
        isempty(const_) || push!(parts, "$(_join_names(const_)) is constant on every row, so it repeats the intercept " *
                                        "or another constant column")
        isempty(alias) || push!(parts, "$(_join_names(alias)) equals a combination of other columns on every row")
        adv = String[]
        isempty(empty) || push!(adv, "remove or recode the term that is zero on every row")
        isempty(const_) && isempty(alias) || push!(adv, "remove or recode the constant or aliased term")
        push!(adv, "or use method = :ML")
        (" The design of `$resp` is already rank deficient on all $(size(X, 1)) rows used in the fit, " *
         "so taking rows with a missing response out of the data cannot help: " * join(parts, "; ") * ".",
         uppercasefirst(join(adv, ", ")) * ".")
    elseif obs_deficient && kept > 0
        # Lost only among the observed rows: constant or aliased there, or independent there and lost only
        # because rows with weight 0 are not used. (A factor level seen only in rows with a missing response
        # is no column of the design, so it cannot be a cause.)
        lost_obs = Set(_lost_index(X[obs, :]))
        w0 = [j for j in lostj if zero_w > 0 && !(j in lost_obs)]
        oth = [names[j] for j in lostj if !(j in w0)]
        adv = String[]
        isempty(oth) || push!(adv, "for $(_join_names(oth)) (constant or aliased on the rows that carry a `$yname` value), " *
             "taking the rows with a missing response out of `data` does not help because the column stays constant or " *
             "aliased on the rows that remain, so remove or recode the term")
        isempty(w0) || push!(adv, "for $(_join_names(names[w0])) (lost only because rows with weight 0 are not used), " *
             "give those rows a positive weight, or remove or recode the term")
        push!(adv, "or use method = :ML")
        (" The $kept rows with a missing `$yname` stay in the fit under " *
         "`miss_control(response = \"include\")` but add no row to the design of `$resp`, so a column " *
         "that varies in the data can still be constant or aliased on the rows that carry a `$yname` value." *
         (zero_w > 0 ? " $zero_w rows with weight 0 are not used." : ""),
         uppercasefirst(join(adv, "; ")) * ".")
    else
        (" $zero_w rows with weight 0 are not used, and the design is full rank only with them.",
         "Remove or recode the term, give the rows of the aliased levels a positive weight, or use method = :ML.")
    end
    throw(ArgumentError("drm: method = :REML needs a full-rank fixed-effect design among the observed rows, " *
        "but `$resp` has rank $r for $p columns on its $(size(Xo, 1)) observed rows " *
        "(constant or aliased there: $(join(lost, ", "))).$why The restricted likelihood is not defined for it. $advice"))
end

function _fit_bivariate_ordinary_re(f::BivariateDrmFormula, fam::Gaussian, data, fixed, spec;
                                    g_tol::Real, method::Symbol = :ML)
    tag, grp = spec
    d = _biv_residual_designs(f, fixed, data)
    # Observed cells. A row with one response missing is here only under
    # `miss_control(response = "include")`; it adds the marginal density of the observed response.
    obs1, obs2 = d.obs1, d.obs2
    y1, X1, nm1, y2, X2, nm2 = d.y1, d.X1, d.nm1, d.y2, d.X2, d.nm2
    Xs1, nms1, Xs2, nms2, Xr, nmr = d.Xs1, d.nms1, d.Xs2, d.nms2, d.Xr, d.nmr
    n, offs = d.n, d.offs
    p1, p2 = size(X1, 2), size(X2, 2)
    pβ = p1 + p2
    pφ0 = offs[end] - pβ                 # sigma1, sigma2, rho12 coefficients
    rng(k) = (offs[k]+1):offs[k+1]
    gidx, G = _group_index(getproperty(data, grp); col = grp)
    G >= 2 || throw(ArgumentError("drm: grouping factor `$grp` needs at least 2 levels"))
    rows_of = [findall(==(k), gidx) for k in 1:G]
    # Prior weights, as in drmTMB: `pw[i]` multiplies the whole log density of row i given the group
    # effects, the same as repeating the row `pw[i]` times; 0 drops it. So S_i^-1, log det S_i and the
    # 2 pi term of the row are multiplied by `pw[i]`. Without weights every `pw[i]` is 1.0 and no number changes.
    _ctl_refuse_cut_weights()
    pw = _ctl_weights(n)
    used1, used2 = obs1 .& (pw .> 0), obs2 .& (pw .> 0)        # cells that enter the likelihood
    count(used1) >= p1 && count(used2) >= p2 || throw(ArgumentError(
        "drm: fewer observed responses with a positive weight than mean coefficients " *
        "($(count(used1)) for $p1 in mu1, $(count(used2)) for $p2 in mu2)."))
    any(used1 .& used2) || throw(ArgumentError(
        "drm: at least one row with a positive weight must observe both responses to estimate rho12"))
    # One row per group: row i is N(X_i b, Sigma_g + S_i), so only the sums Sigma_g + S_i are seen.
    # With the same S on every row only one sum is identified: any split of it has the same likelihood
    # (ML and REML) but gives different group effects and conditional fitted values. One of `sigma1`,
    # `sigma2`, `rho12` changing over rows does not remove that: a line of equally good splits is left
    # (only `sigma1` changes: sigma2 can move while rho12 * sigma2 and Sigma_g[2,2] + sigma2^2 stay the
    # same; only `rho12` changes: sigma1 can move while sigma1 * sigma2 and both diagonal sums stay the
    # same). So at least two of the three must change over rows. And k distinct rows of the three
    # designs give k sums, 3k numbers, which can not fix more than 3k variance parameters (the 3 of
    # Sigma_g and the coefficients of the three). Both are needed, not always enough (the fit of a
    # `rho12` covariate whose true coefficient is 0 stays on a ridge); such a fit is not refused here
    # and `convergence_status` reports it.
    # Only used rows count, and a weight other than 1 is not one row (weight 2 is the row twice).
    used = findall(used1 .| used2)
    _const_rows(X) = all(i -> view(X, i, :) == view(X, first(used), :), used)
    unit_w = all(==(1), view(pw, used))
    _one_per_group(u) = unit_w && all(r -> count(view(u, r)) <= 1, rows_of)
    if _one_per_group(used1 .| used2) && (count(!_const_rows, (Xs1, Xs2, Xr)) <= 1 ||
            3 * length(unique(eachrow(hcat(Xs1, Xs2, Xr)[used, :]))) < pφ0 + 3)
        throw(ArgumentError(
            "drm: every level of `$grp` has one row, and fewer than two of `sigma1`, `sigma2` and `rho12` " *
            "change over rows (or their covariates take too few distinct values for the number of " *
            "variance parameters), so the group covariance of `(1 | $tag | $grp)` cannot be told apart " *
            "from the residual covariance (only their sum is identified; a covariate on one of the " *
            "three is not enough). Fit the model without the random effect, or use data with more " *
            "than one row in at least one level of `$grp`."))
    end
    # The same for one response alone (kept missing cells can leave it with one value per group while the
    # other response has more): Sigma_g[k,k] + sigma_k^2 and rho12 * sigma_k are then all that is seen of
    # its two variances, whatever the other response adds, unless sigma_k or rho12 changes over rows.
    for (resp, u, Xs) in ((f.response1, used1, Xs1), (f.response2, used2, Xs2))
        _one_per_group(u) && _const_rows(Xs) && _const_rows(Xr) && throw(ArgumentError(
            "drm: `$resp` is observed at most once in every level of `$grp`, so its group variance in " *
            "`(1 | $tag | $grp)` cannot be told apart from its residual variance (only their sum is " *
            "identified). Fit the model without the random effect, or use data with more than one " *
            "observed `$resp` in at least one level of `$grp`."))
    end
    # Internal units. The fit is done on Y = (y - X beta0) ./ s: each response centred on its seed
    # regression `beta0` (ordinary least squares, no group effect) and divided by its own unit `s`, the
    # root mean square of the seed residuals. So the starting values, the optimiser's path, its stopping
    # rule and the Hessian checks do not depend on the units or on a common shift of the responses,
    # and the weighted quadratic form y'S^-1 y - 2 b'c + b'Hb does not cancel catastrophically when a
    # response sits far from zero. The reported coefficients are an exact affine function of the
    # internal ones, `theta = t0 .+ dT .* z` (`to_internal` is the inverse):
    #   mean coefficients          b_k = beta0_k + s_k * z
    #   log sigma_k coefficients   shifted by log(s_k) along `c_k`, where Xs_k * c_k = 1 on every row
    #   rho12 coefficients         unchanged
    #   log-Cholesky of Sigma_g    logL11 + log(s1), L21 * s2, logL22 + log(s2)
    # The log-likelihood changes by the Jacobian n (log s1 + log s2) (with weights or missing cells the
    # summed weight of the observed cells of each response replaces n), and the REML term
    # 0.5 logdet(X'V^-1 X) by -(p1 log s1 + p2 log s2). Both are constants, added back below.
    # A `sigma` design that cannot hold a constant (no intercept and no set of columns summing to one)
    # has no such `c_k`: the model itself is then not unit-free, and that response keeps unit 1.
    # A response its seed regression fits exactly (a constant, or an exact linear function of the
    # predictors) is refused: the residuals are then rounding error, which is not a unit (dividing by
    # it made `theta -> z` lose every digit, and a constant response under REML returned the
    # rejection value as its log-likelihood), and the likelihood has no finite optimum.
    # The seeds and units are computed on the used cells (observed, weight above 0).
    if method === :REML
        _check_reml_observed_design(X1, nm1, obs1, pw, :mu1, f.response1)
        _check_reml_observed_design(X2, nm2, obs2, pw, :mu2, f.response2)
    end
    y1u, y2u = Vector{Float64}(y1[used1]), Vector{Float64}(y2[used2])
    β1 = X1[used1, :] \ y1u; β2 = X2[used2, :] \ y2u
    β0 = vcat(β1, β2)
    r1u = y1u - X1[used1, :] * β1; r2u = y2u - X2[used2, :] * β2
    _biv_re_refuse_exact(f.response1, y1u, r1u, spec)
    _biv_re_refuse_exact(f.response2, y2u, r2u, spec)
    s1, c1 = _biv_re_unit(r1u, Xs1)
    s2, c2 = _biv_re_unit(r2u, Xs2)
    lu1, lu2 = log(s1), log(s2)
    dT = vcat(fill(s1, p1), fill(s2, p2), ones(pφ0), [1.0, s2, 1.0])
    t0 = vcat(β0, lu1 .* c1, lu2 .* c2, zeros(size(Xr, 2)), [lu1, 0.0, lu2])
    to_internal(θ) = (θ .- t0) ./ dT
    W1, W2 = sum(pw[obs1]), sum(pw[obs2])         # both are n without weights and missing cells
    jac_ml = W1 == W2 ? W1 * (lu1 + lu2) : W1 * lu1 + W2 * lu2   # -loglik(theta) = internal objective + jac_ml
    jac_reml = jac_ml - (p1 * lu1 + p2 * lu2)     # the same for the restricted objective
    # An unobserved cell is 0 here and its row and column of S_i^-1 are 0, so it never enters a sum.
    # Its design row is left at 0 too: it is NaN when the row has a factor level that no observed row
    # of that response has (such a level is not in the design).
    Y = hcat(ifelse.(obs1, (y1 - X1 * β1) ./ s1, 0.0), ifelse.(obs2, (y2 - X2 * β2) ./ s2, 0.0))
    Xi = [begin
              M = zeros(2, pβ)
              obs1[i] && (M[1, 1:p1] .= X1[i, :])
              obs2[i] && (M[2, (p1+1):pβ] .= X2[i, :])
              M
          end for i in 1:n]
    const_2pi = 0.5 * (W1 + W2) * log(2π)

    # Group-summed GLS pieces at variance parameters `φ` = (sigma1, sigma2, rho12 coefs, lc[3]).
    function pieces(φ)
        # Declared local: the fitting function assigns the same names after the optimisation
        # (`ls1`, `ls2`, `L`, `logdetS`, `yVy`, `c`, `H`), and a closure assignment to such a name would
        # write to that shared variable. Two threads calling `fit.nll` (a threaded profile) would then
        # overwrite each other's partial sums.
        local ls1, ls2, L, logdetS, yVy, c, H
        T = eltype(φ)
        ls1 = Xs1 * φ[1:size(Xs1, 2)]
        ls2 = Xs2 * φ[(size(Xs1, 2)+1):(size(Xs1, 2)+size(Xs2, 2))]
        ηr = Xr * φ[(size(Xs1, 2)+size(Xs2, 2)+1):pφ0]
        L = Matrix(lc_to_chol(φ[(pφ0+1):(pφ0+3)], 2).L)
        logdetS = zero(T); yVy = zero(T)
        c = zeros(T, pβ); H = zeros(T, pβ, pβ)
        for rows in rows_of
            A = zeros(T, 2, 2); sy = zeros(T, 2); B = zeros(T, 2, pβ)
            for i in rows
                ρ = RHO_GUARD * tanh(ηr[i]); om = 1 - ρ * ρ
                e1 = exp(-ls1[i]); e2 = exp(-ls2[i])
                Si = pw[i] .* _biv_re_rowprec(obs1[i], obs2[i], e1, e2, ρ)      # w_i S_i^-1
                logdetS += pw[i] * (obs1[i] && obs2[i] ? 2 * ls1[i] + 2 * ls2[i] + log(om) :
                                    obs1[i] ? 2 * ls1[i] : obs2[i] ? 2 * ls2[i] : zero(T))
                yi = @view Y[i, :]
                Sy = Si * yi
                yVy += dot(yi, Sy)
                A += Si; sy += Sy; B += Si * Xi[i]
                c += Xi[i]' * Sy
                H += Xi[i]' * Si * Xi[i]
            end
            M2 = Matrix(I, 2, 2) + L' * A * L
            # A wild line-search trial (log scale near -370) overflows exp(-ls) and makes M2
            # non-finite. Report that trial as non-finite so the optimiser backs off, rather than
            # letting `inv` throw and abort the fit (n of about 1200 and up).
            all(isfinite, M2) || return (T(NaN), T(NaN), fill(T(NaN), pβ), Symmetric(fill(T(NaN), pβ, pβ)), L)
            # A trial with |rho| at its guard and a tiny sigma makes `A` huge and nearly rank one, so
            # M2 = I + L' A L is finite but numerically indefinite or singular (the `I` is lost to
            # rounding). `logdet` then throws a `DomainError` (negative determinant) or `inv` throws
            # a `SingularException`, and the fit aborts. M2 is positive definite in exact arithmetic,
            # so reject such a trial instead. The trial is reported as non-finite here (a NaN tuple) and
            # the callers `nll_full` and `nll_reml` turn it into the one rejection value, a large finite
            # constant 1e18 (flat, zero gradient), as the sibling routes do. Not NaN or Inf: the
            # Hager-Zhang line search asserts a finite value and gradient while it brackets.
            local W
            try
                ldM, sgM = logabsdet(Symmetric(M2))
                sgM < 0 && return (T(NaN), T(NaN), fill(T(NaN), pβ), Symmetric(fill(T(NaN), pβ, pβ)), L)
                W = inv(Symmetric(M2))
                logdetS += ldM + log(sgM)                          # = logdet(Symmetric(M2))
            catch err
                err isa SingularException || rethrow()
                return (T(NaN), T(NaN), fill(T(NaN), pβ), Symmetric(fill(T(NaN), pβ, pβ)), L)
            end
            Ls = L' * sy; LB = L' * B
            yVy -= dot(Ls, W * Ls)
            c -= LB' * (W * Ls)
            H -= LB' * W * LB
        end
        return logdetS, yVy, c, Symmetric(H), L
    end
    ml_from(logdetS, yVy, c, H, β) = const_2pi + 0.5 * (logdetS + yVy - 2 * dot(β, c) + dot(β, H * β))
    # ML objective in internal units, `z = to_internal(theta)`.
    function nll_centred(z)
        pf = pieces(z[(pβ+1):end])
        bc = z[1:pβ]
        isfinite(pf[1]) || return convert(eltype(z), 1e18)   # rejected trial: the one rejection value
        # The weighted residual sum of squares can not be negative. At a trial with a huge, nearly
        # singular row precision the cancellation in `yVy - 2 b'c + b'H b` loses every digit and can
        # return a large negative number, which would look like a far better fit. Reject it (flat 1e18).
        pf[2] - 2 * dot(bc, pf[3]) + dot(bc, pf[4] * bc) < 0 && return convert(eltype(z), 1e18)
        v = ml_from(pf[1], pf[2], pf[3], pf[4], bc)
        # Every rejected trial returns the same finite 1e18. Mixing 1e18 with `Inf` made the Hager-Zhang
        # line search throw `AssertionError: isfinite(phi_c) ...` (seed 7080, ML: trial 2 was 1e18, trial 3 `Inf`).
        return isfinite(v) ? v : oftype(v, 1e18)     # non-finite trial: reject, do not throw
    end
    # The same on the reported coefficients, in the units of the data. A rejected trial keeps the one
    # rejection value (the Jacobian constant is not added to it).
    function nll_full(θ)
        local vz
        vz = nll_centred(to_internal(θ))
        return vz < _BIV_RE_REJECT ? vz + jac_ml : vz
    end

    # Starting values, in internal units: mean coefficients 0 (the seed regression), log sigma from the
    # seed residuals (0 for a response in its own unit), group SD 0.5 of that unit.
    φ0 = zeros(pφ0 + 3)
    φ0[offs[3]-pβ+1] = _seed_ls(Y[used1, 1], y1u ./ s1)
    φ0[offs[4]-pβ+1] = _seed_ls(Y[used2, 2], y2u ./ s2)
    φ0[(pφ0+1):(pφ0+3)] .= cov_to_lc(Matrix(Symmetric([0.25 0.02; 0.02 0.25])))
    function nll_reml(φ)
        # (local names differ from the enclosing scope's: a shared name would be captured, not local)
        pr = pieces(φ)
        isfinite(pr[1]) || return oftype(pr[1], 1e18)   # non-finite trial: reject, do not throw
        chH = cholesky(pr[4]; check = false)
        issuccess(chH) || return oftype(pr[1], 1e18)   # X'V^-1 X numerically indefinite: reject the step
        bh = chH \ pr[3]
        pr[2] - 2 * dot(bh, pr[3]) + dot(bh, pr[4] * bh) < 0 && return oftype(pr[1], 1e18)   # same: negative sum of squares
        v = ml_from(pr[1], pr[2], pr[3], pr[4], bh) + logdet(chH) / 2 - 0.5 * pβ * log(2π)
        return isfinite(v) ? v : oftype(v, 1e18)   # non-finite final sum: the one rejection value, as in nll_full
    end
    # The restricted objective on the reported variance parameters, in the units of the data.
    function reml_theta(φv)
        local vz
        vz = nll_reml((φv .- t0[(pβ+1):end]) ./ dT[(pβ+1):end])
        return vz < _BIV_RE_REJECT ? vz + jac_reml : vz
    end

    # Both branches work in internal units and end with the internal estimate `ẑ` and its covariance `Vz`.
    if method === :REML
        function present(start)
            r = _biv_re_best_start(nll_reml, something(start, φ0)) do x
                Optim.optimize(nll_reml, x, Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
            end
            return (; theta = Optim.minimizer(r), converged = Optim.converged(r), steps = Optim.iterations(r))
        end
        # The two-response AI-REML engine (src/aireml.jl) with independent levels. It needs the same mean
        # design for both responses, one number for each of sigma1, sigma2 and rho12, no missing cell and
        # no weights; any other fit stays with the search above.
        function fast()
            X1 == X2 && all(A -> size(A, 2) == 1 && all(==(1), A), (Xs1, Xs2, Xr)) && all(obs1) && all(obs2) &&
                unit_w || return nothing
            # as `make_coevo_problem`, with the levels as nodes
            f2 = _fit_q2_aireml(CoevoProblem(2, G, G, p1, gidx, Y, X1), sparse(1.0I, G, G), zeros(p1, 2),
                                [std(Y[:, 1]), std(Y[:, 2])], clamp(cor(Y[:, 1], Y[:, 2]), -0.95, 0.95))
            f2 === nothing && return nothing
            z = [log.(f2.σ_res); atanh(f2.rho12 / RHO_GUARD); cov_to_lc(Matrix(f2.Λ))]
            all(isfinite, z) || return nothing
            # `nll_reml` loses its digits where a residual SD is tiny beside the group SD. An end point where
            # it does not reproduce the engine's own value is not used: the fit would report a wrong one.
            abs(nll_reml(z) + f2.reml_loglik) < 1e-5 || return nothing
            return (; theta = z, converged = f2.converged, steps = f2.iterations)
        end
        found = _reml_fit(fast, present, nll_reml)
        φz = found.theta
        pc = pieces(φz)
        ẑ = vcat(pc[4] \ pc[3], φz)                           # GLS mean coefficients, internal units
        Vφ = _vcov_from_hessian(ForwardDiff.hessian(nll_reml, φz);
                                context = "bivariate Gaussian ordinary random-effect REML (variance parameters)")
        Gm = ForwardDiff.jacobian(φ -> (q = pieces(φ); q[4] \ q[3]), φz)
        Vβ = _vcov_from_gram(Matrix(pc[4]); context = "bivariate Gaussian ordinary random-effect REML (mean GLS)")
        npar = length(ẑ)
        # As on the residual REML route: a variance coordinate the Hessian guard flagged as flat
        # (NaN in `Vφ`) is held fixed, so it does not turn the fixed-effect covariance into NaN.
        Vz = _derived_vcov(v -> _joint_vcov(Vβ, Gm, v), Vφ, (pβ+1):npar)
    else
        res = _biv_re_best_start(nll_centred, vcat(zeros(pβ), φ0)) do x
            Optim.optimize(nll_centred, x, Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
        end
        found = (; converged = Optim.converged(res), steps = Optim.iterations(res))
        ẑ = Optim.minimizer(res)
        Vz = _vcov_from_hessian(ForwardDiff.hessian(nll_centred, ẑ);
                                context = "bivariate Gaussian ordinary random-effect")
    end
    # Back to the units of the data: theta = t0 + dT .* z, so vcov(theta) = dT vcov(z) dT (exact; a NaN
    # row and column of a coordinate the Hessian guard flagged stays a NaN row and column). The step
    # is registered (`_derived_vcov`): the guard flags provisionally, and `_reconcile_guard_flags`
    # removes a false flag only when it can follow the flagged matrix to the stored covariance.
    # Without it a covariate with values of a few thousand left NaN standard errors on good fits.
    θ̂ = t0 .+ dT .* ẑ
    V = _derived_vcov(v -> v .* (dT * dT'), Vz, 1:length(ẑ))
    # The reported log-likelihoods are the stored objectives at the reported coefficients, so
    # `fit.nll(fit.theta) == -fit.ml_loglik` holds exactly.
    ml_ll = -nll_full(θ̂)
    ll = method === :REML ? -reml_theta(θ̂[(pβ+1):end]) : ml_ll
    # `theta -> z` rounds, so a point the internal objective accepted can be refused when it is
    # evaluated again through the reported coefficients. The rejection value is never reported as a
    # log-likelihood: the internal objective at the internal estimate (accepted by
    # `_biv_re_best_start`) plus the constant is used then.
    ml_ll > -_BIV_RE_REJECT || (ml_ll = -(nll_centred(ẑ) + jac_ml))
    ll > -_BIV_RE_REJECT || (ll = method === :REML ? -(nll_reml(ẑ[(pβ+1):end]) + jac_reml) : ml_ll)

    θb = θ̂[1:pβ]; φ̂ = θ̂[(pβ+1):end]
    Lz = pieces(ẑ[(pβ+1):end])[5]                           # Cholesky factor of Sigma_g, internal units
    L = [s1 0.0; 0.0 s2] * Lz                               # the same in the units of the data
    # BLUPs u_g = L W L' sum_i S_i^-1 (y_i - X_i b), 2 x G, computed in internal units and scaled back.
    ls1 = Xs1 * φ̂[1:size(Xs1, 2)]; ls2 = Xs2 * φ̂[(size(Xs1, 2)+1):(size(Xs1, 2)+size(Xs2, 2))]
    ρv = RHO_GUARD .* tanh.(Xr * φ̂[(size(Xs1, 2)+size(Xs2, 2)+1):pφ0])
    U = zeros(2, G)
    for (k, rows) in enumerate(rows_of)
        A = zeros(2, 2); sy = zeros(2)
        for i in rows
            e1 = s1 * exp(-ls1[i]); e2 = s2 * exp(-ls2[i])                       # 1 / internal sigma
            Si = pw[i] .* _biv_re_rowprec(obs1[i], obs2[i], e1, e2, ρv[i])
            A += Si; sy += Si * (Y[i, :] - Xi[i] * ẑ[1:pβ])
        end
        U[:, k] = [s1, s2] .* (Lz * (inv(Symmetric(I + Lz' * A * Lz)) * (Lz' * sy)))
    end

    blocks = [:mu1 => rng(1), :mu2 => rng(2), :sigma1 => rng(3), :sigma2 => rng(4),
              :rho12 => rng(5), _BIV_RE_GROUP_BLOCK => (offs[end]+1):(offs[end]+3)]
    names = [:mu1 => nm1, :mu2 => nm2, :sigma1 => nms1, :sigma2 => nms2, :rho12 => nmr,
             _BIV_RE_GROUP_BLOCK => _biv_re_group_names()]
    means = Dict(:mu1 => X1 * θb[1:p1], :mu2 => X2 * θb[(p1+1):pβ])
    obs = Dict(:mu1 => Vector{Float64}(y1), :mu2 => Vector{Float64}(y2))
    scales = Dict(:sigma1 => exp.(ls1), :sigma2 => exp.(ls2), :rho12 => ρv)
    # Reorder to the public layout [b_mu1, b_mu2, sigma1, sigma2, rho12, lc] (already so).
    fit = DrmFit(fam, blocks, names, θ̂, V, ll, d.n_like, found.converged, means, obs, scales)
    fit = method === :REML ? _withreml(fit, ll, ml_ll) : fit
    # `internal` is the change of units of this fit, `theta = shift .+ scale .* z`, and the constant
    # that the objective the optimiser minimised differs by. `convergence_status` judges the gradient
    # in those internal units, so the status does not change with the units of the responses.
    re = (; effects = Dict(Symbol(grp) => U), Sigma_g = L * L', axes = (:mu1, :mu2),
          kind = :ordinary, tag = tag, group = grp, group_index = gidx,
          internal = (shift = t0, scale = dT, constant = method === :REML ? jac_reml : jac_ml))
    # `fit.nll(theta)` of a REML fit is the restricted objective at the mean coefficients in theta. The
    # convergence status reads it with the mean profiled out, whose mean slots have score 0.
    stored = nll_full
    if method === :REML
        reml_full_nll(θ) = reml_theta(θ[(pβ+1):end])
        reml_full_grad!(g, θ) = begin
            fill!(g, 0.0)
            g[(pβ+1):end] .= ForwardDiff.gradient(reml_theta, θ[(pβ+1):end])
            g
        end
        function reml_joint(θ)
            local z, v, F
            z = to_internal(θ)
            v = nll_centred(z)
            v < _BIV_RE_REJECT || return v
            F = cholesky(pieces(z[(pβ+1):end])[4]; check = false)
            return issuccess(F) ? v + logdet(F) / 2 - 0.5 * pβ * log(2π) + jac_reml : oftype(v, 1e18)
        end
        stored = _FitObjectiveGradient(reml_full_nll, reml_full_grad!, reml_joint)
    end
    return _withiterations(_withranef(_withformula(_withnll(fit, stored), f), re), found.steps)
end

# Conditional fitted values for `fitted(fit)` (the default `re = :conditional`): the fixed-effect mean of
# each response plus its group's BLUP, `Xb + u_g`, as drmTMB's `fitted()` (its two columns mu1, mu2). The
# BLUPs `fit.ranef.effects` are the ones computed after the fit above (at the fitted variance parameters
# and, for REML, the GLS coefficients); `fit.means` keeps the population values, so `re = :zero` is unchanged.
function _biv_ordinary_re_fitted(fit::DrmFit)
    re = fit.ranef
    U = re.effects[Symbol(re.group)]; gi = re.group_index
    return Dict(:mu1 => fit.means[:mu1] .+ U[1, gi], :mu2 => fit.means[:mu2] .+ U[2, gi])
end

# Fresh-draw simulator for `simulate(fit; data)` and the parametric bootstrap: per group a new
# 2-vector u_g ~ N(0, Sigma_g) is added to mu1 and mu2, then the bivariate residual pair
# (sigma1, sigma2, rho12 at each row). The draw has one row per fitted row, so `data` must be the
# table the fit used with no row dropped (rows lost to missing values would make the draw
# disagree with `data`); anything else is refused, never silently drawn without the group effect.
_is_biv_ordinary_re_fit(fit) =
    fit.formula isa BivariateDrmFormula && fit.ranef isa NamedTuple &&
    get(fit.ranef, :kind, nothing) === :ordinary && haskey(fit.ranef, :Sigma_g)

function _biv_ordinary_re_simulator(fit::DrmFit, data)
    gidx, G, Lg = _biv_re_redraw(fit, data)
    mu1, mu2 = fit.means[:mu1], fit.means[:mu2]
    σ1, σ2, ρ = fit.scales[:sigma1], fit.scales[:sigma2], fit.scales[:rho12]
    n = length(mu1)
    return function (rng)
        u = Lg * randn(rng, 2, G)
        z1 = randn(rng, n); z2 = randn(rng, n)
        return Dict(:mu1 => mu1 .+ u[1, gidx] .+ σ1 .* z1,
                    :mu2 => mu2 .+ u[2, gidx] .+ σ2 .* (ρ .* z1 .+ sqrt.(1 .- ρ .^ 2) .* z2))
    end
end

# What a fresh draw of the group effects needs, for the pair on the means and the pair on the sigmas:
# the group of each row, the number of groups and a square root of Sigma_g. Refuses a `data` that is
# not the fitted table, row for row.
function _biv_re_redraw(fit::DrmFit, data)
    re = fit.ranef
    grp = Symbol(re.group)
    (data !== nothing && hasproperty(data, grp)) || throw(ArgumentError(
        "simulate/bootstrap: this bivariate ordinary random-effect fit needs the fitting `data` " *
        "(with the grouping column `$grp`) to redraw the group effects."))
    col = getproperty(data, grp)
    mu1, mu2 = fit.means[:mu1], fit.means[:mu2]
    n = length(mu1)
    length(col) == n || throw(ArgumentError(
        "simulate/bootstrap: `data` has $(length(col)) rows but the fit used $n (rows with missing " *
        "values are dropped at fit time). Pass the complete table the model was fitted to, or drop " *
        "the incomplete rows first, so the group effects can be redrawn row for row."))
    gidx, G = _group_index(col; col = grp)
    gidx == re.group_index || throw(ArgumentError(
        "simulate/bootstrap: the grouping column `$grp` of `data` does not match the fitted groups."))
    σ1, σ2, ρ = fit.scales[:sigma1], fit.scales[:sigma2], fit.scales[:rho12]
    # The draw uses the fitted row values (means, sigmas, rho12) by position. Two rows of one group that
    # were swapped pass the group check above, and each draw would then sit beside the wrong predictors.
    # Rebuild the row values from `data` and require them to be the fitted ones, row for row.
    rhs, _ = _extract_ordinary_biv_re(Dict(fit.formula.forms), re.axes)
    fixed, _ = _bivariate_q4_marker(rhs)
    dd = _biv_residual_designs(fit.formula, fixed, data)
    cf(k) = fit.theta[last(first(b for b in fit.blocks if first(b) === k))]
    same(a, b) = length(a) == length(b) && all(eachindex(b)) do i
        isequal(a[i], b[i]) || abs(a[i] - b[i]) <= 1e-8 * max(1.0, abs(b[i]))   # NaN: no design row, see the fitter
    end
    (same(dd.X1 * cf(:mu1), mu1) && same(dd.X2 * cf(:mu2), mu2) &&
     same(exp.(dd.Xs1 * cf(:sigma1)), σ1) && same(exp.(dd.Xs2 * cf(:sigma2)), σ2) &&
     same(RHO_GUARD .* tanh.(dd.Xr * cf(:rho12)), ρ)) || throw(ArgumentError(
        "simulate/bootstrap: the rows of `data` are not the fitted rows in the fitted order (the " *
        "predictors of at least one row give another mean, sigma or rho12 than the fit holds for " *
        "that row). Pass the table the model was fitted to, in the same row order."))
    F = eigen(Symmetric(Matrix{Float64}(re.Sigma_g)))
    Lg = F.vectors * Diagonal(sqrt.(max.(F.values, 0.0)))     # Lg Lg' = Sigma_g, also on the boundary
    return gidx, G, Lg
end
