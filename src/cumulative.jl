# cumulative.jl — Cumulative-logit ordinal regression. Ordered categorical
# response y ∈ {1,…,K}; Pr(y ≤ k) = logistic(θ_k − η) with ordered cutpoints
# θ_1 < … < θ_{K-1} and a single linear predictor η. The location intercept is
# dropped (a free intercept and free cutpoints are not jointly identifiable), so
# the `mu` formula contributes slopes only. No `sigma`. A fixed-effect fit may add
# `disc ~ z` (#2089): Pr(y ≤ k) = logistic(disc·(θ_k − η)), log(disc) = Zγ. The cutpoints are kept
# ordered by the increment parameterisation θ_1 = δ_1, θ_k = θ_{k-1} + exp(δ_k).
# Mirrors drmTMB's `cumulative_logit`. Fixed effects, ML, plus an ordinary
# random intercept `(1 | g)` or independent random slope `(0 + x | g)` on `mu`
# (#563 S8) via per-group adaptive Gauss–Hermite quadrature (src/adaptive_ghq.jl),
# plus an unlabelled, intercept-only `phylo(1 | species)`
# structured `mu` effect (#563 S8 follow-on) via the sparse augmented-state
# Laplace GLMM route (src/sparse_laplace_glmm.jl), matching drmTMB 0.7.0's own
# `validate_ordinal_phylo_mu_structured_term()`. Crossed/multiple random
# intercepts, `(1 | g) + (1 | h)` (#738), reuse the PLAIN (no-nuisance)
# sparse-Laplace crossed engine (`_fit_crossed_mean_laplace`) that
# Poisson/Binomial's crossed routes already share; the `nc = K - 1` ordered
# cutpoints (which that engine's θ layout has no slot for) are profiled out
# by an outer Nelder–Mead search, refitting the (β, σ_g, σ_h) crossed model
# via the existing engine at each candidate cutpoint vector. Correlated
# slopes `(1 + x | g)` and `relmat`/`animal`/`spatial` structured markers are
# refused, matching drmTMB 0.7.0's own
# `validate_cumulative_logit_mu_random_terms()` /
# `validate_ordinal_phylo_mu_structured_term()` scope.

"""
    CumulativeLogit()

Cumulative-logit (proportional-odds) ordinal family. The response is an ordered
category coded `1, 2, …, K`. Every code in `1:K` must be observed at least once;
a skipped level is an `ArgumentError` naming the missing level(s) and the
observed levels (drmTMB refuses that empty category too). `Pr(y ≤ k) =
logistic(θ_k − η)` with ordered
cutpoints `θ_1 < … < θ_{K-1}`; the single linear predictor `η` comes from the
`mu` formula **with its intercept dropped** (cutpoints absorb it). No `sigma`
parameter. `coef(fit, :mu)` are the slopes; `coef(fit, :cutpoints)` are the raw
increment parameters (`θ_1 = δ_1`, `θ_k = θ_{k-1} + exp(δ_k)`). `fitted` returns
the expected ordered-category score `Σ_k k·Pr(y=k)`. Mirrors `drmTMB`'s
`cumulative_logit`. An ordinary random intercept `(1 | g)` or an independent
random slope `(0 + x | g)` on `mu` integrates the group-level term out by
per-group adaptive Gauss–Hermite quadrature (41 nodes centred on each group's
conditional mode); `coef(fit, :resd)` is the log random-effect
SD. `marginal = :Laplace` fits one ordinary random intercept `(1 | g)` by the one-point
Laplace approximation instead, which is what drmTMB computes (`fit.marginal === :Laplace`);
it is refused for any other model and the default is unchanged. An unlabelled, intercept-only phylogenetic random intercept
`phylo(1 | species)` on `mu` is fit via the sparse-Laplace GLMM route instead
(needs `tree = …`); it cannot be combined with an ordinary random effect. For
the `phylo` route, `re_sd(fit)[:group]` is on the RAW branch-length scale (tip
variance equals the tree height `h`, not 1) — this differs from drmTMB's
`sdpars\$mu[["phylo(1 | species)"]]`, which is on the CORRELATION scale
(`ape::vcv(tree, corr = TRUE)`, tip variance 1 regardless of `h`). Convert with
`re_sd(fit)[:group] * sqrt(phylo_tree_height(augmented_phy(tree)))` to compare
against drmTMB's number (the same convention used throughout the Gaussian
phylo-mean route, e.g. `test_parity_gaussian_phylo_mean.jl`). Crossed/multiple
random intercepts, `(1 | g) + (1 | h)`, are also supported, via the same
sparse-Laplace engine Poisson/Binomial's crossed routes reuse; the cutpoints
are found by an outer profile search since that engine has no cutpoint slot.
Correlated slopes `(1 + x | g)` and `relmat`/`animal`/`spatial` structured
markers are not implemented.

A discrimination formula `disc ~ z` is available for fixed-effect fits with `K ≥ 3`:
`Pr(y ≤ k) = logistic(disc·(θ_k − η))` with `log(disc) = Zγ`, as in drmTMB. The intercept
of `disc` is fixed at `log(disc) = 0` and dropped, because rescaling the cutpoints, the
slopes and `1/disc` together leaves the likelihood unchanged. `coef(fit, :disc)` are
therefore log-ratios of discrimination relative to the reference row (`z = 0`, or the
first factor level), and `sigma(fit)` is the latent scale `1/disc`. `disc ~ 1` is the
proportional-odds model. `disc ~ 0 + z`, a `disc` predictor with two categories, and
`disc ~ z` together with a random or structured effect are refused.

```julia
fit = drm(bf(@formula(y ~ x)), CumulativeLogit(); data = dat)          # y coded 1..K
fit_re = drm(bf(@formula(y ~ x + (1 | g))), CumulativeLogit(); data = dat)
fit_lap = drm(bf(@formula(y ~ x + (1 | g))), CumulativeLogit(); data = dat, marginal = :Laplace)
fit_slope = drm(bf(@formula(y ~ x + (0 + x | g))), CumulativeLogit(); data = dat)
fit_phylo = drm(bf(@formula(y ~ x + phylo(1 | species))), CumulativeLogit(); data = dat, tree = tr)
fit_crossed = drm(bf(@formula(y ~ x + (1 | g) + (1 | h))), CumulativeLogit(); data = dat)
re_sd(fit_crossed)                                            # Dict(:g => ..., :h => ...)
fit_disc = drm(bf(@formula(y ~ x), @formula(disc ~ z)), CumulativeLogit(); data = dat)
predict_parameters(fit_disc, dat)[:disc]                      # exp(z * coef(fit_disc, :disc))
```
"""
struct CumulativeLogit end

# Ordered cutpoints from the free increment parameters: θ_1 = δ_1,
# θ_k = θ_{k-1} + exp(δ_k) for k ≥ 2. Shared by the fixed-effect and
# random-effect fitters below.
function _cumulative_cuts(δ)
    nc = length(δ)
    cuts = similar(δ)
    cuts[1] = δ[1]
    for k in 2:nc
        cuts[k] = cuts[k-1] + exp(δ[k])
    end
    return cuts
end

# Per-observation cumulative-logit log-likelihood log P(y=k | η, cuts).
@inline function _cumulative_loglik(k::Int, η, cuts, K::Int, nc::Int)
    if k == 1
        return _log_logistic(cuts[1] - η)                    # P(y=1) = F(θ_1−η)
    elseif k == K
        return _log_logistic(η - cuts[nc])                   # P(y=K) = 1−F(θ_{K-1}−η)
    else
        # P(y=k) = F(a) - F(b), a = cuts[k]-η > b = cuts[k-1]-η. Write
        # F(a)-F(b) = F(a)·(1 - F(b)/F(a)) = F(a)·(1 - exp(logF(b)-logF(a))),
        # so log P(y=k) = logF(a) + log1mexp(logF(b)-logF(a)) — only ever
        # combines two already-stable log-probabilities (`_log_logistic`),
        # never subtracts raw probabilities, and its `log1mexp` argument is
        # ≤ 0 by construction (logF is monotone, b < a), so it never throws
        # or NaNs, only saturating to the mathematically-correct -Inf when
        # a and b coincide (or round to bit-identical floats).
        la = _log_logistic(cuts[k] - η)
        lb = _log_logistic(cuts[k-1] - η)
        # `lb - la` is ≤ 0 analytically (monotone `_log_logistic`, `cuts[k-1] <
        # cuts[k]`), but two independently-rounded evaluations at very close
        # arguments can round to a tiny POSITIVE float; clamp before
        # `_log1mexp` so that never throws/NaNs (only ever saturates to the
        # correct -Inf when `la`/`lb` coincide).
        return la + _log1mexp(min(lb - la, zero(lb - la)))
    end
end

# With discrimination `a` (#2089): F(a·(θ_k − η)) is the kernel above at a·η and a·θ.
@inline _cumulative_loglik(k::Int, η, cuts, K::Int, nc::Int, a) =
    _cumulative_loglik(k, a * η, _ScaledCuts(cuts, a), K, nc)

# Lazy `a .* cuts`, so the per-row likelihood allocates nothing.
struct _ScaledCuts{C,A}
    cuts::C
    a::A
end
Base.@propagate_inbounds Base.getindex(s::_ScaledCuts, k::Int) = s.a * s.cuts[k]

# Expected ordered-category score Σ_k k·P(y=k|η,cuts), the `fitted()` value. `disc` is the
# per-row discrimination, or `nothing` for a fit without a `disc` formula.
_cumulative_score(η̂, cuts_hat, K, ::Nothing) = _cumulative_score(η̂, cuts_hat, K)
_cumulative_score(η̂, cuts_hat, K, disc) =
    [only(_cumulative_score([disc[i] * η̂[i]], disc[i] .* cuts_hat, K)) for i in eachindex(η̂)]
function _cumulative_score(η̂, cuts_hat, K)
    n = length(η̂); nc = K - 1
    score = Vector{Float64}(undef, n)
    for i in 1:n
        sc = 0.0
        for k in 1:K
            Pk = k == 1 ? _logistic(cuts_hat[1] - η̂[i]) :
                 k == K ? 1 - _logistic(cuts_hat[nc] - η̂[i]) :
                 _logistic(cuts_hat[k] - η̂[i]) - _logistic(cuts_hat[k-1] - η̂[i])
            sc += k * Pk
        end
        score[i] = sc
    end
    return score
end

# Initial cutpoint increments from empirical cumulative category proportions.
function _cumulative_cut_init(y, K, n)
    nc = K - 1
    cnt = [count(==(k), y) for k in 1:K]
    cum = clamp.(cumsum(cnt)[1:nc] ./ n, 1e-3, 1 - 1e-3)
    θc0 = log.(cum ./ (1 .- cum))
    δ0 = zeros(nc)
    δ0[1] = θc0[1]
    for k in 2:nc
        δ0[k] = log(max(θc0[k] - θc0[k-1], 1e-2))
    end
    return δ0
end

# drmTMB does not read a character response: it refuses a character response and an
# unordered factor, and asks for an ordered factor or integer category scores. Here a
# string or symbol response is a Julia-side convenience, recoded in sorted label order
# to the integer codes 1..K the
# route fits (gap map v2: `y ~ x1` with labels "o1".."o4" died with
# `Float64(::String)`). Numeric codes pass through; any other element type is refused.
function _cumulative_label_response(f::DrmFormula, data)
    col = _maybe_table_column(data, f.response)
    col isa AbstractVector || return data
    all(x -> ismissing(x) || x isa Real, col) && return data
    all(x -> ismissing(x) || x isa Union{AbstractString,Symbol}, col) || throw(ArgumentError(
        "CumulativeLogit(): the response `$(f.response)` must be integer categories coded " *
        "1, 2, …, K, or string/symbol labels that sort in category order; got element type " *
        "$(nonmissingtype(eltype(col)))."))
    labels = sort!(unique(string(x) for x in col if !ismissing(x)))
    code = Dict(l => k for (k, l) in enumerate(labels))
    @info "CumulativeLogit(): response `$(f.response)` has labels; coded 1..$(length(labels)) in " *
          "sorted label order ($(join(labels, " < "))). Pass integer codes to choose another order."
    coded = [ismissing(x) ? missing : code[string(x)] for x in col]
    any(ismissing, coded) || (coded = Int.(coded))
    return _replace_table_column(data, f.response, coded)
end

# #1303. `K = maximum(y)` would otherwise reserve a cutpoint for a code that
# never occurs and drive that increment to −Inf, collapsing two thresholds.
# drmTMB's `validate_ordinal_codes` refuses the same hole: every category in
# `1:K` must appear at least once, and the empty categories are named. Two
# observed categories remain valid here when both codes occur.
function _cumulative_require_observed_levels(response::Symbol,
                                             yi::AbstractVector{<:Integer}, K::Integer)
    observed = sort!(unique(yi))
    length(observed) == K && first(observed) == 1 && return nothing
    gaps = String[]
    prev = 0
    for v in observed
        if v > prev + 1
            lo = prev + 1
            hi = v - 1
            push!(gaps, lo == hi ? string(lo) : string(lo, ":", hi))
        end
        prev = v
    end
    if prev < K
        lo = prev + 1
        hi = Int(K)
        push!(gaps, lo == hi ? string(lo) : string(lo, ":", hi))
    end
    msg = string(
        "CumulativeLogit() requires every ordered category in 1:", K,
        " to appear at least once in the fitted data. Response `", response,
        "` has missing level(s): ", join(gaps, ", "),
        " (observed levels: ", join(observed, ", "),
        "). Drop unused levels or combine sparse categories before fitting.")
    throw(ArgumentError(msg))
end

# FX3b: `se = false` is recorded on the fit (`DrmFit.uncertainty`), so
# `convergence_status` does not read the skipped (NaN) covariance as a failure.
@drm_entry function drm(f::DrmFormula, fam::CumulativeLogit; se::Bool = true, kwargs...)
    return _withuncertainty(_drm_cumulative_fit(f, fam; se = se, kwargs...), se)
end

# `marginal` on `CumulativeLogit`: `:LA` (the default, any case) keeps every route as it was;
# `:Laplace` is admitted for exactly one ordinary random intercept `(1 | g)` (checked in
# `_drm_cumulative_fit`). Returns `:LA` or `:Laplace`; anything else is refused by name.
function _cumulative_marginal(marginal::Symbol)
    t = Symbol(uppercase(String(marginal)))
    t === :LA && return :LA
    t === :LAPLACE && return :Laplace
    throw(ArgumentError(
        "drm (CumulativeLogit): `marginal = :$marginal` is not available for CumulativeLogit(). " *
        "Use the default `marginal = :LA` (adaptive Gauss-Hermite quadrature on a random " *
        "intercept) or `marginal = :Laplace` (the Laplace approximation drmTMB uses) for a " *
        "single random intercept `(1 | g)`."))
end

function _cumulative_laplace_reject(what)
    throw(ArgumentError(
        "marginal = :Laplace is not available for CumulativeLogit() with $what. This route " *
        "covers exactly one ordinary random intercept `(1 | g)` on the mean, fitted by " *
        "maximum likelihood. Omit `marginal` (the default `:LA`) for other models."))
end

# The `disc` right-hand side of `f` when it has predictors, else `nothing` (#2089). The
# refusals are drmTMB's `ordinal_disc_formula()`: a one-sided fixed-effect formula whose
# intercept, fixed at log(disc) = 0, cannot be removed.
function _cumulative_disc_rhs(f::DrmFormula)
    i = findfirst(p -> first(p) === :disc, f.forms)
    i === nothing && return nothing
    rhs = last(f.forms[i])
    terms = _rhs_terms(rhs)
    any(t -> t isa ConstantTerm && t.n <= 0, terms) && throw(ArgumentError(
        "CumulativeLogit(): the `disc` formula cannot remove the intercept. It is already " *
        "fixed at log(disc) = 0, because the latent scale is not identifiable alongside " *
        "free cutpoints. Write `disc ~ z`; its coefficients are log-discrimination " *
        "contrasts relative to `z = 0` or the first factor level."))
    any(t -> t isa FunctionTerm && (t.f === (|) || _is_structured_or_temporal_marker(t)), terms) &&
        throw(ArgumentError("CumulativeLogit(): the `disc` formula takes fixed effects only; " *
            "random, structured and `meta_V` terms are not supported in it."))
    return all(t -> t isa ConstantTerm, terms) ? nothing : rhs
end

function _drm_cumulative_fit(f::DrmFormula, fam::CumulativeLogit; data, tree = nothing, g_tol::Real = 1e-8,
             se::Bool = true, marginal::Union{Nothing,Symbol} = nothing)
    mkind = marginal === nothing ? :LA : _cumulative_marginal(marginal)
    laplace = mkind === :Laplace
    _require_no_r_minus_one(f)
    disc_rhs = _cumulative_disc_rhs(f)            # #2089
    # `disc ~ 1` is disc = 1, the model without the formula: drop it, so every route,
    # stored quantity and coefficient block is that of the location-only fit.
    disc_rhs === nothing && any(p -> first(p) === :disc, f.forms) &&
        (f = DrmFormula(f.response, filter(p -> first(p) !== :disc, f.forms), f.response2,
                        f.schema_cache, f.sd_targets))
    _drm_entry_guard(f, fam, data; tree = tree)   # #1027 #1022 #1010
    data = _cumulative_label_response(f, data)    # string/symbol labels -> codes 1..K
    # The response-mask wrapper rebuilds full-design outputs and does not yet
    # preserve this route's group-specific scale design. Refuse incomplete data
    # until that mapping is implemented rather than silently fitting a changed
    # SD model.
    if !isempty(_sd_parts(f)) && !all(_formula_response_observed_mask(f, data))
        throw(ArgumentError("CumulativeLogit random-effect SD regression requires observed responses; remove incomplete rows before fitting."))
    end
    missing_fit = _fit_observed_response_rows(f, data) do data_observed
        laplace ? drm(f, fam; data = data_observed, tree = tree, g_tol = g_tol, se = se, marginal = :Laplace) :
                  drm(f, fam; data = data_observed, tree = tree, g_tol = g_tol, se = se)
    end
    missing_fit !== nothing && return missing_fit

    sd_parts = _sd_parts(f)
    isempty(_sdphylo_parts(f)) || throw(ArgumentError(
        "CumulativeLogit() does not yet support predictor-dependent `sd_phylo()` formulas."))
    rhs = Dict(f.forms)
    fixed_mu, re, mv, st = _split_ranef(rhs[:mu])
    indep_route = laplace && length(re) > 1 && _has_indep_slopes(re) && st === nothing && mv === nothing
    fixed_mu, offset_term = _extract_offset(fixed_mu)   # #938: offset(z), coefficient fixed at 1
    disc_rhs === nothing || (isempty(re) && st === nothing && mv === nothing && isempty(sd_parts)) ||
        throw(ArgumentError("CumulativeLogit(): a `disc` formula with predictors is available for " *
            "fixed-effect fits only; it cannot yet be combined with a random, structured, " *
            "`meta_V` or `sd(group)` term. Remove that term or the `disc` formula."))
    if laplace && !indep_route
        isempty(sd_parts) || _cumulative_laplace_reject("an `sd(group) ~ ...` formula")
        mv === nothing || _cumulative_laplace_reject("a `meta_V` marker")
        st === nothing || _cumulative_laplace_reject("a phylogenetic/structured random effect")
        offset_term === nothing || _cumulative_laplace_reject("an `offset(...)`")
        isempty(re) && _cumulative_laplace_reject("no random effect (there is nothing to integrate)")
        length(re) == 1 || _cumulative_laplace_reject("crossed or multiple random effects")
        _re_kind(re[1][1])[1] === :intercept ||
            _cumulative_laplace_reject("a random slope or correlated random-effect block")
        for (pname, r) in f.forms
            (pname === :mu || (pname === :sigma && r == ConstantTerm(1))) ||
                _cumulative_laplace_reject("a formula for `$pname`")
        end
    end
    offset_term === nothing || (isempty(re) && mv === nothing && st === nothing) ||
        _refuse_offset_route(fam, "a random, structured or `meta_V` term on the mean")
    mv === nothing ||
        error("CumulativeLogit() does not support meta_V markers")
    if st !== nothing
        kind, grp = st
        kind === :phylo ||
            error("CumulativeLogit() structured `mu` random effects support only an " *
                  "unlabelled, intercept-only phylo(1 | group) term (matches drmTMB " *
                  "0.7.0's validate_ordinal_phylo_mu_structured_term()); relmat/animal/" *
                  "spatial are not implemented in this slice")
        tree === nothing && error("phylo(1 | $grp) needs `tree = …`")
        isempty(re) ||
            error("CumulativeLogit() phylo(1 | $grp) cannot be combined with an ordinary " *
                  "random effect on `mu` yet")
    end
    if !isempty(sd_parts)
        length(sd_parts) == 1 || throw(ArgumentError(
            "CumulativeLogit() SD regression currently requires one ordinary `sd(group) ~ …` formula."))
        target = only(_sd_target_parts(f))
        descriptor = target.target
        (descriptor.level === :iid && descriptor.dpar === :mu &&
         descriptor.block === nothing) || throw(ArgumentError(
            "CumulativeLogit SD regression targets one ordinary mean intercept or independent numeric slope."))
        sgrp, srhs = descriptor.group, target.rhs
        st === nothing || throw(ArgumentError(
            "CumulativeLogit() SD regression currently supports one ordinary random intercept or independent slope; structured effects are not admitted."))
        length(re) == 1 || throw(ArgumentError(
            "CumulativeLogit() SD regression currently supports one ordinary random-effect coefficient."))
        rk, slope = _re_kind(re[1][1])
        member = rk === :intercept ? :intercept : rk === :slope ? slope : nothing
        rk in (:intercept, :slope) || throw(ArgumentError(
            "CumulativeLogit() SD regression supports `(1 | group)` or one independent numeric `(0 + x | group)` slope; correlated blocks are not admitted."))
        member === nothing && throw(ArgumentError(
            "CumulativeLogit() SD regression requires an ordinary intercept or independent numeric slope."))
        descriptor.member in (nothing, member) || throw(ArgumentError(
            "CumulativeLogit SD target `coef($(descriptor.member))` does not match random-effect coefficient `$member`."))
        re[1][2] === sgrp || throw(ArgumentError(
            "CumulativeLogit() `sd($sgrp)` must target the grouping variable in the `mu` random effect."))
        sd_keys = Set(item.key for item in _sd_target_parts(f))
        any(!(p === :mu || p in sd_keys ||
              (p === :sigma && r == ConstantTerm(1))) for (p, r) in f.forms) &&
            throw(ArgumentError("CumulativeLogit() SD regression supports only `mu` and one ordinary `sd(group)` formula."))
    end
    y, Xμ, nmμ = _design(f.response, fixed_mu, data)
    ic = findfirst(==("(Intercept)"), nmμ)               # drop the location intercept
    if ic !== nothing
        keep = setdiff(1:length(nmμ), ic)
        Xμ = Xμ[:, keep]; nmμ = nmμ[keep]
    end
    (all(yi -> yi >= 1 && isinteger(yi), y) && maximum(y) >= 2) ||
        error("CumulativeLogit() requires ordered integer categories coded 1, 2, …, K (K ≥ 2)")
    K = round(Int, maximum(y))
    yi = round.(Int, y)
    # Before any route allocates `K - 1` cutpoints (#1303). Fixed effects,
    # random intercepts/slopes, phylo and crossed intercepts all pass through here.
    _cumulative_require_observed_levels(f.response, yi, K)
    if st !== nothing                  # phylo(1 | g) random intercept → sparse Laplace (#563 S8 follow-on)
        _, grp = st
        labels = getproperty(data, grp)
        return _withformula(
            _fit_cumulative_phylo_laplace(fam, yi, Xμ, K, labels, tree, nmμ, grp, g_tol; se = se), f)
    end
    if !isempty(re)                    # random intercept/slope on mu → GHQ marginal (#563 S8)
        if length(re) > 1               # crossed/multiple intercepts (#738)
            if _has_indep_slopes(re)    # `(1 | g) + (0 + x | g)`: drmTMB's Laplace objective (zi_re_laplace.jl)
                isempty(sd_parts) || throw(ArgumentError(
                    "CumulativeLogit() independent random intercept and slope terms do not combine with `sd(...)` formulas"))
                for r in re
                    kd, var = _re_kind(r[1])
                    kd === :slope && _require_finite_data_column(data, var)
                end
                return _withformula(_fit_cumulative_indep_laplace(
                    fam, yi, Xμ, K, _indep_slope_comps(re, data, length(yi)), nmμ, g_tol), f)
            end
            all(_re_kind(r[1])[1] === :intercept for r in re) ||
                error("CumulativeLogit() supports multiple random effects only as " *
                      "crossed/nested intercepts, e.g. `(1 | g) + (1 | h)`")
            comps = map(re) do r
                grp = r[2]; gidx, G = _group_index(getproperty(data, grp); col = grp)
                (ones(length(yi)), gidx, G, String(grp))
            end
            return _withformula(_fit_cumulative_crossed_laplace(fam, yi, Xμ, K, comps, nmμ, g_tol; se = se), f)
        end
        length(re) == 1 ||
            error("CumulativeLogit() supports only a single `(1 | g)` random intercept or " *
                  "`(0 + x | g)` random slope on `mu`; crossed/multiple random effects are " *
                  "not implemented in this slice")
        (rk, var) = _re_kind(re[1][1]); grp = re[1][2]
        gidx, G = _group_index(getproperty(data, grp); col = grp)
        if rk === :intercept
            if !isempty(sd_parts)
                target = only(_sd_target_parts(f))
                Zg, nmsd = _sd_group_design(f.response, target.rhs, data, gidx, G, grp;
                                            schema_cache = f.schema_cache, schema_key = target.key)
                size(Zg, 2) <= G && rank(Zg) == size(Zg, 2) || throw(ArgumentError(
                    "CumulativeLogit() `sd($grp)` group-level design is rank deficient; use predictors that vary independently across groups."))
                return _withformula(_fit_cumulative_sd_regression(
                    fam, yi, Xμ, K, ones(length(yi), 1), Zg, gidx, G,
                    nmμ, nmsd, grp, g_tol; se = se), f)
            end
            laplace && return _withformula(_withmarginal(
                _fit_cumulative_ranef(fam, yi, Xμ, K, gidx, G, nmμ, grp, g_tol; nq = 1), :Laplace), f)
            return _withformula(_fit_cumulative_ranef(fam, yi, Xμ, K, gidx, G, nmμ, grp, g_tol), f)
        elseif rk === :slope
            _require_finite_data_column(data, var)
            raw_slope = getproperty(data, var)
            raw_slope isa AbstractVector{<:Real} && length(raw_slope) == length(yi) &&
                all(isfinite, raw_slope) || throw(ArgumentError(
                    "CumulativeLogit random-slope predictor `$var` must contain one finite numeric value per response."))
            xs = Float64.(raw_slope)
            if !isempty(sd_parts)
                target = only(_sd_target_parts(f))
                Zg, nmsd = _sd_group_design(f.response, target.rhs, data, gidx, G, grp;
                                            schema_cache = f.schema_cache, schema_key = target.key)
                size(Zg, 2) <= G && rank(Zg) == size(Zg, 2) || throw(ArgumentError(
                    "CumulativeLogit() `sd($grp)` group-level design is rank deficient; use predictors that vary independently across groups."))
                return _withformula(_fit_cumulative_sd_regression(
                    fam, yi, Xμ, K, reshape(xs, :, 1), Zg, gidx, G,
                    nmμ, nmsd, grp, g_tol; se = se), f)
            end
            return _withformula(
                _fit_cumulative_slope_ranef(fam, yi, Xμ, K, xs, gidx, G, nmμ, grp, g_tol), f)
        else
            error("CumulativeLogit() supports only an ordinary `(1 | g)` random intercept " *
                  "or an independent `(0 + x | g)` random slope on `mu`; correlated random " *
                  "slopes `(1 + x | g)` are not implemented (matches drmTMB 0.7.0: " *
                  "\"Only independent cumulative_logit() mu random intercepts and slopes " *
                  "are implemented in this slice\")")
        end
    end
    Xd, nmd = nothing, String[]
    if disc_rhs !== nothing
        K == 2 && throw(ArgumentError("CumulativeLogit(): a model with two ordered categories " *
            "cannot have predictors in `disc`. With one cutpoint the single logit is " *
            "disc * (theta - mu), so the `disc` and `mu` coefficients are not separately " *
            "identified. Drop the `disc` formula, or use `Binomial()` for a binary response."))
        _, Xd, nmd = _design(f.response, disc_rhs, data)
        keep = findall(!=("(Intercept)"), nmd)           # fixed at log(disc) = 0
        Xd = Xd[:, keep]; nmd = nmd[keep]
    end
    return _withformula(_fit_cumulative(fam, yi, Xμ, K, nmμ, g_tol; Xd = Xd, nmd = nmd,
                                        offset = _offset_for_fit(fam, offset_term, data, size(Xμ, 1))), f)
end

# #1221: separation message for the fixed-effect CumulativeLogit fit, as the Binomial
# route has (`separation.jl`). With cutpoints θ_1 < … < θ_{K-1} and linear predictor
# η, the log-likelihood is non-decreasing along (d, δ) iff δ_{y_i - 1} <= x_i·d <= δ_{y_i}
# for every row, i.e. iff the stacked binary problem (row (i, k): response 1{y_i > k},
# design [x_i, e_k], k = 1..K-1) has a (quasi-)complete separating direction. The
# existing exact screen is reused on that stacked design. Estimates and SEs are
# left as fitted; the fit is flagged `:ordinal_separation` so the converged rule
# reports `:degenerate` (#1221). Quiet inside bootstrap /
# profile refits.
function _cumulative_separation_warn(Xμ, y, K, nmμ; w = nothing)
    if w !== nothing   # positive-weight rows only: zero-weight rows add nothing to the likelihood
        keep = findall(>(0), w)
        Xμ = Xμ[keep, :]; y = y[keep]
    end
    pμ = size(Xμ, 2); n = length(y); nc = K - 1
    (pμ == 0 || n == 0 || nc < 1) && return String[]
    Xs = zeros(n * nc, pμ + nc); s = zeros(n * nc)
    r = 0
    for k in 1:nc, i in 1:n
        r += 1
        Xs[r, 1:pμ] .= view(Xμ, i, :)
        Xs[r, pμ + k] = 1.0
        s[r] = y[i] > k ? 1.0 : 0.0
    end
    det = try
        _detect_separation(Xs, s, ones(length(s)))
    catch err
        _boundary_diagnostic_failed("CumulativeLogit separation", err)
        return String[]
    end
    flagged = [string(nmμ[j]) for j in det.flagged if j <= pμ]
    (det.separated && !isempty(flagged)) || return String[]
    get(task_local_storage(), :drm_quiet_boundary, false) === true && return flagged
    partial = det.conclusive ? "" :
        "\nThe separation check ran out of its iteration budget, so this list may be incomplete."
    @warn """
          CumulativeLogit fixed-effect fit shows (quasi-)complete separation. The
          maximum-likelihood estimate does not exist (or is not finite): the affected
          coefficients can grow without bound at little or no cost in likelihood, and
          their reported estimates are an arbitrary stopping point of the optimiser.
          Any standard errors printed for this fit (large but finite, or 0) are not
          meaningful. A separated fit is classified `:degenerate` unless the
          optimiser did not finish or the gradient check fails first.
          Consider removing or collapsing the offending predictor, or a penalised fit.$partial
          """ separation = :complete_or_quasi flagged_coefficients = flagged
    return flagged
end

# L-BFGS for the cumulative-logit random-effect routes (`_fit_cumulative_sd_regression`,
# `_fit_cumulative_ranef`, `_fit_cumulative_slope_ranef`). The first attempt is the plain default
# call, so a fit that meets the gradient tolerance is bit-for-bit unchanged. When L-BFGS stops on its
# objective-change test with the gradient still above `g_tol`, the fit is polished from that point
# with the same call, and the polish is kept only if it ran and did not end higher (the pattern of
# `_optimize_corr_ranef`). Measured case: the `re_ord_int_s2` parity-scorecard fixture (n = 240,
# 12 unbalanced groups) stopped at |g|_inf = 4.3e-8 against g_tol = 1e-8, at drmTMB's optimum to
# 1e-9, and so reported `converged = false`; three polish iterations reach |g| = 3.5e-9.
# The fitters then set `converged` from the unit-free check (#1050). Returns the kept result
# and the total iteration count: both passes when the polish ran to its end, also when the polish
# ended higher and the first result is the one kept.
function _optimize_cumulative_re(nll, θ0, g_tol)
    res = Optim.optimize(nll, θ0, Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
    drm_optim_converged(res) && return res, Optim.iterations(res)
    r2 = try
        Optim.optimize(nll, Optim.minimizer(res), Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
    catch e
        e isa AssertionError ? nothing : rethrow()
    end
    r2 === nothing && return res, Optim.iterations(res)
    # The polish ran, so its iterations are counted whether or not its result is kept.
    iters = Optim.iterations(res) + Optim.iterations(r2)
    return (Optim.minimum(r2) <= Optim.minimum(res) ? r2 : res), iters
end

# Cumulative-logit ordinal GLMM with a group-specific SD for one ordinary
# location random coefficient. `Zre` is the observation-level loading (ones for
# an intercept or the numeric covariate for an independent slope); the scale
# design is constant within group. Each group's scalar effect is integrated by
# the same 41-node adaptive Gauss-Hermite approximation as the constant-SD fit.
function _fit_cumulative_sd_regression(fam::CumulativeLogit, y::Vector{Int}, Xμ, K,
                                       Zre, Zg, gidx, G, nmμ, nmsd, grp, g_tol;
                                       nq::Int = _CUMLOGIT_AGHQ_K, se::Bool = true)
    n = length(y); pμ = size(Xμ, 2); nc = K - 1; psd = size(Zg, 2)
    members = [Int[] for _ in 1:G]
    for i in 1:n
        push!(members[gidx[i]], i)
    end
    rule = _AGHQRule(1, nq); bcache = zeros(1, G)
    function nll(θ)
        β = @view θ[1:pμ]
        δ = @view θ[(pμ+1):(pμ+nc)]
        α = @view θ[(pμ+nc+1):(pμ+nc+psd)]
        cuts = _cumulative_cuts(δ)
        η0 = pμ == 0 ? zeros(eltype(θ), n) : Xμ * β
        sd_group = exp.(Zg * α)
        ll = (i, η) -> _cumulative_loglik(y[i], η, cuts, K, nc)
        total = zero(eltype(θ))
        for gi in 1:G
            Lg = reshape([sd_group[gi]], 1, 1)
            value, bhat = _aghq_group_logint(ll, members[gi], η0, Zre, Lg,
                                              rule, @view(bcache[:, gi]))
            bcache[1, gi] = isfinite(bhat[1]) ? bhat[1] : 0.0
            total += value
        end
        return -total
    end
    θ0 = zeros(pμ + nc + psd)
    θ0[(pμ+1):(pμ+nc)] = _cumulative_cut_init(y, K, n)
    θ0[(pμ+nc+1):end] .= Zg \ fill(log(0.5), G)
    res, iters = _optimize_cumulative_re(nll, θ0, g_tol)
    θ̂ = Optim.minimizer(res)
    capped = _optim_capped(res)
    # The Hessian feeds the covariance and the converged flag: skip it when the fit is capped and SEs are off.
    H = (capped && !se) ? nothing : ForwardDiff.hessian(nll, θ̂)
    V = se ? _vcov_from_hessian(H) :
             fill(NaN, length(θ̂), length(θ̂))
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = !capped &&
        _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    sd_range = (pμ + nc + 1):(pμ + nc + psd)
    blocks = [:mu => 1:pμ, :cutpoints => (pμ+1):(pμ+nc), :sd => sd_range]
    names = [:mu => nmμ, :cutpoints => ["theta$k" for k in 1:nc], :sd => nmsd]
    β̂ = θ̂[1:pμ]; cuts_hat = _cumulative_cuts(θ̂[pμ+1:pμ+nc])
    η̂ = pμ == 0 ? zeros(n) : Xμ * β̂
    score = _cumulative_score(η̂, cuts_hat, K)
    sd_group = exp.(Zg * θ̂[sd_range])
    means = Dict(:mu => score); obs = Dict(:mu => Float64.(y))
    scales = Dict(:ordinal_eta => η̂, :ordinal_cuts => Float64.(cuts_hat),
                  :sd_group => sd_group, :sd => sd_group[gidx],
                  :sd_group_index => Float64.(gidx), :aghq_nodes => [Float64(nq)])
    _record_cond_fit_aghq!(scales, nll, θ̂, bcache, gidx, Zre)   # fitted-row modes for `fitted(fit)` (#1804)
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n,
                        opt_converged, means, obs, scales), nll),
        iters)
end

# A marginal bootstrap draw must apply its freshly sampled random effect before
# converting the new linear predictor into ordered categories. The generic
# simulator's fitted `ordinal_eta` is correct for ordinary simulation but must
# not override the explicit `mu` supplied by the marginal simulator.
function _simulate_once(fit::DrmFit{CumulativeLogit}, rng; mu = nothing, sigma = nothing)
    eta = mu === nothing ? _scale_vector(fit, :ordinal_eta) : Float64.(mu)
    cuts = _scale_vector(fit, :ordinal_cuts)
    length(eta) == length(fit.means[:mu]) || throw(ArgumentError(
        "CumulativeLogit simulation predictor length does not match the fitted design"))
    disc = get(fit.scales, :disc, nothing)
    disc === nothing || return Float64[_rand_cumulative_logit(rng, disc[i] * eta[i], disc[i] .* cuts)
                                       for i in eachindex(eta)]
    return Float64[_rand_cumulative_logit(rng, eta[i], cuts) for i in eachindex(eta)]
end

function _fit_cumulative(fam::CumulativeLogit, y::Vector{Int}, Xμ, K, nmμ, g_tol; offset = nothing,
                         Xd = nothing, nmd = String[])
    n = length(y); pμ = size(Xμ, 2); nc = K - 1
    pd = Xd === nothing ? 0 : size(Xd, 2)   # discrimination slopes γ, log(disc) = Xd·γ (#2089)
    w = _ctl_weights(n)                  # prior weights: row log-lik multipliers (#931)
    function nll(θ)
        β = θ[1:pμ]; δ = θ[pμ+1:pμ+nc]
        cuts = _cumulative_cuts(δ)
        η = _add_offset(pμ == 0 ? zeros(eltype(θ), n) : Xμ * β, offset)   # #938
        s = zero(eltype(θ))
        if pd > 0
            a = exp.(Xd * θ[pμ+nc+1:pμ+nc+pd])
            @inbounds for i in 1:n
                s -= w[i] * _cumulative_loglik(y[i], η[i], cuts, K, nc, a[i])
            end
            return s
        end
        @inbounds for i in 1:n
            s -= w[i] * (_cumulative_loglik(y[i], η[i], cuts, K, nc))
        end
        return s
    end
    θ0 = zeros(pμ + nc + pd)             # disc starts at 1, as in drmTMB
    θ0[(pμ+1):(pμ+nc)] = _cumulative_cut_init(y, K, n)
    # #1221: a line search that throws on separated data is rerun with BackTracking.
    res = _ctl_optimize((x0, opts, method) -> _optimize_or_backtrack(nll, x0, opts, method),
                       θ0; g_tol = g_tol, objective = nll)   # control: maxit / start / multi_start (#948 #994)
    θ̂ = Optim.minimizer(res); capped = _optim_capped(res)
    # The Hessian feeds the covariance and the converged flag: skip it when the fit is capped and SEs are off.
    H = (capped && !_ctl_merge_se(true)) ? nothing : ForwardDiff.hessian(nll, θ̂)
    # #1221: a non-finite Hessian (complete separation) gives a NaN covariance with a warning, not an error.
    V = _ctl_se(() -> _vcov_or_nan(H), θ̂)
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = !capped &&
        _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    separated = !isempty(_cumulative_separation_warn(Xμ, y, K, nmμ; w))   # #1221
    blocks = [:mu => 1:pμ, :cutpoints => (pμ+1):(pμ+nc)]
    names = [:mu => nmμ, :cutpoints => ["theta$k" for k in 1:nc]]
    if pd > 0
        push!(blocks, :disc => (pμ+nc+1):(pμ+nc+pd)); push!(names, :disc => nmd)
    end
    # fitted = expected category score Σ_k k·P(y=k)
    β̂ = θ̂[1:pμ]; δ̂ = θ̂[pμ+1:pμ+nc]
    # `cuts_hat`, NOT `cuts` (#549 class): the nll closure above also assigns
    # `cuts`, and sharing the name here would make it one boxed variable shared
    # with a closure that threaded profile CIs call concurrently.
    cuts_hat = _cumulative_cuts(δ̂)
    η̂ = _add_offset(pμ == 0 ? zeros(n) : Xμ * β̂, offset)   # #938
    disc_hat = pd > 0 ? exp.(Xd * θ̂[pμ+nc+1:end]) : nothing
    score = _cumulative_score(η̂, cuts_hat, K, disc_hat)
    means = Dict(:mu => score); obs = Dict(:mu => Float64.(y))
    scales = Dict(:ordinal_eta => η̂, :ordinal_cuts => Float64.(cuts_hat))
    disc_hat === nothing || (scales[:disc] = disc_hat)
    fit = _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, opt_converged, means, obs, scales), nll),
        Optim.iterations(res))
    return separated ? _withgeometry(fit, :ordinal_separation) : fit   # converged rule: separation is :degenerate
end

# Default AGHQ nodes for the CumulativeLogit `(1 | g)` / `(0 + x | g)` routes. The
# ordinal group posterior is far from Gaussian when σ_b is large (a group with all
# observations in an end category has a flat, logistic-tailed posterior), so these
# routes need more nodes than the `_RANEF1D_AGHQ_K = 5` used by the other families.
# Swept against an exact per-group QuadGK integral on the seed-24 fuzzer dataset
# (test/test_cumlogit_aghq.jl; n = 48, G = 6, σ_b up to 13.8), worst |error| over
# three θ: K=5 1.4e-2, K=9 4.7e-4, K=15 2.0e-5, K=21 2.6e-6, K=31 4.7e-7,
# K=41 2.9e-9 nat. K = 41 is the first with a >100× margin on a 1e-6 check; the
# per-group cost stays close to the old 32-node prior-scale grid it replaces.
const _CUMLOGIT_AGHQ_K = 41

# Cumulative-logit ordinal GLMM with a random intercept (1|g) on the latent
# linear predictor η. b_g ~ N(0,σ_b²) integrated out per group by ADAPTIVE
# Gauss–Hermite quadrature (`_aghq_marginal_loglik`, src/adaptive_ghq.jl: nodes
# b̂_g + √2 C z at each group's conditional mode), `nq` nodes (`nq = 1` is
# Laplace). The old fixed 32-node prior-scale grid (b = √2 σ_b z) was badly
# under-resolved for large σ_b: on the seed-24 fuzzer dataset it sat 1.36 nat
# below the true marginal at its own optimum. Cutpoints stay ordinary fixed
# effects (shared across groups). #563 S8.
function _fit_cumulative_ranef(fam::CumulativeLogit, y::Vector{Int}, Xμ, K, gidx, G, nmμ, grp, g_tol;
                               nq::Int = _CUMLOGIT_AGHQ_K)
    n = length(y); pμ = size(Xμ, 2); nc = K - 1
    members = [Int[] for _ in 1:G]
    for i in 1:n
        push!(members[gidx[i]], i)
    end
    rule = _AGHQRule(1, nq); Zre = ones(n, 1); bcache = zeros(1, G)
    function nll(θ)
        β = θ[1:pμ]; δ = θ[pμ+1:pμ+nc]; σb = exp(θ[pμ+nc+1])
        cuts = _cumulative_cuts(δ)
        η0 = pμ == 0 ? zeros(eltype(θ), n) : Xμ * β
        ll = (i, η) -> _cumulative_loglik(y[i], η, cuts, K, nc)
        return -_aghq_marginal_loglik(ll, members, η0, Zre, reshape([σb], 1, 1), rule, bcache)
    end
    θ0 = zeros(pμ + nc + 1)
    θ0[(pμ+1):(pμ+nc)] = _cumulative_cut_init(y, K, n)
    θ0[pμ+nc+1] = log(0.5)             # σ_b
    res, iters = _optimize_cumulative_re(nll, θ0, g_tol)
    θ̂ = Optim.minimizer(res); H = ForwardDiff.hessian(nll, θ̂); V = _vcov_from_hessian(H)
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = !_optim_capped(res) &&
        _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    blocks = [:mu => 1:pμ, :cutpoints => (pμ+1):(pμ+nc), :resd => (pμ+nc+1):(pμ+nc+1)]
    names = [:mu => nmμ, :cutpoints => ["theta$k" for k in 1:nc], :resd => [String(grp)]]
    β̂ = θ̂[1:pμ]; cuts_hat = _cumulative_cuts(θ̂[pμ+1:pμ+nc])
    η̂ = pμ == 0 ? zeros(n) : Xμ * β̂     # population (b=0) linear predictor
    score = _cumulative_score(η̂, cuts_hat, K)
    means = Dict(:mu => score); obs = Dict(:mu => Float64.(y))
    scales = Dict(:ordinal_eta => η̂, :ordinal_cuts => Float64.(cuts_hat))
    _record_cond_fit_aghq!(scales, nll, θ̂, bcache, gidx, Zre)   # fitted-row modes for `fitted(fit)`
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, opt_converged, means, obs, scales), nll),
        iters)
end

# Cumulative-logit ordinal GLMM with an INDEPENDENT random slope (0+x|g) on
# the latent linear predictor η. b_g ~ N(0,σ_b²) integrated out per group by
# ADAPTIVE Gauss–Hermite quadrature (as `_fit_cumulative_ranef` above); the group
# term enters as b_g·x_i rather than b_g (random-effect design column `xs`). #563 S8.
function _fit_cumulative_slope_ranef(fam::CumulativeLogit, y::Vector{Int}, Xμ, K, xs, gidx, G, nmμ, grp, g_tol;
                                     nq::Int = _CUMLOGIT_AGHQ_K)
    n = length(y); pμ = size(Xμ, 2); nc = K - 1
    members = [Int[] for _ in 1:G]
    for i in 1:n
        push!(members[gidx[i]], i)
    end
    rule = _AGHQRule(1, nq); Zre = reshape(Float64.(xs), n, 1); bcache = zeros(1, G)
    function nll(θ)
        β = θ[1:pμ]; δ = θ[pμ+1:pμ+nc]; σb = exp(θ[pμ+nc+1])
        cuts = _cumulative_cuts(δ)
        η0 = pμ == 0 ? zeros(eltype(θ), n) : Xμ * β
        ll = (i, η) -> _cumulative_loglik(y[i], η, cuts, K, nc)
        return -_aghq_marginal_loglik(ll, members, η0, Zre, reshape([σb], 1, 1), rule, bcache)
    end
    θ0 = zeros(pμ + nc + 1)
    θ0[(pμ+1):(pμ+nc)] = _cumulative_cut_init(y, K, n)
    θ0[pμ+nc+1] = log(0.5)             # σ_b
    res, iters = _optimize_cumulative_re(nll, θ0, g_tol)
    θ̂ = Optim.minimizer(res); H = ForwardDiff.hessian(nll, θ̂); V = _vcov_from_hessian(H)
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = !_optim_capped(res) &&
        _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    blocks = [:mu => 1:pμ, :cutpoints => (pμ+1):(pμ+nc), :resd => (pμ+nc+1):(pμ+nc+1)]
    names = [:mu => nmμ, :cutpoints => ["theta$k" for k in 1:nc], :resd => [String(grp)]]
    β̂ = θ̂[1:pμ]; cuts_hat = _cumulative_cuts(θ̂[pμ+1:pμ+nc])
    η̂ = pμ == 0 ? zeros(n) : Xμ * β̂     # population (b=0) linear predictor
    score = _cumulative_score(η̂, cuts_hat, K)
    means = Dict(:mu => score); obs = Dict(:mu => Float64.(y))
    scales = Dict(:ordinal_eta => η̂, :ordinal_cuts => Float64.(cuts_hat))
    _record_cond_fit_aghq!(scales, nll, θ̂, bcache, gidx, Zre)   # fitted-row modes for `fitted(fit)`
    return _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, opt_converged, means, obs, scales), nll),
        iters)
end

# ---- phylogenetic random intercept on the mean, `phylo(1 | g)` (#563 S8 follow-on) ----
#
# drmTMB 0.7.0 admits an unlabelled, intercept-only `phylo(1 | species)` term on
# `cumulative_logit()`'s `mu` (`validate_ordinal_phylo_mu_structured_term()`,
# R/drmTMB.R:10500). This route reuses the sparse augmented-state Laplace GLMM
# spine already proven for Poisson/Gamma/Binomial/Beta `phylo(1 | g)`
# (src/sparse_laplace_glmm.jl): the random-effect mode is found by the SAME
# generic `_phylo_mean_mode` Newton solver (dispatched on `Val(:cumlogit)` via
# `_laplace_value`/`_laplace_d12` below), and the exact O(p) implicit-log-det
# outer gradient generalises `_phylo_mean_laplace_hetero_fg`'s scalar/Xσ-chained
# nuisance-parameter pattern (#164) from a scalar dispersion to the ordinal
# cutpoints — the one genuinely new piece this family needs. Cutpoints are NOT
# a per-observation linear predictor (unlike `Xσ·βσ`): each observation's
# likelihood touches at most two of the `nc = K-1` cutpoints directly
# (`cuts[y-1]`, `cuts[y]`), so their partials are accumulated straight into a
# length-`nc` vector per group rather than chained through a design matrix,
# and the resulting ∂/∂cuts gradient is mapped to ∂/∂δ (the ordered increment
# parameterisation) by the reparameterisation's own Jacobian at the end.

# Sigmoid and its first three derivatives (shared by all three cumulative-logit
# categories below via the "phantom boundary" trick: k=1 has no lower
# cutpoint, k=K has no upper one — represented by g=0/g=1 with all derivatives
# 0, so ONE formula covers k=1, interior k, and k=K; verified the interior
# formula's boundary limit reduces exactly to the direct k=1/k=K derivatives).
#
# The complement 1 - σ(x) is formed as σ(-x), not by subtraction: for x ≳ 37,
# σ(x) rounds to exactly 1.0 so `g * (1 - g)` was 0 and every derivative below
# collapsed to 0 in the upper logistic tail, where the true value is ≈ e^{-x}
# (D08-F2: the top-category score was 0 instead of ≈ -1 at b = 40). With
# gm = σ(-x), gp = g·gm stays accurate in both tails, and 1 - 2g = gm - g.
@inline function _sig_derivs(x)
    g = _logistic(x)
    gm = _logistic(-x)
    gp = g * gm
    gpp = gp * (gm - g)
    gppp = gpp * (gm - g) - 2 * gp^2
    return g, gp, gpp, gppp
end

# Per-observation cumulative-logit NEGATIVE-loglik kernel for category k=y[i]:
# value + derivatives in η (order 1-3, for mode-finding and the IFT log-det
# sensitivity) AND in the (at most two) active cutpoints cuts[k-1]/cuts[k]
# (direct partial `nval`, the η-cross partial `nr` needed for the IFT implicit
# correction, and the log-det-sensitivity partial `nw`). `has_lo`/`has_hi`
# flag which of the two are active (k=1: hi only; k=K: lo only; interior:
# both). Derived by hand from D = σ(cuts[k]-η) - σ(cuts[k-1]-η),
# value = log D (cross-checked against the direct k=1/k=K single-cutpoint
# forms in the phantom limit, and against finite differences by
# test/test_cumlogit_phylo.jl's gradient-sanity test).
function _cumulative_phylo_kernel(k::Int, η, cuts, K::Int, nc::Int)
    has_lo = k >= 2
    has_hi = k <= nc
    a = has_hi ? cuts[k] - η : zero(η)
    b = has_lo ? cuts[k-1] - η : zero(η)
    ga, gpa, gppa, gpppa = has_hi ? _sig_derivs(a) : (one(η), zero(η), zero(η), zero(η))
    gb, gpb, gppb, gpppb = has_lo ? _sig_derivs(b) : (zero(η), zero(η), zero(η), zero(η))
    # D = P(y=k). The general `ga - gb` cancels for the TOP category (has_hi is
    # false, so ga is the phantom 1 and D = 1 - σ(b)): use the logistic identity
    # σ(-b) = 1 - σ(b) instead, computed exactly rather than by subtraction from
    # 1 (Opus review D-2 — matches the fixed-effect route's `_cumulative_loglik`
    # and drmTMB's `drm_log1m_inv_logit`, both exact to |η-c| ≈ 700 instead of
    # cancelling from |η-c| ≈ 20). The k=1 branch (`!has_lo`) already avoids
    # cancellation since D = ga there; interior categories keep the plain
    # subtraction (not the reported issue).
    D = has_hi ? (has_lo ? ga - gb : ga) : _logistic(-b)
    v = -log(D)                                     # NLL contribution

    N1 = gpb - gpa                                   # D'  (w.r.t. η)
    d1 = -N1 / D
    N1p = gppa - gppb                                # N1' (w.r.t. η)
    N2 = N1p * D - N1^2                               # D²·(∂²logD/∂η²)
    d2 = -N2 / D^2
    N1pp = gpppb - gpppa                              # N1''(w.r.t. η)
    N2p = N1pp * D - N1 * N1p
    d3 = -(N2p * D - 2 * N2 * N1) / D^3

    nval_hi = has_hi ? -gpa / D : zero(η)
    nval_lo = has_lo ? gpb / D : zero(η)
    nr_hi = has_hi ? (gppa * D + gpa * N1) / D^2 : zero(η)
    nr_lo = has_lo ? -(gppb * D + gpb * N1) / D^2 : zero(η)
    dN2_hi = gpppa * D + N1p * gpa + 2 * N1 * gppa
    dN2_lo = -gpppb * D - N1p * gpb - 2 * N1 * gppb
    nw_hi = has_hi ? -(dN2_hi * D - 2 * N2 * gpa) / D^3 : zero(η)
    nw_lo = has_lo ? -(dN2_lo * D + 2 * N2 * gpb) / D^3 : zero(η)

    return v, d1, d2, d3, has_lo, has_hi, nval_lo, nval_hi, nr_lo, nr_hi, nw_lo, nw_hi
end

# `Val(:cumlogit)` dispatch for the generic `_phylo_mean_mode` Newton solver
# (src/sparse_laplace_glmm.jl): `aux = (y, cuts, K, nc)`, rebuilt from the
# current outer θ's cutpoint increments at the top of
# `_cumulative_phylo_laplace_fg` below (cutpoints are fixed constants during
# the inner Newton solve, exactly like a nuisance-family's `aux_from(θσ)`).
_laplace_value(::Val{:cumlogit}, aux, i, η) =
    _cumulative_phylo_kernel(aux.y[i], η, aux.cuts, aux.K, aux.nc)[1]

function _laplace_d12(::Val{:cumlogit}, aux, i, η)
    _, d1, d2, = _cumulative_phylo_kernel(aux.y[i], η, aux.cuts, aux.K, aux.nc)
    return d1, d2
end

function _cumulative_phylo_laplace_fg(y::Vector{Int}, K::Int, nc::Int, n::Int, Xμ,
                                      leaf_node, Q, logdetQ, θ; grad::Bool = false,
                                      b0 = nothing, newton_tol::Real = 1e-10,
                                      newton_maxiter::Int = 60)
    pμ = length(θ) - nc - 1
    βμ = θ[1:pμ]
    δ = θ[pμ+1:pμ+nc]
    logσ = clamp(θ[pμ+nc+1], -8.0, 3.0)
    cuts = _cumulative_cuts(δ)
    aux = (y = y, cuts = cuts, K = K, nc = nc)
    η0 = pμ == 0 ? zeros(eltype(θ), n) : Xμ * βμ
    b, ch, _, ok = _phylo_mean_mode(Val(:cumlogit), aux, η0, leaf_node, Q, logσ; b0 = b0,
                                    tol = newton_tol, maxiter = newton_maxiter)
    if !ok
        return grad ? (1e18, zeros(length(θ)), b, false) : (1e18, b, false)
    end

    q = size(Q, 1)
    invσ2 = exp(-2 * logσ)
    data = zero(eltype(θ))
    prior = 0.5 * invσ2 * dot(b, Q * b)
    gradβ_raw = zeros(eltype(θ), pμ)
    gcuts_raw = zeros(eltype(θ), nc)
    wstore = Vector{eltype(θ)}(undef, n)
    tstore = Vector{eltype(θ)}(undef, n)
    hlostore = Vector{Bool}(undef, n)
    hhistore = Vector{Bool}(undef, n)
    nrlostore = Vector{eltype(θ)}(undef, n)
    nrhistore = Vector{eltype(θ)}(undef, n)
    nwlostore = Vector{eltype(θ)}(undef, n)
    nwhistore = Vector{eltype(θ)}(undef, n)
    @inbounds for i in 1:n
        η = η0[i] + b[leaf_node[i]]
        v, d1, d2, d3, has_lo, has_hi, nval_lo, nval_hi, nr_lo, nr_hi, nw_lo, nw_hi =
            _cumulative_phylo_kernel(y[i], η, cuts, K, nc)
        data += v
        wstore[i] = d2
        tstore[i] = d3
        hlostore[i] = has_lo
        hhistore[i] = has_hi
        nrlostore[i] = nr_lo
        nrhistore[i] = nr_hi
        nwlostore[i] = nw_lo
        nwhistore[i] = nw_hi
        for k in 1:pμ
            gradβ_raw[k] += Xμ[i, k] * d1
        end
        yi = y[i]
        has_hi && (gcuts_raw[yi] += nval_hi)
        has_lo && (gcuts_raw[yi-1] += nval_lo)
    end
    val = data + prior + q * logσ - 0.5 * logdetQ + 0.5 * logdet(ch)
    grad || return val, b, true

    S = takahashi_selinv(ch)
    hd = diag(S)
    traceSQ = _sparse_trace_product(S, Q)
    tlogdet = zeros(eltype(θ), q)
    crossβ = zeros(eltype(θ), q, pμ)
    crossδcuts = zeros(eltype(θ), q, nc)
    gβ = gradβ_raw
    gcuts = gcuts_raw
    @inbounds for i in 1:n
        li = leaf_node[i]
        lever = hd[li]
        tlever = tstore[i] * lever
        tlogdet[li] += tlever
        adj = 0.5 * tlever
        for k in 1:pμ
            xik = Xμ[i, k]
            gβ[k] += xik * adj
            crossβ[li, k] += wstore[i] * xik
        end
        yi = y[i]
        if hhistore[i]
            gcuts[yi] += 0.5 * nwhistore[i] * lever
            crossδcuts[li, yi] += nrhistore[i]
        end
        if hlostore[i]
            gcuts[yi-1] += 0.5 * nwlostore[i] * lever
            crossδcuts[li, yi-1] += nrlostore[i]
        end
    end
    implicit = ch \ tlogdet
    @inbounds for k in 1:pμ
        gβ[k] -= 0.5 * dot(@view(crossβ[:, k]), implicit)
    end
    @inbounds for m in 1:nc
        gcuts[m] -= 0.5 * dot(@view(crossδcuts[:, m]), implicit)
    end

    # Map ∂(val)/∂cuts → ∂(val)/∂δ via the increment reparameterisation's own
    # Jacobian (cuts[1]=δ[1]; cuts[j]=cuts[j-1]+exp(δ[j]) for j≥2):
    # ∂cuts[j]/∂δ[1]=1 for every j (δ[1] shifts every cutpoint equally);
    # ∂cuts[j]/∂δ[m]=exp(δ[m]) for j≥m≥2, else 0. So g_δ[m] is the TAIL SUM
    # Σ_{j=m}^{nc} g_cuts[j], scaled by exp(δ[m]) for m≥2 (unscaled at m=1).
    gδ = zeros(eltype(θ), nc)
    tail = zero(eltype(θ))
    for m in nc:-1:1
        tail += gcuts[m]
        gδ[m] = m == 1 ? tail : tail * exp(δ[m])
    end

    Qb = Q * b
    Pu = invσ2 .* Qb
    gσ = q - invσ2 * (dot(b, Qb) + traceSQ) + dot(implicit, Pu)
    # Past the clamp the objective does not depend on the log SD, so its slope is 0 (#1804).
    -8.0 <= θ[pμ+nc+1] <= 3.0 || (gσ = zero(gσ))
    return val, vcat(gβ, gδ, [gσ]), b, true
end

"""
    _fit_cumulative_phylo_laplace(fam, y, Xμ, K, labels, tree, nmμ, grp, g_tol; se)

Sparse-Laplace `CumulativeLogit()` fit with a phylogenetic random intercept
`phylo(1 | grp)` on the mean linear predictor `η` (#563 S8 follow-on). Cutpoints
stay ordinary fixed effects (shared across the tree, exactly as in
`_fit_cumulative_ranef`'s GHQ route); only the `mu` intercept varies by
tip. See the file-level comment above for the exact-gradient design.
"""
function _fit_cumulative_phylo_laplace(fam::CumulativeLogit, y::Vector{Int}, Xμ, K, labels,
                                       tree, nmμ, grp, g_tol; se::Bool = false,
                                       polish_iterations::Int = 0)
    n = length(y); pμ = size(Xμ, 2); nc = K - 1
    Q, leaf_node, _ = _poisson_phylo_setup(tree, labels)
    q = size(Q, 1)
    qchol = cholesky(Symmetric(Q); check = false)
    issuccess(qchol) ||
        error("phylo(1 | $grp) tree precision is not positive definite after root conditioning")
    logdetQ = logdet(qchol)
    last_b = zeros(q)

    function eval_laplace(θ; grad::Bool = false)
        if grad
            val, g, b, ok = _cumulative_phylo_laplace_fg(
                y, K, nc, n, Xμ, leaf_node, Q, logdetQ, θ; grad = true, b0 = last_b
            )
            if !ok
                val, g, b, ok = _cumulative_phylo_laplace_fg(
                    y, K, nc, n, Xμ, leaf_node, Q, logdetQ, θ; grad = true, b0 = zeros(q)
                )
            end
            ok || return 1e18, zeros(length(θ))
            last_b .= b
            return val, g
        else
            val, b, ok = _cumulative_phylo_laplace_fg(
                y, K, nc, n, Xμ, leaf_node, Q, logdetQ, θ; grad = false, b0 = last_b
            )
            if !ok
                val, b, ok = _cumulative_phylo_laplace_fg(
                    y, K, nc, n, Xμ, leaf_node, Q, logdetQ, θ; grad = false, b0 = zeros(q)
                )
            end
            ok || return 1e18
            last_b .= b
            return val
        end
    end

    nll(θ) = eval_laplace(θ; grad = false)
    function grad!(Gout, θ)
        _, g = eval_laplace(θ; grad = true)
        Gout .= g
        return Gout
    end

    θ0 = zeros(pμ + nc + 1)
    θ0[(pμ+1):(pμ+nc)] = _cumulative_cut_init(y, K, n)
    θ0[pμ+nc+1] = log(0.4)             # σ_b
    od = Optim.OnceDifferentiable(nll, grad!, θ0)
    method = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking())
    res_fast = Optim.optimize(od, θ0, method, Optim.Options(g_tol = g_tol, iterations = 250))
    res = if polish_iterations > 0
        try
            θp = Optim.minimizer(res_fast)
            odp = Optim.OnceDifferentiable(nll, grad!, θp)
            Optim.optimize(odp, θp, Optim.LBFGS(),
                           Optim.Options(g_tol = g_tol, iterations = polish_iterations))
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the fit (#1705)
            res_fast
        end
    else
        res_fast
    end
    θ̂ = Optim.minimizer(res)
    nllhat = nll(θ̂)
    θ̂, nllhat = _laplace_boundary_polish(nll, grad!, θ̂, nllhat)   # issue #422
    gfinal = zeros(length(θ̂))
    grad!(gfinal, θ̂)
    converged = _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol)
    V = if se
        Hθ = if _se_hessian_path(θ̂; sd = (pμ + nc + 1):(pμ + nc + 1), sd_lo = _SE_LOGSD_LO) === :value
            _warn_value_hessian("sparse-Laplace CumulativeLogit (phylo-mean)")
            _finite_hessian(nll, θ̂; h = _fd_hessian_step(n))
        else
            _finite_hessian_from_gradient(
                _se_grad((θ, tol) -> _cumulative_phylo_laplace_fg(
                    y, K, nc, n, Xμ, leaf_node, Q, logdetQ, θ; grad = true, b0 = zeros(q),
                    newton_tol = tol, newton_maxiter = _SE_MODE_MAXITER)),
                θ̂; context = "sparse-Laplace CumulativeLogit (phylo-mean)")
        end
        _vcov_from_fd_hessian(Hθ; context = "sparse-Laplace CumulativeLogit (phylo-mean)")
    else
        fill(NaN, length(θ̂), length(θ̂))
    end
    blocks = [:mu => 1:pμ, :cutpoints => (pμ+1):(pμ+nc), :resd => (pμ+nc+1):(pμ+nc+1)]
    names = [:mu => nmμ, :cutpoints => ["theta$k" for k in 1:nc], :resd => [String(grp)]]
    β̂ = θ̂[1:pμ]; cuts_hat = _cumulative_cuts(θ̂[pμ+1:pμ+nc])
    η̂ = pμ == 0 ? zeros(n) : Xμ * β̂     # population (b=0) linear predictor
    score = _cumulative_score(η̂, cuts_hat, K)
    means = Dict(:mu => score); obs = Dict(:mu => Float64.(y))
    scales = Dict(:ordinal_eta => η̂, :ordinal_cuts => Float64.(cuts_hat))
    mode_at = (θ, b0) -> _cumulative_phylo_laplace_fg(y, K, nc, n, Xμ, leaf_node, Q, logdetQ, θ;
                                                      grad = false, b0 = b0)
    _record_laplace_modes!(scales, mode_at, θ̂, last_b, leaf_node)   # for `fitted(fit)` (#1804)
    fit = DrmFit(fam, blocks, names, θ̂, Matrix(V), -nllhat, n, converged, means, obs, scales)
    _warn_laplace_clamp(fit)   # #959 / D3: record a log-SD wall this sparse-Laplace route ends on
    return _withnll(fit, nll, grad!)
end

# ---------------------------------------------------------------------------
# Crossed/multiple random intercepts (1|g)+(1|h) on the latent linear
# predictor η (#738), reusing the PLAIN (no-nuisance) sparse augmented-state
# Laplace GLMM engine already shared by Poisson/Binomial's crossed routes
# (`_fit_crossed_mean_laplace` in src/sparse_laplace_glmm.jl) — NOT a new
# integrator for the random effects.
#
# That shared engine's outer θ layout is `[βμ; logσ_g; logσ_h]` — no slot for
# the `nc = K - 1` ordered-cutpoint parameters, which (unlike a dispersion
# nuisance) enter the likelihood as extra fixed structure, not a single
# scalar. Rather than widen the shared engine's layout (a shared-file change
# out of this family file's ownership), the cutpoints are PROFILED OUT: an
# outer derivative-free (Nelder–Mead, since ForwardDiff cannot see through
# the inner engine's own nested `Optim.optimize` calls) search over the
# unconstrained increment parameterisation `_cumulative_cuts` refits the full
# (β, σ_g, σ_h) crossed model at each candidate cutpoint vector via the
# existing engine, and finds the cutpoints minimising that profile deviance
# — exact profile-likelihood optimisation, not an approximation.
#
# Per-observation value/derivatives reuse `_cumulative_loglik` (already
# exact and smooth in η for FIXED cutpoints and category) via nested
# `ForwardDiff.derivative` on η, verified against central finite differences
# (interactive check, not part of the test suite; the same nested-autodiff
# pattern `src/tweedie.jl` documents and checks for `_logpdf_tweedie`).
#
# `_laplace_mean(kind, η)` (the shared engine's per-fit convenience "mean" for
# `fitted()`/reporting) receives only `(kind, η)` — no `aux` — so it cannot
# reconstruct the expected category score, which needs the cutpoints. It
# returns `NaN` here rather than a plausible-looking wrong number; the
# outer `_fit_cumulative_crossed_laplace` overwrites `means`/`scales` with the
# correct expected-category-score convention (matching `_fit_cumulative`)
# once the profiled cutpoints are known.
_laplace_value(::Val{:cumlogit_fixed}, aux, i, η) =
    -_cumulative_loglik(aux.y[i], η, aux.cuts, aux.K, aux.nc)

_laplace_d1(::Val{:cumlogit_fixed}, aux, i, η) =
    ForwardDiff.derivative(x -> _laplace_value(Val(:cumlogit_fixed), aux, i, x), η)

_laplace_d2(::Val{:cumlogit_fixed}, aux, i, η) =
    ForwardDiff.derivative(x -> _laplace_d1(Val(:cumlogit_fixed), aux, i, x), η)

_laplace_d3(::Val{:cumlogit_fixed}, aux, i, η) =
    ForwardDiff.derivative(x -> _laplace_d2(Val(:cumlogit_fixed), aux, i, x), η)

_laplace_mean(::Val{:cumlogit_fixed}, η) = NaN
_laplace_obs(::Val{:cumlogit_fixed}, aux, i) = Float64(aux.y[i])

# Crossed Laplace objective as a function of ALL parameters, θ = [β; log σ_g; log σ_h; δ],
# cutpoint increments included: what the joint Hessian of the standard errors needs (#1804).
# The inner mode is solved cold at tolerance `tol`, so a stencil sees the same solve everywhere.
function _cumulative_crossed_joint_nll(y, K, nc, Xμ, comps, θ, tol)
    pμ = size(Xμ, 2)
    (_, gidx, G, _), (_, hidx, H, _) = comps
    logσ = clamp.(θ[(pμ+1):(pμ+2)], -8.0, 3.0)
    aux = (y = y, cuts = _cumulative_cuts(θ[(pμ+3):end]), K = K, nc = nc)
    kind = Val(:cumlogit_fixed)
    η0 = Xμ * θ[1:pμ]
    b, ch, _, ok = _crossed_mean_mode(kind, aux, η0, gidx, G, hidx, H, logσ;
                                      b0 = zeros(G + H), tol = tol, maxiter = _SE_MODE_MAXITER)
    ok || return NaN
    data = sum(_laplace_value(kind, aux, i, η0[i] + b[gidx[i]] + b[G+hidx[i]]) for i in eachindex(y))
    prior = 0.5 * exp(-2 * logσ[1]) * sum(abs2, @view b[1:G]) +
            0.5 * exp(-2 * logσ[2]) * sum(abs2, @view b[(G+1):(G+H)])
    return data + prior + G * logσ[1] + H * logσ[2] + 0.5 * logdet(ch)
end

function _fit_cumulative_crossed_laplace(fam::CumulativeLogit, y::Vector{Int}, Xμ, K, comps, nmμ, g_tol;
                                         se::Bool = true)
    length(comps) == 2 || error("_fit_cumulative_crossed_laplace requires two random-intercept components")
    n = length(y); pμ = size(Xμ, 2); nc = K - 1
    θβ0 = zeros(pμ)
    # Warm start for the inner mean-coefficient fit: cold-starting at β = 0 with
    # cutpoints far from zero can stall (#953: -107 vs -81.5 at the nested-model
    # cutpoints), so each inner fit starts from the last converged β.
    βwarm = Ref(copy(θβ0))

    function inner_fit(δ::Vector{<:Real}; polish_iterations::Int = 0)
        cuts = _cumulative_cuts(δ)
        aux = (y = y, cuts = cuts, K = K, nc = nc)
        fit = _fit_crossed_mean_laplace(
            fam, Val(:cumlogit_fixed), aux, n, Xμ,
            comps[1][2], comps[1][3], comps[2][2], comps[2][3], nmμ,
            [comps[1][4], comps[2][4]], g_tol;
            θβ0 = βwarm[], se = false, polish_iterations = polish_iterations)
        fit.converged && (βwarm[] = copy(fit.theta[1:pμ]))
        return fit
    end

    # Quiet during the search: only the fit at the chosen cutpoints is the user's (#959).
    obj(δ) = -_without_boundary_warnings(() -> inner_fit(δ)).loglik
    # #953: the profile deviance in δ is only as smooth as each inner fit's
    # convergence, and one Nelder–Mead run from the empirical-proportion start
    # stopped 0.19 below the single-random-intercept fit the crossed model
    # nests (`ordinal::wine`, bottle SD → 0). Start from the best of the
    # empirical start and the cutpoints of each one-component fit (the nested
    # models, so the crossed fit starts no worse than them up to the
    # GHQ-vs-Laplace gap), then restart Nelder–Mead from its own optimum until
    # a restart no longer improves (a standard remedy for a collapsed simplex).
    starts = Vector{Vector{Float64}}([_cumulative_cut_init(y, K, n)])
    for c in comps
        try
            f1 = _fit_cumulative_ranef(fam, y, Xμ, K, c[2], c[3], nmμ, c[4], g_tol)
            push!(starts, f1.theta[(pμ+1):(pμ+nc)])
            βwarm[] = copy(f1.theta[1:pμ])
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the fit (#1705)
            # a failed one-component fit only loses a candidate start
        end
    end
    fstarts = map(δ -> (v = obj(δ); isfinite(v) ? v : Inf), starts)
    δ̂ = starts[argmin(fstarts)]; best = minimum(fstarts)
    for _ in 1:4
        res = Optim.optimize(obj, δ̂, Optim.NelderMead(),
                             Optim.Options(iterations = 500, g_tol = g_tol))
        fnew = Optim.minimum(res)
        fnew < best || break
        improved = best - fnew
        δ̂ = Optim.minimizer(res); best = fnew
        improved < 1e-6 && break
    end
    fit = inner_fit(δ̂; polish_iterations = 25)

    pμ2 = pμ    # (== pμ; named for readability against the block-index arithmetic below)
    nblk = pμ2 + 2   # mu + 2 crossed RE sds, the engine's own blocks
    blocks = vcat(fit.blocks, [:cutpoints => (nblk + 1):(nblk + nc)])
    names = vcat(fit.coefnames, [:cutpoints => ["theta$k" for k in 1:nc]])
    theta = vcat(fit.theta, δ̂)
    # The inner fits hold the cutpoints fixed, so their covariance would leave the cutpoint
    # uncertainty out of every SE. Difference the joint objective instead, as the crossed
    # Tweedie route does (#1804).
    V = fill(NaN, length(theta), length(theta))
    if se
        for tol in _SE_MODE_TOLS
            Hθ = _finite_hessian(θ -> _cumulative_crossed_joint_nll(y, K, nc, Xμ, comps, θ, tol),
                                 theta; h = _fd_hessian_step(n))
            if all(isfinite, Hθ)
                V = _vcov_with_clamped_logsd_fixed(Hθ, theta, (pμ2 + 1):(pμ2 + 2);
                    context = "sparse-Laplace CumulativeLogit (crossed random intercepts, joint Hessian)")
                break
            end
        end
    end

    β̂ = fit.theta[1:pμ2]
    cuts_hat = _cumulative_cuts(δ̂)
    η̂ = pμ2 == 0 ? zeros(n) : Xμ * β̂       # population (b=0) linear predictor
    score = _cumulative_score(η̂, cuts_hat, K)
    means = Dict(:mu => score)
    obs = Dict(:mu => Float64.(y))
    scales = Dict(:ordinal_eta => η̂, :ordinal_cuts => Float64.(cuts_hat))
    # fitted-row modes from the inner crossed engine at the final cutpoints (conditional `fitted`)
    # D3: keep the inner crossed engine's record of a log-SD wall it ended on.
    for k in (:cond_fit_eta_re, :cond_fit_failed, :optimizer_logsd_bound)
        haskey(fit.scales, k) && (scales[k] = fit.scales[k])
    end

    # Keep the joint objective: `convergence_status` checks its gradient (#1804).
    function nll_joint(θ)
        v = _cumulative_crossed_joint_nll(y, K, nc, Xμ, comps, θ, 1e-10)
        return isfinite(v) ? v : 1e18
    end
    return _withnll(DrmFit(fam, blocks, names, theta, V, fit.loglik, fit.nobs, fit.converged,
                           means, obs, scales), nll_joint)
end
