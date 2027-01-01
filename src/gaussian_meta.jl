# gaussian_meta.jl — Gaussian meta-analysis with known sampling (co)variances.
#
#   y_i ~ N(x_iᵀβ, v_i + σ_i²),   v_i supplied (known),  σ_i the residual
# heterogeneity SD (the σ formula; σ ~ 1 gives a single between-study
# heterogeneity SD σ, the classical meta-analytic τ). Marker: `meta_V(v)` inside
# the μ formula flags the data column `v` of known sampling variances. Mirrors
# drmTMB's `gaussian() + meta_V(V = V)`.

"""
    meta_V(v)

Formula marker for Gaussian meta-analysis: `v` is the data column of **known**
sampling variances. Use inside a `μ` formula, e.g.
`bf(y ~ x + meta_V(v), sigma ~ 1)`. The residual (between-study) heterogeneity SD
is the `σ` parameter (the between-study τ of classical meta-analysis).
(Diagonal known variances; dense/bivariate sampling covariance is planned.)

Random intercepts on the mean combine with `meta_V`, e.g.
`bf(y ~ x + meta_V(v) + (1 | study), sigma ~ 1)` or
`bf(y ~ x + meta_V(v) + phylo(1 | species) + (1 | study), sigma ~ 1)` (with
`tree = …`); `relmat` / `animal` take `K = …` / `A = …`. The marginal is
`N(Xβ, diag(v + σ²) + Σₖ sₖ² Zₖ Cₖ Zₖᵀ)`, drmTMB's model. Each random component
needs its own grouping column; slopes and `spatial` are not implemented. `method = :REML` is available for
all of these models, with predictors of `σ` too.
"""
meta_V(v) = v     # identity stub; the marker is intercepted during formula parsing

# Both meta-analysis routes use the same response, design and known-variance
# contract. Validate before least squares, initialization or @inbounds loops.
function _check_meta_gaussian_inputs(y, Xμ, Xσ, vv, g_tol; prior_w = nothing)
    y isa AbstractVector && axes(y, 1) == Base.OneTo(length(y)) ||
        throw(ArgumentError("drm: Gaussian meta-analysis requires a one-based response vector."))
    n = length(y)
    n >= 2 || throw(ArgumentError("drm: Gaussian meta-analysis requires at least two response rows to initialize the residual SD."))
    all(v -> v isa Real && isfinite(v), y) ||
        throw(ArgumentError("drm: Gaussian meta-analysis responses must be finite real values."))
    for (name, X) in ((:mu, Xμ), (:sigma, Xσ))
        X isa AbstractMatrix && axes(X, 1) == Base.OneTo(n) &&
            axes(X, 2) == Base.OneTo(size(X, 2)) ||
            throw(ArgumentError("drm: Gaussian meta-analysis `$name` design must be a matrix with one row per response."))
        all(v -> v isa Real && isfinite(v), X) ||
            throw(ArgumentError("drm: Gaussian meta-analysis `$name` design must contain finite real values."))
    end
    size(Xσ, 2) > 0 ||
        throw(ArgumentError("drm: Gaussian meta-analysis sigma design requires at least one column."))
    vv isa AbstractVector ||
        throw(ArgumentError("drm: `meta_V(...)` requires a vector of sampling variances."))
    length(vv) == n ||
        throw(ArgumentError("drm: `meta_V(...)` needs one sampling variance per row " *
            "($(length(vv)) given for $n rows)"))
    axes(vv) == axes(y) && all(v -> v isa Real, vv) ||
        throw(ArgumentError("drm: `meta_V(...)` requires real sampling variances aligned with the response."))
    _require_meta_V_variances(vv, "…")
    all(v -> isfinite(v) && v >= 0, vv) ||
        throw(ArgumentError("drm: `meta_V(...)` sampling variances must be finite and non-negative."))
    g_tol isa Real && isfinite(g_tol) && g_tol > 0 ||
        throw(ArgumentError("drm: Gaussian meta-analysis g_tol must be finite and strictly positive."))
    if prior_w !== nothing
        prior_w isa AbstractVector && axes(prior_w) == axes(y) ||
            throw(ArgumentError("drm: Gaussian meta-analysis requires one prior weight per response row."))
        all(w -> w isa Real && isfinite(w) && w >= 0, prior_w) ||
            throw(ArgumentError("drm: Gaussian meta-analysis prior weights must be finite and non-negative."))
        sw = sum(Float64, prior_w)
        isfinite(sw) && sw > 0 ||
            throw(ArgumentError("drm: Gaussian meta-analysis prior weights must have a finite positive sum."))
    end
    return nothing
end

function _fit_meta_gaussian(fam::Gaussian, y, Xμ, Xσ, vv, nmμ, nmσ, g_tol; reml::Bool = false, prior_w = nothing)
    _check_meta_gaussian_inputs(y, Xμ, Xσ, vv, g_tol; prior_w = prior_w)
    n = length(y)
    # #1014: sampling variances are checked before either fitting route.
    pμ, pσ = size(Xμ, 2), size(Xσ, 2)
    # drmTMB `weights`: row i's log-density (including the known variance) is multiplied by
    # prior_w[i]. `nothing` leaves the unweighted arithmetic untouched.
    pw = prior_w === nothing ? nothing : Vector{Float64}(prior_w)
    sw = pw === nothing ? n : sum(pw)
    function nll(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]
        ημ = Xμ * βμ; ησ = Xσ * βσ                 # ησ = log σ_i
        s = zero(eltype(θ))
        @inbounds for i in 1:n
            wi = pw === nothing ? 1.0 : pw[i]
            iszero(wi) && continue
            var = vv[i] + exp(2 * ησ[i])           # known sampling var + heterogeneity σ²
            r = y[i] - ημ[i]
            s += wi * (log(var) + r * r / var)
        end
        return 0.5 * s + 0.5 * sw * log(2π)
    end
    βμ0 = Xμ \ y
    # REML (opt-in): drmTMB puts β_μ in TMB's random block with a flat prior, so the
    # Laplace step is exact for this Gaussian-linear mean and
    #   nll_REML = nll_ML + ½ logdet(Xμ′ diag(wᵢ/Ωᵢ) Xμ) − ½ pμ log(2π),   Ωᵢ = vᵢ + σᵢ²,
    # constants included, so the reported logLik is drmTMB's REML logLik. wᵢ is the prior
    # row weight (1 when none): weights enter the restriction as wᵢ/Ωᵢ (checked against
    # drmTMB 0.8.1 for continuous and integer weights).
    function nll_reml(θ)
        T = eltype(θ)
        ησ = Xσ * θ[pμ+1:pμ+pσ]
        w = [(pw === nothing ? 1.0 : pw[i]) / (vv[i] + exp(2 * ησ[i])) for i in 1:n]
        XtWX = Symmetric(Matrix{T}(Xμ' * (w .* Xμ)))
        return _reml_add_restriction(nll(θ), XtWX, pμ)
    end
    nll_opt = reml ? nll_reml : nll
    θ0 = zeros(pμ + pσ)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(std(y - Xμ * βμ0) / 2 + eps())   # σ below the total residual sd
    res = Optim.optimize(nll_opt, θ0, Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
    θ̂ = Optim.minimizer(res)
    H = ForwardDiff.hessian(nll_opt, θ̂)
    V = _vcov_from_hessian(H)
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    opt_converged = !_optim_capped(res) && _unitfree_converged(H, ForwardDiff.gradient(nll_opt, θ̂))
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ)]
    names = [:mu => nmμ, :sigma => nmσ]
    means = Dict(:mu => Xμ * θ̂[1:pμ])
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:sigma => sqrt.(vv .+ exp.(2 .* (Xσ * θ̂[(pμ+1):(pμ+pσ)]))))  # √(v + σ²)
    fit = _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, opt_converged, means, obs, scales),
                   reml ? _reml_fit_nll(nll_reml) : nll)
    return reml ? _withreml(fit, -nll_reml(θ̂), -nll(θ̂)) : fit
end

# ─────────────────────────────────────────────────────────────────────────────
# Gaussian meta-analysis with known sampling variances PLUS random intercepts
# on the mean (Arc 2, drmTMB's `meta_V(V = v) + (1 | study)`, `+ phylo(1 | sp)`,
# `+ relmat(1 | id)`, `+ animal(1 | id)`, and sums of these).
#
# The model drmTMB fits (src/drmTMB.cpp, univariate Gaussian branch): given the
# random effects u, yᵢ ~ N(xᵢᵀβ + (Zu)ᵢ, vᵢ + σᵢ²) with vᵢ = `V_known`, σᵢ =
# exp(xσᵢᵀβσ) the residual heterogeneity, and one intercept field per component
# k, u_k ~ N(0, s_k² C_k) (C_k = I for `(1 | g)`, the tip correlation for
# `phylo`, K / A for `relmat` / `animal`). drmTMB integrates u by Laplace, which
# is exact here (Gaussian-linear), so the marginal it maximises is
#
#     y ~ N(Xβ, Ω),   Ω = D + Σ_k s_k² Z_k C_k Z_kᵀ,   D = diag(vᵢ + σᵢ²).
#
# Before this route existed the Gaussian router returned the `meta_V`-only fit
# for `meta_V + (1 | g)` (the random effect silently dropped) and the dense
# structured fit for `meta_V + phylo/relmat` (the known variances silently
# dropped). Both were a different model at the same formula.
#
# Evaluation: whitened Woodbury. With C_k = L_k L_kᵀ and Z̃ = Z·blockdiag(L_k)·S,
# S = diag(s_k per column), Ω = D + Z̃Z̃ᵀ and
#     logdet Ω = Σ log Dᵢ + logdet(I + Z̃ᵀD⁻¹Z̃),
#     rᵀΩ⁻¹r   = rᵀD⁻¹r − c̃ᵀ(I + Z̃ᵀD⁻¹Z̃)⁻¹c̃,   c̃ = Z̃ᵀD⁻¹r.
# The whitened capacitance stays well conditioned as s_k → 0 (a boundary
# variance), and Dᵢ ≥ vᵢ > 0 keeps D⁻¹ bounded. ZᵀD⁻¹Z is accumulated row by row
# (each row has one nonzero per component), so one evaluation costs
# O(n·K² + q³), q = Σ_k (levels of component k).
#
# `comps` is a vector of `(gidx, G, L, name)`: row → level index, the number of
# levels, the lower Cholesky factor of C (or `nothing` for C = I), and the
# grouping name reported in the `:resd` block (the same block layout as the
# single-intercept and structured routes, so the bridge labels it identically).
# ─────────────────────────────────────────────────────────────────────────────
function _fit_meta_gaussian_re(fam::Gaussian, y, Xμ, Xσ, vv, comps, nmμ, nmσ, g_tol; reml::Bool = false)
    _check_meta_gaussian_inputs(y, Xμ, Xσ, vv, g_tol)
    n = length(y)
    pμ, pσ = size(Xμ, 2), size(Xσ, 2)
    K = length(comps)
    K ≥ 1 || error("drm: internal — _fit_meta_gaussian_re needs at least one random component")
    for (k, component) in enumerate(comps)
        (component isa Tuple || component isa NamedTuple) && length(component) == 4 ||
            throw(ArgumentError("drm: meta-analysis random component $k requires (indices, levels, factor, name)."))
        idx, G, L, _ = component
        G isa Integer && !(G isa Bool) && G > 0 ||
            throw(ArgumentError("drm: meta-analysis random component $k requires a positive number of levels."))
        idx isa AbstractVector && axes(idx) == axes(y) &&
            all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= G, idx) ||
            throw(ArgumentError("drm: meta-analysis random component $k requires one valid level index per row."))
        if L !== nothing
            L isa AbstractMatrix && size(L) == (G, G) &&
                axes(L, 1) == Base.OneTo(G) && axes(L, 2) == Base.OneTo(G) &&
                all(v -> v isa Real && isfinite(v), L) ||
                throw(ArgumentError("drm: meta-analysis random component $k requires a finite $G by $G factor."))
        end
    end
    Gks = [c[2] for c in comps]
    q = sum(Gks)
    offs = cumsum([0; Gks])
    colcomp = Vector{Int}(undef, q)
    for k in 1:K, c in 1:Gks[k]
        colcomp[offs[k]+c] = k
    end
    # Row i's column in the stacked design, per component.
    cols = [offs[k] .+ comps[k][1] for k in 1:K]
    # blockdiag(L_k): identity blocks for ordinary `(1 | g)`.
    Lbd = zeros(q, q)
    for k in 1:K
        r = (offs[k]+1):offs[k+1]
        L = comps[k][3]
        if L === nothing
            for c in r
                Lbd[c, c] = 1.0
            end
        else
            Lbd[r, r] .= L
        end
    end
    const_2pi = 0.5 * n * log(2π)

    # The pieces shared by the objective and the BLUPs, at any θ (dual-safe).
    function _pieces(θ)
        T = eltype(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]
        ημ = Xμ * βμ; ησ = Xσ * βσ
        A = zeros(T, q, q)                       # ZᵀD⁻¹Z
        b = zeros(T, q)                          # ZᵀD⁻¹r
        q1 = zero(T); logdetD = zero(T)
        @inbounds for i in 1:n
            Di = vv[i] + exp(2 * ησ[i])          # known sampling var + heterogeneity σ²
            invD = 1 / Di
            r = y[i] - ημ[i]
            q1 += r * r * invD
            logdetD += log(Di)
            for a in 1:K
                ca = cols[a][i]
                b[ca] += r * invD
                for bb in 1:K
                    A[ca, cols[bb][i]] += invD
                end
            end
        end
        s = [exp(θ[pμ+pσ+colcomp[c]]) for c in 1:q]
        W = Lbd .* s'                            # blockdiag(L_k)·S
        M = Symmetric(I + W' * A * W)
        c̃ = W' * b
        return M, c̃, q1, logdetD, W
    end

    function nll(θ)
        M, c̃, q1, logdetD, _ = _pieces(θ)
        Mfac = cholesky(M; check = false)
        # A line-search probe at an extreme scale must not throw, and must not
        # return Inf (HagerZhang asserts a finite objective).
        issuccess(Mfac) || return convert(eltype(θ), 1e18)
        return 0.5 * (logdetD + logdet(Mfac) + q1 - dot(c̃, Mfac \ c̃)) + const_2pi
    end

    # REML (opt-in): nll_ML + ½ logdet(Xμ′Ω⁻¹Xμ) − ½ pμ log(2π) (see `_fit_meta_gaussian`),
    # with Xμ′Ω⁻¹Xμ = Xμ′D⁻¹Xμ − B′W M⁻¹ W′B by Woodbury, B = ZᵀD⁻¹Xμ (q × pμ).
    function nll_reml(θ)
        T = eltype(θ)
        M, _, _, _, W = _pieces(θ)
        ησ = Xσ * θ[pμ+1:pμ+pσ]
        invD = [1 / (vv[i] + exp(2 * ησ[i])) for i in 1:n]
        XtDX = Matrix{T}(Xμ' * (invD .* Xμ))
        B = zeros(T, q, pμ)
        @inbounds for i in 1:n, a in 1:K
            ca = cols[a][i]
            for j in 1:pμ
                B[ca, j] += invD[i] * Xμ[i, j]
            end
        end
        val = nll(θ)
        Mfac = cholesky(M; check = false)
        issuccess(Mfac) || return convert(T, 1e18)
        Ct = Mfac.L \ (W' * B)
        return _reml_add_restriction(val, Symmetric(XtDX - Ct' * Ct), pμ)
    end
    nll_opt = reml ? nll_reml : nll

    βμ0 = Xμ \ y
    res0 = y - Xμ * βμ0
    s0 = std(res0) / sqrt(K + 1)                 # balanced split: heterogeneity + K fields
    θ0 = zeros(pμ + pσ + K)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(s0 + eps())
    θ0[(pμ+pσ+1):end] .= log(s0 + eps())
    # #1050: not the iteration cap, and the Newton step in SE units; not `Optim.g_converged` (absolute 1e-8).
    present(start) = _present_search(nll_opt, something(start, θ0), g_tol)
    terms() = [_AITerm(c[1], c[2], ones(n), c[3] === nothing ? nothing : c[3] * c[3]') for c in comps]
    found = reml ? _reml_fit(() -> _fit_aireml_general(y, Xμ, Xσ, terms(); v = vv), present, nll_reml) : present(nothing)
    θ̂, H, opt_converged = found.theta, found.H, found.converged
    V = _vcov_from_hessian(H)

    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ), :resd => (pμ+pσ+1):(pμ+pσ+K)]
    names = [:mu => nmμ, :sigma => nmσ, :resd => [String(c[4]) for c in comps]]
    means = Dict(:mu => Xμ * θ̂[1:pμ])
    obs = Dict(:mu => Vector{Float64}(y))
    # √(v + σ²): the conditional observation SD (random effects excluded), the
    # same `scales[:sigma]` convention as the `meta_V`-only route, from which
    # the bridge recovers σ and `V_known` (`_bridge_meta_parts`).
    scales = Dict(:sigma => sqrt.(vv .+ exp.(2 .* (Xσ * θ̂[(pμ+1):(pμ+pσ)]))))
    # BLUPs: E[u | y] = W (I + WᵀAW)⁻¹ c̃ at θ̂, split per component.
    blup = let
        M, c̃, _, _, W = _pieces(θ̂)
        u = W * (cholesky(M) \ c̃)
        # fitted-row modes for `fitted(fit)` (conditional default): row i loads one column per component
        _record_cond_fit!(scales, sum(u[cols[k]] for k in 1:K))
        Dict(Symbol(comps[k][4]) => u[(offs[k]+1):offs[k+1]] for k in 1:K)
    end
    # `converged` is a stationarity criterion (the #609 lesson: Optim's OR of the
    # x/f/g criteria can report a flat-but-unfinished run as converged), in SE units (#1050).
    converged = opt_converged
    fit = _withranef(_withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, converged,
        means, obs, scales), reml ? _reml_fit_nll(nll_reml) : nll), blup)
    return reml ? _withreml(fit, -nll_reml(θ̂), -nll(θ̂)) : fit
end
