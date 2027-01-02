# gaussian_structured.jl — Gaussian structured random effects on the mean with a
# KNOWN relatedness matrix. A structured intercept u ~ N(0, σ_s² K) leaves the
# marginal exactly Gaussian:
#     y ~ N(Xβ, D + σ_s² Z K Zᵀ),   D = diag(σ_i²),  Z the group indicator,
# fit in closed form (PGLS-style) via the matrix-determinant lemma + Woodbury:
#   logdet(V) = logdet(D) + G·log σ_s² + logdet(K) + logdet(M),
#   rᵀV⁻¹r    = rᵀD⁻¹r − Cᵀ M⁻¹ C,   M = (1/σ_s²)K⁻¹ + ZᵀD⁻¹Z (diagonal part).
# `relmat(1 | id)` supplies K directly; `animal()` / `phylo()` / `spatial()`
# reuse this engine with K from a pedigree / tree / coordinates.

using LinearAlgebra: cholesky, cholesky!, Symmetric, Diagonal, dot, logdet, inv, diag, I, issuccess,
    eigen, SymTridiagonal
using SparseArrays: SparseArrays, SparseMatrixCSC, sparse, nonzeros, rowvals,
    nzrange, blockdiag, dropzeros!

"""
    relmat(1 | id)

Structured random-intercept marker with a user-supplied relatedness matrix:

```julia
drm(bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ 1)), Gaussian(); data, K = K)
```

For a univariate Gaussian model, supply the covariance `K` or its precision
`Q`. Use `ids` to label the rows and columns in matrix order. Without labels
the order is that of first appearance in `data`. With a mean intercept or
independent intercept and slope, `V` adds a known sampling covariance in
observation order. For example, `drm(f, Gaussian(); data, Q, ids, V)`.
A dense `V` with REML requires a constant residual scale. Matching
`relmat(1 | id)` intercepts on the mean and log scale estimate their
correlation by maximum likelihood with a Laplace approximation.
"""
relmat(x) = x   # marker; intercepted during formula parsing

"""
    animal(1 | id)

Animal-model structured random intercept. Supply the additive-relatedness matrix
over the levels of `id` via `drm(...; A = A)`. Reuses the closed-form
structured-Gaussian engine (same as [`relmat`](@ref)).

`A` is matched to the data **by label**, so its rows may be in any order:
pass it as a table whose column names are the animal labels, or as a plain
matrix together with `ids = [label of each row]`. Rows of `A` for labels that
are not in the data are dropped; a level of `id` with no row in `A` is an
`ArgumentError`. A plain matrix without `ids` is taken to be in order of first
appearance of `id` in the data, and warns on every call. `ids` is accepted by
the Gaussian, Poisson, NegBinomial2, Gamma, Beta and ZeroOneBeta `drm` methods.
"""
animal(x) = x

"""
    phylo(1 | species)

Phylogenetic structured random intercept on the Gaussian **mean**: pass the tree
via `drm(...; tree = tree)` (an `AugmentedPhy` from `random_balanced_tree` /
`augmented_phy`, or a Newick string). The phylogenetic correlation is built from
the tree (`sigma_phy_dense`) and the marginal is fit in closed form. (The q=4
phylogenetic *location-scale* model — a structured effect on `log σ` too — uses
the verified sparse-Laplace engine instead; see `HANDOVER.md`.)
"""
phylo(x) = x

# Phylogenetic correlation from a tree (AugmentedPhy or Newick string).
function _phylo_correlation(tree)
    phy = tree isa AbstractString ? augmented_phy(tree) : tree
    C = sigma_phy_dense(phy; σ²_phy = 1.0)
    d = sqrt.(diag(C))
    return C ./ (d * d')
end

"""
    spatial(1 | site)

Coordinate-spatial structured random intercept on the Gaussian mean. Pass site
coordinates via `drm(...; coords = coords)` (a `G×2` matrix, one row per `site`
level). `coords` is matched to the data **by site label**: pass it as a plain
matrix together with `ids = [site label of each row]`, or as a `Dict` keyed by site
label. Coordinates for sites not in the data are dropped; a level of `site` with no
coordinates is an `ArgumentError`. A plain matrix without `ids` is taken to be in order
of first appearance of `site` in the data, and warns on every call. The spatial correlation `K(ρ) = exp(-d / ρ)` is built
from pairwise distances with the range `ρ` FIXED at the median positive pairwise
distance (plus a 1e-6 diagonal ridge), as drmTMB does; the range is not estimated.
Closed-form Gaussian marginal, ML or REML.
"""
spatial(x) = x

# Shared PD/symmetry guard for a user-supplied relatedness matrix `C` (relmat /
# animal / a dense phylo correlation) attached to grouping factor `grp`.
# Symmetry is checked at a sqrt(eps) relative tolerance, then a Cholesky is
# attempted with `check = false` so a failure is a controlled `ArgumentError`
# naming the grouping factor rather than a bare `PosDefException`. This does
# NOT reject an ill-conditioned-but-technically-PD matrix (e.g. a floating-
# point "semidefinite" matrix with a tiny positive pivot factors successfully
# in both Julia and R); whether to add a condition-number threshold is an
# owner decision, tracked separately.
function _checked_relmat_chol(C, grp::Symbol)
    Cm = _checked_relmat_symmetric(C, grp)
    ch = cholesky(Symmetric(Cm); check = false)
    issuccess(ch) ||
        throw(ArgumentError("relmat/animal matrix for `$grp` is not positive " *
            "definite (Cholesky factorization failed); check the matrix scale, " *
            "level ordering, and for duplicated levels"))
    return ch
end

# Symmetry-only guard, for routes that only need C to be PSD (they form and
# factor the marginal V, never C⁻¹ itself) — see `_fit_two_structured_gaussian`
# below. A singular-but-PSD C (e.g. clonal/duplicated relmat rows, or a phylo
# correlation with a zero-length terminal branch) is a valid input there.
function _checked_relmat_symmetric(C, grp::Symbol)
    Cm = Matrix{Float64}(C)
    isapprox(Cm, Cm'; rtol = sqrt(eps(Float64))) ||
        throw(ArgumentError("relmat/animal matrix for `$grp` is not symmetric " *
            "(outside a sqrt(eps) relative tolerance); check the matrix was " *
            "built correctly"))
    return Cm
end

# A square factor F with F F′ = C for a symmetric PSD C (eigen-based, so a singular-but-PSD
# relatedness or phylo correlation is accepted). Used only by the REML restriction term.
function _psd_factor(C::AbstractMatrix)
    ev = eigen(Symmetric(Matrix{Float64}(C)))
    return ev.vectors * Diagonal(sqrt.(max.(ev.values, 0.0)))
end

function _fit_structured_gaussian(fam::Gaussian, y, Xμ, Xσ, gidx, G, K, nmμ, nmσ, grp, g_tol;
                                  reml::Bool = false, start = nothing, algorithm::Symbol = :auto)
    n = length(y)
    pμ, pσ = size(Xμ, 2), size(Xσ, 2)
    # #548: with a NON-CONSTANT residual scale the Woodbury quadratic below
    # (`q1 - dot(C, Mfac \ C)`) loses every digit as σ_e,i → 0 — measured, it
    # returned logLik +1.1e105 with `converged = true` at a point whose true dense
    # value was −1873.48 (drmTMB: −70.38). Route that case through the stable
    # dense assembly added for #545, which reproduces drmTMB to 7 s.f. The
    # homoscedastic path (pσ == 1) is the verified one and is left untouched.
    if pσ > 1
        return _fit_structured_gaussian_lss(fam, y, Xμ, Xσ, ones(G, 1), gidx, G, K,
                                            nmμ, nmσ, [String(grp)], grp, g_tol;
                                            block = :resd, reml)
    end
    # #2065: REML with a constant sigma decomposes K once (src/aireml.jl); the L-BFGS search below is its
    # fallback, and `algorithm = :lbfgs` asks for it. `sigma ~ 0 + x` also has one column, so the
    # column itself is checked.
    if reml && algorithm !== :lbfgs && all(==(1), Xσ)
        present(θ) = _fit_structured_gaussian(fam, y, Xμ, Xσ, gidx, G, K, nmμ, nmσ, grp, g_tol;
                                              reml = true, start = θ, algorithm = :lbfgs)
        return _fit_relmat_reml(_reml_engine_request(), present, fam, y, Xμ, Xσ, gidx, K, nmμ, nmσ, grp)
    end
    Kfac = _checked_relmat_chol(K, grp)
    Kinv = inv(Kfac)            # constant (K fixed)
    logdetK = logdet(Kfac)

    function nll(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]; lσs = θ[pμ+pσ+1]
        ημ = Xμ * βμ; ησ = Xσ * βσ
        σs² = exp(2 * lσs)
        T = eltype(θ)
        S = zeros(T, G); C = zeros(T, G); rv = zeros(T, n)
        cnt = zeros(Int, G); last = zeros(Int, G)
        logdetD = zero(T)
        @inbounds for i in 1:n
            invD = exp(-2 * ησ[i]); r = y[i] - ημ[i]; k = gidx[i]
            rv[i] = r
            S[k] += invD; C[k] += r * invD; logdetD += 2 * ησ[i]
            cnt[k] += 1; last[k] = i
        end
        P = Kinv ./ σs²
        M = P + Diagonal(S)                         # (1/σ_s²)K⁻¹ + ZᵀD⁻¹Z
        # `check = false` + a large FINITE penalty: a line-search step into a
        # non-PD region must not throw (PosDefException) nor return Inf — Julia
        # 1.12's HagerZhang line search asserts the objective is finite.
        Mfac = cholesky(Symmetric(M); check = false)
        issuccess(Mfac) || return convert(eltype(θ), 1e18)
        # #764: the naive quadratic form `q1 - dot(C, Mfac \ C)` (q1 = Σrᵢ²/Dᵢᵢ)
        # is a difference of two terms that are BOTH O(1/σ_e²) and cancel to an
        # O(1) residual as σ_e → 0 — with one record per structured level
        # (an animal-model `id`), that residual is the *entire* quadratic form,
        # so it is lost to rounding at float64 precision (measured: logLik
        # +4.4e253 at a point where a dense/naive reassembly gives −468.76, the
        # SAME plateau a 1-D profile finds — the true likelihood is BOUNDED as
        # σ_e → 0 here, not unbounded; this is cancellation, not identifiability).
        # Fixed via the standard within/between-group SS decomposition, computed
        # Welford-style (deviations from the group mean, never Σrᵢ²/Dᵢᵢ minus a
        # near-equal term): weighted group mean r̄ = D_S⁻¹C, within-group SS
        # accumulated directly from (rᵢ − r̄_{g(i)}), and the leftover
        # `r̄ᵀ P (M⁻¹C)` term stays O(1) as σ_e → 0 by construction (`M⁻¹C` is a
        # well-conditioned Cholesky solve regardless of how large `S` gets).
        # A structured level `k` with no observations (e.g. a phylo tip absent
        # from the data, or an internal/ancestor node in the dense route) has
        # S[k] == 0 and C[k] == 0, so `C ./ S` divides 0/0 = NaN and poisons
        # `dot(rbar, ...)` below even though such a level contributes nothing
        # to q1 (no i falls in it). Map that 0/0 to 0, its only consistent value.
        rbar = [s > 0 ? c / s : zero(T) for (c, s) in zip(C, S)]
        # A one-row level's mean is its residual: (r·w)/w can miss r by an ulp, and
        # SSW then multiplies that error by w (huge as σ_e → 0), W12D-10-F2.
        @inbounds for k in 1:G
            (cnt[k] == 1 && S[k] > 0) && (rbar[k] = rv[last[k]])   # keep 0 for a zero-weight row
        end
        SSW = zero(T)
        @inbounds for i in 1:n
            invD = exp(-2 * ησ[i]); k = gidx[i]
            dev = rv[i] - rbar[k]
            SSW += invD * dev^2
        end
        MinvC = Mfac \ C
        quad = SSW + dot(rbar, P * MinvC)
        logdetV = logdetD + G * log(σs²) + logdetK + logdet(Mfac)
        return 0.5 * (logdetV + quad) + 0.5 * n * log(2π)
    end

    # REML (exact for Gaussian): nll_ML + ½ logdet(Xμ′V⁻¹Xμ) − ½ pμ log(2π), V = σ²I + σ_s² Z K Z′.
    # Restriction from the stacked QR of Z̃ = σ_s Z F (F F′ = K); constant residual scale only
    # (pσ == 1 here; the pσ > 1 case was already routed to the LSS fitter above).
    Zs = reml ? _structured_Z(gidx, G) * _psd_factor(K) : nothing
    function nll_reml(θ)
        val = nll(θ)
        σs = exp(θ[pμ+pσ+1])
        # Row-wise 1/σ_e from the scale design: its one column need not be an
        # intercept (sigma ~ 0 + x), and nll uses exp(Xσ βσ) per row (W12D-10-F1).
        sdinv = exp.(-(Xσ * θ[pμ+1:pμ+pσ]))
        return _reml_add_restriction(val, _reml_xtvinvx_qr(σs .* Zs, sdinv, Xμ), pμ)
    end
    nll_opt = reml ? nll_reml : nll

    βμ0 = Xμ \ y; res0 = y - Xμ * βμ0
    θ0 = zeros(pμ + pσ + 1)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(std(res0) + eps())
    θ0[pμ+pσ+1] = log(std(res0) / 2 + eps())
    start === nothing || (θ0 .= start)
    res = Optim.optimize(nll_opt, θ0, Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
    θ̂ = Optim.minimizer(res)
    H = ForwardDiff.hessian(nll_opt, θ̂)
    # Unit-free stationarity (DRModels.jl#1050, as PR #1044): not the iteration cap,
    # and the Newton step in SE units, not `g_converged` (absolute 1e-8), which a
    # rescaled predictor trips on the same stationary fit.
    converged = !_optim_capped(res) &&
        _unitfree_converged(H, ForwardDiff.gradient(nll_opt, θ̂))
    # `V` is assigned after the gradient call: the objective closure assigns an
    # outer `V`, which a Dual-valued call would otherwise leave in the fit.
    V = _vcov_from_hessian(H)

    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ), :resd => (pμ+pσ+1):(pμ+pσ+1)]
    names = [:mu => nmμ, :sigma => nmσ, :resd => [String(grp)]]
    means = Dict(:mu => Xμ * θ̂[1:pμ])
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:sigma => exp.(Xσ * θ̂[(pμ+1):(pμ+pσ)]))
    _record_cond_fit!(scales, _structured_gaussian_modes(y, Xμ, Xσ, gidx, G, Kinv, θ̂, pμ, pσ)[gidx])   # for `fitted(fit)`
    fit = _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, converged, means, obs, scales),
                   reml ? _reml_fit_nll(nll_reml) : nll)
    reml && return _withreml(fit, -nll_reml(θ̂), -nll(θ̂))
    return fit
end

# Conditional modes of the structured intercept at the fitted parameters of the dense
# single-marker Gaussian route: the BLUP û = (σ_s⁻² K⁻¹ + ZᵀD⁻¹Z)⁻¹ ZᵀD⁻¹ (y - Xβ̂), with
# D = diag(σ_e²) from the fitted sigma. This is the posterior mean (and mode) of the group
# effects given β̂, σ_e and σ_s, the same quantity drmTMB reports as the random-effect modes.
# NaN (so the conditional default refuses) when the system is not positive definite.
function _structured_gaussian_modes(y, Xμ, Xσ, gidx, G, Kinv, θ̂, pμ, pσ)
    ησ = Xσ * θ̂[(pμ+1):(pμ+pσ)]
    σs² = exp(2 * θ̂[pμ+pσ+1])
    r = y .- Xμ * θ̂[1:pμ]
    S = zeros(G); C = zeros(G)
    @inbounds for i in eachindex(y)
        invD = exp(-2 * ησ[i]); k = gidx[i]
        S[k] += invD; C[k] += r[i] * invD
    end
    Mfac = cholesky(Symmetric(Kinv ./ σs² + Diagonal(S)); check = false)
    issuccess(Mfac) || return fill(NaN, G)
    return Mfac \ C
end

# Row → level index for one structured marker on the dense Gaussian routes (the
# single-structured fallback and the two-structured route). A PHYLO marker maps
# rows to tree tips BY NAME / tip index (#482, `_phylo_mean_leaf_index`) with
# G = the number of tips, exactly as the sparse phylo-mean and meta_V routes do;
# first-seen order put rows on the wrong tips whenever the data's species order
# differed from the tree's (a different model from drmTMB's, and a different
# logLik from `algorithm = :auto` on the same data). relmat/animal/spatial levels
# are the user's matrix rows in first-seen order (`_group_index`), unchanged.
function _structured_group_index(kind::Symbol, grp::Symbol, labels, tree)
    kind === :phylo || return _group_index(labels)
    tree === nothing && error("phylo(1 | $grp) needs `tree = …`")
    phy = tree isa AbstractString ? augmented_phy(tree) : tree
    return _phylo_mean_leaf_index(phy, labels), phy.n_leaves
end

# Resolve one structured marker to its fixed G×G correlation/relatedness matrix
# from the keyword args. Used by the two-component path (relmat/animal/phylo;
# spatial (fixed median-distance range) is not yet supported alongside a second
# component — tracked as a follow-up).
function _resolve_structured_matrix(kind::Symbol, grp::Symbol, G::Int; K, A, tree, coords)
    Cmat = if kind === :relmat
        K === nothing && error("relmat(1 | $grp) needs `K = …`")
        _finite_user_matrix(K, "K")
    elseif kind === :animal
        A === nothing && error("animal(1 | $grp) needs the relatedness matrix `A = …`")
        _finite_user_matrix(A, "A")
    elseif kind === :phylo
        tree === nothing && error("phylo(1 | $grp) needs `tree = …`")
        _phylo_correlation(tree)
    else  # :spatial
        error("spatial(1 | $grp) is not yet supported as one of two structured components " *
              "(not yet wired for the fixed median-distance kernel); use it as the only structured marker")
    end
    size(Cmat) == (G, G) ||
        error("structured matrix for `$grp` must be $(G)×$(G) (the number of `$grp` levels)")
    return Cmat
end

# Build the n×G group-indicator (one-hot) for a structured intercept.
function _structured_Z(gidx, G)
    n = length(gidx)
    Z = zeros(n, G)
    @inbounds for i in 1:n
        Z[i, gidx[i]] = 1.0
    end
    return Z
end

# Two structured intercepts on the Gaussian mean in ONE fit (e.g.
# `phylo(1|species) + relmat(1|id)`). The latent field is the SUM of two
# structured effects:
#     y = Xβ + Z₁a₁ + Z₂a₂ + ε,  a₁~N(0,σ₁²C₁),  a₂~N(0,σ₂²C₂),  ε~N(0,σ²I)
# so the marginal stays exactly Gaussian:
#     y ~ N(Xβ, V),  V = σ²I + σ₁² Z₁C₁Z₁ᵀ + σ₂² Z₂C₂Z₂ᵀ.
# FIRST CUT: DENSE assembly of V (correctness first); the residual scale is a
# single `sigma ~ 1` (homoscedastic), so D = σ²I. θ = [βμ; logσ (resid); logσ₁; logσ₂].
# Both σ₁ and σ₂ are reported as named variance components via `re_sd`/`vc`.
# Follow-up: sparse/Woodbury assembly for speed (tracked separately); a `sigma`
# predictor on the residual is a straightforward extension (D → diag).
function _fit_two_structured_gaussian(fam::Gaussian, y, Xμ, gidx1, G1, C1, gidx2, G2, C2,
                                      nmμ, grp1, grp2, g_tol; reml::Bool = false)
    n = length(y)
    pμ = size(Xμ, 2)
    # Symmetry only: this route forms and factors the marginal V = σ²I +
    # σ₁²Z₁C₁Z₁' + σ₂²Z₂C₂Z₂' and never C⁻¹ itself, so a singular-but-PSD C
    # (clonal relmat rows, a zero-length phylo tip) is a valid input — V-level
    # `Vfac` below (`check = false`) is what actually enforces PD-ness.
    _checked_relmat_symmetric(C1, grp1)
    _checked_relmat_symmetric(C2, grp2)
    Z1 = _structured_Z(gidx1, G1)
    Z2 = _structured_Z(gidx2, G2)
    ZC1Zt = Z1 * C1 * Z1'        # constant building blocks (C₁, C₂ fixed)
    ZC2Zt = Z2 * C2 * Z2'
    Iₙ = Matrix{Float64}(I, n, n)

    function nll(θ)
        βμ = θ[1:pμ]; lσ = θ[pμ+1]; lσ1 = θ[pμ+2]; lσ2 = θ[pμ+3]
        σ² = exp(2 * lσ); σ1² = exp(2 * lσ1); σ2² = exp(2 * lσ2)
        V = σ² .* Iₙ .+ σ1² .* ZC1Zt .+ σ2² .* ZC2Zt
        # `check = false` so a line-search step that drives the residual scale to a
        # numerically non-PD V is rejected with a large finite penalty (the optimiser
        # then backtracks) instead of throwing a `PosDefException`.
        Vfac = cholesky(Symmetric(V); check = false)
        issuccess(Vfac) || return convert(eltype(θ), 1e18)
        r = y .- Xμ * βμ
        quad = dot(r, Vfac \ r)
        return 0.5 * (logdet(Vfac) + quad) + 0.5 * n * log(2π)
    end

    # REML (exact for Gaussian): nll_ML + ½ logdet(Xμ′V⁻¹Xμ) − ½ pμ log(2π), as in the other routes.
    ZF1 = reml ? Z1 * _psd_factor(C1) : Z1
    ZF2 = reml ? Z2 * _psd_factor(C2) : Z2
    nll_reml(θ) = _reml_add_restriction(nll(θ),
        _reml_xtvinvx_qr([exp(θ[pμ+2]) .* ZF1 exp(θ[pμ+3]) .* ZF2], fill(exp(-θ[pμ+1]), n), Xμ), pμ)

    βμ0 = Xμ \ y; res0 = y - Xμ * βμ0
    s0 = std(res0)
    θ0 = zeros(pμ + 3)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(s0 / sqrt(3) + eps())     # balanced split: resid + 2 structured
    θ0[pμ+2] = log(s0 / sqrt(3) + eps())
    θ0[pμ+3] = log(s0 / sqrt(3) + eps())
    # Unit-free stationarity (DRModels.jl#1050, as PR #1044): not the iteration cap,
    # and the Newton step in SE units, not `g_converged` (absolute 1e-8), which a
    # rescaled predictor trips on the same stationary fit.
    present(start) = _present_search(reml ? nll_reml : nll, something(start, θ0), g_tol)
    found = reml ? _reml_fit(() -> _fit_aireml_general(y, Xμ, ones(n, 1), [_AITerm(gidx1, G1, ones(n), C1),
                                                                           _AITerm(gidx2, G2, ones(n), C2)]),
                             present, nll_reml) : present(nothing)
    θ̂, H, converged = found.theta, found.H, found.converged
    # `V` is assigned after the gradient call: the objective closure assigns an
    # outer `V`, which a Dual-valued call would otherwise leave in the fit.
    V = _vcov_from_hessian(H)

    # :resd carries BOTH structured SD parameters (logσ₁, logσ₂) so `re_sd` and
    # `vc` report them per grouping factor; :resid carries the residual logσ.
    blocks = [:mu => 1:pμ, :resid => (pμ+1):(pμ+1), :resd => (pμ+2):(pμ+3)]
    names = [:mu => nmμ, :resid => ["residual"], :resd => [String(grp1), String(grp2)]]
    means = Dict(:mu => Xμ * θ̂[1:pμ])
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:sigma => fill(exp(θ̂[pμ+1]), n))
    # Conditional RE estimates (BLUPs): â_j = σ_j² C_j Z_jᵀ V⁻¹ r at θ̂.
    blup = let
        βμ = θ̂[1:pμ]; σ1² = exp(2 * θ̂[pμ+2]); σ2² = exp(2 * θ̂[pμ+3])
        Vh = exp(2 * θ̂[pμ+1]) .* Iₙ .+ σ1² .* ZC1Zt .+ σ2² .* ZC2Zt
        Vinvr = _blup_vinv_r(Vh, y .- Xμ * βμ)
        a1 = σ1² .* (C1 * (Z1' * Vinvr))
        a2 = σ2² .* (C2 * (Z2' * Vinvr))
        Dict(Symbol(grp1) => a1, Symbol(grp2) => a2)
    end
    _flag_blup_unavailable!(scales, blup)
    haskey(scales, :cond_blup_unavailable) ||
        _record_cond_fit!(scales, Z1 * blup[Symbol(grp1)] .+ Z2 * blup[Symbol(grp2)])   # fitted-row modes for `fitted(fit)`
    fit = _withranef(_withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n,
        converged, means, obs, scales), reml ? _reml_fit_nll(nll_reml) : nll), blup)
    return reml ? _withreml(fit, -nll_reml(θ̂), -nll(θ̂)) : fit
end

# Gaussian phylogenetic random INTERCEPT + SLOPE with two SDs (#620) — the
# model drmTMB fits for `phylo(1 + x | species, tree = tree)` on `mu`
# (`src/drmTMB.cpp` `has_phylo_mu`, q = 2, both dpars on mu):
#     yᵢ = xᵢᵀβ + a_{s(i)} + b_{s(i)} xᵢ + εᵢ,
#     a ~ N(0, σₐ² C),  b ~ N(0, σ_b² C),  a ⊥ b,  ε ~ N(0, D),  D = diag(σᵢ²),
# with C the tree correlation (tip covariance / tree height, drmTMB
# `drm_phylo_tip_covariance(correlation = TRUE)` ≡ `_phylo_correlation`) and
# σᵢ = exp(xσᵢᵀβσ) the fixed-effect residual scale. There is NO intercept–slope
# correlation: drmTMB's C++ adds one `exp(-2·log_sd_k)·uₖᵀQuₖ` term per field
# and never a cross term (the correlated branch there is the mu↔sigma q = 2
# cell only). The marginal stays exactly Gaussian, so the ML fit is the
# closed-form
#     y ~ N(Xβ, V),  V = D + σₐ² Z C Zᵀ + σ_b² Zₓ C Zₓᵀ,  Zₓ = diag(x) Z,
# which is drmTMB's Laplace objective evaluated exactly (Gaussian-linear).
# DENSE assembly (n×n), like `_fit_two_structured_gaussian`; a sparse/Woodbury
# spine is a follow-up. θ = [βμ; βσ; log σₐ; log σ_b].
function _fit_phylo_slope_gaussian(fam::Gaussian, y, Xμ, Xσ, gidx, G, C, xs, nmμ, nmσ,
                                   grp, var, g_tol; reml::Bool = false)
    n = length(y)
    length(xs) == n || error("drm: slope variable `$(var)` has $(length(xs)) rows, expected $n")
    pμ, pσ = size(Xμ, 2), size(Xσ, 2)
    Z = _structured_Z(gidx, G)          # n×G intercept indicator
    Zx = Z .* xs                        # n×G slope design: row i of Z scaled by xᵢ
    ZCZt_a = Z * C * Z'                 # constant building blocks (C fixed)
    ZCZt_b = Zx * C * Zx'

    function nll(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]; lσa = θ[pμ+pσ+1]; lσb = θ[pμ+pσ+2]
        ημ = Xμ * βμ; ησ = Xσ * βσ
        σa² = exp(2 * lσa); σb² = exp(2 * lσb)
        V = σa² .* ZCZt_a .+ σb² .* ZCZt_b
        @inbounds for i in 1:n
            V[i, i] += exp(2 * ησ[i])
        end
        # `check = false` + a large FINITE penalty: a line-search step into a
        # non-PD region must not throw nor return Inf (HagerZhang asserts finite).
        Vfac = cholesky(Symmetric(V); check = false)
        issuccess(Vfac) || return convert(eltype(θ), 1e18)
        r = y .- ημ
        quad = dot(r, Vfac \ r)
        return 0.5 * (logdet(Vfac) + quad) + 0.5 * n * log(2π)
    end

    # REML (exact for Gaussian): nll_ML + ½ logdet(Xμ′V⁻¹Xμ) − ½ pμ log(2π). Restriction from the
    # stacked QR of Z̃ = [σₐ Z F, σ_b Zₓ F] (F F′ = C), D = diag(σᵢ²).
    Fc = reml ? _psd_factor(C) : nothing
    ZFa = reml ? Z * Fc : nothing
    ZFb = reml ? Zx * Fc : nothing
    function nll_reml(θ)
        val = nll(θ)
        βσ = θ[pμ+1:pμ+pσ]
        σa = exp(θ[pμ+pσ+1]); σb = exp(θ[pμ+pσ+2])
        Z̃ = hcat(σa .* ZFa, σb .* ZFb)
        return _reml_add_restriction(val, _reml_xtvinvx_qr(Z̃, exp.(-(Xσ * βσ)), Xμ), pμ)
    end
    nll_opt = reml ? nll_reml : nll

    βμ0 = Xμ \ y; res0 = y - Xμ * βμ0
    s0 = std(res0)
    θ0 = zeros(pμ + pσ + 2)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(s0 / sqrt(3) + eps())              # balanced split: resid + 2 fields
    θ0[pμ+pσ+1] = log(s0 / sqrt(3) + eps())
    θ0[pμ+pσ+2] = log(s0 / sqrt(3) / (std(xs) + eps()) + eps())
    # Unit-free stationarity (DRModels.jl#1050, as PR #1044): not the iteration cap,
    # and the Newton step in SE units, not `g_converged` (absolute 1e-8), which a
    # rescaled predictor trips on the same stationary fit.
    present(start) = _present_search(nll_opt, something(start, θ0), g_tol)
    found = reml ? _reml_fit(() -> _fit_aireml_general(y, Xμ, Xσ, [_AITerm(gidx, G, ones(n), C), _AITerm(gidx, G, xs, C)]),
                             present, nll_reml) : present(nothing)
    θ̂, H, converged = found.theta, found.H, found.converged
    # `V` is assigned after the gradient call: the objective closure assigns an
    # outer `V`, which a Dual-valued call would otherwise leave in the fit.
    Vθ = _vcov_from_hessian(H)

    # :resd carries the two field SDs (log σₐ, log σ_b): the intercept field keyed
    # by the bare group name (the single-structured convention), the slope field
    # by `<group>:<x>` — drmTMB's `phylo(1 | g)` / `phylo(0 + x | g)` rows.
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ), :resd => (pμ+pσ+1):(pμ+pσ+2)]
    names = [:mu => nmμ, :sigma => nmσ, :resd => [String(grp), "$(grp):$(var)"]]
    means = Dict(:mu => Xμ * θ̂[1:pμ])
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:sigma => exp.(Xσ * θ̂[(pμ+1):(pμ+pσ)]))
    # Conditional field estimates (BLUPs) at θ̂: â = σₐ² C Zᵀ V⁻¹ r, b̂ = σ_b² C Zₓᵀ V⁻¹ r.
    blup = let
        βμ = θ̂[1:pμ]; βσ = θ̂[(pμ+1):(pμ+pσ)]
        σa² = exp(2 * θ̂[pμ+pσ+1]); σb² = exp(2 * θ̂[pμ+pσ+2])
        Vh = σa² .* ZCZt_a .+ σb² .* ZCZt_b
        ση² = exp.(2 .* (Xσ * βσ))
        @inbounds for i in 1:n
            Vh[i, i] += ση²[i]
        end
        Vinvr = _blup_vinv_r(Vh, y .- Xμ * βμ)
        a = σa² .* (C * (Z' * Vinvr))
        b = σb² .* (C * (Zx' * Vinvr))
        Dict(Symbol(grp) => a, Symbol("$(grp):$(var)") => b)
    end
    _flag_blup_unavailable!(scales, blup)
    haskey(scales, :cond_blup_unavailable) ||
        _record_cond_fit!(scales, Z * blup[Symbol(grp)] .+ Zx * blup[Symbol("$(grp):$(var)")])   # fitted-row modes for `fitted(fit)`
    fit = DrmFit(fam, blocks, names, θ̂, Vθ, -nll(θ̂), n, converged, means, obs, scales)
    fit = _withranef(_withnll(fit, reml ? _reml_fit_nll(nll_reml) : nll), blup)
    reml && return _withreml(fit, -nll_reml(θ̂), -nll(θ̂))
    return fit
end

# One STRUCTURED marker (phylo / relmat / animal, fixed correlation K) PLUS one
# or more ordinary scalar random effects `(1 | h)` / `(0 + x | h)` on the
# Gaussian mean (Arc 2 `structured_with_ordinary_bar`). This is the model
# drmTMB fits natively for e.g. `y ~ x + phylo(1 | sp, tree = tree) + (1 | h)`:
# every component is its OWN independent block (`src/drmTMB.cpp`: the ordinary
# bars are the `u_mu` block, N(0, exp(2 log_sd_mu)) iid per level; the marker
# is the `u_phylo` block, N(0, exp(2 log_sd_phylo) K)), and nothing couples
# them. Writing the ordinary bars as components with K = I,
#     yᵢ = xᵢᵀβ + Σ_k w_{k,i} u_{k, g_k(i)} + εᵢ,
#     u_k ~ N(0, σ_k² K_k),  u_k ⊥ u_l,  ε ~ N(0, D),  D = diag(exp(2 xσᵢᵀβσ)),
# the marginal is exactly Gaussian,
#     y ~ N(Xβ, V),  V = D + Σ_k σ_k² Z_k K_k Z_kᵀ,  Z_k[i, g_k(i)] = w_{k,i},
# so the ML fit is the closed form (drmTMB's Laplace objective is exact here).
# Before this route existed the dispatcher sent this formula to the
# single-structured fitter, which silently DROPPED every ordinary bar.
#
# `comps` is a vector of `(w, gidx, G, K, label)`: `w` the per-row design
# weight (ones for an intercept), `K === nothing` for an ordinary (identity)
# component. θ = [βμ; βσ; log σ_1 … log σ_m] in `comps` order, which the caller
# lays out in drmTMB's own order: ordinary bars first (formula order), the
# structured marker last. DENSE assembly (n×n), like
# `_fit_two_structured_gaussian`; a sparse/Woodbury spine is a follow-up.
function _fit_structured_ranef_gaussian(fam::Gaussian, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol;
                                        reml::Bool = false, sampling = nothing)
    n = length(y)
    pμ, pσ = size(Xμ, 2), size(Xσ, 2)
    m = length(comps)
    Zs = Matrix{Float64}[]
    ZKZt = Matrix{Float64}[]           # constant building blocks (every K fixed)
    for (w, gidx, G, K, _) in comps
        length(w) == n || error("drm: internal — component weight has $(length(w)) rows, expected $n")
        Z = _structured_Z(gidx, G) .* w
        push!(Zs, Z)
        push!(ZKZt, K === nothing ? Z * Z' : Z * K * Z')
    end
    const_2pi = 0.5 * n * log(2π)

    function nll(θ, restrict = false)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]
        ημ = Xμ * βμ; ησ = Xσ * βσ
        T = eltype(θ)
        V = sampling === nothing ? zeros(T, n, n) : Matrix{T}(sampling)
        for k in 1:m
            V .+= exp(2 * θ[pμ+pσ+k]) .* ZKZt[k]
        end
        @inbounds for i in 1:n
            V[i, i] += exp(2 * ησ[i])
        end
        # `check = false` + a large FINITE penalty: a line-search step into a
        # non-PD region must not throw nor return Inf (HagerZhang asserts finite).
        Vfac = cholesky(Symmetric(V); check = false)
        issuccess(Vfac) || return convert(T, 1e18)
        r = y .- ημ
        val = 0.5 * (logdet(Vfac) + dot(r, Vfac \ r)) + const_2pi
        restrict || return val
        return _reml_add_restriction(val, Symmetric(Xμ' * (Vfac \ Xμ)), pμ)
    end

    # REML (exact for Gaussian): nll_ML + ½ logdet(Xμ′V⁻¹Xμ) − ½ pμ log(2π), as in the other routes.
    ZFs = reml && sampling === nothing ? [c[4] === nothing ? Zs[k] : Zs[k] * _psd_factor(c[4]) for (k, c) in enumerate(comps)] : Zs
    function nll_reml(θ)
        # The diagonal-error QR and AI solvers cannot absorb off-diagonal sampling error.
        sampling === nothing || return nll(θ, true)
        Z̃ = reduce(hcat, [exp(θ[pμ+pσ+k]) .* ZFs[k] for k in 1:m])
        return _reml_add_restriction(nll(θ), _reml_xtvinvx_qr(Z̃, exp.(-(Xσ * θ[pμ+1:pμ+pσ])), Xμ), pμ)
    end

    βμ0 = Xμ \ y; res0 = y - Xμ * βμ0
    s0 = std(res0)
    θ0 = zeros(pμ + pσ + m)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(s0 / sqrt(m + 1) + eps())          # balanced split: resid + m components
    for (k, c) in enumerate(comps)
        θ0[pμ+pσ+k] = log(s0 / sqrt(m + 1) / (sqrt(mean(abs2, c[1])) + eps()) + eps())
    end
    # Unit-free stationarity (DRModels.jl#1050, as PR #1044): not the iteration cap,
    # and the Newton step in SE units, not `g_converged` (absolute 1e-8), which a
    # rescaled predictor trips on the same stationary fit.
    present(start) = _present_search(reml ? nll_reml : nll, something(start, θ0), g_tol)
    found = reml && sampling === nothing ? _reml_fit(() -> _fit_aireml_general(y, Xμ, Xσ, [_AITerm(c[2], c[3], c[1], c[4]) for c in comps]),
                             present, nll_reml) : present(nothing)
    θ̂, H, converged = found.theta, found.H, found.converged
    # `V` is assigned after the gradient call: the objective closure assigns an
    # outer `V`, which a Dual-valued call would otherwise leave in the fit.
    Vθ = _vcov_from_hessian(H)

    labels = [String(c[5]) for c in comps]
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ), :resd => (pμ+pσ+1):(pμ+pσ+m)]
    names = [:mu => nmμ, :sigma => nmσ, :resd => labels]
    means = Dict(:mu => Xμ * θ̂[1:pμ])
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:sigma => exp.(Xσ * θ̂[(pμ+1):(pμ+pσ)]))
    # Conditional estimates (BLUPs) at θ̂: û_k = σ_k² K_k Z_kᵀ V⁻¹ r.
    eta_rows = zeros(n)
    blup = let
        βμ = θ̂[1:pμ]; βσ = θ̂[(pμ+1):(pμ+pσ)]
        Vh = sampling === nothing ? zeros(n, n) : copy(sampling)
        for k in 1:m
            Vh .+= exp(2 * θ̂[pμ+pσ+k]) .* ZKZt[k]
        end
        ση² = exp.(2 .* (Xσ * βσ))
        @inbounds for i in 1:n
            Vh[i, i] += ση²[i]
        end
        Vinvr = _blup_vinv_r(Vh, y .- Xμ * βμ)
        out = Dict{Symbol,Vector{Float64}}()
        for k in 1:m
            σk² = exp(2 * θ̂[pμ+pσ+k])
            ZtVr = Zs[k]' * Vinvr
            K = comps[k][4]
            uk = K === nothing ? σk² .* ZtVr : σk² .* (K * ZtVr)
            out[Symbol(labels[k])] = uk
            eta_rows .+= Zs[k] * uk            # fitted-row modes (labels can repeat, so summed here)
        end
        out
    end
    _flag_blup_unavailable!(scales, blup)
    haskey(scales, :cond_blup_unavailable) || _record_cond_fit!(scales, eta_rows)   # for `fitted(fit)`
    fit = DrmFit(fam, blocks, names, θ̂, Vθ, -nll(θ̂), n, converged, means, obs, scales)
    fit = _withranef(_withnll(fit, reml ? _reml_fit_nll(nll_reml) : nll), blup)
    return reml ? _withreml(fit, -nll_reml(θ̂), -nll(θ̂)) : fit
end

# Router for one structured marker + ordinary bars on the Gaussian mean (see
# `_fit_structured_ranef_gaussian`). Builds the component list in drmTMB's
# order (ordinary bars in formula order, then the marker) and REFUSES, by name,
# every variant this route does not fit, so none of them can fall through to a
# fitter that drops a term. `:resd` labels: an ordinary `(1 | h)` is keyed by
# the bare group name `h` and `(0 + x | h)` by `h:x` (the multi-component
# `(1 | g)` convention); the marker is keyed by its bare group name (the
# single-structured convention). When an ordinary intercept shares the marker's
# grouping — `(1 | sp) + phylo(1 | sp)` — the ordinary one is keyed `sp_iid` so
# every `:resd` name (and `re_sd`/`vc`/`ranef` key) stays unique.
function _drm_gaussian_structured_plus_ranef(fam::Gaussian, structured, re, metav, y, Xμ, Xσ,
        nmμ, nmσ, data; K, A, tree, algorithm::Symbol, penalty, g_tol,
        reml::Bool = false, sampling = nothing, provider_index = nothing, slope = nothing)
    kind, sgrp = structured
    marker = "$(kind)(1 | $(sgrp))"
    metav === nothing ||
        throw(ArgumentError("drm: `$(marker)` with an ordinary random effect cannot also take " *
            "`meta_V(...)` on this route."))
    penalty === nothing ||
        throw(ArgumentError("drm: `penalty` is not wired for `$(marker)` combined with an " *
            "ordinary `(1 | g)` random effect; the penalized phylo fit is the marker-only route."))
    algorithm in (:auto, :gls, :lbfgs) ||
        throw(ArgumentError("drm: `algorithm = :$(algorithm)` is not implemented for " *
            "`$(marker)` combined with an ordinary random effect; this route is the dense " *
            "closed-form marginal only (use `algorithm = :auto`)."))
    kind === :spatial &&
        throw(ArgumentError("drm: `spatial(1 | $(sgrp))` (fixed median-distance range from `coords`) cannot " *
            "be combined with an ordinary random effect yet. Pass the fixed spatial covariance as " *
            "`relmat(1 | $(sgrp))` with `K = …` — the form drmTMB's bridge sends for native " *
            "`spatial(1 | site, coords = …)` — which this route fits together with `(1 | g)`."))
    n = length(y)
    comps = Tuple{Vector{Float64},Vector{Int},Int,Union{Nothing,Matrix{Float64}},String}[]
    for (rl, g) in re
        re_kind, var = _re_kind(rl)
        re_kind === :corr &&
            throw(ArgumentError("drm: a correlated `(1 + $(var) | $(g))` block cannot be combined " *
                "with `$(marker)` on this route; independent `(1 | $(g)) + (0 + $(var) | $(g))` " *
                "terms can."))
        re_kind === :intercept || _require_finite_data_column(data, var)
        w = re_kind === :intercept ? ones(n) : Float64.(getproperty(data, var))
        gidx, G = _group_index(getproperty(data, g); col = g)
        label = re_kind === :intercept ? (g === sgrp ? "$(g)_iid" : String(g)) : "$(g):$(var)"
        any(c -> c[5] == label, comps) &&
            throw(ArgumentError("drm: the random-effect term for `$(label)` appears twice in the " *
                "mean formula."))
        push!(comps, (w, gidx, G, nothing, label))
    end
    if kind === :phylo
        tree === nothing && error("phylo(1 | $sgrp) needs `tree = …`")
        phy = tree isa AbstractString ? augmented_phy(tree) : tree
        # Rows → tree leaves BY NAME / tip index (#482), never first-seen order.
        gidx = _phylo_mean_leaf_index(phy, getproperty(data, sgrp))
        push!(comps, (ones(n), gidx, phy.n_leaves, _phylo_correlation(phy), String(sgrp)))
    elseif provider_index !== nothing
        G = size(K, 1)
        push!(comps, (ones(n), provider_index, G, K, String(sgrp)))
        if slope !== nothing
            _require_finite_data_column(data, slope)
            w = Float64.(_table_column(data, slope))
            label = "$(sgrp):$(slope)"
            any(c -> c[5] == label, comps) && throw(ArgumentError("duplicate slope `$label`"))
            push!(comps, (w, provider_index, G, K, label))
        end
    else  # :relmat / :animal — K over the levels in first-seen order
        gidx, G = _group_index(getproperty(data, sgrp); col = sgrp)
        Kmat = _resolve_structured_matrix(kind, sgrp, G; K = K, A = A, tree = nothing, coords = nothing)
        # Symmetric(V) reads only one triangle after expansion to observation order.
        _checked_relmat_symmetric(Kmat, sgrp)
        push!(comps, (ones(n), gidx, G, Kmat, String(sgrp)))
    end
    return _fit_structured_ranef_gaussian(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol; reml, sampling)
end

# Coordinate-spatial structured intercept: K(ρ) = exp(-d/ρ) from site distances,
# with the range ρ estimated jointly (θ gains log σ_s and log ρ). NOT USED by `drm`
# since the fixed median-distance range was adopted (drmTMB's kernel); kept for reference. K depends on θ
# so it is rebuilt each evaluation; otherwise the closed-form marginal is as in
# `_fit_structured_gaussian`.
function _fit_spatial_gaussian(fam::Gaussian, y, Xμ, Xσ, gidx, G, coords, nmμ, nmσ, grp, g_tol)
    _require_finite_inputs(; coords=coords)
    n = length(y)
    pμ, pσ = size(Xμ, 2), size(Xσ, 2)
    # The spatial range is only identified with ≥2 distinct sites; a single level
    # (G=1) divides by G^2-G = 0, and coincident coordinates make every pairwise
    # distance 0 so meandist=0 seeds log(0) = -Inf, a non-finite optimiser start.
    G >= 2 || error("spatial(1 | $(grp)) needs at least 2 distinct sites; got G=$(G).")
    Ddist = [sqrt(sum(abs2, coords[k, :] .- coords[l, :])) for k in 1:G, l in 1:G]
    any(Ddist .> 0) ||
        error("spatial(1 | $(grp)): all site coordinates coincide; the spatial " *
              "range is not identified. Check for dropped coordinate variation.")
    meandist = sum(Ddist) / (G^2 - G)

    function nll(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]; lσs = θ[pμ+pσ+1]; lρ = θ[pμ+pσ+2]
        ημ = Xμ * βμ; ησ = Xσ * βσ
        σs² = exp(2 * lσs); ρ = exp(lρ)
        K = exp.(-Ddist ./ ρ) + 1e-8 * I           # exponential spatial correlation (+ jitter)
        Kfac = cholesky(Symmetric(K); check = false)
        issuccess(Kfac) || return convert(eltype(θ), 1e18)
        T = eltype(θ)
        S = zeros(T, G); C = zeros(T, G)
        rv = Vector{T}(undef, n); invDv = Vector{T}(undef, n)
        logdetD = zero(T)
        @inbounds for i in 1:n
            invD = exp(-2 * ησ[i]); r = y[i] - ημ[i]; k = gidx[i]
            rv[i] = r; invDv[i] = invD
            S[k] += invD; C[k] += r * invD; logdetD += 2 * ησ[i]
        end
        M = inv(Kfac) ./ σs² + Diagonal(S)
        Mfac = cholesky(Symmetric(M); check = false)
        issuccess(Mfac) || return convert(eltype(θ), 1e18)
        # Cancellation-free r′V⁻¹r (the #764/#835 class). The Woodbury form
        # r′D⁻¹r − C′M⁻¹C is a difference of two O(1/σ_e²) terms; with one record
        # per site it lost every digit as σ_e → 0 (measured: logLik off by 541
        # nats, BELOW the truth, at log σ_e = −20; test_cancellation_sweep.jl).
        # Same quantity as the penalised RSS at the conditional mode û = M⁻¹C:
        #   Σᵢ (rᵢ − û_{g(i)})²/Dᵢ + ‖L_K⁻¹û‖²/σ_s²   (every term ≥ 0),
        # with one refinement step on û re-formed from the observations.
        û = Mfac \ C
        grad_u = zeros(T, G)
        @inbounds for i in 1:n
            k = gidx[i]; grad_u[k] += (rv[i] - û[k]) * invDv[i]
        end
        û = û .+ Mfac \ (grad_u .- (Kfac \ û) ./ σs²)
        quad = sum(abs2, Kfac.L \ û) / σs²
        @inbounds for i in 1:n
            e = rv[i] - û[gidx[i]]
            quad += e * e * invDv[i]
        end
        logdetV = logdetD + G * log(σs²) + logdet(Kfac) + logdet(Mfac)
        return 0.5 * (logdetV + quad) + 0.5 * n * log(2π)
    end

    βμ0 = Xμ \ y; res0 = y - Xμ * βμ0
    θ0 = zeros(pμ + pσ + 2)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(std(res0) + eps())
    θ0[pμ+pσ+1] = log(std(res0) / 2 + eps())
    θ0[pμ+pσ+2] = log(max(meandist, eps()))   # meandist>0 by the G/coincidence guards
    res = Optim.optimize(nll, θ0, Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
    θ̂ = Optim.minimizer(res)
    H = ForwardDiff.hessian(nll, θ̂)
    # Unit-free stationarity (DRModels.jl#1050, as PR #1044): not the iteration cap,
    # and the Newton step in SE units, not `g_converged` (absolute 1e-8), which a
    # rescaled predictor trips on the same stationary fit.
    converged = !_optim_capped(res) &&
        _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    # `V` is assigned after the gradient call: the objective closure assigns an
    # outer `V`, which a Dual-valued call would otherwise leave in the fit.
    V = _vcov_from_hessian(H)

    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ),
        :resd => (pμ+pσ+1):(pμ+pσ+1), :range => (pμ+pσ+2):(pμ+pσ+2)]
    names = [:mu => nmμ, :sigma => nmσ, :resd => [String(grp)], :range => ["range"]]
    means = Dict(:mu => Xμ * θ̂[1:pμ])
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:sigma => exp.(Xσ * θ̂[(pμ+1):(pμ+pσ)]))
    return _withnll(DrmFit(fam, blocks, names, θ̂, V, -nll(θ̂), n, converged, means, obs, scales), nll)
end

# ===========================================================================
# SPARSE O(p) path for the SAME two-structured Gaussian model (#225 follow-up)
# ===========================================================================
# Same model as `_fit_two_structured_gaussian`:
#     y = Xβ + Z₁a₁ + Z₂a₂ + ε,  aₖ ~ N(0, σₖ²Cₖ),  ε ~ N(0, σ²I),
#     y ~ N(Xβ, V),   V = σ²I + σ₁² Z₁C₁Z₁ᵀ + σ₂² Z₂C₂Z₂ᵀ.
#
# The dense path assembles and factors the n×n V each evaluation — O(n³). This
# path NEVER forms V. It works with the AUGMENTED LATENT a = [a₁; a₂] (length
# m = m₁ + m₂) whose prior precision is BLOCK-SPARSE,
#     P(θ) = blockdiag(σ₁⁻² Q₁, σ₂⁻² Q₂),   Qₖ = Cₖ⁻¹ (sparse for tree / Ainv),
# and integrates a out EXACTLY via one sparse Cholesky of the m×m
#     H(θ) = P(θ) + ZᵀZ / σ²,   Z = [Z₁ Z₂].
#
# Marginal NLL (matrix-determinant lemma + Woodbury, exact — the Gaussian
# Laplace is exact, so the "inner mode" is a single linear solve â = H⁻¹ b):
#     logdet V = n logσ² − logdet P + logdet H,
#     rᵀV⁻¹r   = rᵀr/σ² − bᵀâ,   b = Zᵀr/σ²,  â = H⁻¹ b,
#     NLL = ½(logdet V + rᵀV⁻¹r) + ½ n log 2π.
#
# Analytic gradient (mirrors the q4 engine's logdet/Takahashi recipe). With
# u = V⁻¹r = (r − Zâ)/σ² and â = [â₁; â₂] = H⁻¹b = Σ Zᵀu (BLUPs):
#   ∂NLL/∂β   = −Xᵀu
#   ∂NLL/∂lσ  = ½(2n − 2 tr(H⁻¹ ZᵀZ)/σ²) − σ²‖u‖²
#   ∂NLL/∂lσₖ = ½(2mₖ − 2 tr(σₖ⁻²Qₖ H⁻¹)) − wₖᵀâₖ,  wₖ = Zₖᵀu
# where the traces are read off the Takahashi SELECTED INVERSE of H at the
# (sparse) pattern of ZᵀZ / Qₖ — never a dense m×m inverse.

# Build the n×m sparse incidence Z mapping each observation to its latent row,
# with per-observation weight `wts` (defaults to 1). A non-unit weight folds a
# diagonal rescaling of the latent into Z — used to convert the augmented tree
# COVARIANCE into the leaf CORRELATION (the dense path's parameterisation) by
# scaling each leaf's contribution by 1/√(leaf variance), which keeps Z sparse.
function _sparse_incidence(rows::AbstractVector{<:Integer}, n::Int, m::Int,
                           wts::AbstractVector{<:Real} = ones(n))
    return sparse(collect(1:n), collect(rows), Float64.(wts), n, m)
end

# tr(Sblock · Hinv) for Sblock = Qk placed at offset `off`, Hinv the selected
# inverse. Only entries of Hinv at Qk's pattern (⊆ L+Lᵀ) are read.
function _trace_block_selinv(Hinv::SparseMatrixCSC, Qk::SparseMatrixCSC, off::Int)
    s = 0.0
    rv = rowvals(Qk); nzv = nonzeros(Qk)
    Hcol = Hinv.colptr; Hrow = rowvals(Hinv); Hval = nonzeros(Hinv)
    @inbounds for jk in 1:size(Qk, 2)
        jH = jk + off
        for p in nzrange(Qk, jk)
            iH = rv[p] + off
            idx = _csc_rowidx(Hcol, Hrow, jH, iH)
            idx == -1 && continue
            s += nzv[p] * Hval[idx]
        end
    end
    return s
end

# tr(H⁻¹ ZᵀZ): ZᵀZ sparse and ⊆ H's pattern. Read selected-inverse entries.
function _trace_selinv_full(Hinv::SparseMatrixCSC, ZtZ::SparseMatrixCSC)
    s = 0.0
    rv = rowvals(ZtZ); nzv = nonzeros(ZtZ)
    Hcol = Hinv.colptr; Hrow = rowvals(Hinv); Hval = nonzeros(Hinv)
    @inbounds for j in 1:size(ZtZ, 2)
        for p in nzrange(ZtZ, j)
            idx = _csc_rowidx(Hcol, Hrow, j, rv[p])
            idx == -1 && continue
            s += nzv[p] * Hval[idx]
        end
    end
    return s
end

# One structured component for the spec-based sparse engine. `Q` is the SPARSE
# prior precision over the component's latent (m rows); `rows[i]` maps obs i to a
# latent row and `wts[i]` weights that obs's incidence; `logdetCprior =
# logdet(Q⁻¹) = −logdet Q` is the constant in the Woodbury logdet. `leaf_pos[t]`
# maps level/leaf t → latent row and `blup_scale[t]` rescales that level's BLUP
# (so per-level estimates read out of an AUGMENTED, covariance-parameterised
# latent match the leaf-CORRELATION model). `grp` names the grouping factor.
struct _StructComp
    Q::SparseMatrixCSC{Float64,Int}
    rows::Vector{Int}
    wts::Vector{Float64}
    m::Int
    logdetCprior::Float64
    leaf_pos::Vector{Int}
    blup_scale::Vector{Float64}
    grp::Symbol
end

# DENSE-correlation component: Qₖ = Cₖ⁻¹ (inverts the dense leaf correlation —
# the original #231 behaviour). Latent rows ARE the levels, so leaf_pos = 1:G,
# unit weights / BLUP scales.
function _dense_comp(gidx, G, C, grp::Symbol)
    ch = _checked_relmat_chol(C, grp)
    Q = dropzeros!(sparse(Symmetric(inv(ch))))
    logdetC = 2 * sum(log, diag(ch.U))
    rows = collect(Int, gidx)
    return _StructComp(Q, rows, ones(length(rows)), G, logdetC,
                       collect(1:G), ones(G), grp)
end

# END-TO-END SPARSE phylo component (#232): feed the root-conditioned augmented
# tree precision Q (O(p) nnz) DIRECTLY — no dense Ck, no dense inversion. The
# latent ã spans q = 2p−2 augmented nodes with prior precision Q (covariance
# Σ = Q⁻¹); obs attach at leaf nodes via leaf_pos.
#
# The dense `phylo(1|g)` path models the leaf CORRELATION C = D^{-1/2} Σ D^{-1/2}
# (D = diag of leaf variances). To match it EXACTLY while keeping the augmented
# precision sparse, reparametrise a_c = D^{-1/2} ã: the correlation effect on obs
# i becomes (1/√v_leaf(i)) · ã_leaf(i), i.e. a per-obs incidence WEIGHT
# 1/√v_leaf. The leaf variances v_t = (Q⁻¹)_{leaf,leaf} are read once from the
# Takahashi selected inverse of Q (O(p)). logdet(Σ) = −logdet(Q) is unchanged
# (the D-rescale lives in Z, not in the prior). Per-level BLUPs are scaled back
# by 1/√v_t.
function _phylo_aug_comp(gidx, G, tree, grp::Symbol)
    phy = tree isa AbstractString ? augmented_phy(tree) : tree
    phy.n_leaves == G ||
        error("phylo($grp): tree has $(phy.n_leaves) tips but `$grp` has $G levels")
    Q, leaf_pos, q = augmented_tree_precision(phy)
    Qs = dropzeros!(sparse(Symmetric(Q, :U)))   # symmetric, sparse, PD over kept nodes
    chQ = cholesky(Symmetric(Qs); check = false)
    issuccess(chQ) ||
        error("phylo($grp): root-conditioned augmented precision is not PD")
    logdetCprior = -logdet(chQ)                       # logdet(Σ) = logdet(Q⁻¹)
    # Leaf variances from the selected inverse of Q (diagonal entries are always
    # in the Takahashi pattern) — O(p), never forms a dense Q⁻¹.
    Qinv = takahashi_selinv(chQ)
    leaf_var = [Qinv[leaf_pos[t], leaf_pos[t]] for t in 1:G]
    inv_sd = [1.0 / sqrt(leaf_var[t]) for t in 1:G]   # D^{-1/2} per leaf
    rows = [leaf_pos[g] for g in gidx]                # obs → augmented leaf node
    wts = [inv_sd[g] for g in gidx]                   # incidence weight = 1/√v_leaf
    return _StructComp(Qs, rows, wts, q, logdetCprior, leaf_pos, inv_sd, grp)
end

# Spec-based sparse fitter for the two-structured Gaussian mean model. Integrates
# the augmented latent a = [a₁; a₂] via ONE sparse Cholesky of
#     H(θ) = blockdiag(σ₁⁻²Q₁, σ₂⁻²Q₂) + ZᵀWZ,   W = diag(σ⁻²) (the residual prec)
# reusing a SINGLE symbolic factorisation across all evaluations (cholesky! into a
# pre-analysed factor). `Xσ` carries the residual-scale design: `sigma ~ 1` ⇒
# homoscedastic (one logσ); `sigma ~ x` ⇒ D → diag (a logσ per row). logLik via
# det-lemma + Woodbury, variance-component gradient via Takahashi selected inverse.
function _fit_two_structured_gaussian_sparse_spec(fam::Gaussian, y, Xμ, Xσ,
                                                  comp1::_StructComp, comp2::_StructComp,
                                                  nmμ, nmσ, g_tol)
    n = length(y)
    pμ = size(Xμ, 2); pσ = size(Xσ, 2)
    Q1 = comp1.Q; Q2 = comp2.Q
    m1 = comp1.m; m2 = comp2.m; m = m1 + m2; off2 = m1
    Z1 = _sparse_incidence(comp1.rows, n, m1, comp1.wts)
    Z2 = _sparse_incidence(comp2.rows, n, m2, comp2.wts)
    Z = hcat(Z1, Z2)
    Xt = Matrix(Xμ')
    Xσt = Matrix(Xσ')
    logdetCprior1 = comp1.logdetCprior; logdetCprior2 = comp2.logdetCprior

    # ZᵀWZ at W = I gives the FIXED sparsity pattern of the data contribution; with
    # a heteroscedastic W only the VALUES move, so the union pattern of
    # H = blockdiag(Q1,Q2)+ZᵀWZ is CONSTANT across θ. We analyse it ONCE (the
    # `chol_ref` factor) and reuse that symbolic analysis via `cholesky!` (numeric
    # refactor only — no re-analysis). The `+ 0·H_template` term forces every
    # evaluation's H to carry the full analysed pattern; if a CHOLMOD pattern check
    # ever rejects the in-place update we fall back to a fresh `cholesky` (still
    # tree-sparse O(p)), so correctness never depends on the reuse succeeding.
    ZtZ_pat = dropzeros!(sparse(Symmetric(Z' * Z)))
    H_template = blockdiag(Q1, Q2) + ZtZ_pat
    Hzero = 0.0 .* H_template               # pattern carrier (all-structural-zero)
    chol_ref = Ref(cholesky(Symmetric(H_template); check = false))
    issuccess(chol_ref[]) ||
        error("sparse two-structured: template Cholesky failed (non-PD pattern)")

    # Square-root prior factors Bₖ (BₖᵀBₖ = Qₖ), for the QR evaluation below.
    Bsqrt1 = _prec_sqrt_factor(Q1); Bsqrt2 = _prec_sqrt_factor(Q2)

    # ZᵀWZ for a diagonal residual precision w (length n). Same nnz pattern as ZtZ_pat.
    function _ZtWZ(w)
        ZtW = Z' * Diagonal(w)
        return dropzeros!(sparse(Symmetric(ZtW * Z)))
    end

    function eval_all(βμ, βσ, lσ1, lσ2; want_grad::Bool)
        ησ = Xσ * βσ                       # log residual SD per row
        w = exp.(-2 .* ησ)                 # residual precision diag W
        σ1² = exp(2lσ1); σ2² = exp(2lσ2)
        r = y .- Xμ * βμ
        ZtWZ = _ZtWZ(w)
        H = blockdiag(Q1 ./ σ1², Q2 ./ σ2²) + ZtWZ + Hzero
        ch = try
            cholesky!(chol_ref[], H; check = false); chol_ref[]
        catch err
            err isa InterruptException && rethrow()   # a Ctrl-C must stop the fit (#1705)
            cholesky(Symmetric(H); check = false)
        end
        issuccess(ch) || return (1e18, Float64[], r, zeros(m), w, false)
        b = Z' * (w .* r)
        â = ch \ b
        # Cancellation-free r′V⁻¹r and logdet H (the #764/#835 class).
        # `rᵀWr − bᵀâ` is a difference of two O(1/σ²) terms, and with two
        # components the Cholesky pivots of H = P + ZᵀWZ are themselves such
        # differences (Schur complements), so as σ → 0 with one record per level
        # both lost every digit (measured: nll off by +4e-3 and −0.21 at
        # log σ = −16 / −18, test_cancellation_sweep.jl). The quadratic is the GMRF
        # penalised RSS at the mode (the gaussian_sparse_lss.jl form, every term
        # ≥ 0), with one refinement step on â. Once the residual precision
        # dominates the prior scale (κ = max w · max σₖ² > 1e5, where the Cholesky
        # route's error reaches ~1e-11) â and logdet H come instead from a sparse
        # QR of the stacked design [W^{1/2}Z; blockdiag(B₁/σ₁, B₂/σ₂)] (RᵀR = H
        # without squaring the condition number). Below κ the Cholesky values are
        # kept; the gradient keeps the Cholesky/Takahashi route throughout.
        Pâ(a) = vcat(Q1 * view(a, 1:m1) ./ σ1², Q2 * view(a, (m1+1):m) ./ σ2²)
        if maximum(w) * max(σ1², σ2²) > 1e5
            sw = sqrt.(w)
            Fq = qr(vcat(Diagonal(sw) * Z, blockdiag(Bsqrt1 ./ sqrt(σ1²), Bsqrt2 ./ sqrt(σ2²))))
            â = Fq \ vcat(sw .* r, zeros(m))
            logdetH = 2 * sum(log ∘ abs, diag(Fq.R))
        else
            â = â .+ ch \ (Z' * (w .* (r .- Z * â)) .- Pâ(â))
            logdetH = logdet(ch)
        end
        logdetP = -2 * (m1 * lσ1 + m2 * lσ2) - logdetCprior1 - logdetCprior2
        logdetD = -sum(log, w)             # logdet(D) = Σ 2 ησ = −Σ log w
        logdetV = logdetD - logdetP + logdetH
        res_lat = r .- Z * â
        quad = dot(res_lat, w .* res_lat) + dot(â, Pâ(â))
        nll = 0.5 * (logdetV + quad) + 0.5 * n * log(2π)
        isfinite(nll) || return (1e18, Float64[], r, â, w, false)
        want_grad || return (nll, Float64[], r, â, w, true)
        # u = V⁻¹ r = W(r − Zâ); ∂NLL/∂β = −Xᵀu.
        u = w .* (r .- Z * â)
        gβ = -(Xt * u)
        Hinv = takahashi_selinv(ch)
        # ∂NLL/∂βσ_j: D=diag(σ_i²), ∂logσ_i. ½(2·#rows·... ) with the residual trace.
        # tr(V⁻¹ ∂D/∂(2ησ_i)) − uᵢ² ∂(σ_i²). The residual log-det trace through H is
        # tr(H⁻¹ Zᵀ(∂W)Z) with ∂W/∂ησ_i = −2 w_i e_iᵀ. Collapsed per σ-covariate.
        # diag of V⁻¹ at row i: w_i − w_i (ZH⁻¹Zᵀ)_ii w_i = w_i − sᵢ, where
        # sᵢ = w_i² (Z Hinv Zᵀ)_ii. We need diag(Z Hinv Zᵀ).
        zHz = _diag_ZHinvZt(Hinv, comp1.rows, comp1.wts, comp2.rows, comp2.wts, off2, n)
        gβσ = zeros(pσ)
        @inbounds for i in 1:n
            vinv_ii = w[i] - w[i]^2 * zHz[i]          # (V⁻¹)_ii
            # ∂NLL/∂ησ_i = (V⁻¹)_ii σ_i² − u_i² σ_i², with σ_i² = 1/w_i ⇒
            #             = (V⁻¹)_ii / w_i − u_i² / w_i. Times design row.
            dη = vinv_ii / w[i] - (u[i]^2) / w[i]
            for k in 1:pσ
                gβσ[k] += Xσt[k, i] * dη
            end
        end
        trQ1 = _trace_block_selinv(Hinv, Q1, 0) / σ1²
        trQ2 = _trace_block_selinv(Hinv, Q2, off2) / σ2²
        w1pos = @view â[1:m1]; w2pos = @view â[off2+1:off2+m2]
        Zw = Z' * u                                   # = Σ Zᵀu (BLUP-conjugate)
        wv1 = @view Zw[1:m1]; wv2 = @view Zw[off2+1:off2+m2]
        glσ1 = 0.5 * (2 * m1 - 2 * trQ1) - dot(wv1, w1pos)
        glσ2 = 0.5 * (2 * m2 - 2 * trQ2) - dot(wv2, w2pos)
        grad = vcat(gβ, gβσ, glσ1, glσ2)
        # A finite nll can still pair with a non-finite gradient near a boundary
        # (overflowing residual precision, ill-conditioned selected-inverse).
        # LineSearches (HagerZhang) asserts both value and directional derivative
        # are finite, so fall back to the penalty region instead of emitting NaN/Inf.
        all(isfinite, grad) || return (1e18, Float64[], r, â, w, false)
        return (nll, grad, r, â, w, true)
    end

    # parameter layout: θ = [βμ(pμ); βσ(pσ); lσ1; lσ2]
    iβμ = 1:pμ; iβσ = (pμ+1):(pμ+pσ); il1 = pμ + pσ + 1; il2 = pμ + pσ + 2
    unpack(θ) = (θ[iβμ], θ[iβσ], θ[il1], θ[il2])
    nll_only(θ) = (p = unpack(θ); eval_all(p...; want_grad = false)[1])
    function fg!(F, Gout, θ)
        nll, grad, _, _, _, ok = eval_all(unpack(θ)...; want_grad = true)
        if Gout !== nothing
            ok ? copyto!(Gout, grad) : fill!(Gout, 0.0)
        end
        return nll
    end

    βμ0 = Xμ \ y; res0 = y - Xμ * βμ0
    s0 = std(res0)
    np = pμ + pσ + 2
    θ0 = zeros(np)
    θ0[iβμ] .= βμ0
    θ0[first(iβσ)] = log(s0 / sqrt(3) + eps())   # intercept of log σ; slopes start 0
    θ0[il1] = log(s0 / sqrt(3) + eps())
    θ0[il2] = log(s0 / sqrt(3) + eps())
    od = Optim.NLSolversBase.only_fg!(fg!)
    res = Optim.optimize(od, θ0, Optim.LBFGS(), Optim.Options(g_tol = g_tol))
    θ̂ = Optim.minimizer(res)

    grad_at(θ) = eval_all(unpack(θ)...; want_grad = true)[2]
    Hmat = zeros(np, np)
    hstep = 1e-6
    hess_ok = true
    for k in 1:np
        θp = copy(θ̂); θm = copy(θ̂)
        step = hstep * max(abs(θ̂[k]), 1.0)
        θp[k] += step; θm[k] -= step
        gp = grad_at(θp); gm = grad_at(θm)
        # `eval_all` returns an EMPTY gradient when the nll or gradient is not
        # finite (its boundary fallback); a FD probe off a boundary optimum can
        # land there. Report no vcov (the NaN convention below), don't crash.
        if isempty(gp) || isempty(gm)
            hess_ok = false
            break
        end
        Hmat[:, k] .= (gp .- gm) ./ (2 * step)
    end
    Hmat .= 0.5 .* (Hmat .+ Hmat')
    # #956: guarded constructor (an indefinite FD Hessian is no longer inverted).
    V = hess_ok ? _vcov_from_fd_hessian(Hmat; context = "two-structured Gaussian") :
        fill(NaN, np, np)
    # Unit-free stationarity (DRModels.jl#1050, as PR #1044): not the iteration cap,
    # and the Newton step in SE units, not `g_converged` (absolute 1e-8). The
    # analytic gradient and the FD Hessian above are the ones this route already
    # uses; an unusable Hessian is not converged.
    converged = hess_ok && !_optim_capped(res) &&
        _unitfree_converged(Hmat, grad_at(θ̂))

    grp1 = comp1.grp; grp2 = comp2.grp
    blocks = [:mu => iβμ, :sigma => iβσ, :resd => (il1):(il2)]
    names = [:mu => nmμ, :sigma => nmσ, :resd => [String(grp1), String(grp2)]]
    means = Dict(:mu => Xμ * θ̂[iβμ])
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:sigma => exp.(Xσ * θ̂[iβσ]))
    blup = let v = eval_all(unpack(θ̂)...; want_grad = false)
        â = v[4]
        # Read per-LEVEL BLUPs out of the (possibly augmented) latent, rescaling
        # by blup_scale (= 1/√v_leaf for the correlation-matched phylo latent).
        a1 = Float64[comp1.blup_scale[t] * â[comp1.leaf_pos[t]] for t in eachindex(comp1.leaf_pos)]
        a2 = Float64[comp2.blup_scale[t] * â[off2+comp2.leaf_pos[t]] for t in eachindex(comp2.leaf_pos)]
        Dict(grp1 => a1, grp2 => a2)
    end
    return _withranef(_withnll(DrmFit(fam, blocks, names, θ̂, V, -nll_only(θ̂), n,
        converged, means, obs, scales), nll_only), blup)
end

# Sparse square-root factor B of a sparse SPD precision Q (BᵀB = Q): with the
# CHOLMOD factorisation Q[p, p] = LLᵀ, B = Lᵀ·Π where Π a = a[p].
function _prec_sqrt_factor(Q::SparseMatrixCSC)
    F = _pd_chol_or_throw(Q, "a structured-component precision Q")
    return sparse(sparse(F.L)'[:, invperm(F.p)])
end

# diag(Z H⁻¹ Zᵀ) where Z rows map obs → augmented latent with per-obs weights
# (wts1/wts2). Hinv is the Takahashi selected inverse (diagonal entries are always
# in its pattern). Used only by the `sigma ~ x` (heteroscedastic) gradient.
function _diag_ZHinvZt(Hinv::SparseMatrixCSC, rows1, wts1, rows2, wts2, off2, n)
    Hcol = Hinv.colptr; Hrow = rowvals(Hinv); Hval = nonzeros(Hinv)
    out = zeros(n)
    @inbounds for i in 1:n
        # obs i hits latent row r1 (comp1, weight w1) and r2+off2 (comp2, weight
        # w2); (ZH⁻¹Zᵀ)_ii = w1²(H⁻¹)_{r1,r1} + w2²(H⁻¹)_{r2,r2} + 2 w1 w2 (H⁻¹)_{r1,r2}.
        a = rows1[i]; bcol = rows2[i] + off2
        w1 = wts1[i]; w2 = wts2[i]
        ia = _csc_rowidx(Hcol, Hrow, a, a); out[i] += ia == -1 ? 0.0 : w1^2 * Hval[ia]
        ib = _csc_rowidx(Hcol, Hrow, bcol, bcol); out[i] += ib == -1 ? 0.0 : w2^2 * Hval[ib]
        iab = _csc_rowidx(Hcol, Hrow, max(a, bcol), min(a, bcol))
        out[i] += iab == -1 ? 0.0 : 2 * w1 * w2 * Hval[iab]
    end
    return out
end

# Resolve ONE structured marker to a sparse `_StructComp` for the end-to-end
# sparse engine. A phylo component feeds the augmented tree precision DIRECTLY
# (O(p), no dense Ck inversion, #232); relmat/animal use the user-supplied dense
# relatedness matrix with Qk = K⁻¹ (the matrix IS the input — no tree to exploit).
function _sparse_struct_comp(kind::Symbol, grp::Symbol, G::Int, gidx;
                             K, A, tree)
    if kind === :phylo
        tree === nothing && error("phylo(1 | $grp) needs `tree = …`")
        return _phylo_aug_comp(gidx, G, tree, grp)
    elseif kind === :relmat
        K === nothing && error("relmat(1 | $grp) needs `K = …`")
        return _dense_comp(gidx, G, _finite_user_matrix(K, "K"), grp)
    elseif kind === :animal
        A === nothing && error("animal(1 | $grp) needs the relatedness matrix `A = …`")
        return _dense_comp(gidx, G, _finite_user_matrix(A, "A"), grp)
    else
        error("the sparse two-structured path supports phylo / relmat / animal " *
              "components (got $kind for `$grp`)")
    end
end

# Backward-compatible entry (#231 signature): two DENSE leaf correlations,
# homoscedastic residual (`sigma ~ 1`). Builds dense-C specs and delegates.
function _fit_two_structured_gaussian_sparse(fam::Gaussian, y, Xμ, gidx1, G1, C1,
                                             gidx2, G2, C2, nmμ, grp1, grp2, g_tol)
    n = length(y)
    Xσ = ones(n, 1)
    comp1 = _dense_comp(gidx1, G1, C1, grp1)
    comp2 = _dense_comp(gidx2, G2, C2, grp2)
    fit = _fit_two_structured_gaussian_sparse_spec(fam, y, Xμ, Xσ, comp1, comp2,
                                                   nmμ, ["(Intercept)"], g_tol)
    # #231 reported the residual under :resid and used :sigma in scales; map the
    # homoscedastic intercept back to the historical block names for compatibility.
    return _remap_resid_block(fit)
end

# The #231 entry exposed blocks [:mu,:resid,:resd]; the spec engine exposes
# [:mu,:sigma,:resd]. For the homoscedastic wrapper, rename :sigma → :resid so the
# existing accessors/tests (which read `:resid => ["residual"]`) are unchanged.
function _remap_resid_block(fit::DrmFit)
    blocks = [k === :sigma ? (:resid => v) : (k => v) for (k, v) in fit.blocks]
    names = [k === :sigma ? (:resid => ["residual"]) : (k => v) for (k, v) in fit.coefnames]
    return DrmFit(fit.family, blocks, names, fit.theta, fit.vcov, fit.loglik,
                  fit.nobs, fit.converged, fit.means, fit.obs, fit.scales,
                  fit.formula, fit.nll, fit.nllgrad, fit.ranef,
                  fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal)
end

# Invert the full precision before selecting levels. Inverting Q[observed,observed]
# would condition on the absent effects instead of integrating them out.
function _relmat_provider(data, grp, K, Q, ids)
    (K === nothing) != (Q === nothing) ||
        throw(ArgumentError("drm: supply exactly one of `K` and `Q` for relmat"))
    input = something(K, Q)
    name = K === nothing ? "Q" : "K"
    if ids === nothing
        ids = if !(input isa AbstractMatrix) && Tables.istable(input)
            Tables.columnnames(Tables.columns(input))
        else
            unique(_group_key.(_table_column(data, grp)))
        end
    end
    any(ismissing, ids) && throw(ArgumentError("drm: missing relmat label"))
    labels = string.(_group_key.(collect(ids)))
    allunique(labels) || throw(ArgumentError("drm: relmat labels must be unique"))
    M = _finite_user_matrix(input, name)
    size(M) == (length(labels), length(labels)) ||
        throw(ArgumentError("drm: supply one label per row and column of `$name`"))
    factor = _checked_relmat_chol(M, grp)
    return Q === nothing ? M : Matrix(inv(factor)), labels
end

function _relmat_indices(labels, levels, grp)
    pos = Dict(label => i for (i, label) in enumerate(labels))
    return map(levels) do level
        get(pos, string(_group_key(level))) do
            throw(ArgumentError("drm: level `$level` of `$grp` has no relmat row"))
        end
    end
end

function _fit_relmat_sampling(f, fam, data, grp, K, labels, V, method, algorithm, g_tol)
    _drm_entry_guard(f, fam, data; K)
    _ctl_require_default_route(fam, false, "dense sampling covariance")
    method in (:ML, :REML) || throw(ArgumentError("drm: use :ML or :REML"))
    rhs = Dict(f.forms)
    fixed, re, meta, marker, _, _, slope =
        _split_ranef(rhs[:mu]; allow_relmat_intercept_slope=true)
    scale, sre, smeta, smarker = _split_ranef(rhs[:sigma])
    paired = smarker === (:relmat, grp) && isempty(re) && slope === nothing &&
        length(_collect_structured(rhs[:sigma])) == 1
    (length(f.forms) == 2 && marker == (:relmat, grp) &&
     length(_collect_structured(rhs[:mu])) == 1 && meta === nothing &&
     isempty(sre) && smeta === nothing && (smarker === nothing || paired)) ||
        throw(ArgumentError("drm: use one relmat mean term with fixed sigma predictors or matching relmat intercepts"))

    cols = Tables.columntable(data)
    keep = _formula_response_observed_mask(f, cols)
    n = length(keep)
    V === nothing || (V isa AbstractMatrix && size(V) == (n, n)) ||
        throw(ArgumentError("drm: `V` needs one row and column per observation"))
    # The sampling matrix follows observations by position. Group effects still
    # use the full provider, even for a level with no measured response.
    predictors = union(_predictor_columns(f), [grp], last.(re))
    slope === nothing || push!(predictors, slope)
    for (lhs, _) in re
        append!(predictors, StatsModels.termvars(lhs))
    end
    for col in unique(predictors)
        haskey(cols, col) || throw(ArgumentError("drm: missing column `$col`"))
        keep .&= map(v -> !(ismissing(v) || (v isa AbstractFloat && isnan(v))), cols[col])
    end
    any(keep) || throw(ArgumentError("drm: no complete observations for relmat"))
    if !all(keep)
        _warn_dropped_response("drm: dropped $(count(!, keep)) of $n incomplete rows and their sampling covariances")
        _drop_scope_weight_rows!(keep)
        cols = _subset_rows_narrowed(cols, keep)
    end
    _ctl_refuse_cut_weights()
    all(isone, _ctl_weights(count(keep))) || throw(ArgumentError(
        "drm: weights cannot be combined with a full sampling covariance"))
    sampling = if V === nothing
        zeros(count(keep), count(keep))
    else
        S = _require_symmetric_finite_covariance(V[keep, keep], "sampling covariance V")
        _require_meta_V_variances(diag(S), "V")
        eigmin(Symmetric(S)) >= -sqrt(eps(Float64)) * maximum(abs, S) ||
            throw(ArgumentError("drm: `V` must be positive semidefinite"))
        S
    end
    index = _relmat_indices(labels, cols[grp], grp)
    y, Xμ, nmμ = _design(f.response, fixed, cols; schema_cache=f.schema_cache, schema_key=:mu)
    _, Xσ, nmσ = _design(f.response, scale, cols; schema_cache=f.schema_cache, schema_key=:sigma)
    size(Xσ, 2) > 0 || throw(ArgumentError("drm: sigma needs at least one fixed effect"))
    method === :REML && !_is_intercept_design(Xσ) &&
        throw(ArgumentError("drm: REML with relmat on the mean and dense V requires sigma ~ 1"))
    _check_fixed_design_rank((:mu, Xμ, nmμ), (:sigma, Xσ, nmσ))
    if paired
        method === :ML && algorithm === :auto || throw(ArgumentError(
            "drm: matching relmat mean and scale intercepts require ML and algorithm = :auto"))
        return _withformula(_fit_relmat_pair(fam, y, Xμ, Xσ, nmμ, nmσ, grp, K, index, sampling, g_tol), f)
    end
    fit = _drm_gaussian_structured_plus_ranef(fam, marker, re, nothing, y, Xμ, Xσ,
        nmμ, nmσ, cols; K, A=nothing, tree=nothing, algorithm, penalty=nothing,
        g_tol, reml=method === :REML, sampling, provider_index=index, slope)
    return _withformula(fit, f)
end

# Conditional observation covariance S = V + diag(exp(2η)). With t = S⁻¹r,
# the log-scale score of the negative log density is exp(2η) .* (diag(S⁻¹) - t²).
# Differentiate it before projecting the two scores onto the whitened fields.
function _relmat_pair_joint(v, deriv, r0, eta0, M, D, sampling)
    r = r0 - M * v
    e = exp.(2 .* (eta0 + D * v))
    S = cholesky(Symmetric(sampling + Diagonal(e)); check=false)
    if !issuccess(S) || !all(isfinite, e)
        return Inf, fill(NaN, length(v)), zeros(length(v), length(v))
    end
    t = S \ r
    value = (length(r)*log(2π) + logdet(S) + dot(r, t) + dot(v, v)) / 2
    deriv || return value, nothing, nothing
    P = inv(S)
    ge = e .* (diag(P) .- t.^2)
    gradient = v - M' * t + D' * ge
    cross = M' * (P .* (2 .* e .* t)') * D
    Hscale = Diagonal(2 .* ge) + 2 .* (e * e') .* P .* (2 .* (t * t') .- P)
    H = I + M' * P * M + cross + cross' + D' * Hscale * D
    return value, gradient, H
end

function _fit_relmat_pair(fam, y, Xμ, Xσ, nmμ, nmσ, grp, K, index, sampling, g_tol)
    n, p = size(Xμ)
    s = p+1:p+size(Xσ, 2)
    G = size(K, 1)
    2G <= _GSL_MAX_LATENT || throw(ArgumentError("drm: too many levels for dense relmat Laplace"))
    L = Matrix(cholesky(Symmetric(K)).L)
    Z = L[index, :]
    function joint(θ)
        r0 = y - Xμ * θ[1:p]
        eta0 = Xσ * θ[s]
        M = exp(θ[end-1]) .* hcat(Z, zeros(n, G))
        ρ = _GLSP_COR_CAP * tanh(θ[end-2])
        D = exp(θ[end]) .* hcat(ρ .* Z, sqrt(1 - ρ^2) .* Z)
        return (v, deriv) -> _relmat_pair_joint(v, deriv, r0, eta0, M, D, sampling)
    end

    # One Newton update at the mode supplies its implicit first derivative
    # for the log determinant, as in the Gaussian sigma SD fitter.
    function laplace(θ, mode)
        evaluate = joint(θ)
        _, g, H = evaluate(mode, true)
        v = mode - cholesky(Symmetric(H)) \ g
        value, _, Hv = evaluate(v, true)
        return value + logdet(cholesky(Symmetric(Hv))) / 2
    end
    function fg(θ, start, grad)
        evaluate = joint(θ)
        isfinite(first(evaluate(start, false))) ||
            return grad ? (1e18, fill(NaN, length(θ)), start, false) : (1e18, start, false)
        v, ok = _gsl_mode(evaluate, start)
        value, _, H = evaluate(v, true)
        if !ok || !isfinite(value) || !isposdef(Symmetric(H))
            return grad ? (1e18, fill(NaN, length(θ)), v, false) : (1e18, v, false)
        end
        ll = value + logdet(cholesky(Symmetric(H))) / 2
        grad || return ll, v, true
        g = ForwardDiff.gradient(t -> laplace(t, v), θ)
        return ll, g, v, all(isfinite, g)
    end
    β = Xμ \ y
    initial = log(std(y - Xμ * β) / sqrt(2) + eps())
    # The shared optimizer applies boundary polishing to the final log SD.
    θ0 = [β; initial; zeros(length(s)-1); 0.0; initial; log(0.3)]
    θhat, minimum_nll, conv, vc, nll, grad! = _ordinary_laplace_optimize(
        fg, θ0, n, 2G, g_tol; se=true, context="Gaussian relmat mean and scale")
    # Distinct names keep the dual-valued Newton update local to laplace().
    cold, mode, ok = fg(θhat, zeros(2G), false)
    ok && abs(cold - minimum_nll) < 1e-6 || (conv = false)
    ρhat = _GLSP_COR_CAP * tanh(θhat[end-2])
    u = exp(θhat[end-1]) .* (L * mode[1:G])
    b = exp(θhat[end]) .* (L * (ρhat .* mode[1:G] + sqrt(1 - ρhat^2) .* mode[G+1:end]))
    q = length(θhat)
    blocks = [:mu => 1:p, :sigma => s, :cor => (q-2):(q-2), :resd => (q-1):q]
    names = [:mu => nmμ, :sigma => nmσ, :cor => ["cor(mu, sigma | $grp)"],
             :resd => [String(grp), "$(grp)_logsigma"]]
    means = Dict(:mu => Xμ * θhat[1:p])
    eta = Xσ * θhat[s]
    scales = Dict(:sigma => exp.(eta + b[index]), :sigma_fixed => exp.(eta),
                  :sigma_random_effect => b, :sigma_group_index => Float64.(index))
    _record_cond_fit!(scales, u[index])
    fit = DrmFit(fam, blocks, names, θhat, vc, -minimum_nll, n, conv, means, Dict(:mu => y), scales)
    effects = Dict(grp => u, Symbol(grp, "_logsigma") => b)
    return _withranef(_withmarginal(_withnll(fit, nll, grad!), :Laplace), effects)
end
