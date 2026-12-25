# Gaussian ordinary correlated block of three or four coefficients with
# coefficient-specific SD formulas (design: DESIGN-gaussian-q3q4.md):
#   y ~ x + z + (1 + x + z | g),  sd(g, coef(intercept)) ~ w, sd(g, coef(x)) ~ w, …
# b_g ~ N(0, D(w_g) R D(w_g)), exact marginal y_g ~ N(X_g β, S_g + U_g Σ_g U_g'),
# R from TMB's UNSTRUCTURED_CORR_t map (unit-diagonal lower L, row-major free
# entries, R = scale(L L')), so `theta` matches native drmTMB's `theta_re_cov`.
# Evaluated per group by the q×q Woodbury form: no n×n matrix.

# `(1 + x + z | g)` lhs → [:x, :z]; nothing when the lhs is not an
# intercept-plus-one-or-more-numeric-variable block (q = 2 is the ordinary
# `(1 + x | g)` case: the same machinery with q = 2). `_re_kind` stays q ≤ 2.
function _re_multi_corr_vars(lhs)
    (lhs isa FunctionTerm && lhs.f === (+)) || return nothing
    consts = filter(t -> t isa ConstantTerm, lhs.args)
    vars = filter(t -> t isa Term, lhs.args)
    (length(consts) == 1 && only(consts).n == 1 && length(vars) ≥ 1 &&
     length(vars) + 1 == length(lhs.args)) || return nothing
    return Symbol[v.sym for v in vars]
end

# Unit-diagonal lower factor L(θ) (TMB `UNSTRUCTURED_CORR_t`) → Cholesky factor
# of the correlation matrix, `Lc` with `Lc Lc' = R`.
function _q34_corr_chol(θ::AbstractVector{T}, q::Int) where {T}
    q >= 1 || throw(ArgumentError("Gaussian correlation: dimension must be positive"))
    npair = widen(q) * (q - 1) ÷ 2
    length(θ) == npair || throw(DimensionMismatch(
        "Gaussian correlation: expected $npair free parameters for dimension $q, got $(length(θ))"))
    Base.require_one_based_indexing(θ)
    all(x -> x isa Real && isfinite(x), θ) || throw(ArgumentError(
        "Gaussian correlation: free parameters must be finite real numbers"))
    # Integer matrix multiplication can silently wrap before the row-norm
    # checks. Keep floating-point and AD element types on their native path.
    if T <: Integer || T <: Rational
        return _q34_corr_chol(float.(θ), q)
    end
    L = zeros(T, q, q)
    k = 0
    for i in 1:q
        L[i, i] = one(T)
        for j in 1:(i-1)
            k += 1
            L[i, j] = θ[k]
        end
    end
    Σ0 = L * L'
    # Keep the original arithmetic for ordinary parameters. A finite free
    # parameter can still overflow when squared; rescale only affected rows.
    if any(i -> !isfinite(Σ0[i, i]), 1:q)
        for i in 1:q
            isfinite(Σ0[i, i]) && continue
            row = view(L, i, 1:i)
            scale = maximum(abs, row)
            row ./= scale
            Σ0[i, i] = sum(abs2, row)
        end
    end
    all(i -> isfinite(Σ0[i, i]) && Σ0[i, i] > 0, 1:q) || throw(ArgumentError(
        "Gaussian correlation: invalid row norm"))
    d = [inv(sqrt(Σ0[i, i])) for i in 1:q]
    # Rows of L scaled by 1/√Σ0_ii give a factor of R (R = S^-1/2 L L' S^-1/2).
    return d .* L
end
function _q34_corr_from_theta(θ::AbstractVector)
    # Infer q exactly from m = q(q - 1)/2. Widen before multiplying:
    # floating-point inversion can round a nontriangular length to an integer.
    m = length(θ)
    discriminant = 1 + 8 * widen(m)
    root = isqrt(discriminant)
    root * root == discriminant && isodd(root) || throw(DimensionMismatch(
        "Gaussian correlation: $m free parameters do not form a triangular length"))
    return _q34_corr_from_theta(θ, Int((1 + root) ÷ 2))
end

function _q34_corr_from_theta(θ::AbstractVector, q::Int)
    q >= 1 || throw(ArgumentError("Gaussian correlation: dimension must be positive"))
    npair = widen(q) * (q - 1) ÷ 2
    length(θ) == npair || throw(DimensionMismatch(
        "Gaussian correlation: expected $npair free parameters for dimension $q, got $(length(θ))"))
    Base.require_one_based_indexing(θ)
    all(x -> x isa Real && isfinite(x), θ) || throw(ArgumentError(
        "Gaussian correlation: free parameters must be finite real numbers"))
    Lc = _q34_corr_chol(Vector{Float64}(θ), q)
    return Lc * Lc'
end

function _drm_gaussian_ordinary_q34_sd(f::DrmFormula, fam::Gaussian, sdpp, re, multi,
                                       structured, structured_sigma, sigma_re, metav,
                                       has_missing_response, y, Xμ, Xσ, nmμ, nmσ, data,
                                       g_tol, method, algorithm)
    isempty(sdpp) && structured === nothing && structured_sigma === nothing &&
        isempty(sigma_re) && metav === nothing && length(re) == 1 || throw(ArgumentError(
        "drm: a Gaussian ordinary `(1 + x + z | g)` block with `sd()` formulas must be the only " *
        "random-effect term (no other ordinary, structured, `sigma` or `meta_V` terms)."))
    (_, grp) = re[1]
    length(multi) == 1 && multi[1] !== nothing || throw(ArgumentError(
        "drm: expected one intercept-plus-slopes correlated block."))
    vars = multi[1]
    (vars isa AbstractVector || vars isa Tuple) &&
        all(v -> v isa Symbol && v !== :intercept, vars) && allunique(vars) || throw(ArgumentError(
        "drm: correlated-block slopes must have unique symbolic names distinct from the intercept."))
    q = 1 + length(vars)
    q in (2, 3, 4) || throw(ArgumentError(
        "drm: Gaussian `sd()` regression on a correlated block supports 2 to 4 coefficients " *
        "(got $q); use independent terms or a smaller block."))
    length(unique(vars)) == length(vars) || throw(ArgumentError(
        "drm: repeated coefficient in `(1 + $(join(vars, " + ")) | $grp)`."))
    members = Symbol[:intercept; vars]
    has_missing_response && throw(ArgumentError(
        "drm: Gaussian correlated-block SD regression requires observed responses; remove incomplete rows first."))
    algorithm === :auto || throw(ArgumentError(
        "drm: `algorithm = :$algorithm` is not implemented for Gaussian correlated-block SD regression."))
    targets = _sd_target_parts(f)
    reml = method === :REML
    reml && _gaussian_block_reml_gate(targets, Xμ, Xσ, "a Gaussian correlated block `(1 + … | $grp)`")
    all(item -> item.target.level === :iid && item.target.group === grp &&
        item.target.dpar === :mu && item.target.block === nothing, targets) ||
        throw(ArgumentError("drm: Gaussian correlated-block SD regression requires ordinary " *
            "mean targets `sd($grp, coef(…)) ~ …` on the block's grouping."))
    chosen = [item.target.member for item in targets]
    all(m -> m isa Symbol && m in members, chosen) || throw(ArgumentError(
        "drm: every `sd($grp, coef(…))` target in a correlated block must name a block " *
        "coefficient exactly (one of $(join(members, ", ")))."))
    length(unique(chosen)) == length(chosen) || throw(ArgumentError(
        "drm: each coefficient of the block takes at most one `sd($grp, coef(…))` formula."))
    allowed = Set(vcat([:mu, :sigma], [item.key for item in targets]))
    all(first(pair) in allowed for pair in f.forms) || throw(ArgumentError(
        "drm: Gaussian correlated-block SD regression supports only `mu`, `sigma` and the SD formulas."))
    gidx, G = _group_index(getproperty(data, grp); col = grp)
    n = length(y)
    U = ones(Float64, n, q)
    for (k, v) in enumerate(vars)
        _require_finite_data_column(data, v)
        U[:, k+1] = Float64.(getproperty(data, v))
    end
    Zgs = Matrix{Float64}[]; nmsds = Vector{String}[]; blocks = Symbol[]
    for m in members
        idx = findfirst(==(m), chosen)
        if idx === nothing
            push!(Zgs, ones(G, 1)); push!(nmsds, ["(Intercept)"])
            push!(blocks, _sd_target_block((group = grp, level = :iid, member = m,
                                            dpar = :mu, block = nothing); disambiguate = true))
        else
            item = targets[idx]
            Zg, nm = _sd_group_design(f.response, item.rhs, data, gidx, G, grp;
                                      schema_cache = f.schema_cache, schema_key = item.key)
            _q34_check_sd_design(Zg, G, nm)
            size(Zg, 2) ≤ G && rank(Zg) == size(Zg, 2) || throw(ArgumentError(
                "drm: Gaussian SD target `coef($m)` has a rank-deficient group-level design."))
            push!(Zgs, Matrix{Float64}(Zg)); push!(nmsds, nm)
            push!(blocks, _sd_target_block(item.target; disambiguate = true))
        end
    end
    return _fit_gaussian_ordinary_q34_sd(fam, y, Xμ, Xσ, U, Zgs, gidx, G, nmμ, nmσ,
                                         nmsds, blocks, members, grp, g_tol; reml)
end

# Shared REML admission rule for the Gaussian correlated-block routes (single block q = 2..4,
# and a block beside crossed intercepts). The restriction term is exact for every shape here
# (the marginal is Gaussian-linear in `beta_mu`), but drmTMB 0.8.1 admits REML on these blocks
# only without `sd()` formulas and with a constant residual scale (measured on the 3008-cell
# gap map, 2026-11-09: every `sd-one` / `sd-z` / `sd-first` REML cell of these shapes is
# refused by R), so the same two cases stay refused here rather than ship an untested route.
function _gaussian_block_reml_gate(targets, Xμ, Xσ, what::AbstractString)
    isempty(targets) || throw(ArgumentError(
        "drm: method = :REML is not implemented for $what together with `sd()` formulas: " *
        "drmTMB refuses this combination too, and no restricted objective is validated for it. " *
        "Use method = :ML, or drop the `sd()` formulas for REML."))
    size(Xσ, 2) == 1 || throw(ArgumentError(
        "drm: method = :REML for $what requires a constant residual scale (`sigma ~ 1`); " *
        "a `sigma` predictor is not validated against drmTMB there. Use `sigma ~ 1` or method = :ML."))
    Xμ isa AbstractMatrix && Xσ isa AbstractMatrix || throw(DimensionMismatch(
        "drm: REML fixed-effect designs must be matrices."))
    Base.require_one_based_indexing(Xμ, Xσ)
    size(Xμ, 1) == size(Xσ, 1) || throw(DimensionMismatch(
        "drm: REML mean and residual-scale designs must have the same number of rows."))
    size(Xμ, 1) > 0 && all(x -> x isa Real && isfinite(x), Xμ) &&
        all(x -> x isa Real && isfinite(x), Xσ) || throw(ArgumentError(
        "drm: REML requires nonempty observations and finite real fixed-effect designs."))
    all(==(Xσ[1, 1]), view(Xσ, :, 1)) && !iszero(Xσ[1, 1]) || throw(ArgumentError(
        "drm: method = :REML requires a constant, nonzero residual-scale design (`sigma ~ 1`)."))
    rank(Xμ) == size(Xμ, 2) || throw(ArgumentError(
        "drm: method = :REML requires a full-rank `mu` fixed-effect design."))
    return nothing
end

# Shared by the ordinary and crossed Gaussian correlated-block routes.
function _q34_check_fixed(y, Xμ, Xσ, nmμ, nmσ)
    y isa AbstractVector && Xμ isa AbstractMatrix && Xσ isa AbstractMatrix ||
        throw(DimensionMismatch("drm: expected a response vector and two fixed-effect design matrices."))
    Base.require_one_based_indexing(y, Xμ, Xσ)
    n = length(y)
    n > 0 || throw(ArgumentError("drm: correlated-block regression requires observations."))
    size(Xμ, 1) == n && size(Xσ, 1) == n || throw(DimensionMismatch(
        "drm: response, mean and residual-scale designs must have the same number of rows."))
    size(Xμ, 2) == length(nmμ) && size(Xσ, 2) == length(nmσ) || throw(DimensionMismatch(
        "drm: fixed-effect coefficient names must match the design columns."))
    all(x -> x isa Real && isfinite(x), y) &&
        all(x -> x isa Real && isfinite(x), Xμ) &&
        all(x -> x isa Real && isfinite(x), Xσ) || throw(ArgumentError(
        "drm: Gaussian response and fixed-effect designs must contain finite real numbers."))
    return nothing
end

function _q34_check_groups(gidx, G, n)
    G isa Integer && !(G isa Bool) && 0 < G <= typemax(Int) || throw(ArgumentError(
        "drm: group count must be a positive representable integer."))
    gidx isa AbstractVector && length(gidx) == n || throw(DimensionMismatch(
        "drm: expected a vector of $n group indices."))
    Base.require_one_based_indexing(gidx)
    all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= G, gidx) || throw(ArgumentError(
        "drm: group indices must be integers in 1:$G."))
    return nothing
end

function _q34_check_sd_design(Zg, G, nm)
    G isa Integer && !(G isa Bool) && 0 < G <= typemax(Int) || throw(ArgumentError(
        "drm: group count must be a positive representable integer."))
    Zg isa AbstractMatrix && size(Zg, 1) == G && size(Zg, 2) == length(nm) ||
        throw(DimensionMismatch(
        "drm: group-level SD design must be a matrix with one row per group and one name per column."))
    Base.require_one_based_indexing(Zg)
    all(x -> x isa Real && isfinite(x), Zg) || throw(ArgumentError(
        "drm: group-level SD design must contain finite real numbers."))
    return nothing
end

function _q34_check_block(n, q, U, Zgs, gidx, G, nmsds, blocks, members)
    q isa Int && q in (2, 3, 4) || throw(ArgumentError(
        "drm: correlated blocks require an integer dimension of 2 to 4 coefficients."))
    U isa AbstractMatrix && size(U) == (n, q) || throw(DimensionMismatch(
        "drm: expected an $n by $q random-effect design."))
    Base.require_one_based_indexing(U)
    all(x -> x isa Real && isfinite(x), U) || throw(ArgumentError(
        "drm: random-effect design must contain finite real numbers."))
    length(Zgs) == length(nmsds) == length(blocks) == length(members) == q ||
        throw(DimensionMismatch("drm: each correlated coefficient requires its own SD design, names and block key."))
    first(members) === :intercept && all(m -> m isa Symbol, members) &&
        allunique(members) || throw(ArgumentError(
        "drm: correlated coefficients must start with the intercept and have unique symbolic names."))
    all(key -> key isa Symbol, blocks) && allunique(blocks) || throw(ArgumentError(
        "drm: correlated SD block keys must be unique symbols."))
    for collection in (Zgs, nmsds, blocks, members)
        collection isa AbstractArray && Base.require_one_based_indexing(collection)
    end
    _q34_check_groups(gidx, G, n)
    for k in 1:q
        _q34_check_sd_design(Zgs[k], G, nmsds[k])
    end
    return nothing
end

function _fit_gaussian_ordinary_q34_sd(fam::Gaussian, y, Xμ, Xσ, U, Zgs, gidx, G,
                                       nmμ, nmσ, nmsds, blocks, members, grp, g_tol;
                                       reml::Bool = false)
    n = length(y); q = size(U, 2)
    _q34_check_fixed(y, Xμ, Xσ, nmμ, nmσ)
    _q34_check_block(n, q, U, Zgs, gidx, G, nmsds, blocks, members)
    pμ, pσ = size(Xμ, 2), size(Xσ, 2)
    ps = size.(Zgs, 2)
    rg = UnitRange{Int}[]
    off = pμ + pσ
    for p in ps
        push!(rg, (off+1):(off+p)); off += p
    end
    npair = q * (q - 1) ÷ 2
    rθ = (off+1):(off+npair)
    ntot = off + npair
    n ≥ ntot || throw(ArgumentError("drm: only $n observations for $ntot parameters in the " *
        "Gaussian correlated-block SD model."))
    rows = [Int[] for _ in 1:G]
    for i in 1:n
        push!(rows[gidx[i]], i)
    end
    const_2pi = 0.5 * n * log(2π)
    # Per group, ½[logdet(S_g + Z̃_g Z̃_g′) + r_g′(S_g + Z̃_g Z̃_g′)⁻¹ r_g] with Z̃_g = U_g L_g, from
    # ONE Householder QR of the stacked whitened design [S_g^-1/2 Z̃_g; I_q]:
    #   R′R = I + Z̃_g′ S_g⁻¹ Z̃_g = M_g, so logdet(M_g) = 2 Σ log|R_kk|, and
    #   r_g′ V_g⁻¹ r_g = min_z ‖S_g^-1/2 (r_g − Z̃_g z)‖² + ‖z‖² = ‖(Q′ [S_g^-1/2 r_g; 0])[q+1:end]‖².
    # The quadratic form is a sum of squares, so it is ≥ 0 by construction. The earlier
    # Woodbury subtraction r′S⁻¹r − v′M⁻¹v cancelled catastrophically when sigma → 0 and
    # the slope SD is large (x scaled 1e6): at log sigma ≈ −110 it returned ≈ −1e106,
    # the optimiser accepted that as an improvement and the fit ran away to a stored
    # logLik of +1e63…+1e106, decided by last-digit platform noise. Same value in exact
    # arithmetic; `nll_reml` already uses this stacked-QR form for its restriction term.
    function nll(θ)
        T = eltype(θ)
        length(θ) == ntot || throw(DimensionMismatch("drm: expected $ntot correlated-block parameters."))
        all(isfinite, θ) || return convert(T, 1e18)
        ημ = Xμ * θ[1:pμ]; ησ = Xσ * θ[pμ+1:pμ+pσ]
        all(isfinite, ημ) && all(isfinite, ησ) || return convert(T, 1e18)
        Lc = _q34_corr_chol(θ[rθ], q)
        sdg = [exp.(Zgs[k] * θ[rg[k]]) for k in 1:q]
        # Underflow to zero is a valid variance-component boundary. Overflow
        # must be rejected even for a group with no contributing observations.
        all(s -> all(isfinite, s), sdg) || return convert(T, 1e18)
        tot = zero(T)
        L = Matrix{T}(undef, q, q)
        for g in 1:G
            rg_ = rows[g]
            ng = length(rg_)
            for a in 1:q, c in 1:q
                L[a, c] = sdg[a][g] * Lc[a, c]
            end
            W = zeros(T, ng + q, q); w = zeros(T, ng + q)
            ldS = zero(T)
            for (j, i) in enumerate(rg_)
                wi = exp(-ησ[i])                 # S_g^-1/2 entry, without squaring first
                ldS += 2 * ησ[i]
                w[j] = wi * (y[i] - ημ[i])
                for c in 1:q
                    acc = zero(T)
                    for a in 1:q
                        acc += U[i, a] * L[a, c]
                    end
                    W[j, c] = wi * acc
                end
            end
            for k in 1:q
                W[ng+k, k] = one(T)
            end
            isfinite(ldS) && all(isfinite, W) && all(isfinite, w) || return convert(T, 1e18)
            F = qr(W)
            ldM = zero(T)
            for k in 1:q
                ldM += log(abs(F.R[k, k]))
            end
            c = F.Q' * w
            qf = zero(T)
            for j in (q+1):(ng+q)
                qf += abs2(c[j])
            end
            (isfinite(ldM) && isfinite(qf)) || return convert(T, 1e18)
            tot += 0.5 * (ldS + 2 * ldM + qf)
            isfinite(tot) || return convert(T, 1e18)
        end
        return tot + const_2pi
    end
    # REML: nll_ML + ½ logdet(Xμ′V⁻¹Xμ) − ½ pμ log(2π), V = ⊕_g (S_g + (U_g L_g)(U_g L_g)′).
    # X′V⁻¹X is the sum over groups of the stacked-QR restriction of Z̃_g = U_g L_g
    # (`_reml_xtvinvx_qr`): PSD by construction, no Woodbury subtraction.
    function nll_reml(θ)
        val = nll(θ)
        val >= 1e18 && return val
        T = eltype(θ)
        ησ = Xσ * θ[pμ+1:pμ+pσ]
        Lc = _q34_corr_chol(θ[rθ], q)
        sdg = [exp.(Zgs[k] * θ[rg[k]]) for k in 1:q]
        XtVinvX = zeros(T, pμ, pμ)
        for g in 1:G
            r = rows[g]
            isempty(r) && continue
            L = Matrix{T}(undef, q, q)
            for a in 1:q, c in 1:q
                L[a, c] = sdg[a][g] * Lc[a, c]
            end
            XtVinvX .+= _reml_xtvinvx_qr(U[r, :] * L, exp.(-ησ[r]), Xμ[r, :])
        end
        all(isfinite, XtVinvX) || return convert(T, 1e18)
        restricted_val = _reml_add_restriction(val, Symmetric(XtVinvX), pμ)
        return isfinite(restricted_val) ? restricted_val : convert(T, 1e18)
    end
    nll_opt = reml ? nll_reml : nll
    βμ0 = Xμ \ y; res0 = y - Xμ * βμ0
    θ0 = zeros(ntot)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(std(res0) / sqrt(q) + eps())
    s0 = std(res0) / sqrt(q)
    for k in 1:q
        scale_k = s0 / max(sqrt(sum(abs2, @view U[:, k]) / n), eps())
        θ0[rg[k]] .= Zgs[k] \ fill(log(scale_k + eps()), G)
    end
    # The first L-BFGS step is the raw gradient (`InitialStatic`, length ~ 1e2-1e3 here,
    # because the objective is a sum over n rows), so the line search probes points with
    # `sigma` or the SD coefficients of order 1e2: `exp(-2 eta_sigma)` and the group
    # information matrix overflow, the Cholesky of an Inf/NaN matrix "succeeds", and the
    # objective or its AD gradient is NaN. HagerZhang then asserts
    # `isfinite(phi_c) && isfinite(dphi_c)` and the fit is lost (36/300 seeds of the
    # scale-300 campaign on Linux/x86; the same data fit on macOS/aarch64 only because the
    # probe happened to hit the non-PD sentinel instead). Map non-finite probes to the 1e18
    # sentinel inside the optimiser only (probes with a finite value and gradient are
    # untouched, so fits that already succeeded follow the identical path), and retry with
    # BackTracking if the default line search still asserts. The reported value, Hessian
    # and gradient check below use the raw `nll`.
    res = _optimize_with_fallback(nll_opt, θ0, g_tol;
        opts = Optim.Options(g_tol = g_tol, x_abstol = NaN, x_reltol = NaN,
                             f_abstol = NaN, f_reltol = NaN))
    θ̂ = Optim.minimizer(res)
    H = ForwardDiff.hessian(nll_opt, θ̂)
    V = _vcov_from_hessian(H)
    converged = !Optim.iteration_limit_reached(res) &&
        _unitfree_converged(H, ForwardDiff.gradient(nll_opt, θ̂))
    block_list = Pair{Symbol,UnitRange{Int}}[:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ)]
    name_list = Pair{Symbol,Vector{String}}[:mu => nmμ, :sigma => nmσ]
    scales = Dict{Symbol,Vector{Float64}}(:sigma => exp.(Xσ * θ̂[(pμ+1):(pμ+pσ)]))
    for k in 1:q
        push!(block_list, blocks[k] => rg[k]); push!(name_list, blocks[k] => nmsds[k])
        sdk = exp.(Zgs[k] * θ̂[rg[k]])
        scales[blocks[k]] = sdk[gidx]
        scales[Symbol(string(blocks[k]), "_group")] = sdk
    end
    # Conditional modes at θ̂ (closed form: the model is Gaussian). Group g has
    # b_g = L z, z ~ N(0, I), L = diag(sd_g) Lc, so E[z | y_g] = M⁻¹ L'(U' diag(1/σ²) r)
    # with M = I + L' A L, and the row contribution is U_i' L ẑ_g. Recorded as the
    # per-coefficient unit-scale effects (Lc ẑ_g)_k (effect = sd_k[g] · mode_k[g], mode ~ N(0, R)).
    let μhat = Xμ * θ̂[1:pμ], σhat = exp.(Xσ * θ̂[(pμ+1):(pμ+pσ)]),
        Lc = _q34_corr_chol(θ̂[rθ], q), sdg = [exp.(Zgs[k] * θ̂[rg[k]]) for k in 1:q]
        eta_re = zeros(n); modes = [zeros(G) for _ in 1:q]
        for g in 1:G
            A = zeros(q, q); b = zeros(q)
            for i in rows[g]
                si = 1 / σhat[i]^2; ri = y[i] - μhat[i]
                for a in 1:q
                    b[a] += U[i, a] * si * ri
                    for c in 1:q
                        A[a, c] += U[i, a] * si * U[i, c]
                    end
                end
            end
            L = [sdg[a][g] * Lc[a, c] for a in 1:q, c in 1:q]
            zhat = (I + L' * A * L) \ (L' * b)
            bg = L * zhat
            for a in 1:q
                modes[a][g] = (Lc * zhat)[a]
            end
            for i in rows[g]
                eta_re[i] = dot(view(U, i, :), bg)
            end
        end
        _attach_conditional_structured!(scales, eta_re, modes...)
    end
    names_θ = String[]
    for i in 1:q, j in 1:(i-1)
        push!(names_θ, "theta($(members[i]), $(members[j]))")
    end
    push!(block_list, :recov => rθ); push!(name_list, :recov => names_θ)
    fit = DrmFit(fam, block_list, name_list, θ̂, V, -nll_opt(θ̂), n, converged,
                 Dict(:mu => Xμ * θ̂[1:pμ]), Dict(:mu => Vector{Float64}(y)), scales)
    fit = _withiterations(_withnll(fit, nll_opt), Optim.iterations(res))
    reml && return _withreml(fit, -nll_reml(θ̂), -nll(θ̂))
    return fit
end
