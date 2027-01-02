# indep_slopes_laplace.jl — independent random intercepts and slopes on the mean
# for Gamma() and Student(), e.g. `(1 | g) + (0 + x | g)` (#960, drmTMB parity).
#
# drmTMB fits these layouts by TMB's Laplace approximation with one independent
# N(0, σ_k²) prior per term; it refuses the correlated `(1 + x | g)` form for
# these families (drmTMB #1457), so this route deliberately covers the
# independent form only. DRModels.jl's own correlated `(1 + x | g)` GHQ routes
# are unchanged.
#
# Model. K scalar components; component k has a per-observation weight w_k
# (1 for an intercept, the covariate x for a `(0 + x | g)` slope), a grouping
# index and G_k levels. With b = [b_1; …; b_K] (q = Σ G_k effects),
#
#     η_i = X_i′β_μ + Σ_k w_k[i] · b_k[g_k(i)],      b_k ~ N(0, σ_k² I),
#
# and the TMB-convention Laplace marginal (the (2π) constants cancel)
#
#     nll(θ) = Σ_i −log f(y_i | η_i(b̂)) + ½ Σ_k ‖b̂_k‖²/σ_k² + Σ_k G_k log σ_k + ½ log det 𝐇(b̂),
#
# 𝐇 the Hessian in b of the penalised negative log-likelihood. Same machinery
# as the Student crossed-intercept route (`_fit_student_crossed_laplace`, #725):
# Newton inner mode on Float64 primals (expected-information direction where
# the observed 𝐇 is indefinite), then two Newton steps in dual arithmetic so
# ForwardDiff carries db̂/dθ (implicit-function theorem). 𝐇 is dense q×q: fine
# for hundreds of levels.
#
# Per-family observation terms return (−log f, d/dη, d²/dη², expected d²/dη²):
#   Gamma (log link, shape α = σ⁻², the `_fit_gamma` convention):
#     −log f = −α log α + log Γ(α) − (α − 1) log y + α η + α y e^{−η}
#     d/dη = α − α y e^{−η},  d²/dη² = α y e^{−η},  E = α
#   Student (identity link, scale σ, ν = 2 + e^{η_ν}, t = (y − η)/σ, r = 1/ν):
#     as `_fit_student_crossed_laplace`.

function _indep_obs_terms(::Val{:gamma}, y, η, lσ, ην)
    α = exp(-2 * lσ)
    ye = y * exp(-η)
    val = -(α * log(α) - loggamma(α) + (α - 1) * log(y) - α * η - α * ye)
    return val, α - α * ye, α * ye, α
end

function _indep_obs_terms(::Val{:student}, y, η, lσ, ην)
    σ = exp(lσ); t = (y - η) / σ
    r = ην > 0 ? exp(-ην) / (1 + 2 * exp(-ην)) : 1 / (2 + exp(ην))
    d = 1 + r * t^2
    val = lσ - _student_logpdf_std(t, ην)
    g1 = -(1 + r) * t / (σ * d)
    w = (1 + r) * (1 - r * t^2) / (σ^2 * d^2)
    wE = (1 + r) / ((1 + 3r) * σ^2)
    return val, g1, w, wE
end

# Non-Gaussian families added in wave 11 (#960 follow-up). Each returns
# (−log f, d/dη, d²/dη², expected d²/dη²) at one observation, in the same
# conventions as the crossed routes (`_laplace_value`/`_laplace_d12`):
#   Poisson (log link):       no dispersion; E = e^η.
#   NB2 (log link):           size r = exp(−2 lσ) (drmTMB sigma), E = r μ/(r + μ).
#   Binomial (logit link):    `yi = (successes, trials)`; E = n p (1 − p).
#   Beta (logit link):        precision φ = exp(−2 lσ); E drops the A·v′ term.
@inline _indep_clampη(η) = clamp(η, -30, 30)
@inline _indep_logistic(η) = η >= 0 ? 1 / (1 + exp(-η)) : exp(η) / (1 + exp(η))

function _indep_obs_terms(::Val{:poisson}, y, η, lσ, ην)
    ηc = _indep_clampη(η); μ = exp(ηc)
    return μ - y * ηc + loggamma(y + 1), μ - y, μ, μ
end

function _indep_obs_terms(::Val{:nb2}, y, η, lσ, ην)
    ηc = _indep_clampη(η); μ = exp(ηc)
    r = exp(clamp(-2 * lσ, -20, 20)); den = r + μ
    val = -(loggamma(y + r) - loggamma(r) - loggamma(y + 1) + y * ηc + r * log(r) - (y + r) * log(den))
    return val, (y + r) * μ / den - y, (y + r) * r * μ / den^2, r * μ / den
end

function _indep_obs_terms(::Val{:binomial}, ys, η, lσ, ην)
    s, n = ys
    ηc = _indep_clampη(η); p = _indep_logistic(ηc)
    l1pe = ηc > 0 ? ηc + log1p(exp(-ηc)) : log1p(exp(ηc))
    lc = loggamma(n + 1) - loggamma(s + 1) - loggamma(n - s + 1)
    return n * l1pe - s * ηc - lc, n * p - s, n * p * (1 - p), n * p * (1 - p)
end

function _indep_obs_terms(::Val{:beta}, y, η, lσ, ην)
    ηc = _indep_clampη(η); μ = _indep_logistic(ηc)
    # The guard of `_fit_beta`, so that this model contains the fixed-effect one at any sigma (#2154).
    φ = exp(-2 * _softclamp(lσ, -15.0, 15.0, 3.0)); a = μ * φ; b = (1 - μ) * φ
    min(a, b) > _INDEP_BETA_LARGE_SHAPE && return _indep_beta_large_terms(y, ηc, μ, φ)
    val = -(loggamma(φ) - loggamma(a) - loggamma(b) + (a - 1) * log(y) + (b - 1) * log1p(-y))
    ylogit = log(y) - log1p(-y)
    A = φ * (digamma(a) - digamma(b) - ylogit)
    B = φ^2 * (trigamma(a) + trigamma(b))
    v = μ * (1 - μ); vp = v * (1 - 2μ)
    return val, A * v, B * v^2 + A * vp, B * v^2
end

# The Beta density and limit on log sigma as they were before #2154. Only the search uses it, to reach
# the point the previous code reached; that point is then scored by the expressions above.
function _indep_obs_terms(::Val{:beta_plain}, y, η, lσ, ην)
    ηc = _indep_clampη(η); μ = _indep_logistic(ηc)
    φ = exp(clamp(-2 * lσ, -30, 30)); a = μ * φ; b = (1 - μ) * φ
    val = -(loggamma(φ) - loggamma(a) - loggamma(b) + (a - 1) * log(y) + (b - 1) * log1p(-y))
    ylogit = log(y) - log1p(-y)
    A = φ * (digamma(a) - digamma(b) - ylogit)
    B = φ^2 * (trigamma(a) + trigamma(b))
    v = μ * (1 - μ); vp = v * (1 - 2μ)
    return val, A * v, B * v^2 + A * vp, B * v^2
end

# Beta terms when both shapes are large (#2154). The log-gamma differences above cancel numbers of
# size φ log φ, so at φ = 1e13 the value carries rounding noise near 0.1 per observation and the
# inner line search cannot see a decrease. With Stirling's series the large parts cancel exactly:
#   log f = -φ KL(μ, y) + ½ log(φ μ ν / 2π) - log(y (1 - y)) + S(φ) - S(a) - S(b),   ν = 1 - μ,
# where S(x) = 1/(12x) + O(x⁻³) and KL = y h((μ - y)/y) + (1 - y) h((y - μ)/(1 - y)) for
# h(u) = (1 + u) log(1 + u) - u. Above the threshold the dropped terms are below 1e-18; below it
# the original expressions are used, bit for bit.
const _INDEP_BETA_LARGE_SHAPE = 1e6
function _log1p_excess(u)                              # h(u), by its series near 0
    abs(u) > 0.01 && return (1 + u) * log1p(u) - u
    return u^2 * evalpoly(u, (1 / 2, -1 / 6, 1 / 12, -1 / 20, 1 / 30, -1 / 42, 1 / 56, -1 / 72))
end
function _indep_beta_large_terms(y, η, μ, φ)
    ν = _indep_logistic(-η); a = μ * φ; b = ν * φ
    u = (μ - y) / y; w = (y - μ) / (1 - y)
    val = φ * (y * _log1p_excess(u) + (1 - y) * _log1p_excess(w)) - log(φ * μ * ν / (2π)) / 2 +
          log(y) + log1p(-y) - (1 / φ - 1 / a - 1 / b) / 12
    A = φ * (log1p(u) - log1p(w)) - (1 / μ - 1 / ν) / 2 - (1 / (μ * a) - 1 / (ν * b)) / 12
    B = φ^2 * (trigamma(a) + trigamma(b))
    v = μ * ν; vp = v * (ν - μ)
    return val, A * v, B * v^2 + A * vp, B * v^2
end

# Tweedie (log link, φ = exp(2 lσ), power p = 1 + logistic(η_ν)): only the quasi-likelihood
# part of the density depends on η, log f = (y μ^{1-p}/(1-p) - μ^{2-p}/(2-p))/φ + log a(y, φ, p), so
# d/dη and d²/dη² are closed form; the series term enters the value only. E[d²/dη²] = μ^{2-p}/φ.
function _indep_obs_terms(::Val{:tweedie}, y, η, lσ, ην)
    ηc = _indep_clampη(η); lsc = clamp(lσ, -15, 15); νc = clamp(ην, -12, 12)
    μ = exp(ηc); φ = exp(2 * lsc); p = _logit12(νc)
    a = exp((1 - p) * ηc); b = exp((2 - p) * ηc)
    return -_logpdf_tweedie(y, μ, φ, p), (b - y * a) / φ, ((2 - p) * b - (1 - p) * y * a) / φ, b / φ
end

# Response container, mean map, start values and labels per family.
_indep_response(::Val, y) = Float64.(y)
_indep_response(::Val{:binomial}, y) = y                      # vector of (successes, trials)
_indep_mean(::Val{:gamma}, η) = exp(η)
_indep_mean(::Val{:student}, η) = η
_indep_mean(::Val{:poisson}, η) = exp(η)
_indep_mean(::Val{:nb2}, η) = exp(η)
_indep_mean(::Val{:binomial}, η) = _indep_logistic(η)
_indep_mean(::Val{:beta}, η) = _indep_logistic(η)
_indep_mean(::Val{:tweedie}, η) = exp(η)
_indep_nu_scale(::Val{:student}, ην) = _student_nu_response.(ην)
_indep_nu_scale(::Val{:tweedie}, ην) = _reported_tweedie_power(ην)
_indep_sigma_scale(::Val, ησ) = exp.(ησ)
_indep_sigma_scale(::Val{:beta}, ησ) = _reported_sigma(ησ, -15.0, 15.0, 3.0)
_indep_sigma_scale(::Val{:tweedie}, ησ) = _reported_sigma(ησ, -15.0, 15.0)   # the scored value (#1795)
# Clamps in `_indep_obs_terms`, recorded with `_record_clamps!` (#1796); Gamma, Student and SkewNormal
# use the raw log sigma.
_indep_clamps(::Val) = (;)
_indep_clamps(::Val{:nb2}) = (; sigma = (-10.0, 10.0))
_indep_clamps(::Val{:beta}) = (; sigma = (-15.0, 15.0, 3.0))
_indep_clamps(::Val{:tweedie}) = (; sigma = (-15.0, 15.0))
_indep_clamps(::Union{Val{:zinb},Val{:tnb},Val{:hnb}}) = (; mu = (-20.0, 20.0), sigma = (-20.0, 20.0))
_indep_obsval(::Val, yv) = yv
_indep_nu_block(::Val) = :nu
_indep_sigma_block(::Val) = :sigma
# Per-observation auxiliary linear predictors (ησ, ην) from θ. The default is the plain
# design-times-coefficient pair every kind used so far; the ordinal kind overrides it.
function _indep_aux_eta(kind::Val, yv, Xσ, Xν, θ, pμ, pσ, k0, ::Type{T}) where {T}
    n = length(yv)
    ησ = Xσ === nothing ? zeros(T, n) : Xσ * θ[pμ+1:pμ+pσ]
    ην = Xν === nothing ? zeros(T, n) : Xν * θ[pμ+pσ+1:k0]
    return ησ, ην
end
# Post-fit overrides of the stored means / scales (identity by default).
_indep_post(kind::Val, yv, means, scales, ημ̂, θ̂, pμ, pσ) = (means, scales)
# Kinds whose fit keeps the conditional modes for `fitted()`: the zero-inflated, hurdle and
# zero-truncated count routes and the ordinal route (the other kinds keep their own, older behaviour).
_indep_records_modes(::Val) = false
_indep_records_modes(::Union{Val{:zip},Val{:zinb},Val{:tnb},Val{:hnb},Val{:cumlogit}}) = true
_indep_obsval(::Val{:binomial}, yv) = [s / n for (s, n) in yv]
_indep_famname(::Val{:gamma}) = "Gamma"
_indep_famname(::Val{:student}) = "Student"
_indep_famname(::Val{:poisson}) = "Poisson"
_indep_famname(::Val{:nb2}) = "NegBinomial2"
_indep_famname(::Val{:binomial}) = "Binomial"
_indep_famname(::Val{:beta}) = "Beta"
_indep_famname(::Val{:tweedie}) = "Tweedie"

# Fixed-effects start for the leading (β_μ; β_σ) block. Interior and well behaved.
_indep_fixed_start(::Val{:gamma}, fam, yv, Xμ, Xσ, Xν, nmμ, nmσ, nmν, g_tol) =
    _fit_gamma(fam, yv, Xμ, Xσ, nmμ, nmσ, g_tol).theta
_indep_fixed_start(::Val{:poisson}, fam, yv, Xμ, Xσ, Xν, nmμ, nmσ, nmν, g_tol) =
    _poisson_fixed_start(yv, Xμ)
function _indep_fixed_start(::Val{:nb2}, fam, yv, Xμ, Xσ, Xν, nmμ, nmσ, nmν, g_tol)
    θ = zeros(size(Xμ, 2) + size(Xσ, 2))
    θ[1:size(Xμ, 2)] .= _poisson_fixed_start(yv, Xμ)
    m = sum(yv) / length(yv); v = sum(abs2, yv .- m) / max(length(yv) - 1, 1)
    θ[size(Xμ, 2) + 1] = -0.5 * log(max(m^2 / max(v - m, 0.1 * m + eps()), 0.5))
    return θ
end
function _indep_fixed_start(::Val{:binomial}, fam, yv, Xμ, Xσ, Xν, nmμ, nmσ, nmν, g_tol)
    s = [t[1] for t in yv]; n = [t[2] for t in yv]
    return _fit_binomial(fam, s, n, Xμ, nmμ, g_tol).theta
end
function _indep_fixed_start(::Val{:tweedie}, fam, yv, Xμ, Xσ, Xν, nmμ, nmσ, nmν, g_tol)
    return _fit_tweedie(fam, yv, Xμ, Xσ, Xν, nmμ, nmσ, nmν, g_tol).theta
end
function _indep_fixed_start(::Val{:beta}, fam, yv, Xμ, Xσ, Xν, nmμ, nmσ, nmν, g_tol)
    # Throwaway start: its clamp warning would not describe the random-slope fit (#1225).
    return _without_boundary_warnings(() -> _fit_beta(fam, yv, Xμ, Xσ, nmμ, nmσ, g_tol)).theta
end

_indep_primal(x::ForwardDiff.Dual) = _indep_primal(ForwardDiff.value(x))
_indep_primal(x::Real) = Float64(x)

# The objective returns its failure value when a random-effect log SD (or the log sigma) leaves
# [-30, 30]. The value is kept at 30. A fit that ends within `_INDEP_WALL_TOL` of the LOWER end has an
# SD that is zero for every practical purpose: it is reported as a boundary fit (see
# `convergence_status`), not as an interior optimum.
const _INDEP_LOGSD_GUARD = 30.0
const _INDEP_WALL_TOL = 1.0
# Log SD at which a component is numerically absent (sd² φ < 1e-6 at the largest Beta precision), short
# of the guard: the start from which a Beta fit is compared with the fixed-effect model it contains.
const _INDEP_NESTED_LOGSD = -25.0
# A fitted log SD at or below this is treated as absent, and a Beta fit is restarted with it released.
const _INDEP_ABSENT_LOGSD = -10.0
# Those restarts run after a refit from the fixed-effect model, and for data with a tightly clustered
# `sigma` level: some log sigma below the first value (sigma < 0.05) and more than the second below the
# largest.
const _INDEP_TIGHT_LOGSIGMA = -3.0
const _INDEP_TIGHT_GAP = 1.0

_warn_indep_logsd_wall() =
    @warn "A random-effect log SD reached the lower search bound ($(-_INDEP_LOGSD_GUARD)): the fitted SD is " *
          "effectively zero, so this is a boundary fit (see `convergence_status(fit)`) and " *
          "Wald standard errors are not reliable. To test that variance against zero use " *
          "`lrt_boundary(fit, reduced)` with a reduced fit that drops the term (50:50 chi-bar " *
          "mixture). Profile intervals may not converge at the wall."

"""
    _fit_indep_re_laplace(fam, kind, y, Xμ, Xσ, Xν, comps, nmμ, nmσ, nmν, g_tol) -> DrmFit

Laplace fit of `Gamma()` (`kind = Val(:gamma)`, `Xν = nothing`) or `Student()`
(`kind = Val(:student)`) with independent scalar random-effect components on the
mean. `comps` is a vector of `(w, gidx, G, label)` (the Gaussian multi-RE
convention; `w` is the slope covariate or ones). θ = [β_μ; β_σ; (β_ν;) log σ_k].
Blocks `:mu`, `:sigma`, (`:nu`,) `:resd`. Tagged `marginal = :Laplace`.
"""
# Callable `nll` passed to `DrmFit`, plus `.cold` for reproducibility checks (inner mode from b = 0).
struct _IndepReNll{F,G}
    warm::F
    cold::G
end
(f::_IndepReNll)(θ) = f.warm(θ)

function _fit_indep_re_laplace(fam, kind::Val, y, Xμ, Xσ, Xν, comps, nmμ, nmσ, nmν, g_tol;
                               start = nothing, offset = nothing, prior_w = nothing,
                               warn_wall::Bool = true)
    n = length(y); yv = _indep_response(kind, y)
    # `prior_w` (#2169): prior weights, row log-likelihood multipliers as in drmTMB.
    has_nu = Xν !== nothing
    has_sigma = Xσ !== nothing                         # Poisson and Binomial have no dispersion
    pμ = size(Xμ, 2); pσ = has_sigma ? size(Xσ, 2) : 0; pν = has_nu ? size(Xν, 2) : 0
    K = length(comps)
    Gks = [c[3] for c in comps]
    offs = cumsum([0; Gks]); q = offs[end]
    W = [Float64.(c[1]) for c in comps]
    cols = [offs[k] .+ comps[k][2] for k in 1:K]       # column of b loaded by obs i, comp k
    k0 = pμ + pσ + pν                                  # last fixed-effect index
    # Group-level SD designs. A component `(w, gidx, G, label, Zg, nmsd)` carries an `sd(...) ~ ...`
    # regression, log σ_{kg} = Zg[g, :]·α_k; a 4-tuple component has the constant SD of the
    # no-formula route (Zg = 1, α_k = log σ_k), which this reduces to exactly.
    has_sdreg = any(c -> length(c) >= 6, comps)
    Zs = [length(c) >= 6 ? Matrix{Float64}(c[5]) : ones(c[3], 1) for c in comps]
    msd = [size(Z, 2) for Z in Zs]
    sdoffs = k0 .+ cumsum([0; msd]); nα = sdoffs[end] - k0

    plain = Ref(false)          # Beta: search with the density as it was before #2154
    parted = Ref(false)         # Beta: some evaluation was where that density or limit differs
    function joint_terms(b, η0, ησ, ην, invs; expected::Bool = false)
        T = promote_type(eltype(b), eltype(η0), eltype(ησ), eltype(ην), eltype(invs))
        H = zeros(T, q, q); grad = zeros(T, q); data = zero(T)
        @inbounds for i in 1:n
            prior_w === nothing || !iszero(prior_w[i]) || continue   # weight 0: no term, even a non-finite one
            η = η0[i]
            for k in 1:K
                η += W[k][i] * b[cols[k][i]]
            end
            v, g1, w, wE = plain[] ? _indep_obs_terms(Val(:beta_plain), yv[i], η, ησ[i], ην[i]) :
                           _indep_obs_terms(kind, yv[i], η, ησ[i], ην[i])
            expected && (w = wE)
            if prior_w !== nothing
                v *= prior_w[i]; g1 *= prior_w[i]; w *= prior_w[i]
            end
            data += v
            for k in 1:K
                wk = W[k][i]; iszero(wk) && continue
                ck = cols[k][i]
                grad[ck] += wk * g1
                for l in 1:K
                    wl = W[l][i]; iszero(wl) && continue
                    H[ck, cols[l][i]] += wk * wl * w
                end
            end
        end
        pen = zero(T)
        @inbounds for j in 1:q
            iv = invs[j]
            grad[j] += iv * b[j]; H[j, j] += iv
            pen += iv * b[j]^2
        end
        return data + 0.5 * pen, grad, H
    end
    function inner_mode(η0, ησ, ην, invs, b0; maxiter::Int = 200, tol::Real = 1e-10)
        b = copy(b0)
        for it in 1:maxiter
            J0, grad, H = joint_terms(b, η0, ησ, ην, invs)
            isfinite(J0) || return b, false
            ch = cholesky(Symmetric(H); check = false)
            if !issuccess(ch)                          # indefinite: expected-information direction
                ch = cholesky(Symmetric(last(joint_terms(b, η0, ησ, ην, invs; expected = true)));
                              check = false)
                issuccess(ch) || return b, false
            end
            step = ch \ grad
            norm(step) <= tol * (1 + norm(b)) && return b, true
            # Rounding floor: once the predicted decrease (the Newton decrement) is below
            # what `J0` can resolve, the line search below rejects every step (`Jt <= J0`
            # is decided by rounding), halves it to nothing and loops to `maxiter`, which
            # reported a failed inner solve at a benign point (Gamma `(1 | g) + (0 + x | g)`
            # wave-10 cell: |step| stalled at 1.4e-8, |grad| at 2.6e-7). Take the step and stop.
            if _newton_decrement_floor(grad, step, J0)
                return b .- step, true
            end
            # Rounding floor: Newton converges in well under 25 iterations; a step that is still
            # at 1e-6 relative after that is stuck at the noise floor of the objective (NB2 with
            # heavy-tailed counts stalls at about 2e-8), not diverging.
            _newton_stall_floor(it, step, b) && return b, true
            α = 1.0; accepted = false
            while α >= 1e-10
                trial = b .- α .* step
                Jt = first(joint_terms(trial, η0, ησ, ην, invs))
                if isfinite(Jt) && Jt <= J0
                    b = trial; accepted = true; break
                end
                α /= 2
            end
            accepted || return b, norm(grad, Inf) <= 1e-6 * (1 + n)
        end
        return b, false
    end

    last_b = zeros(q)
    function nll_at(θ, binit; update_last::Bool)
        T = eltype(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]
        lsg = vcat([Zs[k] * θ[sdoffs[k]+1:sdoffs[k+1]] for k in 1:K]...)   # log SD of every effect
        any(l -> abs(_indep_primal(l)) > _INDEP_LOGSD_GUARD, lsg) && return T(1e18)
        η0 = _eta_with_offset(Xμ, βμ, offset)          # #938: offset at coefficient 1
        ησ, ην = _indep_aux_eta(kind, yv, has_sigma ? Xσ : nothing, has_nu ? Xν : nothing, θ, pμ, pσ, k0, T)
        any(l -> abs(_indep_primal(l)) > _INDEP_LOGSD_GUARD, ησ) && return T(1e18)
        # Below -6.9 the large-shape form can apply; above 12 in size the soft limit does.
        kind isa Val{:beta} && any(l -> !(-6.9 <= _indep_primal(l) <= 12), ησ) && (parted[] = true)
        invs = exp.(-2 .* lsg)
        f0 = (_indep_primal.(η0), _indep_primal.(ησ), _indep_primal.(ην), _indep_primal.(invs))
        b̂, ok = inner_mode(f0..., binit)
        ok || ((b̂, ok) = inner_mode(f0..., zeros(q)))
        ok || return T(1e18)
        T === Float64 && update_last && (last_b .= b̂)
        b = Vector{T}(b̂)
        for _ in 1:2                                   # lift b̂ to b̂(θ) in dual arithmetic
            _, grad, H = joint_terms(b, η0, ησ, ην, invs)
            ch = cholesky(Symmetric(H); check = false)
            issuccess(ch) || return T(1e18)
            b = b .- (ch \ grad)
        end
        J, _, H = joint_terms(b, η0, ησ, ην, invs)
        ch = cholesky(Symmetric(H); check = false)
        issuccess(ch) || return T(1e18)
        val = J + sum(lsg) + 0.5 * logdet(ch)
        isfinite(val) || return T(1e18)
        return val
    end
    nll(θ) = nll_at(θ, last_b, update_last = true)
    nll_cold(θ) = nll_at(θ, zeros(q), update_last = false)

    # Interior start. Gamma: the fixed-effects fit (shape and mean are well behaved).
    # Student: OLS mean, sigma at half the residual spread, nu = 2 + e^eta at 12 — NOT the
    # fixed-effects Student fit, which sits at the nu -> 2 boundary when the random
    # effects are ignored and then stalls there (ChickWeight: 18 logLik short of drmTMB).
    θ0 = zeros(k0 + nα)
    if kind isa Val{:student}
        βμ0 = Xμ \ yv
        θ0[1:pμ] .= βμ0
        θ0[pμ+1] = log(std(yv - Xμ * βμ0) + eps()) - log(2.0)
        θ0[pμ+pσ+1] = log(10.0)
    else
        θ0[1:k0] .= _starting_fit(() -> _indep_fixed_start(kind, fam, yv, Xμ, Xσ, Xν, nmμ, nmσ, nmν, g_tol))[1:k0]
    end
    offset === nothing || (θ0[1:pμ] .= _offset_start(θ0[1:pμ], Xμ, offset))   # #938
    base = kind isa Val{:student} ? θ0[pμ+1] : log(0.3)
    for k in 1:K
        sw = all(==(1.0), W[k]) ? 1.0 : max(std(W[k]), 1e-8)
        θ0[sdoffs[k]+1] = base - log(sw)
    end
    if start !== nothing                               # caller-supplied start (the zero-mass multi-start)
        length(start) == length(θ0) || throw(ArgumentError("start has length $(length(start)), expected $(length(θ0))"))
        θ0 .= Float64.(start)
    end
    # BFGS first: on the near-flat slope-variance ridge L-BFGS stalled at a 1e18 line-search
    # probe (simulated growth data) while BFGS reaches drmTMB's optimum in 5–25 iterations.
    opts = Optim.Options(g_tol = g_tol, iterations = 1000, f_reltol = NaN, x_abstol = NaN, x_reltol = NaN)
    function search(θs)
        local r = Optim.optimize(nll, θs, Optim.BFGS(), opts; autodiff = :forward)
        for k in 1:8                                   # bounded restarts (see student.jl #827)
            (Optim.converged(r) && nll(Optim.minimizer(r)) < 1e17) && break
            local r2 = Optim.optimize(nll, Optim.minimizer(r), isodd(k) ? Optim.LBFGS() : Optim.BFGS(),
                                      opts; autodiff = :forward)
            nll(Optim.minimizer(r2)) < nll(Optim.minimizer(r)) || break
            r = r2
        end
        return r
    end
    res = search(θ0)
    if kind isa Val{:beta} && start === nothing        # never below the fixed-effect model it contains (#2154)
        θnest = copy(θ0)
        θnest[sdoffs[1:K].+1] .= _INDEP_NESTED_LOGSD
        vnest = nll_cold(θnest)                        # cold: leaves the warm start, so an unaffected fit is unchanged
        nested = vnest < 1e17 && !(vnest >= Optim.minimum(res) - 1e-6)
        if nested
            res = Optim.optimize(nll, θnest, Optim.BFGS(), opts; autodiff = :forward)
        end
        # At an SD of zero the gradient in log SD vanishes, so the optimiser stays there even where a
        # positive SD is far better (#2154). Restart with each absent SD back at its starting value.
        sdi = sdoffs[1:K] .+ 1
        gone = [i for i in sdi if Optim.minimizer(res)[i] <= _INDEP_ABSENT_LOGSD]
        # Each restart is a whole fit, and an SD of zero is common in ordinary data, so they run only
        # after a refit from the fixed-effect model (that fit has every SD at zero, and its sigma does not
        # show whether a level is tight), or when some rows have a far smaller sigma than others.
        σi = (pμ+1):(pμ+pσ)
        lσ = Xσ * Optim.minimizer(res)[σi]
        lomin, lomax = extrema(lσ)
        if !isempty(gone) && (nested || (lomin < _INDEP_TIGHT_LOGSIGMA && lomax - lomin > _INDEP_TIGHT_GAP))
            θc = copy(Optim.minimizer(res)); vbest = nll_cold(θc)
            sets = [[i] for i in gone]
            length(gone) > 1 && push!(sets, gone)
            starts = [(θr = copy(θc); θr[set] .= θ0[set]; θr) for set in sets]
            # The rows with the smallest sigma can also be explained the other way round: a smaller sigma
            # and a random effect that takes up their spread. Releasing the SD alone does not get there.
            lo = max(lomin, -15.0)
            for Δ in (1.0, 3.0)
                θσ = Xσ \ [l <= lo + 1 ? l - Δ : l for l in lσ]
                for set in sets
                    θr = copy(θc); θr[σi] .= θσ; θr[set] .= θ0[set] .+ (lo - base)
                    push!(starts, θr)
                end
            end
            for θr in starts
                bkeep = copy(last_b)
                res2 = Optim.optimize(nll, θr, Optim.BFGS(), opts; autodiff = :forward)
                v2 = nll_cold(Optim.minimizer(res2))
                if v2 < vbest - 1e-6
                    res = res2; vbest = v2
                else
                    last_b .= bkeep                    # a rejected restart leaves the fit as it was
                end
            end
        end
        # The density above changes the path of the search, which can then end at a lower local
        # optimum than the previous code reached. Where the two have differed, repeat that search and
        # continue from its end point if it scores higher here.
        if parted[]
            bkeep = copy(last_b); vbest = nll_cold(Optim.minimizer(res))
            fill!(last_b, 0); plain[] = true
            θp = Optim.minimizer(search(θ0))
            plain[] = false; fill!(last_b, 0)
            if nll_cold(θp) < 1e17
                res2 = Optim.optimize(nll, θp, Optim.BFGS(), opts; autodiff = :forward)
                if nll_cold(Optim.minimizer(res2)) < vbest - 1e-6
                    res = res2; bkeep = copy(last_b)
                end
            end
            last_b .= bkeep
        end
    end
    θ̂ = Optim.minimizer(res)
    nllhat = nll(θ̂)
    gfinal = ForwardDiff.gradient(nll, θ̂)
    Hfinal = ForwardDiff.hessian(nll, θ̂)
    # Beta (#2154): `Optim.converged` also accepts a line search that could not move, so ask for a
    # stationary point; at a tiny sigma only the unit-free test can be met (the mean's curvature is ~ 1/σ²).
    stationary = kind isa Val{:beta} ? Optim.g_converged(res) || _unitfree_converged(Hfinal, gfinal) :
                 Optim.converged(res)
    converged = nllhat < 1e17 && all(isfinite, gfinal) &&
                (stationary || _laplace_outer_converged(res, nllhat, gfinal, θ̂, n, g_tol))
    famname = _indep_famname(kind)
    V = _vcov_from_hessian(Hfinal;
                           context = "Laplace $famname (independent random intercepts/slopes)")
    labels = [c[4] for c in comps]
    blocks = Pair{Symbol,UnitRange{Int}}[:mu => 1:pμ]
    names = Pair{Symbol,Vector{String}}[:mu => nmμ]
    sigblock = _indep_sigma_block(kind)                # `:sigma`, or `:cutpoints` for the ordinal kind
    has_sigma && (push!(blocks, sigblock => (pμ+1):(pμ+pσ)); push!(names, sigblock => nmσ))
    nublock = _indep_nu_block(kind)                    # `:nu`, or `:zi` / `:hu` for the zero-mass kinds
    has_nu && (push!(blocks, nublock => (pμ+pσ+1):k0); push!(names, nublock => nmν))
    if has_sdreg                                       # one `:sd` block of all α_k, as the Gaussian multi route
        sdnames = String[]
        for k in 1:K
            nmk = length(comps[k]) >= 6 ? comps[k][6] : ["(Intercept)"]
            append!(sdnames, K > 1 ? string.(labels[k], ": ", nmk) : String.(nmk))
        end
        push!(blocks, :sd => (k0+1):(k0+nα)); push!(names, :sd => sdnames)
    else
        push!(blocks, :resd => (k0+1):(k0+K)); push!(names, :resd => labels)
    end
    ημ̂ = _eta_with_offset(Xμ, θ̂[1:pμ], offset)
    means = Dict(:mu => _indep_mean.(Ref(kind), ημ̂)); obs = Dict(:mu => _indep_obsval(kind, yv))   # population mean (b = 0)
    scales = has_sigma ? Dict(:sigma => _indep_sigma_scale(kind, Xσ * θ̂[(pμ+1):(pμ+pσ)])) : Dict{Symbol,Vector{Float64}}()
    if has_nu
        ην_hat = Float64.(Xν * θ̂[(pμ+pσ+1):k0])
        scales[nublock] = _indep_nu_scale(kind, ην_hat)
        kind isa Val{:student} && (scales[:eta_nu] = ην_hat)
    end
    means, scales = _indep_post(kind, yv, means, scales, ημ̂, θ̂, pμ, pσ)
    _record_clamps!(scales; _indep_clamps(kind)...)
    kind isa Val{:beta} && _warn_at_clamp("Beta independent random intercepts/slopes",   # as `_fit_beta` (#1225)
                                          ["log sigma" => (Xσ * θ̂[(pμ+1):(pμ+pσ)], -15.0, 15.0)])
    kind isa Val{:binomial} && (scales[:trials] = Float64[t for (_, t) in yv])   # per-row trials, as every other Binomial route
    if _indep_records_modes(kind)
        # Conditional modes at θ̂ (a fresh inner solve from zero, the same solver as the objective),
        # kept as the per-row contribution Z b̂ for `fitted(fit)` (conditional default).
        ησ̂, ην̂ = _indep_aux_eta(kind, yv, has_sigma ? Xσ : nothing, has_nu ? Xν : nothing, θ̂, pμ, pσ, k0, Float64)
        lsĝ = vcat([Zs[k] * θ̂[sdoffs[k]+1:sdoffs[k+1]] for k in 1:K]...)
        b̂m, okm = inner_mode(ημ̂, ησ̂, ην̂, exp.(-2 .* lsĝ), zeros(q))
        if okm && all(isfinite, b̂m)
            _record_cond_fit!(scales, [sum(W[k][i] * b̂m[cols[k][i]] for k in 1:K) for i in 1:n])
        else
            scales[:cond_fit_failed] = [1.0]
        end
    end
    lsg_hat = vcat([Zs[k] * θ̂[sdoffs[k]+1:sdoffs[k+1]] for k in 1:K]...)
    if nllhat < 1e17 && minimum(lsg_hat) <= -(_INDEP_LOGSD_GUARD - _INDEP_WALL_TOL)
        scales[:cond_logsd_wall] = [minimum(lsg_hat)]
        warn_wall && _warn_indep_logsd_wall()
    end
    fit = DrmFit(fam, blocks, names, θ̂, V, -nllhat, n, converged, means, obs, scales)
    nll_out = _IndepReNll(nll, nll_cold)
    return _withiterations(_withmarginal(_withnll(fit, nll_out), :Laplace), Optim.iterations(res))
end

# Build `(w, gidx, G, label)` components for a mean made only of `(1 | g)` and
# `(0 + x | g)` terms with at least one slope; `nothing` otherwise (the caller
# keeps its existing routes). Slope labels are `"g:x"` so `vc`/`re_sd` keep the
# intercept and slope SDs of one factor apart.
function _has_indep_slopes(re)
    kinds = [_re_kind(r[1])[1] for r in re]
    return all(in((:intercept, :slope)), kinds) && any(==(:slope), kinds)
end

function _indep_slope_comps(re, data, n::Int)
    _has_indep_slopes(re) || return nothing
    return _indep_term_comps(re, data, n)
end

# The components of independent `(1 | g)` / `(0 + x | g)` terms, with or without a slope among them.
function _indep_term_comps(re, data, n::Int)
    kinds = [_re_kind(r[1]) for r in re]
    return map(zip(re, kinds)) do ((_, grp), (kind, var))
        gidx, G = _group_index(getproperty(data, grp))
        w = kind === :intercept ? ones(n) : Float64.(getproperty(data, var))
        (w, gidx, G, kind === :intercept ? String(grp) : "$(grp):$(var)")
    end
end

# ---------------------------------------------------------------------------
# `sd(g, coef(·)) ~ …` formulas on independent terms (and on crossed intercepts), non-Gaussian.
#
# Same dense TMB-convention Laplace as above with a group-level log-SD regression per component,
# log σ_{kg} = Z_k[g, ·] α_k (a component without a formula keeps the constant SD). This is the
# route drmTMB takes for these shapes; the family's own single-term SD routes keep their
# integrators and are not used here.
# ---------------------------------------------------------------------------

# The shape this route takes: two or more independent terms `(1 | g)` / `(0 + x | g)` on the
# mean, no structured or `meta_V` terms, and only ordinary mean `sd()` targets. `nothing` otherwise.
function _indep_sd_shape(f::DrmFormula; min_terms::Int = 2)
    rhs = Dict(f.forms)
    haskey(rhs, :mu) || return nothing
    # A structured term (`animal`, `relmat`, `spatial`, ...) with a slope makes `_split_ranef` throw its own
    # message; that is not this route's shape, so leave the error to the route that owns the term.
    split = try
        _split_ranef(rhs[:mu])
    catch err
        err isa ArgumentError || rethrow()
        return nothing
    end
    fixed_mu, re, mv, st = split
    (mv === nothing && st === nothing && length(re) >= min_terms) || return nothing
    all(r -> _laplace_lhs_kind(r[1]) in (:intercept, :slope), re) || return nothing
    kinds = [_re_kind(r[1]) for r in re]
    all(k -> k[1] in (:intercept, :slope), kinds) || return nothing
    isempty(_sdphylo_parts(f)) || return nothing
    targets = _sd_target_parts(f)
    isempty(targets) && return nothing
    all(item -> item.target.level === :iid && item.target.dpar === :mu &&
                item.target.block === nothing, targets) || return nothing
    return (; fixed_mu, re, kinds, targets)
end

# Does the `sd()` target `t` belong to the random-effect coefficient `m` on grouping `grp`?
# A bare `sd(grp) ~ …` (no `coef(·)`) names the grouping's only random-effect coefficient — the
# binding the single-term `marginal = :LA` SD routes already use (#1677). On a grouping with
# two or more coefficients the bare form is ambiguous and is refused up front by
# `_refuse_bare_sd_multi_coef` (drmTMB#2018), so it never reaches this predicate there.
function _sd_target_binds(t, grp::Symbol, m::Symbol, ids)
    t.group === grp || return false
    t.member === m && return true
    t.member === nothing || return false
    return count(id -> id[1] === grp, ids) == 1
end

# drmTMB#2018: a bare `sd(grp) ~ …` on a grouping with two or more random-effect coefficients
# (e.g. `(1 | grp) + (0 + x | grp)`) used to bind silently to the intercept. drmTMB aborts on
# that shape; so does this, naming the coefficients and the explicit spellings.
function _refuse_bare_sd_multi_coef(targets, ids, prefix::AbstractString)
    for item in targets
        t = item.target
        t.member === nothing || continue
        coefs = [id[2] for id in ids if id[1] === t.group]
        length(coefs) ≥ 2 || continue
        grp = t.group
        throw(ArgumentError(
            "$prefix: ambiguous `sd($grp)` target. Group `$grp` has multiple random-effect " *
            "coefficients: " * join(string.(coefs), ", ") * ". Name one with " *
            join(("`sd($grp, coef($c)) ~ …`" for c in coefs), " or ") * "."))
    end
end

# Build the components `(w, gidx, G, label, Zg, nmsd)` of an `sd()` model on independent terms.
function _indep_sd_comps(f::DrmFormula, shape, data, famname::AbstractString)
    re, kinds, targets = shape.re, shape.kinds, shape.targets
    n = length(getproperty(data, f.response))
    mem = Symbol[k === :intercept ? :intercept : v for (k, v) in kinds]
    ids = [(re[i][2], mem[i]) for i in eachindex(re)]
    allunique(ids) || throw(ArgumentError(
        "drm ($famname): repeated random-effect term on one grouping in the mean formula."))
    _refuse_bare_sd_multi_coef(targets, ids, "drm ($famname)")
    used = Set{Int}()
    comps = Any[]
    for i in eachindex(re)
        grp = re[i][2]; m = mem[i]
        hasproperty(data, grp) || throw(ArgumentError(
            "drm ($famname): grouping variable `$grp` of the random-effect term is not a column of `data`."))
        gidx, G = _group_index(getproperty(data, grp); col = grp)
        hit = findall(item -> _sd_target_binds(item.target, grp, m, ids), targets)
        length(hit) ≤ 1 || throw(ArgumentError(
            "drm ($famname): one `sd($grp, coef($m)) ~ …` formula per term."))
        if isempty(hit)
            Zg = ones(G, 1); nm = ["(Intercept)"]
        else
            item = targets[hit[1]]
            push!(used, hit[1])
            Zg, nm = _sd_group_design(f.response, item.rhs, data, gidx, G, grp;
                                      schema_cache = f.schema_cache, schema_key = item.key)
            size(Zg, 2) ≤ G && rank(Zg) == size(Zg, 2) || throw(ArgumentError(
                "drm ($famname): the SD target for `$m` has a rank-deficient group-level design."))
        end
        w = ones(n)
        if m !== :intercept
            _require_finite_data_column(data, m)
            w = Float64.(getproperty(data, m))
        end
        label = m === :intercept ? string(grp) : "$(grp):$(m)"
        push!(comps, (w, gidx, G, label, Matrix{Float64}(Zg), Vector{String}(nm)))
    end
    length(used) == length(targets) || throw(ArgumentError(
        "drm ($famname): an `sd()` target names a coefficient that is not a random-effect term in " *
        "the mean formula (terms: " * join(string.(ids), ", ") * ")."))
    return comps
end

# Shared guards: the model may carry only `mu`, the family's own dispersion formulas and SD formulas;
# no offset, no missing responses.
function _indep_sd_guard(f::DrmFormula, shape, data, famname::AbstractString; extra = (:sigma,))
    allowed = Set(vcat([:mu], collect(extra), [item.key for item in shape.targets]))
    all(pair -> first(pair) in allowed || (first(pair) === :sigma && last(pair) == ConstantTerm(1)),
        f.forms) || throw(ArgumentError(
        "drm ($famname): `sd()` formulas on independent random-effect terms are fitted with only " *
        "the `mu`" * join((", `$e`" for e in extra)) * " and `sd()` formulas."))
    for pn in extra                                    # fixed dispersion submodels only, as the single-term SD routes
        r = get(Dict(f.forms), pn, ConstantTerm(1))
        r == ConstantTerm(1) || throw(ArgumentError(
            "drm ($famname): `sd()` formulas on independent random-effect terms require a fixed " *
            "`$pn ~ 1` submodel."))
    end
    all(_formula_response_observed_mask(f, data)) || throw(ArgumentError(
        "drm ($famname): `sd()` formulas on independent random-effect terms require observed " *
        "responses; remove incomplete rows first."))
    _, off = _extract_offset(shape.fixed_mu)
    off === nothing || throw(ArgumentError(
        "drm ($famname): `offset(...)` is not available with `sd()` formulas on independent terms."))
    return nothing
end

# Poisson / NB2 / Gamma / Beta / Tweedie / Student on the log-/logit-/identity-mean (response `y`).
function _drm_indep_sd_laplace(f::DrmFormula, fam, kind::Val, shape; data, g_tol::Real = 1e-8)
    famname = _indep_famname(kind)
    has_sigma = !(kind isa Union{Val{:poisson},Val{:binomial}})
    has_nu = kind isa Union{Val{:student},Val{:tweedie}}
    extra = has_nu ? (:sigma, :nu) : has_sigma ? (:sigma,) : ()
    _indep_sd_guard(f, shape, data, famname; extra)
    rhs = Dict(f.forms)
    fixed_mu, _ = _extract_offset(shape.fixed_mu)
    y, Xμ, nmμ = _design(f.response, fixed_mu, data)
    if kind isa Val{:binomial}
        y, ntr = _binomial_response(f, data)
        y = collect(zip(y, ntr))
    elseif kind isa Union{Val{:poisson},Val{:nb2}}
        all(yi -> yi >= 0 && isinteger(yi), y) ||
            throw(ArgumentError("$famname requires non-negative integer counts as the response"))
    elseif kind isa Val{:gamma}
        all(yi -> yi > 0, y) || throw(ArgumentError("Gamma() requires strictly positive responses"))
    elseif kind isa Val{:beta}
        all(yi -> 0 < yi < 1, y) ||
            throw(ArgumentError("Beta() requires responses strictly in the open interval (0, 1)"))
    elseif kind isa Val{:tweedie}
        all(yi -> yi >= 0, y) || throw(ArgumentError("Tweedie() requires non-negative responses"))
    end
    Xσ = nmσ = Xν = nmν = nothing
    if has_sigma
        _, Xσ, nmσ = _design(f.response, get(rhs, :sigma, ConstantTerm(1)), data)
    else
        nmσ = String[]
    end
    if has_nu
        _, Xν, nmν = _design(f.response, get(rhs, :nu, ConstantTerm(1)), data)
    else
        nmν = String[]
    end
    comps = _indep_sd_comps(f, shape, data, famname)
    return _withformula(_fit_indep_re_laplace(fam, kind, y, Xμ, Xσ, Xν, comps, nmμ, nmσ, nmν, g_tol), f)
end

# Opt-in `marginal = :Laplace` on the single-term and independent-term `sd()` routes (the
# quadrature routes stay the default). Returns `nothing` unless the Laplace objective was asked for;
# then one independent term or more, each `(1 | g)` or `(0 + x | g)`, with `sd(g, coef(.)) ~ ...`
# formulas on the mean, are fitted by the dense TMB-convention Laplace of this file, which is the
# objective drmTMB optimises. Every other `sd()` shape is refused rather than rerouted.
function _laplace_sd_route(f::DrmFormula, fam, kind::Val, marginal; data, g_tol::Real = 1e-8,
                           fallback::Bool = false)
    _scalar_laplace_requested(marginal) || return nothing
    fam isa Binomial && fam.link !== :logit && throw(ArgumentError(
        "Binomial links other than :logit are not available with `marginal = :Laplace`."))
    shape = _indep_sd_shape(f; min_terms = 1)
    shape === nothing && fallback && return nothing     # the caller owns this shape
    shape === nothing && throw(ArgumentError(
        "drm ($(_indep_famname(kind))): `marginal = :Laplace` with `sd()` formulas covers independent " *
        "intercept and numeric-slope terms `(1 | g)` / `(0 + x | g)` on the mean only. Use `marginal = :LA` " *
        "(the default) for structured, correlated, or distributional-parameter SD formulas."))
    return _drm_indep_sd_laplace(f, fam, kind, shape; data, g_tol)
end

# ---------------------------------------------------------------------------
# `(1 | g) + (0 + x | g)` on ONE grouping with `sd(g, coef(·)) ~ …`: LogNormal() and
# TruncatedNegBinomial2() (drmTMB#2230).
#
# Same model and TMB-convention Laplace marginal as the dense route above, in the non-centred
# form drmTMB uses. With both terms on one grouping the inner Hessian is block diagonal, so
# every group is a 2×2 solve and the cost is linear in the number of rows:
#
#     η_i = X_i′β + s_1g w_1i u_1g + s_2g w_2i u_2g,   u ~ N(0, I),   log s_kg = clamp(Z_k[g,·]α_k),
#     nll = Σ_g { Σ_{i∈g} −log f(y_i | η_i(û)) + ½‖û_g‖² + ½ log det H_g },   H_g = I + Σ_i d_i z_i z_i′,
#
# z_i = (s_1g w_1i, s_2g w_2i) and d_i the OBSERVED second derivative of −log f in η, as in TMB.
# (Expected weights move the zero-truncated NB2 log-likelihood by 0.24 on the fixture of
# test_drm2230_truncnb2_uncorr_sd.jl.) LogNormal is Gaussian on log y, so the Laplace value is the
# exact marginal likelihood.
# ---------------------------------------------------------------------------

# drmTMB's default soft clamp of log(sigma) and of the `sd()` linear predictors.
_pair_clamp(x) = _softclamp(x, -12.0, 12.0, 3.0)

# (−log f, d/dη, observed d²/dη², expected d²/dη²) for one row; `y` is log y for LogNormal.
function _pair_obs_terms(::Val{:lognormal}, y, η, lσ)
    iv = exp(-2 * lσ); r = y - η
    return iv * r^2 / 2 + lσ + log(2π) / 2 + y, -iv * r, iv, iv
end

function _pair_obs_terms(::Val{:tnb}, y, η, lσ)
    θ = exp(-2 * lσ); μ = exp(η); k = round(Int, y)
    lp0 = -θ * log1p(μ / θ); p0 = exp(lp0); p1 = -expm1(lp0)     # P(0), 1 − P(0)
    val = -(_nb2_logpmf(θ, μ, k) - log(p1))
    a = θ * μ / (θ + μ)                                          # −d log P(0) / dη
    da = θ^2 * μ / (θ + μ)^2
    curv(m) = θ * μ * (m + θ) / (θ + μ)^2 + da * p0 / p1 - a^2 * p0 / p1^2
    return val, (y + θ) * μ / (θ + μ) - y + a * p0 / p1, curv(y), curv(μ / p1)
end

# Joint penalised −log density of one group at u, its gradient and Hessian (h11, h12, h22).
function _pair_group_terms(kind::Val, idx, y, η0, lσ, W, s1, s2, u1, u2; expected::Bool = false)
    T = promote_type(eltype(η0), eltype(lσ), typeof(s1), typeof(s2), typeof(u1), typeof(u2))
    J::T = (u1^2 + u2^2) / 2; g1::T = u1; g2::T = u2
    h11 = one(T); h12 = zero(T); h22 = one(T)
    @inbounds for i in idx
        z1 = s1 * W[i, 1]; z2 = s2 * W[i, 2]
        v, d1, dobs, dexp = _pair_obs_terms(kind, y[i], η0[i] + z1 * u1 + z2 * u2, lσ[i])
        d = expected ? dexp : dobs
        J += v; g1 += d1 * z1; g2 += d1 * z2
        h11 += d * z1^2; h12 += d * z1 * z2; h22 += d * z2^2
    end
    return J, g1, g2, h11, h12, h22
end
_pair_pd(h11, h12, h22) = h11 > 0 && h11 * h22 - h12^2 > 0      # false for NaN
_pair_solve(g1, g2, h11, h12, h22) = (D = h11 * h22 - h12^2;
    ((h22 * g1 - h12 * g2) / D, (h11 * g2 - h12 * g1) / D))

# Terms at u with the observed Hessian, or with the expected one (`fisher = true`) where the
# observed block is not positive definite.
function _pair_terms_pd(kind::Val, idx, y, η0, lσ, W, s1, s2, u1, u2)
    t = _pair_group_terms(kind, idx, y, η0, lσ, W, s1, s2, u1, u2)
    (_pair_pd(t[4], t[5], t[6]) || !isfinite(t[1])) && return t, false
    return _pair_group_terms(kind, idx, y, η0, lσ, W, s1, s2, u1, u2; expected = true), true
end

# Conditional mode of one group: safeguarded Newton from u = 0 in Float64. Always started cold, so
# the objective is a pure function of θ.
function _pair_mode(kind::Val, idx, y, η0, lσ, W, s1, s2; maxiter::Int = 100)
    u1 = u2 = 0.0
    for _ in 1:maxiter
        t, _ = _pair_terms_pd(kind, idx, y, η0, lσ, W, s1, s2, u1, u2)
        isfinite(t[1]) || return u1, u2, false
        J = t[1]; δ1, δ2 = _pair_solve(t[2:6]...)
        isfinite(δ1) && isfinite(δ2) || return u1, u2, false
        # converged, or the predicted decrease is below what J resolves
        if max(abs(δ1), abs(δ2)) <= 1e-12 * (1 + max(abs(u1), abs(u2))) ||
           t[2] * δ1 + t[3] * δ2 <= 4 * eps(1 + abs(J))
            return u1 - δ1, u2 - δ2, true
        end
        step = 1.0
        while true
            Jn = _pair_group_terms(kind, idx, y, η0, lσ, W, s1, s2, u1 - step * δ1, u2 - step * δ2)[1]
            Jn <= J && break
            step /= 2
            step < 1e-10 && return u1, u2, false
        end
        u1 -= step * δ1; u2 -= step * δ2
    end
    return u1, u2, false
end

# Negative marginal log-likelihood of one group: `(value, û_1, û_2, fisher)`. `rule` with one node is
# the Laplace approximation; more nodes give adaptive Gauss-Hermite quadrature at the same mode.
function _pair_group_nll(kind::Val, idx, y, η0, lσ, W, s1::T, s2::T, rule::_AGHQRule) where {T}
    p = _indep_primal
    m1, m2, ok = _pair_mode(kind, idx, y, _PrimalView(η0), _PrimalView(lσ), W, p(s1), p(s2))
    ok || return T(Inf), m1, m2, false
    u1 = T(m1); u2 = T(m2)
    if T !== Float64                        # carry dû/dθ and d²û/dθ² (implicit function theorem)
        for _ in 1:2
            t, _ = _pair_terms_pd(kind, idx, y, η0, lσ, W, s1, s2, u1, u2)
            δ1, δ2 = _pair_solve(t[2:6]...)
            u1 -= δ1; u2 -= δ2
        end
    end
    t, fisher = _pair_terms_pd(kind, idx, y, η0, lσ, W, s1, s2, u1, u2)
    J, _, _, h11, h12, h22 = t
    halflogdet = log(h11 * h22 - h12^2) / 2
    rule.K == 1 && return J + halflogdet, m1, m2, fisher
    c11 = sqrt(h11); c21 = h12 / c11; c22 = sqrt(h22 - c21^2)     # H = C C′, nodes û + √2 C⁻ᵀ z
    vals = map(axes(rule.Z, 2)) do j
        e2 = rule.Z[2, j] / c22; e1 = (rule.Z[1, j] - c21 * e2) / c11
        rule.lw[j] - _pair_group_terms(kind, idx, y, η0, lσ, W, s1, s2,
                                       u1 + sqrt(2.0) * e1, u2 + sqrt(2.0) * e2)[1]
    end
    mx = maximum(vals)
    return halflogdet + log(π) - mx - log(sum(v -> exp(v - mx), vals)), m1, m2, fisher
end

# Float64 values of a (possibly dual) vector, without a copy per group.
struct _PrimalView{V<:AbstractVector} <: AbstractVector{Float64}
    v::V
end
Base.size(p::_PrimalView) = size(p.v)
Base.@propagate_inbounds Base.getindex(p::_PrimalView, i::Int) = _indep_primal(p.v[i])

# Objective over θ = [β_μ; β_σ; α_1; α_2]. `(obj)(θ)` is the negative log-likelihood;
# `_pair_eval(obj, θ)` also returns the 2×G modes and the per-group expected-Hessian flags.
struct _PairSdNll{K<:Val,V,M}
    kind::K; y::V; Xμ::M; Xσ::M; W::Matrix{Float64}; Z1::Matrix{Float64}; Z2::Matrix{Float64}
    members::Vector{Vector{Int}}; rule::_AGHQRule
end
function _PairSdNll(kind::Val, y, Xμ, Xσ, comps; nq::Int = 1)
    members = [Int[] for _ in 1:comps[1][3]]
    for (i, g) in enumerate(comps[1][2])
        push!(members[g], i)
    end
    return _PairSdNll(kind, Vector{Float64}(y), Matrix{Float64}(Xμ), Matrix{Float64}(Xσ),
                      hcat(comps[1][1], comps[2][1]), comps[1][5], comps[2][5], members, _AGHQRule(2, nq))
end
function _pair_eval(o::_PairSdNll, θ)
    pμ = size(o.Xμ, 2); k0 = pμ + size(o.Xσ, 2); k1 = k0 + size(o.Z1, 2)
    η0 = o.Xμ * θ[1:pμ]
    lσ = _pair_clamp.(o.Xσ * θ[pμ+1:k0])
    s1 = exp.(_pair_clamp.(o.Z1 * θ[k0+1:k1])); s2 = exp.(_pair_clamp.(o.Z2 * θ[k1+1:end]))
    G = length(o.members); U = zeros(2, G); fisher = falses(G)
    total = zero(eltype(θ))
    for g in 1:G
        val, U[1, g], U[2, g], fisher[g] =
            _pair_group_nll(o.kind, o.members[g], o.y, η0, lσ, o.W, s1[g], s2[g], o.rule)
        total += val
    end
    isfinite(total) || (total = oftype(total, 1e18))              # failure value of these routes, never NaN
    return total, U, fisher, s1, s2
end
(o::_PairSdNll)(θ) = _pair_eval(o, θ)[1]

# The admitted shape: exactly `(1 | g)` and `(0 + x | g)` on one grouping, with ordinary mean
# `sd()` targets. `nothing` otherwise.
function _pair_sd_shape(f::DrmFormula)
    shape = _indep_sd_shape(f)
    shape === nothing && return nothing
    (length(shape.re) == 2 && shape.re[1][2] === shape.re[2][2] &&
     sort!([string(k[1]) for k in shape.kinds]) == ["intercept", "slope"]) || return nothing
    return shape
end

_pair_response(::Val{:lognormal}, y) = log.(y)
_pair_response(::Val{:tnb}, y) = Float64.(y)
function _pair_check_response(::Val{:lognormal}, y)
    all(yi -> isfinite(yi) && yi > 0, y) ||
        throw(ArgumentError("LogNormal() requires finite, strictly positive responses"))
end
function _pair_check_response(::Val{:tnb}, y)
    all(yi -> yi >= 1 && isinteger(yi), y) || throw(ArgumentError(
        "TruncatedNegBinomial2() requires positive integer counts (≥ 1) as the response"))
end

function _drm_pair_sd_laplace(f::DrmFormula, fam, kind::Val, shape; data, g_tol::Real = 1e-8,
                              se::Bool = true)
    famname = string(nameof(typeof(fam)))
    _indep_sd_guard(f, shape, data, famname)
    y, Xμ, nmμ = _design(f.response, first(_extract_offset(shape.fixed_mu)), data)
    _, Xσ, nmσ = _design(f.response, ConstantTerm(1), data)
    _pair_check_response(kind, y)
    comps = _indep_sd_comps(f, shape, data, famname)
    yv = _pair_response(kind, y); n = length(yv)
    nll = _PairSdNll(kind, yv, Xμ, Xσ, comps)
    pμ = size(Xμ, 2); k0 = pμ + 1

    # Interior start: least squares on the log response, spread split evenly over the three scales.
    ly = kind isa Val{:tnb} ? log.(yv .+ 0.5) : yv
    β0 = Xμ \ ly
    base = log(std(ly - Xμ * β0) / sqrt(3) + eps())
    sdstart(k, Z) = Z \ fill(base - log(max(sqrt(sum(abs2, comps[k][1]) / n), 1e-8)), size(Z, 1))
    θ0 = vcat(β0, base, sdstart(1, nll.Z1), sdstart(2, nll.Z2))
    opts = Optim.Options(g_tol = g_tol, iterations = 1000, f_reltol = NaN, x_abstol = NaN, x_reltol = NaN)
    res = Optim.optimize(nll, θ0, Optim.BFGS(), opts; autodiff = :forward)
    for k in 1:8                                       # bounded restarts, as `_fit_indep_re_laplace`
        (Optim.converged(res) && Optim.minimum(res) < 1e17) && break
        res2 = Optim.optimize(nll, Optim.minimizer(res), isodd(k) ? Optim.LBFGS() : Optim.BFGS(),
                              opts; autodiff = :forward)
        Optim.minimum(res2) < Optim.minimum(res) || break
        res = res2
    end
    θ̂ = Optim.minimizer(res)
    nllhat, U, fisher, s1, s2 = _pair_eval(nll, θ̂)
    grad = ForwardDiff.gradient(nll, θ̂)
    converged = nllhat < 1e17 && !any(fisher) && all(isfinite, grad) &&
                (Optim.converged(res) || _laplace_outer_converged(res, nllhat, grad, θ̂, n, g_tol))
    any(fisher) && @warn "$famname: the observed inner Hessian is not positive definite in " *
        "$(count(fisher)) group(s) at the estimates; the expected Hessian was used there, so the fit " *
        "is reported as not converged (`fit.scales[:cond_inner_fisher]` marks the groups)."
    V = se ? _vcov_from_hessian(ForwardDiff.hessian(nll, θ̂); context = "Laplace $famname (independent " *
            "intercept and slope with `sd()` formulas)") : fill(NaN, length(θ̂), length(θ̂))

    # LogNormal keeps the names its two-formula fits already had from the Gaussian route ("g x").
    label(c) = kind isa Val{:lognormal} ? replace(c[4], ":" => " ") : c[4]
    sdnames = reduce(vcat, [string.(label(c), ": ", c[6]) for c in comps])
    blocks = [:mu => 1:pμ, :sigma => k0:k0, :sd => (k0+1):length(θ̂)]
    names = [:mu => nmμ, :sigma => nmσ, :sd => sdnames]
    gidx = comps[1][2]
    scales = Dict(:sigma => fill(exp(_pair_clamp(θ̂[k0])), n), :cond_inner_fisher => Float64.(fisher))
    _record_cond_fit!(scales, [s1[g] * nll.W[i, 1] * U[1, g] + s2[g] * nll.W[i, 2] * U[2, g]
                               for (i, g) in enumerate(gidx)])
    # quantile residuals condition on the modes, as the sibling two-term SD routes do
    haskey(scales, :cond_fit_eta_re) && (scales[:cond_eta_re] = copy(scales[:cond_fit_eta_re]))
    fit = DrmFit(fam, blocks, names, θ̂, V, -nllhat, n, converged,
                 Dict(:mu => exp.(Xμ * θ̂[1:pμ])), Dict(:mu => Float64.(y)), scales)
    fit = _withiterations(_withnll(fit, nll), Optim.iterations(res))
    # LogNormal: the Laplace value is the exact marginal, so the fit keeps the default tag.
    return _withformula(kind isa Val{:tnb} ? _withmarginal(fit, :Laplace) : fit, f)
end
