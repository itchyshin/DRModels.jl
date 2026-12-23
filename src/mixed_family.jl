# mixed_family.jl — CROSS-FAMILY bivariate via a shared per-observation latent.
#
#   y1_i ~ fam1(η1_i),  y2_i ~ fam2(η2_i),   η_k = X_k β_k + λ_k u_i,  u_i ~ N(0,1)
#
# The shared scalar latent u_i induces dependence between two responses that may be
# from DIFFERENT families (e.g. Gaussian × Poisson). The 1-D integral over u is done
# by Gauss–Hermite quadrature (K nodes), so the marginal is smooth and
# ForwardDiff-friendly (LBFGS, autodiff=:forward). The dependence is reported on the
# link/latent scale via `link_residual` (Nakagawa & Schielzeth 2010):
#     ρ = λ1 λ2 / sqrt((λ1² + v1) (λ2² + v2)).
# For Gaussian × Gaussian the marginal is exactly bivariate normal, so logLik and ρ
# reduce to the residual-correlation (rho12) model (identifiability note below).
#
# Identifiability: λ1 is fixed positive (λ1 = exp(lλ1)) to remove the u → -u sign
# flip. When BOTH axes are Gaussian the individual loadings are not separately
# identified (a flat λ1 ridge), but the marginal covariance — hence logLik and ρ —
# are; for Gaussian × non-Gaussian (no free residual variance on the non-Gaussian
# axis) all parameters are identified.

# Which families carry a dispersion parameter in the θ vector. The dispersionless
# families (Poisson, Binomial) are fully pinned by η alone; every other family adds
# one slot per axis that is UNIFORMLY `log σ` — Gaussian/Beta/Gamma AND NB2 (the
# locked twin convention, #315/#316: the `sigma` slot is `log σ` everywhere, and the
# NB2 size is θ = 1/σ²). The scale value `d = exp(slot) = σ` is what `_mf_obs_ll`
# receives; each family then maps σ to its own dispersion (Beta φ = 1/σ², Gamma
# α = 1/σ², NB2 θ = 1/σ²).
_mf_has_disp(fam) = !(fam isa Poisson || fam isa Binomial)

# Per-observation conditional log-density at a latent node, dispatched on family.
# `d` is the family's scale σ = exp(slot) for ALL dispersion-carrying families
# (Gaussian/Beta/Gamma/NB2); dispersionless families ignore it (it is passed as 1).
_mf_obs_ll(::Gaussian, η, y, trials, d) =
    -0.5 * ((y - η) / d)^2 - log(d) - 0.9189385332046727  # 0.5*log(2π)
function _mf_obs_ll(::Poisson, η, y, trials, d)
    ηc = clamp(η, -30.0, 30.0)
    return y * ηc - exp(ηc) - loggamma(y + 1)
end
function _mf_obs_ll(::Binomial, η, y, trials, d)
    p = _logistic(clamp(η, -30.0, 30.0))
    return y * log(p) + (trials - y) * log1p(-p) +
           loggamma(trials + 1) - loggamma(y + 1) - loggamma(trials - y + 1)
end
# NB2 (mean μ=exp(η), scale σ=d, size θ=1/σ²): hand-coded log-pmf with loggamma
# (ForwardDiff-safe in θ; no Distributions.NegativeBinomial domain checks). Var =
# μ + μ²/θ. σ is clamped like Gamma/Beta (ησ∈[-15,15]) so wild line-search steps
# cannot push the size to 0/∞. The slot is `log σ` (θ = 1/σ²), matching
# negbinomial.jl's `r = exp(-2·ησ)` and the univariate fitter (#315/#316).
function _mf_obs_ll(::NegBinomial2, η, y, trials, d)
    μ = exp(clamp(η, -30.0, 30.0)); θ = inv(clamp(d, 3.1e-7, 3.3e6)^2)   # θ = 1/σ²
    θ < _MF_NB2_STABLE_MIN && return loggamma(y + θ) - loggamma(θ) - loggamma(y + 1) +
           θ * (log(θ) - log(θ + μ)) + y * (log(μ) - log(θ + μ))
    # Large size (σ below about 0.03): loggamma(y + θ) - loggamma(θ) subtracts two
    # numbers of size θ·log θ (θ reaches 1e13 at the σ clamp) and loses about
    # eps·θ·log θ, 0.05 nats per observation at the clamp, so the Poisson limit was
    # scored wrongly. Same density with every θ-sized quantity entering through the
    # Stirling-stable A(y, θ) = loggamma(y + θ) - loggamma(θ) - y·log θ
    # (`_nb2_raw_lgamma_ratio`) and log1p(μ/θ):
    #   log p = A − log y! + y·log μ − (y + θ)·log1p(μ/θ).
    return _nb2_raw_lgamma_ratio(y, θ) - loggamma(y + 1) + y * log(μ) - (y + θ) * log1p(μ / θ)
end
# Below this size the direct loggamma form is kept verbatim (its error is under 1e-12
# for θ < 1e3, bit-identical to earlier releases for log σ ≥ -3 where θ ≤ e⁶).
const _MF_NB2_STABLE_MIN = 1.0e3
# Beta (mean μ=logistic(η), precision φ=1/σ², σ=d): Beta(μφ, (1-μ)φ). The
# existing beta.jl uses exactly this Distributions.logpdf path under ForwardDiff;
# σ is clamped to beta.jl's range (ησ∈[-15,15]) to keep φ finite & positive.
function _mf_obs_ll(::Beta, η, y, trials, d)
    μ = _logistic(clamp(η, -30.0, 30.0)); φ = inv(clamp(d, 3.1e-7, 3.3e6)^2)
    return Distributions.logpdf(Distributions.Beta(μ * φ, (1 - μ) * φ), y)
end
# Gamma (mean μ=exp(η), shape α=1/σ², σ=d): Gamma(α, μ/α). Matches gamma.jl,
# including the σ clamp (ησ∈[-15,15]) that guards the shape/scale positivity.
function _mf_obs_ll(::Gamma, η, y, trials, d)
    μ = exp(clamp(η, -30.0, 30.0)); α = inv(clamp(d, 3.1e-7, 3.3e6)^2)
    return Distributions.logpdf(Distributions.Gamma(α, μ / α), y)
end

# Fitted mean on the response scale, for the link-residual evaluation.
_mf_mean(::Gaussian, η) = η
_mf_mean(::Poisson, η) = exp(η)
_mf_mean(::Binomial, η) = _logistic(η)
_mf_mean(::NegBinomial2, η) = exp(η)
_mf_mean(::Beta, η) = _logistic(η)
_mf_mean(::Gamma, η) = exp(η)

# Sensible fixed-effect starting values per family (link scale).
_mf_init(::Gaussian, X, y) = X \ y
_mf_init(::Poisson, X, y) = X \ log.(max.(y, 0.5))
_mf_init(::Binomial, X, y) = zeros(size(X, 2))  # logit scale; 0 → p = 0.5
_mf_init(::NegBinomial2, X, y) = X \ log.(max.(y, 0.5))            # log link
_mf_init(::Beta, X, y) = X \ (log.(clamp.(y, 1e-3, 1 - 1e-3)) .-   # logit link
                              log1p.(-clamp.(y, 1e-3, 1 - 1e-3)))
_mf_init(::Gamma, X, y) = X \ log.(max.(y, 1e-3))                  # log link

# Starting value for the `log σ` dispersion slot, per disp-carrying family
# (uniform `log σ` for Gaussian/Beta/Gamma/NB2; #315/#316).
function _mf_disp_init(::Gaussian, y)
    log(max(Statistics.std(y) / 2, 1e-2))                          # log σ
end
function _mf_disp_init(::NegBinomial2, y)                          # log σ = -½ log θ (MoM)
    m = Statistics.mean(y); v = Statistics.var(y)
    θ_MoM = max(m^2 / max(v - m, 0.1 * m + eps()), 0.5)
    -0.5 * log(θ_MoM)
end
function _mf_disp_init(::Beta, y)                                  # log σ = -½ log φ
    ȳ = Statistics.mean(y); v = Statistics.var(y)
    φ0 = max(ȳ * (1 - ȳ) / max(v, eps()) - 1, 0.5)
    -0.5 * log(φ0)
end
function _mf_disp_init(::Gamma, y)                                 # log σ = -½ log α
    ȳ = Statistics.mean(y); v = Statistics.var(y)
    α0 = max(ȳ^2 / max(v, eps()), 0.5)
    -0.5 * log(α0)
end

# Link-scale residual variance v_k for the latent correlation, given the raw
# dispersion slot value (or `nothing` for dispersionless families) and a
# representative fitted mean. Maps the log-native slot to each family's own
# dispersion convention before calling `link_residual`.
_mf_disp_v(fam::Gaussian, slot, μ̂) = link_residual(fam; dispersion = exp(2 * slot))      # σ²
_mf_disp_v(fam::Gamma, slot, μ̂) = link_residual(fam; dispersion = exp(2 * slot))         # σ² → trigamma(1/σ²)
_mf_disp_v(fam::Beta, slot, μ̂) = link_residual(fam, μ̂; dispersion = exp(-2 * slot))      # φ = 1/σ²
_mf_disp_v(fam::NegBinomial2, slot, μ̂) = link_residual(fam; dispersion = exp(-2 * slot)) # θ = 1/σ²
_mf_disp_v(fam::Poisson, slot, μ̂) = link_residual(fam, μ̂)
_mf_disp_v(fam::Binomial, slot, μ̂) = link_residual(fam, μ̂)

# Per-observation response sampler (for the parametric bootstrap CI). `d` is the
# natural dispersion as in `_mf_obs_ll`.
_mf_rand(::Gaussian, η, trials, d, rng) = η + d * randn(rng)
function _mf_rand(::Poisson, η, trials, d, rng)
    # Same ±30 η clamp as _mf_obs_ll (and drmTMB), so draws follow the fitted law (W16X-3).
    λ = exp(clamp(η, -30.0, 30.0))
    # Knuth's product sampler needs exp(-λ) to be a normal Float64. Past
    # λ ≈ 700 it underflows and the draws pile up near 745 whatever λ is,
    # so large rates go to Distributions' Poisson sampler (W10D-05-F1).
    λ > 700.0 && return Float64(rand(rng, Distributions.Poisson(λ)))
    L = exp(-λ); k = 0; p = 1.0
    while true
        k += 1
        p *= rand(rng)
        p <= L && return Float64(k - 1)
    end
end
function _mf_rand(::Binomial, η, trials, d, rng)
    p = _logistic(clamp(η, -30.0, 30.0))
    s = 0
    for _ in 1:Int(trials)
        s += rand(rng) < p
    end
    return Float64(s)
end
function _mf_rand(::NegBinomial2, η, trials, d, rng)
    # Same η and σ clamps as _mf_obs_ll, so the draws follow the fitted law (W10D-05-F6).
    μ = exp(clamp(η, -30.0, 30.0)); θ = inv(clamp(d, 3.1e-7, 3.3e6)^2)   # d is σ, θ = 1/σ²
    # NB2 as its Gamma-Poisson mixture, drawn in Float64: an Int Poisson draw
    # overflows once the mixing rate passes typemax(Int), which a large μ/θ
    # reaches. Rates that large use the normal limit of the Poisson.
    λ = rand(rng, Distributions.Gamma(θ, μ / θ))
    λ < 1.0e15 && return Float64(rand(rng, Distributions.Poisson(λ)))
    return max(0.0, round(λ + sqrt(λ) * randn(rng)))
end
function _mf_rand(::Beta, η, trials, d, rng)
    μ = _logistic(clamp(η, -30.0, 30.0)); φ = inv(clamp(d, 3.1e-7, 3.3e6)^2)   # as _mf_obs_ll
    return rand(rng, Distributions.Beta(μ * φ, (1 - μ) * φ))
end
function _mf_rand(::Gamma, η, trials, d, rng)
    μ = exp(clamp(η, -30.0, 30.0)); α = inv(clamp(d, 3.1e-7, 3.3e6)^2)   # as _mf_obs_ll
    return rand(rng, Distributions.Gamma(α, μ / α))
end

# Far points tried (outermost first) to decide whether a profile arm crosses
# the cutoff; see `_mf_profile_ci`.
const _MF_PROFILE_FAR = (0.999, 0.95, 0.9, 0.8)

# The profile holds ρ(θ) = ρ0 as an equality constraint (method of multipliers,
# #1766). `_MF_PROFILE_PENALTY` is the starting quadratic weight; the constraint
# counts as met when the atanh gap is below `_MF_PROFILE_CTOL` and what is left of
# it can move the deviance by at most `_MF_PROFILE_DEVTOL`.
const _MF_PROFILE_PENALTY = 1.0e4
const _MF_PROFILE_CTOL = 1.0e-5
const _MF_PROFILE_DEVTOL = 1.0e-4
const _MF_PROFILE_MAXOUTER = 25

# Profile-likelihood CI on ρ (extracted from `fit_mixed_family` so it can be
# tested against a synthetic objective). `objfn` is the negative log-likelihood,
# `rho_of` maps θ to ρ, `θ̂` the optimum and `ρ` its ρ.
function _mf_profile_ci(objfn, rho_of, θ̂, ρ, level)
    nllhat = objfn(θ̂)
    q = Distributions.quantile(Distributions.Chisq(1), level)
    warm = Tuple{Float64,Vector{Float64}}[]   # (ρ0, θ) of trusted solves
    # Minimise the penalised objective `pobj` from `start` (used by `prof_dev` for the
    # trial value ρ0). Returns the most stationary solve found and whether it is trusted.
    inner = function (pobj, start, ρ0)
        # An inner solve is trusted ("ok") only if it is finite, below the 1e10
        # sentinel AND stationary to 1e-6. Optim's `converged` flag alone is not
        # enough: a failed line search or a flat objective sets x_/f_converged
        # with a gradient residual of 0.05 to 2 (measured on the NB2 x Gaussian
        # fixture at rho0 = 0.829 and 0.8396), and that false "convergence"
        # pointed the bisection the wrong way. A residual of 1e-6 is an
        # objective change of ~1e-12 at the curvature here.
        usable(r) = r !== nothing && isfinite(Optim.minimum(r)) && Optim.minimum(r) < 1e9
        ok(r) = usable(r) && Optim.g_residual(r) <= 1e-6
        # A throw from the inner solve (Hager-Zhang asserts a finite trial
        # objective, which fails when a trial step lands on the 1e10 plateau) is
        # an UNRESOLVED point, never an error that aborts the whole fit.
        run = function (start, alg = Optim.LBFGS())
            try
                Optim.optimize(pobj, copy(start), alg,
                               Optim.Options(g_tol = 1e-9); autodiff = :forward)
            catch e
                e isa InterruptException && rethrow()
                nothing
            end
        end
        # r1 === nothing (the first solve threw): any usable rescue is better.
        better(r2, r1) = usable(r2) && (ok(r2) || !ok(r1)) &&
                         (r1 === nothing || Optim.g_residual(r2) <= Optim.g_residual(r1))
        r = run(start)
        # The penalty weight (1e4 or more) makes this solve stiff: from a far start (dev >> q)
        # L-BFGS can stall at a gradient residual of 1e-9 .. 1e-3 because trial
        # objectives differ by less than the ~1e-12 noise floor at nll ~ 600, or
        # burn all 1000 iterations in a narrow valley. Measured: rho0 = 0.999 on
        # the NB2 x Gaussian fixture stops after 252 iterations at residual
        # 1.9e-4 (nll 1107.8, penalty 39.8); rho0 = -0.267 on the n = 200
        # Gaussian x Poisson sentinel-test fit runs 1000 iterations to a residual
        # of 4e-4 (dense BFGS reaches 1.6e-11 in 27 iterations). Whether L-BFGS
        # stalls is decided by last-ulp differences (start point, CPU, BLAS
        # kernel). Rescue ladder, each step only if the previous solve is not ok
        # and keeping the more stationary result (an optimiser returns its last
        # iterate, which can be worse than the point it started from):
        #   1. dense BFGS from the original start (theta has ~10 entries, so the
        #      inverse Hessian is cheap; from the L-BFGS stall point it stays
        #      stuck in the same valley, from theta-hat it does not);
        #   2. L-BFGS restart from the best point (resets the curvature memory);
        #   3. L-BFGS warm start from the nearest rho0 whose solve was trusted.
        # Solves that are ok on the first attempt are untouched (bit-identical).
        if !ok(r) && usable(r)
            r2 = run(start, Optim.BFGS())
            better(r2, r) && (r = r2)
        end
        if !ok(r) && usable(r)
            r2 = run(Optim.minimizer(r))
            better(r2, r) && (r = r2)
        end
        if !ok(r) && !isempty(warm)
            _, iw = findmin(abs(ρ0 - w[1]) for w in warm)
            r3 = run(warm[iw][2])
            better(r3, r) && (r = r3)
        end
        return r, ok(r)
    end
    prof_dev = function (ρ0)
        zr0 = atanh(clamp(ρ0, -0.999999, 0.999999))
        gap(θ) = atanh(clamp(rho_of(θ), -0.999999, 0.999999)) - zr0
        lagrangian(mult, weight) = θ -> (c = gap(θ); objfn(θ) + mult * c + weight * c^2)
        # Method of multipliers: the first solve is the plain quadratic penalty, which
        # stops short of ρ0 when the likelihood is sharp (#1766); each further solve
        # updates the multiplier (and the weight, when the gap shrinks slowly) until ρ
        # is held at ρ0, so the deviance is that of the constrained minimum.
        mult, weight, cprev, start = 0.0, _MF_PROFILE_PENALTY, Inf, θ̂
        for _ in 1:_MF_PROFILE_MAXOUTER
            r, inner_ok = inner(lagrangian(mult, weight), start, ρ0)
            # A non-converged, non-finite or sentinel (>= 1e9) inner solve is
            # UNRESOLVED (NaN), never "crossed": the 1e10 plateau would read as a huge
            # deviance and pin the endpoint to the cliff edge.
            # Checked before reading the minimizer: r is nothing when every inner
            # solve threw (W10D-05-F7), and that is unresolved, not an error.
            inner_ok || return NaN
            θm = Optim.minimizer(r)
            fmin = objfn(θm)
            (isfinite(fmin) && fmin < 1e9) || return NaN
            dev = 2 * (fmin - nllhat)
            c = gap(θm)
            # The minimised Lagrangian is a lower bound for the constrained minimum, so
            # once it and the deviance here are both past q, ρ0 is past the crossing.
            crossed = dev >= q && dev + 2 * (mult * c + weight * c^2) >= q
            mult += 2 * weight * c
            held = abs(c) <= _MF_PROFILE_CTOL && 2 * abs(mult * c) <= _MF_PROFILE_DEVTOL
            if crossed || held
                push!(warm, (ρ0, copy(θm)))
                return dev
            end
            abs(c) > 0.1 * abs(cprev) && (weight *= 10)
            cprev, start = c, θm
        end
        # ρ0 could not be reached (e.g. at a cliff edge): unresolved. It cannot certify
        # "not crossed".
        return NaN
    end
    endpoint = function (a, b)   # dev(a), dev(b) straddle q → bisect for dev = q
        fa = prof_dev(a) - q
        isnan(fa) && return NaN
        for _ in 1:40
            mid = (a + b) / 2
            fm = prof_dev(mid) - q
            isnan(fm) && return NaN
            if fa * fm <= 0
                b = mid
            else
                a = mid; fa = fm
            end
            # 1e-3, or 2% of the distance to ρ̂ when the interval is itself narrow.
            abs(b - a) < min(1e-3, 0.02 * abs(mid - ρ)) && break
        end
        (a + b) / 2
    end
    # An unresolved arm is reported NaN (the same "no interval" convention as
    # the Wald / bootstrap CIs); the other arm is unaffected.
    #
    # The far point (±0.999) only decides whether the arm crosses the cutoff at
    # all; the bisection never evaluates it. Its inner solve is the hardest in
    # the run (the penalised objective is stiff near |ρ| = 1: measured for the
    # NB2 x Gaussian fixture it stalls at a gradient residual of ~2e-4 after
    # ~250 L-BFGS iterations, with dev ~1300), and discarding a whole arm
    # because that one solve stalled threw away a resolvable bound (a NaN
    # upper CI). So when the extreme point is unresolved, walk inward through
    # nearer points (`_MF_PROFILE_FAR`) and take the first with a trusted solve:
    #   dev >= q  -> the arm crosses q somewhere in (ρ̂, ρ_far), bisect as usual;
    #   dev <  q  -> at ±0.999 the arm never crosses (bound = ±0.999); at an
    #                interior point it only certifies "not crossed" up to ρ_far,
    #                so the gap to the boundary stays unresolved: NaN (never a
    #                guessed bound).
    # A point is trusted only through `prof_dev`, i.e. every existing guard
    # (converged or stationary-to-1e-6 inner solve, finite fmin, no 1e10
    # sentinel, constraint met or dev >= q) applies unchanged. No trusted point
    # on the arm -> NaN.
    arm = function (sgn, bnd)   # sgn = +1 upper arm, -1 lower arm; bnd = ±0.999
        for c in _MF_PROFILE_FAR
            ρc = sgn * c
            # An interior candidate must lie beyond ρ̂; the boundary point is
            # always tried (ρ̂ may sit within 0.01 of it).
            (ρc == bnd || sgn * (ρc - ρ) > 0.01) || continue
            d = prof_dev(ρc)
            isnan(d) && continue
            if d >= q
                b = endpoint(ρ, bnd)
                # Fallback when a bisection midpoint beyond the crossing is
                # itself unresolved: bisect inside the trusted bracket instead.
                isnan(b) && ρc != bnd && (b = endpoint(ρ, ρc))
                return b
            end
            return ρc == bnd ? bnd : NaN
        end
        return NaN
    end
    lobnd = arm(-1, -0.999)
    hibnd = arm(+1, 0.999)
    return (lobnd, hibnd)
end

# Percentile bootstrap CI from a vector of refits (`nothing` = threw). Refits that
# did not converge or sit on the 1e10 sentinel (loglik <= -1e9) are skipped.
# Returns `(ci, n_kept)`.
function _mf_boot_ci(fits, B, level)
    ρs = Float64[]
    for fb in fits
        (fb === nothing || !fb.converged || !(fb.loglik > -1e9)) && continue
        push!(ρs, fb.rho_latent)
    end
    filter!(isfinite, ρs)
    if length(ρs) >= max(10, B ÷ 2)
        α = (1 - level) / 2
        return (_bootstrap_percentile(ρs, α), _bootstrap_percentile(ρs, 1 - α)), length(ρs)
    end
    return (NaN, NaN), length(ρs)
end

# Completion status for the cross-family bootstrap (#1051), on the same rules as
# `_finish_bootstrap_status` (src/ci_args.jl): any dropped refit is
# `bootstrap_incomplete` (and warns). The retained-draw floor is the one
# `_mf_boot_ci` already applies (it returns a NaN interval below it); no new
# minimum-success threshold is introduced here.
function _mf_boot_status(attempted::Integer, kept::Integer)
    kept >= max(10, attempted ÷ 2) || return "bootstrap_unavailable"
    return _finish_bootstrap_status(kept, attempted - kept, ())
end

"""
    fit_mixed_family(; y1, X1, fam1, y2, X2, fam2,
                       trials1=ones(n), trials2=ones(n),
                       Xsigma1=ones(n,1), Xsigma2=ones(n,1), K=32, g_tol=1e-6)

Fit the cross-family bivariate model (shared per-observation latent) and return a
`NamedTuple` with fixed effects `β1`/`β2`, loadings `λ1`/`λ2`, per-axis scale
`σ1`/`σ2` (`NaN` for dispersionless axes), dispersion sub-model coefficients
`βσ1`/`βσ2` (`log σ` scale, empty for dispersionless axes), link-scale variances
`v1`/`v2`, the latent-scale correlation `rho_latent`, `loglik`, `converged`,
`iterations`, and the two family instances `fam1`/`fam2` (carried so the post-fit
accessors in `mixed_family_postfit.jl` can recover each axis's inverse link).

`fam1`/`fam2` are DRModels family instances. Supported: `Gaussian`, `Poisson`,
`Binomial`, `NegBinomial2`, `Beta`, `Gamma`. Dispersion-carrying families
(Gaussian/Beta/Gamma/NB2) all carry the scale `σ` in a per-observation `log σ`
SUB-MODEL `log σ_{k,i} = (Xσ_k · β_σk)_i` with `size(Xσ_k, 2)` coefficients;
`Poisson`/`Binomial` are dispersionless. Each family maps σ to its own dispersion
(Beta φ = 1/σ², Gamma α = 1/σ², NB2 size θ = 1/σ²), matching the univariate
fitters and `drmTMB` (#315/#316). `Xsigma1`/`Xsigma2` default to a single intercept
column (`ones(n,1)`), reproducing the intercept-only scalar dispersion. For
dispersion-carrying families `σ1`/`σ2` returns a representative scale
`exp(mean_i log σ_{k,i})` (recover the NB2 size as `θ = 1/σ1²`); the full sub-model
is in `βσ1`/`βσ2`. `trials*` are Binomial denominators (ignored otherwise).
"""
function fit_mixed_family(; y1, X1, fam1, y2, X2, fam2,
        trials1 = ones(length(y1)), trials2 = ones(length(y2)),
        Xsigma1 = ones(length(y1), 1), Xsigma2 = ones(length(y2), 1),
        K::Int = 32, g_tol::Float64 = 1e-6,
        confint::Bool = true, level::Real = 0.95,
        profile::Bool = false, B::Real = 0, rng = Random.default_rng(),
        aghq::Bool = false, aghq_K::Int = _RANEF1D_AGHQ_K)
    _check_family_object((fam1, fam2))
    level = _validate_ci_level(level; what="fit_mixed_family")
    # `B = 0` means "do not bootstrap". Any other value is a replicate count.
    # `false == 0`, so a Bool has to be rejected before that comparison.
    B = !(B isa Bool) && B == 0 ? 0 : _validate_bootstrap_B(B)
    n = length(y1)
    n == length(y2) || throw(ArgumentError("y1 and y2 must have equal length"))
    _require_finite_inputs(; response=(y1, "y1"), response_allow_missing=false,
                           context="fit_mixed_family")
    _require_finite_inputs(; response=(y2, "y2"), response_allow_missing=false,
                           context="fit_mixed_family")
    _require_finite_inputs(; predictors=(X1, "X1"), context="fit_mixed_family")
    _require_finite_inputs(; predictors=(X2, "X2"), context="fit_mixed_family")
    # The objective reads trials1[i]/trials2[i] for every pair under @inbounds,
    # so a short or long trial vector must be refused up front (W10D-05-F3).
    length(trials1) == n ||
        throw(DimensionMismatch("trials1 must have one entry per observation ($n), got $(length(trials1))"))
    length(trials2) == n ||
        throw(DimensionMismatch("trials2 must have one entry per observation ($n), got $(length(trials2))"))
    _require_finite_inputs(; predictors=(trials1, "trials1"), context="fit_mixed_family")
    _require_finite_inputs(; predictors=(trials2, "trials2"), context="fit_mixed_family")
    _require_finite_inputs(; predictors=(Xsigma1, "Xsigma1"), context="fit_mixed_family")
    _require_finite_inputs(; predictors=(Xsigma2, "Xsigma2"), context="fit_mixed_family")
    p1 = size(X1, 2); p2 = size(X2, 2)
    # s1/s2: does each axis carry a `log σ` dispersion SUB-MODEL? `log σ` for all of
    # Gaussian/Beta/Gamma/NB2 (#315/#316); none for Poisson/Binomial. The scale is a
    # per-observation linear predictor on the `log σ` scale,
    #     log σ_{k,i} = (Xσ_k · β_σk)_i,
    # with q_k = size(Xσ_k, 2) coefficients (default Xσ_k = ones(n,1) ⇒ q_k = 1,
    # i.e. the single-scalar intercept-only model — byte-identical to the previous
    # scalar slot). Dispersionless axes carry no σ coefficients (q_k effectively 0).
    s1 = _mf_has_disp(fam1); s2 = _mf_has_disp(fam2)
    q1 = s1 ? size(Xsigma1, 2) : 0      # # dispersion coefficients on axis 1
    q2 = s2 ? size(Xsigma2, 2) : 0      # # dispersion coefficients on axis 2
    s1 && size(Xsigma1, 1) == n ||
        (s1 && throw(ArgumentError("Xsigma1 must have $n rows")))
    s2 && size(Xsigma2, 1) == n ||
        (s2 && throw(ArgumentError("Xsigma2 must have $n rows")))
    iλ1 = p1 + p2 + 1
    iλ2 = p1 + p2 + 2
    # is1/is2 are now RANGES of length q1/q2 (the β_σ coefficient blocks), or empty.
    is1 = s1 ? ((p1 + p2 + 3):(p1 + p2 + 2 + q1)) : (1:0)
    is2 = s2 ? ((p1 + p2 + 3 + q1):(p1 + p2 + 2 + q1 + q2)) : (1:0)
    ntheta = p1 + p2 + 2 + q1 + q2

    z, w = _gauss_hermite(K)
    rt2 = sqrt(2.0)
    logw = log.(w)
    half_log_pi = 0.5 * log(π)

    # NB: nll's locals are deliberately NOT named β1/λ1/σ1 etc. Sharing names with
    # the post-fit outer variables would box them (closure capture), and the
    # ForwardDiff.hessian below would then write Duals into the returned β1/λ1/σ1.
    function nll(θ)
        bb1 = θ[1:p1]
        bb2 = θ[p1+1:p1+p2]
        ll1 = exp(θ[iλ1]); ll2 = θ[iλ2]
        T = eltype(θ)
        # Per-observation scale σ from the `log σ` sub-model
        # σ_{k,i} = exp((Xσ_k·β_σk)_i). With the default ones-column Xσ this is the
        # constant exp(θ[isk[1]]) for every i — byte-identical to the old scalar.
        sd1v = s1 ? exp.(Xsigma1 * θ[is1]) : nothing
        sd2v = s2 ? exp.(Xsigma2 * θ[is2]) : nothing
        one_T = one(T)
        η1f = X1 * bb1
        η2f = X2 * bb2
        acc = Vector{T}(undef, K)
        total = zero(T)
        @inbounds for i in 1:n
            sd1 = s1 ? sd1v[i] : one_T   # scale σ at obs i (θ = 1/σ² for NB2)
            sd2 = s2 ? sd2v[i] : one_T
            for k in 1:K
                u = rt2 * z[k]
                ll = _mf_obs_ll(fam1, η1f[i] + ll1 * u, y1[i], trials1[i], sd1) +
                     _mf_obs_ll(fam2, η2f[i] + ll2 * u, y2[i], trials2[i], sd2)
                acc[k] = logw[k] + ll
            end
            mx = maximum(acc)
            total -= mx + log(sum(exp.(acc .- mx))) - half_log_pi
        end
        # Finite-penalty guard: aggressive line-search steps (e.g. large Poisson
        # loadings) can make the GHQ objective overflow to NaN/Inf mid-search. Map
        # a non-finite total to a large finite penalty of the SAME Dual type so
        # LBFGS backtracks instead of aborting. The finite/well-conditioned path is
        # untouched, so converged estimates and CIs are unchanged.
        return isfinite(ForwardDiff.value(total)) ? total : oftype(total, 1e10)
    end

    # `aghq = true`: the same model, integrated by per-"group" ADAPTIVE
    # Gauss-Hermite quadrature (`_aghq_marginal_loglik`, #834/#719) instead of
    # the fixed prior-scale grid above. Each observation i is its own "group"
    # of two virtual members — family 1's contribution at member 2i-1, family
    # 2's at member 2i — sharing the one latent u_i ~ N(0, 1) (a FIXED prior,
    # L = [1]; the loadings λ1/λ2, not a group SD, carry all θ-dependence, via
    # the random-effect "design" Zre = [λ1; λ2] rebuilt each nll call). Opt-in
    # and off by default: the prior-scale grid above is unchanged unless
    # `aghq = true` is requested (signature-stable; #719's finding names this
    # route but does not require flipping its default).
    aghq_rule = aghq ? _AGHQRule(1, aghq_K) : nothing
    aghq_bcache = aghq ? zeros(1, n) : zeros(0, 0)
    aghq_members = aghq ? [[2i - 1, 2i] for i in 1:n] : Vector{Vector{Int}}()
    function nll_aghq(θ)
        bb1 = θ[1:p1]
        bb2 = θ[p1+1:p1+p2]
        ll1 = exp(θ[iλ1]); ll2 = θ[iλ2]
        T = eltype(θ)
        sd1v = s1 ? exp.(Xsigma1 * θ[is1]) : nothing
        sd2v = s2 ? exp.(Xsigma2 * θ[is2]) : nothing
        one_T = one(T)
        η1f = X1 * bb1
        η2f = X2 * bb2
        η0 = Vector{T}(undef, 2n)
        Zre = Matrix{T}(undef, 2n, 1)
        @inbounds for i in 1:n
            η0[2i-1] = η1f[i]; η0[2i] = η2f[i]
            Zre[2i-1, 1] = ll1; Zre[2i, 1] = ll2
        end
        ll = function (m, η)
            if isodd(m)
                oi = (m + 1) ÷ 2
                sd1 = s1 ? sd1v[oi] : one_T
                return _mf_obs_ll(fam1, η, y1[oi], trials1[oi], sd1)
            else
                oi = m ÷ 2
                sd2 = s2 ? sd2v[oi] : one_T
                return _mf_obs_ll(fam2, η, y2[oi], trials2[oi], sd2)
            end
        end
        L = reshape([1.0], 1, 1)   # u ~ N(0,1) fixed prior; loadings live in Zre
        total = -_aghq_marginal_loglik(ll, aghq_members, η0, Zre, L, aghq_rule, aghq_bcache)
        return isfinite(ForwardDiff.value(total)) ? total : oftype(total, 1e10)
    end
    objfn = aghq ? nll_aghq : nll

    θ0 = zeros(ntheta)
    θ0[1:p1] = _mf_init(fam1, X1, y1)
    θ0[p1+1:p1+p2] = _mf_init(fam2, X2, y2)
    θ0[iλ1] = log(0.3)
    θ0[iλ2] = 0.1
    # Dispersion sub-model start: intercept = the family's scalar log-native init,
    # covariate slopes (if any) = 0. With the default ones-column this is exactly the
    # old single-slot start θ0[is1] = _mf_disp_init(...).
    s1 && (θ0[is1[1]] = _mf_disp_init(fam1, y1))
    s2 && (θ0[is2[1]] = _mf_disp_init(fam2, y2))

    res = Optim.optimize(objfn, θ0, Optim.LBFGS(),
                         Optim.Options(g_tol = g_tol); autodiff = :forward)
    θ̂ = Float64.(Optim.minimizer(res))   # concrete Float64; the ForwardDiff calls below get copies
    β1 = θ̂[1:p1]; β2 = θ̂[p1+1:p1+p2]
    λ1 = exp(θ̂[iλ1]); λ2 = θ̂[iλ2]
    # Dispersion sub-model coefficients (`log σ` scale) and a representative scale
    # σ_k = exp(mean_i log σ_{k,i}). The mean log σ is
    # computed as (column-mean of Xσ)·β_σ — algebraically mean(Xσ·β_σ) but, for the
    # default ones-column, exactly the single intercept (no summation round-off), so
    # σ_k = exp(θ̂[isk[1]]), byte-identical to the old scalar slot.
    βσ1 = s1 ? θ̂[is1] : Float64[]
    βσ2 = s2 ? θ̂[is2] : Float64[]
    σ1 = s1 ? exp(dot(vec(mean(Xsigma1, dims = 1)), βσ1)) : NaN
    σ2 = s2 ? exp(dot(vec(mean(Xsigma2, dims = 1)), βσ2)) : NaN

    # ρ(θ): loadings + link-scale residual variances. Reused by the point estimate
    # and the Fisher-z delta-method CI.
    function rho_of(θ)
        b1 = @view θ[1:p1]
        b2 = @view θ[p1+1:p1+p2]
        l1 = exp(θ[iλ1]); l2 = θ[iλ2]
        μ̄1 = mean(_mf_mean.(Ref(fam1), X1 * b1))
        μ̄2 = mean(_mf_mean.(Ref(fam2), X2 * b2))
        # Representative log-native dispersion = mean per-observation linear
        # predictor, formed as (column-mean of Xσ)·β_σ so the default ones-column
        # collapses exactly to the single intercept (no summation round-off).
        ls1 = s1 ? dot(vec(mean(Xsigma1, dims = 1)), θ[is1]) : nothing
        ls2 = s2 ? dot(vec(mean(Xsigma2, dims = 1)), θ[is2]) : nothing
        vv1 = _mf_disp_v(fam1, ls1, μ̄1)
        vv2 = _mf_disp_v(fam2, ls2, μ̄2)
        return l1 * l2 / sqrt((l1^2 + vv1) * (l2^2 + vv2))
    end
    ρ = rho_of(θ̂)
    v1 = _mf_disp_v(fam1, s1 ? dot(vec(mean(Xsigma1, dims = 1)), βσ1) : nothing,
                    mean(_mf_mean.(Ref(fam1), X1 * β1)))
    v2 = _mf_disp_v(fam2, s2 ? dot(vec(mean(Xsigma2, dims = 1)), βσ2) : nothing,
                    mean(_mf_mean.(Ref(fam2), X2 * β2)))

    # #1050: judge stationarity in SE units using the selected GHQ/AGHQ
    # objective. The Hessian also feeds the Wald CI; only a capped fit with
    # intervals disabled can skip it.
    capped = _optim_capped(res)
    H = (capped && !confint) ? nothing : ForwardDiff.hessian(objfn, copy(θ̂))
    opt_converged = !capped &&
        _unitfree_converged(H, ForwardDiff.gradient(objfn, copy(θ̂)))

    # Fisher-z Wald CI: delta method on atanh(ρ(θ)) with the observed-information
    # vcov. NaN interval if the Hessian is not invertible / variance non-positive.
    rho_ci_wald = (NaN, NaN)
    if confint
        # #956: guarded constructor, so an indefinite H (saddle / ridge stop)
        # gives a NaN interval instead of a Wald CI from a non-PD curvature.
        V = _vcov_from_fd_hessian(H; context = "cross-family rho Wald CI")
        g = ForwardDiff.gradient(t -> atanh(clamp(rho_of(t), -0.999999, 0.999999)), copy(θ̂))
        var_z = isempty(_flagged_coords(V)) ? dot(g, V * g) :
                only(_delta_variances(reshape(g, 1, :), V))
        if isfinite(var_z) && var_z > 0
            zc = Distributions.quantile(Distributions.Normal(), 1 - (1 - level) / 2)
            zr = atanh(clamp(ρ, -0.999999, 0.999999))
            se = sqrt(var_z)
            rho_ci_wald = (tanh(zr - zc * se), tanh(zr + zc * se))
        end
    end

    # Profile-likelihood CI on ρ (the recommended interval): equality-constrained
    # re-optimisation holding ρ(θ)=ρ0 on the atanh scale, bisected to a χ²(1, level)
    # deviance drop. Better-calibrated than Wald near the boundary, cheaper than the
    # bootstrap. (objfn/rho_of are reused; nll's/nll_aghq's locals are renamed so
    # no Dual leaks.)
    rho_ci_profile = profile ? _mf_profile_ci(objfn, rho_of, θ̂, ρ, level) : (NaN, NaN)

    # Parametric bootstrap CI: resample the shared latent + per-family draws at θ̂,
    # refit, take percentile interval. (β1/λ1/σ1 are concrete Float64 — see the nll
    # local-naming note — so the resampled data is clean and the refits converge.)
    rho_ci_boot = (NaN, NaN)
    n_boot_kept = 0
    boot_status = "none"
    if B > 0
        η1f = X1 * β1; η2f = X2 * β2
        # Per-observation natural dispersion at θ̂ (constant = σ1/σ2 under the default
        # ones-column Xσ, so the sampler reduces to the old scalar bootstrap).
        sd1b = s1 ? exp.(Xsigma1 * βσ1) : fill(σ1, n)
        sd2b = s2 ? exp.(Xsigma2 * βσ2) : fill(σ2, n)
        fits = Any[]
        for _ in 1:B
            ub = randn(rng, n)
            y1b = [_mf_rand(fam1, η1f[i] + λ1 * ub[i], trials1[i], sd1b[i], rng) for i in 1:n]
            y2b = [_mf_rand(fam2, η2f[i] + λ2 * ub[i], trials2[i], sd2b[i], rng) for i in 1:n]
            fb = try
                fit_mixed_family(; y1 = y1b, X1 = X1, fam1 = fam1, y2 = y2b, X2 = X2,
                                 fam2 = fam2, trials1 = trials1, trials2 = trials2,
                                 Xsigma1 = Xsigma1, Xsigma2 = Xsigma2,
                                 K = K, g_tol = g_tol, confint = false,
                                 aghq = aghq, aghq_K = aghq_K)
            catch e
                e isa InterruptException && rethrow()   # Ctrl-C stops the bootstrap
                nothing
            end
            push!(fits, fb)
        end
        rho_ci_boot, n_boot_kept = _mf_boot_ci(fits, B, level)
        boot_status = _mf_boot_status(length(fits), n_boot_kept)
    end

    # #966: the flat 1e10 sentinel has zero derivatives, but is not a fit.
    # Reject it for matrix callers, formula callers and bootstrap refits alike.
    loglik = -objfn(θ̂)
    return (; β1, β2, λ1, λ2, σ1, σ2, βσ1, βσ2, v1, v2, rho_latent = ρ,
            rho_ci_wald = rho_ci_wald, rho_ci_profile = rho_ci_profile,
            rho_ci_boot = rho_ci_boot, n_boot_kept = n_boot_kept,
            n_boot_failed = B > 0 ? B - n_boot_kept : 0, boot_status = boot_status,
            loglik = loglik, converged = opt_converged && loglik > -1e9,
            iterations = res.iterations,
            fam1 = fam1, fam2 = fam2)   # carried for post-fit accessors (mf_fitted)
end

# ---------------------------------------------------------------------------
# Formula front end for the cross-family latent-rho route.
#
# WHY THIS EXISTS. `fit_mixed_family` takes RAW DESIGN MATRICES
# (`y1, X1, fam1, y2, X2, fam2, …`) and is not exported, so cross-family is the
# only fit in DRModels.jl a user reaches by hand-building matrices — every other route
# is `drm(bf(...), Family(); data = …)`. drmTMB spells the same model with its
# ordinary formula bundle and `family = c(gaussian(), poisson())`. That gap is
# the "mixed-family API mismatch" the `cross_family_latent` capability row names
# as the blocker before any public promotion.
#
# This closes it: a `drm` method taking a TUPLE of families, mirroring drmTMB's
# vector of families, that builds the designs from the formula and delegates to
# the unchanged `fit_mixed_family`.
#
# What it deliberately REFUSES, matching the row's own claim_boundary
# ("public docs must not present rho12 formulas"):
#   * a `rho12` formula — the cross-family correlation is a LATENT SCALAR, not a
#     per-observation linear predictor. Accepting `rho12 ~ x` would imply a
#     modelled correlation this route does not fit.
#   * random effects and structured markers on either axis.

"""
    drm(f::BivariateDrmFormula, fams::Tuple; data, kwargs...)

Cross-family bivariate fit — two responses from **different** families coupled by
a latent-scale correlation `rho`. The Julia twin of drmTMB's
`family = c(gaussian(), poisson())` route.

```julia
fit = drm(bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
             sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1)),
          (Gaussian(), Poisson()); data = dat)
fit.rho_latent            # the latent-scale correlation
mf_summary(fit)
```

Each axis takes its own `mu` and (where the family has one) `sigma` formula.
`sigma` is ignored for dispersionless families (`Poisson`, `Binomial`).
`(Gaussian(), Gaussian())` is refused: use the bivariate Gaussian model,
`drm(bf(...), Gaussian(); data = …)`.

!!! warning "`rho12` is not a formula here"
    In the *Gaussian* bivariate route `rho12 ~ x` models a per-observation
    residual correlation. In the cross-family route the correlation is a
    **latent scalar** — the two responses live on different scales, so there is
    no common residual to correlate per observation. Supplying `rho12` is an
    error rather than being silently ignored.

Returns the `fit_mixed_family` result; see [`mf_summary`](@ref), [`mf_coef`](@ref).
This route is **experimental** — see the `cross_family_latent` capability row.
"""
@drm_entry function drm(f::BivariateDrmFormula, fams::Tuple; data, K::Int = 32,
             g_tol::Real = 1e-6, confint::Bool = true, level::Real = 0.95,
             profile::Bool = false, B::Real = 0, rng = Random.default_rng())
    length(fams) == 2 || throw(ArgumentError(
        "drm: the cross-family route takes exactly two families, e.g. " *
        "`(Gaussian(), Poisson())` (got $(length(fams)))"))
    for fam in fams
        fam isa Union{Gaussian,Poisson,Binomial,NegBinomial2,Beta,Gamma} || throw(ArgumentError(
            "drm: the cross-family route supports Gaussian, Poisson, Binomial, NegBinomial2, " *
            "Beta and Gamma; $(nameof(typeof(fam)))() is not implemented here (drmTMB refuses " *
            "mixed-response pairs altogether, so there is no R reference). Fit the two responses separately, or choose one of those families."))
    end
    # #1767: two Gaussian axes are the bivariate Gaussian model. Its two loadings and two
    # residual SDs are only three covariance entries, so this route would count one
    # parameter too many in AIC and BIC. drmTMB refuses the pair here too.
    all(fam -> fam isa Gaussian, fams) && throw(ArgumentError(
        "drm: the cross-family route is for two responses from different families; two " *
        "Gaussian responses are the bivariate Gaussian model with a residual correlation. " *
        "Fit `drm(bf(mu1 = …, mu2 = …, rho12 = @formula(rho12 ~ 1)), Gaussian(); data = …)` " *
        "instead."))
    _require_no_r_minus_one(f)   # #1349: R's `x - 1` is not 'no intercept' here
    _require_simple_bar_groups(f)   # nested `g / h` and other compound groupings: a named refusal
    _require_formula_column_lengths(f, data)   # #1022: no ragged columns under @inbounds
    data = _drop_missing_predictor_rows(f, data)   # #1089: R's na.omit, with a count
    fam1, fam2 = fams
    rhs = Dict(f.forms)

    haskey(rhs, :rho12) && rhs[:rho12] !== ConstantTerm(1) && throw(ArgumentError(
        "drm: the cross-family route fits a LATENT-SCALE correlation, which is a " *
        "scalar — `rho12 ~ …` would imply a per-observation modelled correlation " *
        "this route does not fit. Drop the `rho12` formula; read the fitted value " *
        "from `fit.rho_latent`. (A per-observation `rho12` formula is the " *
        "two-Gaussian residual route: `drm(bf(...), Gaussian(); data = …)`.)"))

    for p in (:mu1, :mu2)
        _, re_p, mv_p, st_p = _split_ranef(rhs[p])
        isempty(re_p) || throw(ArgumentError(
            "drm: the cross-family route does not support random effects on `$p` yet."))
        st_p === nothing || throw(ArgumentError(
            "drm: the cross-family route does not support structured markers on `$p` yet."))
        mv_p === nothing || throw(ArgumentError(
            "drm: the cross-family route does not support `meta_V` on `$p`."))
    end

    y1, X1, _ = _design(f.response1, rhs[:mu1], data)
    y2, X2, _ = _design(f.response2, rhs[:mu2], data)
    # #966: `_design` marks a missing response with NaN, which made every
    # objective evaluation the 1e10 sentinel. This route has no observed-rows
    # path, so refuse here, naming the column.
    for (yk, rk) in ((y1, f.response1), (y2, f.response2))
        bad = findfirst(!isfinite, yk)
        bad === nothing ||
            throw(ArgumentError("drm: the cross-family route needs complete, finite " *
                "responses; `$rk` is missing or non-finite at row $bad. Drop those rows " *
                "first (e.g. with `drm_listwise`)."))
    end
    # σ designs: the sigma formulas reuse a real LHS (only the matrix is kept),
    # exactly as the Gaussian bivariate residual route does.
    _, Xs1, _ = _design(f.response1, get(rhs, :sigma1, ConstantTerm(1)), data)
    _, Xs2, _ = _design(f.response1, get(rhs, :sigma2, ConstantTerm(1)), data)

    fit = fit_mixed_family(; y1 = Float64.(y1), X1 = X1, fam1 = fam1,
                           y2 = Float64.(y2), X2 = X2, fam2 = fam2,
                           Xsigma1 = Xs1, Xsigma2 = Xs2,
                           K = K, g_tol = Float64(g_tol), confint = confint,
                           level = Float64(level), profile = profile, B = B, rng = rng)
    # Carry the designs so the post-fit surface works WITHOUT them being handed
    # back by the user. `mf_fitted(fit, X1, X2)` demanding the matrices is the
    # same API mismatch in post-fit form: a formula user has no X1 to give it.
    # The shared fitter already rejects the flat likelihood sentinel (#966).
    return (; fit..., X1 = X1, X2 = X2)
end
