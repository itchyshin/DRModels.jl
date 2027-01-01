# Profile-likelihood confidence intervals for the q=4 phylogenetic among-axis SDs.
#
# The parametric bootstrap (bootstrap_sigma_a) undercovers the SCALE-axis SDs at a
# boundary (~0.52 at nominal 0.90 — a known boundary-bootstrap effect). The profile
# likelihood is the principled fix: it needs NO Hessian (so it sidesteps the
# pdHess=FALSE that defeats Wald), and it respects the SD ≥ 0 boundary. Its
# coverage is below nominal with few rows per species; see the docstring.
#
# Construction: the Fisher-z parameterization writes Σ_a = D·R·D with D=diag(exp.(φ[1:4])),
# so the SD of axis a IS exp(φ[a]). To profile sd_a = s we FIX φ[a]=log(s) and
# re-optimise the other 9 φ + the β block (a constrained marginal-likelihood fit — no
# Hessian). The profile deviance is the (non-negative) LR statistic
#   D(s) = 2(ℓ̂ − ℓ_p(s)) = 2(nll_p(s) − nll_hat) ≥ 0,
# and the (1−α) CI is {s : D(s) ≤ thr}, thr from the χ²₁ reference. At the boundary the
# lower endpoint is 0 (the deviance floor stays below thr down to s≈0) — the honest "no
# detectable scale-phylo signal" interval. Both limits are searched on log(s) with a relative
# tolerance, so an axis with a small SD gets the same search as one with a large SD (#1786).
#
# Numerical care (panel review): the inner Laplace mode is warm-started only within a solve;
# each profile point is the smallest of several starts (the solved neighbours on both sides and
# the global-MLE block), so warm-start continuation cannot mode-lock on a worse local branch
# and bias endpoints inward; the root-finder refuses to bisect a non-straddling bracket (the
# limit is then NaN = not found, never an end point); and nll_hat is computed on the SAME code
# path as the profile (a full unconstrained re-optimisation), so D(sd̂)≈0 by construction.

"""
    profile_sigma_a(fit; level=0.95, axes=:all, chibar=false, n_newton=nothing,
                    g_tol=1e-3, max_bisect=14) -> NamedTuple

Profile-likelihood CIs for the among-axis SDs `sqrt.(diag(Σ_a))` of a bivariate q=4
phylogenetic location–scale fit. Returns a `NamedTuple` with `summary` rows
`(param, coef, estimate, lower, upper, deviance_floor, bounded)` for
`param ∈ (:sd_mu1, :sd_mu2, :sd_sigma1, :sd_sigma2)`. `lower=0` ⇒ the axis is at /
near the boundary: the profile was solved at one thousandth of the estimated SD and is still
below the threshold there; `upper=Inf` or `lower=NaN` (with `bounded=false`) ⇒ that limit was not
found (no crossing within the search budget, or no verified bracket — report it honestly,
do not invent a bound). Also returns
`level`, `chibar`, `threshold`, `nll_hat`, `axes`. Both limits are searched on the log SD, to
a relative width of 0.001 or a deviance within 0.01 of the threshold (at most `max_bisect`
halvings), so the search does not depend on the units of the response.

Threshold: `chibar=false` (default) uses the standard profile-LR cutoff `χ²₁(level)`.
`chibar=true` uses the boundary mixture cutoff `χ²₁(2·level−1)`, which gives a narrower
interval. It assumes the axis is at the boundary AND the other variance/correlation
nuisances are interior.

**Coverage with few rows per species.** In simulations with 3 or 5 rows per species
(24 to 64 species), the default 90% intervals contained the true SD about 81% of the time.
The ML estimates of the two `sigma` SDs were too low there, by about 18% (3 rows) and 10%
(5 rows). More species did not remove that bias; 10 or more rows per species nearly did.
When the true SD was 0, about half of the 90% intervals excluded 0, and more rows did not
cure this. The three correlations of that axis are free, so the usual boundary argument
does not apply. Do not read `lower > 0` alone as evidence of phylogenetic signal.

**Fit not at the best optimum.** The profile is read against the fit's own optimum. The
function re-optimises from a few other starts for the `Σ_a` block. If one of them, or a
point on a profile, is better by more than 0.05 in deviance, the limits are not
trustworthy: every `lower` and `upper` is `NaN`, `bounded` is `false`, and the function
warns. Refit from a different start before using the intervals. A fit that
[`convergence_status`](@ref) calls `:not_converged` also gets a warning.

**REML fits.** The profile uses the ML likelihood. For a fit with `method = :REML` the limits
are ML limits, beside the REML estimate, and the function warns.

Needs no Hessian; the fit must carry `fit.ranef.prob`.
The calibrated complement to [`bootstrap_sigma_a`].
"""
function profile_sigma_a(fit::DrmFit; level::Real = 0.95, axes = :all, chibar::Bool = false,
                         n_newton::Union{Nothing,Int} = nothing, g_tol::Real = 1e-3,
                         max_bisect::Int = 14)
    level = _validate_ci_level(level; what="profile_sigma_a")
    re = fit.ranef
    (re isa NamedTuple && haskey(re, :prob) && haskey(re, :Sigma_a) && haskey(re, :Q_cond)) ||
        throw(ArgumentError("profile_sigma_a requires a bivariate q=4 phylogenetic fit whose " *
            "ranef carries `prob` (re-fit on this DRModels version)"))
    # FX3b: a boundary Sigma_a is what this profiles. #1360: the shared gradient rule
    # also catches a fit whose optimiser flag alone says it converged.
    (_converged_nondegenerate(fit) && convergence_status(fit) !== :not_converged) ||
        @warn "profile_sigma_a: the supplied fit did not converge; profile CIs may be unreliable"
    fit.estim_method === :REML &&
        @warn "profile_sigma_a: this is a REML fit, but the limits come from the ML likelihood (no REML profile is implemented); refit with `method = :ML` for limits that match the estimate"
    prob = re.prob
    Q_cond = re.Q_cond
    Σa = Matrix{Float64}(re.Sigma_a)
    nn = n_newton === nothing ? Int(get(re, :n_newton, 40)) : n_newton
    g_tol = Float64(g_tol)
    nβ = theta_len(prob) - 10
    φ̂0 = fz_init_from_Sigma(Σa)
    ψ̂0 = vcat(Vector{Float64}(fit.theta[1:nβ]), Vector{Float64}(φ̂0))

    # nll_hat on the SAME path as the profile: one unconstrained re-optimisation from the
    # fitted point (it should barely move — the fit is already the MLE — but this puts the
    # deviance reference on exactly the scale dev() uses, so D(sd̂) ≈ 0).
    ψ̂, nll_hat = _q4_full_refit(prob, Q_cond, ψ̂0, nn, g_tol)
    better = _q4_better_optimum(prob, Q_cond, ψ̂0, nβ, nll_hat, nn, g_tol)   # #1360
    sd_hat = sqrt.(max.(diag(Σa), 0.0))         # = vc(fit); the reported point estimate
    # keep nll_hat ≤ the fit's own nll so dev(sd̂) ≥ 0 (the refit only refines convergence)
    nll_hat = min(nll_hat, fz_marginal_nll(prob, Q_cond, ψ̂0; n_newton = nn))

    thr = chibar ? quantile(Chisq(1), max(2 * level - 1, 1e-6)) : quantile(Chisq(1), level)
    axisnames = (:sd_mu1, :sd_mu2, :sd_sigma1, :sd_sigma2)
    want = axes === :all ? (1:4) : collect(axes)

    RowT = NamedTuple{(:param, :coef, :estimate, :lower, :upper, :deviance_floor, :bounded),
                      Tuple{Symbol,String,Float64,Float64,Float64,Float64,Bool}}
    rows = RowT[]
    for a in want
        lo, hi, dfloor, bnd = _q4_profile_axis(prob, Q_cond, ψ̂, nβ, a, nll_hat, thr,
                                               nn, g_tol, max_bisect)
        lo = min(lo, sd_hat[a]); hi = max(hi, sd_hat[a])     # containment guard (NaN stays NaN)
        bnd || @warn "profile_sigma_a: a limit of $(axisnames[a]) was not found (lower=$lo, upper=$hi)"
        push!(rows, (param = axisnames[a], coef = String(axisnames[a]), estimate = sd_hat[a],
                     lower = lo, upper = hi, deviance_floor = dfloor, bounded = bnd))
    end
    # #1360: a point better than the reference optimum, from another start or on a
    # profile (negative deviance at the floor), means every limit was read against
    # the wrong optimum.
    if better || any(r -> r.deviance_floor < -_Q4_BETTER_DEVIANCE, rows)
        @warn "profile_sigma_a: the supplied fit is not at the best optimum of the likelihood, " *
              "so the limits are unresolved (NaN). Refit from a different start and profile again."
        rows = RowT[merge(r, (lower = NaN, upper = NaN, bounded = false)) for r in rows]
    end
    return (summary = rows, level = level, chibar = chibar, threshold = thr,
            nll_hat = nll_hat, axes = axisnames)
end

# Unconstrained re-optimisation of the full Fisher-z ψ from a start, returning (ψ̂, nll̂).
# Shares the exact fg! contract used inside the profile so the deviance reference matches.
function _q4_full_refit(prob, Q_cond, ψ0::Vector{Float64}, nn::Int, g_tol::Float64)
    u_cache = Ref{Union{Nothing,Vector{Float64}}}(nothing)
    fg! = function (F, G, ψ)
        nll, g = _q4_nll_grad(prob, Q_cond, ψ, nn, u_cache)
        G !== nothing && copyto!(G, g)
        return nll
    end
    res = Optim.optimize(Optim.only_fg!(fg!), copy(ψ0),
        Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking()),
        Optim.Options(g_tol = g_tol, iterations = 250, time_limit = 30.0))
    return Optim.minimizer(res), _objective_at_minimizer_fg(fg!, res)
end

# A deviance this far below the reference optimum is not rounding or a loose `g_tol`.
const _Q4_BETTER_DEVIANCE = 0.05

# #1360: unconstrained re-optimisations with the Σ_a block shifted. `true` when one of
# them ends clearly below `nll_hat`.
function _q4_better_optimum(prob, Q_cond, ψ0::Vector{Float64}, nβ::Int,
                            nll_hat::Float64, nn::Int, g_tol::Float64)
    for shift in (-0.6, -0.3, 0.3, 0.6)
        start = copy(ψ0); start[(nβ + 1):end] .+= shift
        nll = try
            _q4_full_refit(prob, Q_cond, start, nn, g_tol)[2]
        catch err
            err isa Union{ErrorException,AssertionError} || rethrow()
            Inf                              # a failed line search is not evidence
        end
        2 * (nll - nll_hat) < -_Q4_BETTER_DEVIANCE && return true
    end
    return false
end

# Shared marginal NLL + FULL ψ-gradient with the Inf robustness barrier. Returns
# (nll, g_full); callers fill Optim's G (sliced to whatever block they optimise).
# Caches the inner Laplace mode (warm start). On a caught barrier error returns
# (Inf, zeros) so a line search can't read a stale gradient.
function _q4_nll_grad(prob, Q_cond, ψ::AbstractVector, nn::Int,
                      u_cache::Ref{Union{Nothing,Vector{Float64}}})
    try
        nll, g, û, _ = fz_marginal_and_grad(prob, Q_cond, Vector{Float64}(ψ);
                                            u0 = u_cache[], n_newton = nn)
        any(!isfinite, g) && return (Inf, zeros(length(ψ)))
        u_cache[] = û
        return (nll, g)
    catch e
        (e isa DomainError || e isa LinearAlgebra.PosDefException ||
         e isa LinearAlgebra.SingularException || e isa ArgumentError) || rethrow(e)
        return (Inf, zeros(length(ψ)))
    end
end

# Profile one axis. Returns (lower, upper, deviance_floor, bounded). `bounded=false`
# ⇒ a limit was not found, reported honestly: upper=Inf (no crossing within the search
# budget) and/or lower=NaN (no bracketed root).
function _q4_profile_axis(prob, Q_cond, ψ̂::Vector{Float64}, nβ::Int, a::Int,
                          nll_hat::Float64, thr::Float64,
                          nn::Int, g_tol::Float64, max_bisect::Int)
    fix = nβ + a
    free = setdiff(1:length(ψ̂), [fix])
    ψ_free0 = ψ̂[free]                            # the global-MLE free block (cold reference)
    l_c = ψ̂[fix]                                 # centre of the profile, log sd: the refit optimum
    pts = Tuple{Float64,Vector{Float64}}[(l_c, copy(ψ_free0))]   # solved (log sd, free block)

    # constrained profile NLL at log sd = ls: the smallest of three solves started from the solved
    # profile point just below ls, the one just above ls, and the global-MLE block ψ_free0. A
    # solve that stops on g_tol is not thereby on the global branch: a warm chain from the
    # extreme floor point mode-locked on a worse local branch (dev ≈ 3-9 at s ≈ sd̂, where the
    # true deviance is 0) and Optim reported it converged; the neighbour on the MLE side keeps
    # the continuation on the global branch. The inner Laplace mode is warm-started only WITHIN
    # a solve, and a trial point whose objective jumps far above the best seen in the solve is
    # re-evaluated from a cold inner start (keeping the smaller): a stale mode from a wild
    # line-search trial otherwise returns a garbage NLL (1e9..1e19) that is then read as a
    # deviance and as the minimum. No wall-clock limit: the iteration cap bounds the work and
    # results must not depend on machine load.
    function solve_at(ls)
        ψw = copy(ψ̂); ψw[fix] = ls
        below = nothing; above = nothing
        for pt in pts
            if pt[1] <= ls
                (below === nothing || pt[1] > below[1]) && (below = pt)
            else
                (above === nothing || pt[1] < above[1]) && (above = pt)
            end
        end
        starts = Vector{Float64}[ψ_free0]
        for pt in (below, above)
            pt === nothing || any(==(pt[2]), starts) || push!(starts, pt[2])
        end
        best = Inf; bestψ = ψ_free0
        for start in starts
            uc = Ref{Union{Nothing,Vector{Float64}}}(nothing)
            seen = Ref(Inf)
            fg! = function (F, G, ψf)
                ψw[free] .= ψf
                nll, g = _q4_nll_grad(prob, Q_cond, ψw, nn, uc)
                if !(nll <= seen[] + 25.0)
                    uc2 = Ref{Union{Nothing,Vector{Float64}}}(nothing)
                    nll2, g2 = _q4_nll_grad(prob, Q_cond, ψw, nn, uc2)
                    if nll2 < nll
                        nll, g = nll2, g2; uc[] = uc2[]
                    end
                end
                seen[] = min(seen[], nll)
                G !== nothing && copyto!(G, @view g[free])   # slice full grad → free block
                return nll
            end
            res = Optim.optimize(Optim.only_fg!(fg!), copy(start),
                Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking()),
                Optim.Options(g_tol = g_tol, iterations = 150))
            m = _objective_at_minimizer_fg(fg!, res)
            if isfinite(m) && m < best
                best = m; bestψ = Optim.minimizer(res)
            end
        end
        isfinite(best) && push!(pts, (ls, bestψ))
        return best
    end
    function dev(ls)
        best = solve_at(ls)
        if !isfinite(best)
            # No start is feasible at ls (the MLE block with sd fixed far from sd̂ can have a
            # non-finite gradient): march from the nearest solved sd toward it in geometric
            # steps, halving the step on failure; give up (Inf = not solved) below a tiny step.
            l = argmin(pt -> abs(pt[1] - ls), pts)[1]
            step = ls - l
            for _ in 1:60
                abs(ls - l) > 1e-9 || break
                lc = abs(ls - l) <= abs(step) ? ls : l + step
                bc = solve_at(lc)
                if isfinite(bc)
                    l = lc; best = bc; step = ls - l
                else
                    step /= 2
                    abs(step) < 0.02 && break
                end
            end
            (isfinite(best) && abs(ls - l) <= 1e-9) || return Inf
        end
        return 2 * (best - nll_hat)
    end

    # D at the centre l_c = ψ̂[fix] (the refit optimum; ≈ sd̂): solved FIRST, from the
    # global-MLE block itself, so it is ≈ 0 and cannot inherit a stalled warm start from the
    # extreme floor point (where it came out > thr and the bisection returned sd̂ as the lower
    # limit). Centre the brackets on l_c, not on log(sd̂): ψ̂ with fix = log(sd̂) can be infeasible.
    d_hat = dev(l_c)
    return _q4_profile_limits(dev, l_c, d_hat, thr, max_bisect)
end

# Both limits from the profile deviance `dev(log sd)`, centred on the optimum `l_c`, where it is
# `d_hat`. Every step is on log(sd): no absolute SD enters, so the limits scale with the SD (#1786).
function _q4_profile_limits(dev, l_c::Float64, d_hat::Float64, thr::Float64, max_bisect::Int)
    # lower endpoint: solve at a tiny SD relative to the optimum. If the deviance there is below
    # thr, the bound IS 0. If it could not be solved, the bound is NaN (not found), never 0.
    l_floor = l_c + log(1e-3)
    dfloor = dev(l_floor)
    lower = (isfinite(dfloor) && dfloor < thr) ? 0.0 :
            exp(_bisect_dev(dev, l_floor, dfloor, l_c, d_hat, thr, max_bisect))

    # upper endpoint: expand by factors of 1.6 until the deviance exceeds thr, then bisect the
    # STRADDLING bracket. After four steps the log step doubles, so that an SD estimated at ≈ 0
    # reaches an ordinary upper limit. If the budget runs out without a crossing, report
    # upper=Inf (unbounded) — never bisect a non-straddling bracket.
    l_in = l_c; d_in = d_hat; upper = Inf
    for its in 0:max_bisect
        l_hi = l_in + log(1.6) * 2.0^max(its - 3, 0)
        d_hi = dev(l_hi)
        isfinite(d_hi) || break
        if d_hi >= thr
            upper = exp(_bisect_dev(dev, l_in, d_in, l_hi, d_hi, thr, max_bisect))
            isnan(upper) && (upper = Inf)       # no straddle
            break
        end
        l_in = l_hi; d_in = d_hi
    end
    bounded = isfinite(upper) && !isnan(lower)
    return lower, upper, dfloor, bounded
end

# Bisection for dev(x)=thr on [a,b] whose endpoint deviances (da,db) must STRADDLE thr.
# `x` is log(sd), so the width tolerance 1e-3 is relative in sd (#1786).
# If they do not (or a deviance is non-finite) there is no bracketed root: return NaN
# (not found) — never an end point. Otherwise the bracket stays straddling, and the end
# point with the smaller |dev − thr| (an EVALUATED point) is returned. A midpoint whose
# solve fails (non-finite) is retried at two nearby points, then the limit is NaN.
function _bisect_dev(dev, a::Float64, da::Float64, b::Float64, db::Float64, thr::Float64, iters::Int)
    (isfinite(da) && isfinite(db)) || return NaN
    fa = da - thr; fb = db - thr
    sign(fa) == sign(fb) && return NaN
    for _ in 1:iters
        (b - a) < 1e-3 && break
        m = 0.5 * (a + b); fm = NaN
        for frac in (0.5, 0.4, 0.6)             # a failed solve at one point: try a nearby one
            m = a + frac * (b - a); fm = dev(m) - thr
            isfinite(fm) && break
        end
        isfinite(fm) || return NaN
        abs(fm) < 1e-2 && return m
        if sign(fm) == sign(fa)
            a = m; fa = fm
        else
            b = m; fb = fm
        end
    end
    return abs(fa) <= abs(fb) ? a : b
end
