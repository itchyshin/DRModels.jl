# Exact Gaussian candidate fits for one structured variance and one independent
# variance. Work on the natural variance scale to include zero exactly.
function _drm_cal_prepared(y, X, K, reml::Bool)
    n, p = size(X)
    length(y) == n && size(K) == (n, n) && 0 < p < n ||
        throw(ArgumentError("Supply a response, aligned full-rank design and square kernel"))
    all(isfinite, y) && all(isfinite, X) && all(isfinite, K) ||
        throw(ArgumentError("The Gaussian response, design and kernel must be finite"))
    rank(X) == p || throw(ArgumentError("The fixed-effect design must have full column rank"))
    isapprox(K, K'; rtol=1e-12) || throw(ArgumentError("The kernel must be symmetric"))

    full = eigen(Symmetric((K + K') / 2))
    function nonnegative(values)
        tol = 32eps(Float64) * n * maximum(abs, values)
        minimum(values) >= -tol || throw(ArgumentError("The kernel must be positive semidefinite"))
        [v <= tol ? 0.0 : v for v in values]
    end
    lambda_full = nonnegative(full.values)
    design = qr(X)
    Qperp = (design.Q * Matrix{Float64}(I, n, n))[:, (p+1):n]
    logdet_design = 2sum(log ∘ abs, diag(design.R))
    if reml
        # The density of orthonormal error contrasts is the restricted
        # likelihood up to the constant determinant of the fixed design.
        rotated = full.vectors' * Qperp
        spectrum = eigen(Symmetric(rotated' * (lambda_full .* rotated)))
        lambda = nonnegative(spectrum.values)
        transform = spectrum.vectors' * Qperp'
        design_t = zeros(n-p, 0)
    else
        lambda = lambda_full
        transform = full.vectors'
        design_t = transform * X
    end
    maximum(lambda) - minimum(lambda) > sqrt(eps(Float64)) * maximum(lambda) ||
        throw(ArgumentError("The kernel and independent variance cannot be separated on this design"))
    (; X, U=full.vectors, lambda_full, lambda, transform, design_t, Qperp, reml,
       offset=reml ? logdet_design / 2 : 0.0)
end

function _drm_cal_gls(y, X, v)
    w = inv.(sqrt.(v))
    yw = y .* w
    size(X, 2) == 0 && return Float64[], sum(abs2, yw)
    Xw = X .* w
    beta = qr(Xw) \ yw
    beta, sum(abs2, yw - Xw * beta)
end

function _drm_cal_scalar_objective(f; probes=())
    grid = sort!(unique!([range(0.0,1.0;length=33)..., probes...]))
    scores = map(f, grid)
    best, at = findmin(scores)
    x = grid[at]
    isfinite(best) || return (; value=x, objective=Inf, qualified=false)
    for i in eachindex(grid)
        left = max(firstindex(grid), i-1)
        right = min(lastindex(grid), i+1)
        isfinite(scores[i]) && scores[i] <= min(scores[left], scores[right]) || continue
        i != left && i != right && scores[i] == scores[left] == scores[right] && continue
        fit = Optim.optimize(f, grid[left], grid[right], Optim.Brent();
                             rel_tol=1e-10, abs_tol=1e-12, iterations=200)
        candidate = Optim.minimizer(fit)
        value = f(candidate)
        if !Optim.converged(fit) && value <= best
            return (; value=x, objective=best, qualified=false)
        end
        if Optim.converged(fit) && isfinite(value) && value < best
            best, x = value, candidate
        end
    end
    (; value=x, objective=best, qualified=true)
end

function _drm_cal_context(prep, y)
    signal = prep.Qperp' * y
    y_t = prep.transform * y
    rss = sum(abs2, signal)
    d = length(y_t)
    tiny_signal = norm(signal) <= 64eps(Float64) * norm(y)
    near_zero = iszero.(prep.lambda)
    singular_limit = false
    if any(near_zero)
        yn = y_t[near_zero]
        Xn = prep.design_t[near_zero, :]
        resid = if size(Xn, 2) == 0
            yn
        else
            tol = 64eps(Float64) * opnorm(prep.X)
            yn - Xn * (pinv(Xn; atol=tol) * yn)
        end
        # At a singular covariance limit, a zero residual in every null
        # direction means the Gaussian likelihood is unbounded.
        singular_limit = norm(resid) <= 64eps(Float64) * norm(y)
    end
    (; prep, y, y_t, rss, d, tiny_signal, singular_limit)
end

function _drm_cal_nll(ctx, a, b)
    (; prep, y_t, d) = ctx
    v = a .* prep.lambda .+ b
    all(vj -> isfinite(vj) && vj > 0, v) || return Inf
    _, rss = _drm_cal_gls(y_t, prep.design_t, v)
    (d * log(2pi) + sum(log, v) + rss) / 2 + prep.offset
end

function _drm_cal_ratio_fit(ctx, h)
    (; prep, y_t, d) = ctx
    shape = h .* prep.lambda .+ (1 - h)
    all(>(0), shape) || return (; nll=Inf, a=NaN, b=NaN)
    _, ss = _drm_cal_gls(y_t, prep.design_t, shape)
    total = ss / d
    isfinite(total) && total > 0 || return (; nll=Inf, a=NaN, b=NaN)
    a, b = h * total, (1-h) * total
    nll = (d * (log(2pi) + log(total) + 1) + sum(log, shape)) / 2 + prep.offset
    (; nll, a, b)
end

function _drm_cal_qualified(ctx, fit)
    !isfinite(fit.nll) && return (; fit..., status=:refit_failed)
    iszero(fit.b) && any(iszero,ctx.prep.lambda_full) &&
        return (; fit..., status=:singular_covariance)
    (; fit..., status=:ok)
end

function _drm_cal_free(ctx; probes=())
    fail(status) = (; nll=NaN, a=NaN, b=NaN, status)
    ctx.tiny_signal && return fail(:undefined_total)
    ctx.singular_limit && return fail(:unbounded_fit)
    opt = _drm_cal_scalar_objective(h -> _drm_cal_ratio_fit(ctx,h).nll; probes)
    opt.qualified || return fail(:refit_failed)
    _drm_cal_qualified(ctx, _drm_cal_ratio_fit(ctx,opt.value))
end

function _drm_cal_fixed(ctx, target, value)
    fail(status) = (; nll=NaN, a=NaN, b=NaN, status)
    if target != :variance
        value == 1 && any(iszero,ctx.prep.lambda_full) && return fail(:singular_covariance)
        return _drm_cal_qualified(ctx, _drm_cal_ratio_fit(ctx,value))
    end
    a = value
    iszero(a) && return _drm_cal_qualified(ctx, _drm_cal_ratio_fit(ctx,0.0))
    q = ctx.rss / ctx.d
    L = maximum(ctx.prep.lambda)
    # Beyond this bound the quadratic score contribution is dominated by
    # the log determinant, so NLL increases with the independent variance.
    upper = q + hypot(q, 2sqrt(q) * sqrt(a) * sqrt(L))
    isfinite(upper) && upper > 0 || return fail(:refit_failed)
    opt = _drm_cal_scalar_objective(t -> _drm_cal_nll(ctx,a,t*upper))
    opt.qualified || return fail(:refit_failed)
    _drm_cal_qualified(ctx,(; nll=opt.objective, a, b=opt.value*upper))
end

function _drm_cal_decision(candidate, observed_lr, stats, fit_status, nsim, level)
    if fit_status != :ok
        return (; candidate, lr=NaN, status=:invalid, lower=NaN, upper=NaN,
                  fit_status, failed=0, skipped=nsim)
    end
    finite = filter(isfinite, stats)
    failed = nsim - length(finite)
    tail = count(t -> t >= observed_lr - 1e-8, finite)
    lower = (tail + 1) / (nsim + 1)
    upper = (tail + 1 + failed) / (nsim + 1)
    status = if failed / nsim > 0.05
        :unresolved
    elseif (nsim-tail-failed) / (nsim+1) >= level
        :reject
    elseif (nsim-tail) / (nsim+1) < level
        :retain
    else
        :unresolved
    end
    (; candidate, lr=observed_lr, status, lower, upper, fit_status, failed, skipped=0)
end

function _drm_cal_components(grid, tests)
    edges = vcat(first(grid), grid[1:end-1] .+ diff(grid) ./ 2, last(grid))
    keep = findall(t -> t.status == :retain, tests)
    isempty(keep) && return zeros(0, 2)
    gaps = diff(keep) .> 1
    hcat(edges[keep[vcat(true,gaps)]],edges[keep[vcat(gaps,true)] .+ 1])
end

"""
    calibrated_confset(y, X, K; target=:variance, grid, reml=true,
                       level=.95, nsim=399, seed=1, draws=nothing)

Experimental bootstrap calibration for a complete univariate Gaussian response
with a supplied, aligned kernel. The observation covariance is `a*K + b*I`
with both variances nonnegative. Select `:variance` for `a` or
`:repeatability` or `:icc` for `a/(a+b)` per unit kernel diagonal. Supply
a strictly increasing grid starting at zero. For a ratio it ends at one.
For variance it ends at a finite value and the upper tail remains untested.

Each candidate has its own constrained fit and simulated likelihood-ratio
reference. Singular covariance limits, an undefined total, and failed refits
have explicit statuses. The optional `draws` contains one matrix of
`length(y) × nsim` simulated responses per candidate. Results approximate set
inversion on the grid and do not establish empirical coverage. This option
uses its own matrix interface and applies only to the specified covariance
model. It leaves formula-based inference defaults in place.
"""
function calibrated_confset(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
                            K::AbstractMatrix{<:Real}; target=:variance, grid,
                            reml::Bool=true, level=.95, nsim=399, seed=1, draws=nothing)
    target in (:variance,:repeatability,:icc) || throw(ArgumentError("Unsupported calibrated target"))
    grid isa AbstractVector{<:Real} && length(grid) >= 2 ||
        throw(ArgumentError("Supply a finite candidate grid starting at zero"))
    values = Float64.(grid)
    all(isfinite,values) && all(>(0),diff(values)) &&
        first(values) == 0 && (target == :variance || last(values) == 1) ||
        throw(ArgumentError("Supply an increasing finite grid with the required endpoints"))
    level isa Real && 0 < level < 1 || throw(ArgumentError("The level must be in (0,1)"))
    nsim isa Integer && !(nsim isa Bool) && nsim > 0 ||
        throw(ArgumentError("nsim must be a positive integer"))
    seed isa Integer && seed >= 0 || throw(ArgumentError("seed must be a nonnegative integer"))
    if draws !== nothing
        draws isa AbstractVector && length(draws) == length(values) &&
            all(panel -> panel isa AbstractMatrix{<:Real} &&
                         size(panel)==(length(y),nsim),draws) ||
            throw(ArgumentError("Supply one n × nsim response panel per candidate"))
    end

    observed = Float64.(y)
    prep = _drm_cal_prepared(observed,Matrix{Float64}(X),Matrix{Float64}(K),reml)
    ctx = _drm_cal_context(prep,observed)
    fixed_fits = if ctx.tiny_signal || ctx.singular_limit
        []
    else
        [_drm_cal_fixed(ctx,target,x) for x in values]
    end
    # Every qualified null fit gives a feasible ray in the unrestricted
    # search. Probe these rays before comparing all candidates to one baseline.
    probes = [fit.a / (fit.a + fit.b) for fit in fixed_fits if fit.status == :ok]
    baseline = _drm_cal_free(ctx; probes)
    tail = target == :variance
    meta = (; target, level, reml, experimental=true, upper_tail_unresolved=tail,
             grid_resolution=maximum(diff(values)), fit_status=baseline.status)
    if baseline.status != :ok
        tests = [_drm_cal_decision(x,NaN,Float64[],baseline.status,nsim,level) for x in values]
        return (; status=baseline.status, estimate=NaN, fitted_total=NaN,
                  components=zeros(0,2), tests, meta...)
    end

    rng = Random.Xoshiro(seed)
    X_full = prep.U' * prep.X
    y_full = prep.U' * observed
    tests = map(eachindex(values)) do i
        candidate = values[i]
        fixed = fixed_fits[i]
        if fixed.status != :ok
            return _drm_cal_decision(candidate,NaN,Float64[],fixed.status,nsim,level)
        end
        delta = fixed.nll - baseline.nll
        if delta < -1e-8
            return _drm_cal_decision(candidate,NaN,Float64[],:ordering_failed,nsim,level)
        end
        observed_lr = 2max(0.0,delta)
        v = fixed.a .* prep.lambda_full .+ fixed.b
        beta, _ = _drm_cal_gls(y_full,X_full,v)
        mu = prep.X * beta
        sd = sqrt.(v)
        stats = fill(NaN,nsim)
        for j in 1:nsim
            draw = draws === nothing ? mu + prep.U * (sd .* randn(rng,length(mu))) :
                   Float64.(view(draws[i],:,j))
            all(isfinite,draw) || continue
            dc = _drm_cal_context(prep,draw)
            (dc.tiny_signal || dc.singular_limit) && continue
            dfixed = _drm_cal_fixed(dc,target,candidate)
            dfixed.status == :ok || continue
            probe = dfixed.a / (dfixed.a + dfixed.b)
            dfree = _drm_cal_free(dc; probes=(probe,))
            dfree.status == :ok || continue
            delta = dfixed.nll - dfree.nll
            delta >= -1e-8 && (stats[j] = 2max(0.0,delta))
        end
        _drm_cal_decision(candidate,observed_lr,stats,:ok,nsim,level)
    end

    nret = count(t -> t.status == :retain,tests)
    status = if tail
        :unresolved_upper_tail
    elseif any(t -> t.status ∉ (:retain,:reject),tests)
        :partial_set
    elseif nret == 0
        :empty_set
    elseif nret == length(tests)
        :full_range
    else
        :resolved_set
    end
    total = baseline.a + baseline.b
    estimate = target == :variance ? baseline.a : baseline.a / total
    (; status, estimate, fitted_total=total, components=_drm_cal_components(values,tests),
       tests, meta...)
end
