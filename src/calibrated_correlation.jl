using LinearAlgebra
import Random

# The full spectrum checks the support of the observation model. Rotate the
# orthonormal fixed-effect contrasts separately for the restricted likelihood.
function corr_design(Y, X, K)
    Y isa AbstractMatrix{<:Real} && X isa AbstractMatrix{<:Real} &&
        K isa AbstractMatrix{<:Real} || throw(ArgumentError("Expected numeric matrices"))
    n, p = size(X)
    size(Y) == (n, 2) && size(K) == (n, n) && 0 < p < n - 1 ||
        throw(ArgumentError("Supply aligned two-column responses, design and kernel"))
    all(A -> all(isfinite, A), (Y, X, K)) || throw(ArgumentError("Inputs must be finite"))
    Y, X, K = Matrix{Float64}(Y), Matrix{Float64}(X), Matrix{Float64}(K)
    rank(X) == p || throw(ArgumentError("The fixed-effect design must have full column rank"))
    isapprox(K, K'; rtol=1e-12) || throw(ArgumentError("The kernel must be symmetric"))
    eig = eigen(Symmetric((K + K') / 2))
    ktol = 32eps(Float64) * n * maximum(abs, eig.values)
    minimum(eig.values) >= -ktol || throw(ArgumentError("The kernel must be positive semidefinite"))
    full = [x <= ktol ? 0.0 : x for x in eig.values]
    F = qr(X)
    C = (F.Q * Matrix{Float64}(I, n, n))[:, (p+1):n]
    A = eig.vectors' * C
    contrast = eigen(Symmetric(A' * (full .* A)))
    lambda = max.(0.0, contrast.values)
    spread = maximum(lambda) - minimum(lambda)
    spread > sqrt(eps(Float64)) * maximum(lambda) ||
        throw(ArgumentError("The structured and independent covariances cannot be separated"))
    z = contrast.vectors' * (C' * Y)
    spread_y = [norm(z[:, i]) / sqrt(size(z, 1)) for i in 1:2]
    degenerate = rank(z) != 2
    offset = 2sum(log ∘ abs, diag(F.R))
    (; n, p, z, lambda, low=minimum(full), high=maximum(full), spread_y,
       degenerate, offset, full, U=eig.vectors, X)
end

function _corr_physical_cov(w, i)
    a, b, r = w[i], w[i+1], w[i+2]
    [a^2 r*a*b; r*a*b b^2]
end

# The determinant expands as a sum of nonnegative terms on the model domain,
# including at exact rank-one structured or independent covariance endpoints.
function _corr_score(d, w)
    isvalid = length(w) == 6 && all(isfinite, w) &&
              minimum(w[[1,2,4,5]]) >= 0 && abs(w[3]) <= 1 && abs(w[6]) <= 1
    isvalid || return Inf, fill(NaN,6), nothing
    a, b, r, c, e, s = w
    ap, bp, cq, eq = a^2, b^2, c^2, e^2
    p12, q12 = r*a*b, s*c*e
    detp = ap*bp*(1-r)*(1+r)
    detq = cq*eq*(1-s)*(1+s)
    mixed = (a*e-b*c)^2 + 2*(1-r*s)*a*b*c*e
    determinant(l) = detq + l*(mixed+l*detp)
    for l in (d.low, d.high)
        check = determinant(l)
        isfinite(check) && check > 0 || return Inf, fill(NaN,6), nothing
    end
    nll = size(d.z, 1)*log(2pi) + d.offset
    Gp = zeros(3)
    Gq = zeros(3)
    for i in eachindex(d.lambda)
        l = d.lambda[i]
        u = l*ap + cq
        v = l*bp + eq
        cross = l*p12 + q12
        D = determinant(l)
        x, y = d.z[i,1], d.z[i,2]
        resid = y - (cross/u)*x
        inv_schur = u/D
        nll += (log(D) + x^2/u + resid^2*inv_schur)/2
        py = resid*inv_schur
        px = (x - cross*py)/u
        t11, t22, t12 = (v/D-px^2)/2, (u/D-py^2)/2, (-cross/D-px*py)/2
        Gp[1] += l*t11
        Gp[2] += l*t22
        Gp[3] += l*t12
        Gq[1] += t11
        Gq[2] += t22
        Gq[3] += t12
    end
    gradient = 2 .* [
        a*Gp[1]+r*b*Gp[3], b*Gp[2]+r*a*Gp[3], a*b*Gp[3],
        c*Gq[1]+s*e*Gq[3], e*Gq[2]+s*c*Gq[3], c*e*Gq[3]]
    nll, gradient, (Gp, Gq)
end

corr_nll(d, w) = first(_corr_score(d, w))

function _corr_coords(M)
    a, b = sqrt(M[1,1]), sqrt(M[2,2])
    r = clamp(M[1,2]/(a*b), -1.0, 1.0)
    [a,b,r]
end

function _corr_starts(d)
    n = size(d.z, 1)
    S = d.z' * d.z / n
    avg = (sum(d.lambda) / length(d.lambda))
    delta = d.lambda .- avg
    slope = d.z' * (delta .* d.z) / sum(abs2, delta)
    rootS = Diagonal(sqrt.(diag(S)))
    Sstd = rootS \ S / rootS
    floor_pd(M) = begin
        spectral = eigen(Symmetric(M))
        spectral.vectors * Diagonal(max.(spectral.values, .02)) * spectral.vectors'
    end
    P = rootS * floor_pd(rootS \ slope / rootS * avg) * rootS / avg
    Q = rootS * floor_pd(rootS \ (S-avg*P) / rootS) * rootS
    starts = [vcat(_corr_coords(P), _corr_coords(Q))]
    for h in (.18, .5, .82)
        push!(starts, vcat(_corr_coords(h*S/avg), _corr_coords((1-h)*S)))
    end
    for r in (-.8, .8)
        w = copy(starts[3])
        w[3] = r
        push!(starts,w)
    end
    starts
end

function _corr_projected(x, g, lo, hi)
    active = ((x .== lo) .& (g .> 0)) .| ((x .== hi) .& (g .< 0)) .| (lo .== hi)
    v = copy(g)
    v[active] .= 0
    v, active
end

# At zero SD, an SD-coordinate gradient alone can miss a feasible descent
# direction in the PSD covariance cone. Check the missing covariance axes.
function _corr_cone_score(x, G, scale, at)
    g11 = G[1] * scale[at]^2
    g22 = G[2] * scale[at+1]^2
    g12 = G[3] * scale[at] * scale[at+1]
    if iszero(x[at]) && iszero(x[at+1])
        return max(0.0, -eigmin(Symmetric([g11 g12; g12 g22])))
    elseif iszero(x[at])
        return max(0.0, -g11, abs(g12))
    elseif iszero(x[at+1])
        return max(0.0, -g22, abs(g12))
    end
    0.0
end

function _corr_fixed_cone_score(x, G, scale)
    g11 = G[1] * scale[1]^2
    g22 = G[2] * scale[2]^2
    if iszero(x[1]) && iszero(x[2])
        # With rho fixed, every rank-zero departure has nonnegative SDs.
        # The quadratic score must be nonnegative on that quadrant.
        cross = x[3]*G[3]*scale[1]*scale[2]
        return max(0.0, -g11, -g22, -cross-sqrt(max(0.0,g11)*max(0.0,g22)))
    elseif iszero(x[3]) && iszero(x[1])
        return max(0.0, -g11)
    elseif iszero(x[3]) && iszero(x[2])
        return max(0.0, -g22)
    end
    0.0
end

function _corr_minimize(d, initial, scale, lo, hi; fixed_correlation = lo[3] == hi[3])
    tol = 1e-6
    x = clamp.(initial ./ scale, lo, hi)
    eval(x) = _corr_score(d, x .* scale)
    f, phys_g, matrices = eval(x)
    g = phys_g .* scale
    J = Matrix{Float64}(I, 6, 6) / length(d.lambda)
    H = copy(J)
    best = nothing
    for _ in 1:700
        isfinite(f) && all(isfinite,g) || break
        pg, active = _corr_projected(x,g,lo,hi)
        score = norm(pg,Inf)
        if score <= tol
            cone = _corr_cone_score(x, matrices[2], scale, 4)
            structure = if fixed_correlation
                _corr_fixed_cone_score(x,matrices[1],scale)
            else
                _corr_cone_score(x,matrices[1],scale,1)
            end
            cone = max(cone,structure)
            if cone <= tol
                if isnothing(best) || f < best.nll
                    best = (; nll=f, w=x .* scale, score=max(score,cone))
                end
                max(score,cone) <= 1e-9 && break
            end
        end
        step = -H*pg
        step[active] .= 0
        moved = false
        for k in 0:63
            if k == 32
                H .= J
                step = -J*pg
            end
            trial = clamp.(x .+ 2.0^(-(k%32)) .* step,lo,hi)
            dx = trial-x
            slope = dot(g,dx)
            slope < 0 || continue
            val, gphys, mats = eval(trial)
            gnew = gphys .* scale
            isfinite(val) && all(isfinite,gnew) || continue
            tie = abs(val-f) <= 8eps(abs(f)) &&
                  norm(first(_corr_projected(trial,gnew,lo,hi)),Inf) < score
            (val <= f + 1e-4slope || tie) || continue
            dg = gnew-g
            dg[active] .= 0
            if any(active)
                H[:,active] .= J[:,active]
                H[active,:] .= J[active,:]
            end
            curvature = dot(dx,dg)
            if curvature > 1e-10*norm(dx)*norm(dg)
                h = H*dg
                H .+= ((1+dot(dg,h)/curvature)*(dx*dx') - h*dx' - dx*h')/curvature
            end
            x,f,g,matrices = trial,val,gnew,mats
            moved = true
            break
        end
        moved || break
    end
    (; best, reached=f)
end

"""
Fit free or candidate-specific structured correlation in the complete
two-response REML model. Zero structured variance makes correlation
undefined, even when its covariance fit has a finite likelihood.
"""
function corr_fit(d; rho=nothing, starts=())
    rho === nothing || (rho isa Real && isfinite(rho) && abs(rho) <= 1) ||
        throw(ArgumentError("The candidate correlation must be in [-1,1]"))
    unavailable(status) = (; status, nll=NaN, w=fill(NaN,6), score=Inf)
    d.degenerate && return unavailable(:degenerate_response)
    rho = rho === nothing ? nothing : Float64(rho)
    a, b = d.spread_y
    k = sqrt((sum(d.lambda) / length(d.lambda)))
    scale = [a/k,b/k,1.0,a,b,1.0]
    lo = [0.,0.,-1.,0.,0.,-1.]
    hi = [Inf,Inf,1.,Inf,Inf,1.]
    if rho !== nothing
        lo[3] = hi[3] = rho
    end
    candidates = vcat(_corr_starts(d),collect(starts))
    best = nothing
    reached = Inf
    for init in candidates
        result = _corr_minimize(d, init, scale, lo, hi)
        reached = min(reached, result.reached)
        fit = result.best
        if fit !== nothing && (best === nothing || fit.nll < best.nll)
            best = fit
        end
    end
    (best === nothing || best.nll > reached + 1e-8) &&
        return unavailable(:unresolved_fit)
    # A small positive optimizer coordinate can represent an exact zero
    # variance. Refit the feasible zero faces and require both a qualified
    # covariance score and a likelihood tie before calling it zero.
    weak = findall(best.w[1:2] ./ scale[1:2] .<= 8sqrt(eps(Float64)))
    if !isempty(weak)
        faces = [[i] for i in weak]
        length(weak) == 2 && pushfirst!(faces, weak)
        face_best = nothing
        allowance = 128eps(Float64) * max(1.0, abs(best.nll))
        for zero in faces
            face_lo, face_hi = copy(lo), copy(hi)
            face_hi[zero] .= 0
            if rho === nothing
                face_lo[3] = face_hi[3] = 0.0
            end
            face = _corr_minimize(d, best.w, scale, face_lo, face_hi;
                                  fixed_correlation=rho !== nothing).best
            if face !== nothing && face.nll <= best.nll + allowance &&
               (face_best === nothing || face.nll < face_best.nll)
                face_best = face
            end
        end
        face_best === nothing && return unavailable(:unresolved_weak_variance)
        best = face_best
    end
    undefined = best.w[1] == 0 || best.w[2] == 0
    status = undefined ? (rho === nothing ? :undefined_target : :undefined_constraint) : :ok
    (; status, best...)
end

function corr_ordered(d, rhos)
    fixed = [corr_fit(d; rho) for rho in rhos]
    free = corr_fit(d)
    finite = filter(fit -> isfinite(fit.nll), fixed)
    better = !isempty(finite) && (!isfinite(free.nll) ||
                                 minimum(fit -> fit.nll, finite) < free.nll - 1e-8)
    ratios = fill(NaN,length(fixed))
    if better
        # Recover the common unrestricted fit only when a candidate proves
        # a material gap. A rounding tie can move a zero SD off its boundary.
        free = corr_fit(d; starts=[fit.w for fit in finite])
        if !isfinite(free.nll) || minimum(fit -> fit.nll,finite) < free.nll - 1e-8
            return (; status=:ordering_failed, free, fixed, lr=ratios)
        end
    end
    status = free.status
    if status == :ok
        for (i,fit) in pairs(fixed)
            if fit.status == :ok
                ratios[i] = 2max(0.0,fit.nll-free.nll)
            end
        end
    end
    (; status, free, fixed, lr=ratios)
end

# Draw the two covariance terms with possibly singular factors. The sum has
# positive-definite observation covariance at every qualified candidate.
function _corr_null_draw(d, w, mu, rng)
    a, b, r, c, e, s = w
    scaled_residual(sd1, sd2, rho) = begin
        factor = [sd1 rho*sd2; 0.0 sd2*sqrt((1-rho)*(1+rho))]
        Random.randn(rng, d.n, 2) * factor
    end
    structured = d.U * (sqrt.(d.full) .* scaled_residual(a,b,r))
    mu + structured + scaled_residual(c,e,s)
end

function _corr_candidate(candidate, lr, statistics, fit_status, nsim, level)
    if fit_status != :ok
        return (; candidate, lr=NaN, status=:invalid, lower=NaN, upper=NaN,
                  fit_status, failed=0, skipped=nsim)
    end
    failed = count(!isfinite, statistics)
    tail = count(x -> isfinite(x) && x >= lr - 1e-8, statistics)
    lower = (1 + tail) / (nsim + 1)
    upper = (1 + tail + failed) / (nsim + 1)
    status = if failed / nsim > .05
        :unresolved
    elseif (nsim - tail - failed) / (nsim + 1) >= level
        :reject
    elseif (nsim - tail) / (nsim + 1) < level
        :retain
    else
        :unresolved
    end
    (; candidate, lr, status, lower, upper, fit_status, failed, skipped=0)
end

function _corr_set_geometry(grid, tests)
    kept = findall(t -> t.status == :retain, tests)
    status = if any(t -> t.status ∉ (:retain,:reject), tests)
        :partial_set
    elseif isempty(kept)
        :empty_set
    elseif length(kept) == length(grid)
        :full_range
    else
        :resolved_set
    end
    isempty(kept) && return (; status, components=zeros(0,2))
    edges = vcat(first(grid), grid[1:end-1] .+ diff(grid)./2, last(grid))
    gaps = diff(kept) .> 1
    components = hcat(edges[kept[vcat(true,gaps)]], edges[kept[vcat(gaps,true)].+1])
    (; status, components)
end

"""
    calibrated_correlation_set(Y, X, K; grid, level=.95, nsim=399, seed=1, draws=nothing)

Experimental confidence set for the correlation in the structured covariance
of a complete bivariate Gaussian response. Fit by REML with a common
fixed-effect design `X` and a known observation-aligned positive semidefinite
unit or group covariance kernel `K` on the observation rows. The model covariance is `P ⊗ K + Q ⊗ I` in
column-major response order. Both trait covariance matrices are fitted.
A structured variance of zero in either trait leaves the correlation undefined.

Supply an increasing candidate grid including -1 and +1. Each candidate
uses its own fitted-null bootstrap reference and can be incomplete if refits
fail. Optional `draws` is a vector with one matrix of `length(Y) × nsim`
per candidate, with one column-major vectorized response per column.
The returned components approximate inversion on the supplied grid.
The option is intended for small dense designs. Empirical interval
coverage needs separate validation.
"""
function calibrated_correlation_set(Y, X, K; grid, level=.95, nsim=399,
                                    seed=1, draws=nothing)
    grid isa AbstractVector{<:Real} && length(grid) >= 2 ||
        throw(ArgumentError("Supply a candidate grid from -1 to +1"))
    values = collect(Float64,grid)
    all(isfinite,values) && all(>(0),diff(values)) &&
        first(values) == -1 && last(values) == 1 ||
        throw(ArgumentError("Supply a finite increasing grid including -1 and +1"))
    level isa Real && 0 < level < 1 || throw(ArgumentError("The level must be in (0,1)"))
    nsim isa Integer && !(nsim isa Bool) && nsim > 0 ||
        throw(ArgumentError("nsim must be a positive integer"))
    seed isa Integer && seed >= 0 || throw(ArgumentError("seed must be a nonnegative integer"))
    if draws !== nothing
        draws isa AbstractVector && length(draws) == length(values) &&
            all(panel -> panel isa AbstractMatrix{<:Real} &&
                         size(panel) == (length(Y),nsim), draws) ||
            throw(ArgumentError("Supply one length(Y) × nsim response panel per candidate"))
    end
    d = corr_design(Y,X,K)
    observed = corr_ordered(d,values)
    if observed.status != :ok
        tests = [_corr_candidate(x,NaN,(),observed.status,nsim,level) for x in values]
        return (; status=observed.status, components=zeros(0,2), estimate=NaN,
                  tests, experimental=true, fit_status=observed.status)
    end

    # Any fitted mean in span(X) vanishes after applying the REML contrasts.
    # OLS therefore gives the same bootstrap reference as the null-fit GLS mean.
    mu = d.X * (qr(d.X) \ Matrix{Float64}(Y))
    rng = Random.Xoshiro(seed)
    tests = map(eachindex(values)) do i
        candidate = values[i]
        fit = observed.fixed[i]
        if fit.status != :ok
            return _corr_candidate(candidate,NaN,(),fit.status,nsim,level)
        end
        statistics = fill(NaN,nsim)
        for j in 1:nsim
            response = if draws === nothing
                _corr_null_draw(d,fit.w,mu,rng)
            else
                reshape(view(draws[i],:,j),size(Y))
            end
            all(isfinite,response) || continue
            sim = corr_ordered(corr_design(response,X,K),(candidate,))
            if sim.status == :ok && only(sim.fixed).status == :ok
                statistics[j] = only(sim.lr)
            end
        end
        _corr_candidate(candidate, observed.lr[i], statistics, :ok, nsim, level)
    end
    (; _corr_set_geometry(values,tests)..., estimate=observed.free.w[3],
      tests, experimental=true, fit_status=:ok)
end
