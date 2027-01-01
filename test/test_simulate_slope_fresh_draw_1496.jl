using DRModels, Test, Random, Statistics

# #1496. `simulate(fit; data = data)` draws FRESH random slopes for an ordinary correlated `(1 + x | g)`
# and an independent `(1 | g) + (0 + x | g)` on the mean, as drmTMB's default `re.form = NA` does. The
# draw uses the fitted covariance `vc(fit)`. Gaussian is checked against the exact marginal variance
# Var(y_i) = sigma^2 + S00 + 2 x_i S01 + x_i^2 S11.
function _slope1496_data(seed)
    r = Random.Xoshiro(seed); G = 40; n = G * 10
    g = repeat(1:G, inner = 10); x = randn(r, n)
    b0 = 0.8 .* randn(r, G); b1 = 0.3 .* b0 .+ 0.4 .* randn(r, G)
    eta = 0.3 .+ 0.4 .* x .+ b0[g] .+ b1[g] .* x
    return (; x, g = string.("g", g), eta, y = eta .+ 0.5 .* randn(r, n))
end

@testset "simulate draws fresh slope effects (#1496)" begin
    d = _slope1496_data(11)
    for (label, f) in (("correlated", @formula(y ~ x + (1 + x | g))),
                       ("independent", @formula(y ~ x + (1 | g) + (0 + x | g))))
        fit = drm(bf(f), Gaussian(); data = d)
        Y = simulate(fit; nsim = 3000, rng = Random.Xoshiro(5), data = d)
        @test size(Y) == (length(d.y), 3000)
        v = vc(fit)
        S = label == "correlated" ? Matrix(v[:g]) :
            [only(v[:g]) 0.0; 0.0 only(v[Symbol("g:x")])]
        s2 = DRModels._scale_vector(fit, :sigma) .^ 2
        theory = s2 .+ S[1, 1] .+ 2 .* d.x .* S[1, 2] .+ d.x .^ 2 .* S[2, 2]
        emp = vec(var(Y; dims = 2))
        @test mean(emp ./ theory) ≈ 1.0 atol = 0.05
        # the draw is not the b = 0 draw: its variance exceeds the zero-effect draw's
        Z = simulate(fit; nsim = 300, rng = Random.Xoshiro(5), data = d, re = :zero)
        @test mean(var(Y; dims = 2)) > 1.2 * mean(var(Z; dims = 2))
    end
end

@testset "non-Gaussian slope draws carry between-group signal (#1496)" begin
    d = _slope1496_data(12)
    yp = Float64.(rand.(Random.Xoshiro(3), DRModels.Distributions.Poisson.(exp.(d.eta))))
    dp = merge(d, (; y = yp))
    fit = drm(bf(@formula(y ~ x + (1 + x | g))), Poisson(); data = dp)
    Y = simulate(fit; nsim = 400, rng = Random.Xoshiro(9), data = dp)
    Z = simulate(fit; nsim = 400, rng = Random.Xoshiro(9), data = dp, re = :zero)
    @test all(isfinite, Y) && all(>=(0), Y)
    @test mean(var(Y; dims = 2)) > 1.3 * mean(var(Z; dims = 2))
end

@testset "nullable slope column without missing values still draws (#1496)" begin
    d = _slope1496_data(11)
    dn = merge(d, (; x = Vector{Union{Missing,Float64}}(d.x)))
    fit = drm(bf(@formula(y ~ x + (1 + x | g))), Gaussian(); data = d)
    Y = simulate(fit; nsim = 300, rng = Random.Xoshiro(5), data = dn)
    Z = simulate(fit; nsim = 300, rng = Random.Xoshiro(5), data = dn, re = :zero)
    @test size(Y) == (length(d.y), 300)
    @test mean(var(Y; dims = 2)) > 1.2 * mean(var(Z; dims = 2))
end

@testset "rows of one group share one intercept and one slope (#1496)" begin
    # Residual SD far below the random-effect SDs, so within a group a draw is a straight line in x.
    r = Random.Xoshiro(21); G = 30; m = 8; n = G * m
    g = repeat(1:G, inner = m); x = randn(r, n)
    b0 = 0.8 .* randn(r, G); b1 = 0.3 .* b0 .+ 0.4 .* randn(r, G)
    d = (; x, g, y = 0.3 .+ 0.4 .* x .+ b0[g] .+ b1[g] .* x .+ 0.01 .* randn(r, n))
    for f in (@formula(y ~ x + (1 + x | g)), @formula(y ~ x + (1 | g) + (0 + x | g)))
        fit = drm(bf(f), Gaussian(); data = d)
        s = only(unique(DRModels._scale_vector(fit, :sigma)))
        @test s < 0.02
        Y = simulate(fit; nsim = 400, rng = Random.Xoshiro(22), data = d)
        dev = Y .- predict(fit, d)
        B = zeros(2, G, 400); rss = 0.0
        for k in 1:G
            rows = findall(==(k), g)
            Z = [ones(m) x[rows]]
            B[:, k, :] = Z \ dev[rows, :]
            rss += sum(abs2, dev[rows, :] .- Z * B[:, k, :])
        end
        # what one line per group leaves is the residual SD, not random-effect variation
        @test sqrt(rss / ((m - 2) * G * 400)) ≈ s rtol = 0.02
        # and the lines have the fitted covariance
        E = reshape(B, 2, :)
        V = vc(fit)
        S = length(V) == 1 ? V[:g] : [only(V[:g]) 0.0; 0.0 only(V[Symbol("g:x")])]
        @test E * E' ./ size(E, 2) ≈ S rtol = 0.05
    end
end

@testset "Poisson slope draws have the log-link marginal mean (#1496)" begin
    # E(y_i) = exp(eta_i + v_i / 2) with v_i = S00 + 2 x_i S01 + x_i^2 S11.
    r = Random.Xoshiro(31); G = 40; n = G * 10
    g = repeat(1:G, inner = 10); x = 2 .* rand(r, n) .- 1
    b0 = 0.5 .* randn(r, G); b1 = 0.5 .* b0 .+ 0.2 .* randn(r, G)
    eta = 0.8 .+ 0.3 .* x .+ b0[g] .+ b1[g] .* x
    d = (; x, g, y = Float64.(rand.(r, DRModels.Distributions.Poisson.(exp.(eta)))))
    fit = drm(bf(@formula(y ~ x + (1 + x | g))), Poisson(); data = d)
    S = vc(fit)[:g]
    v = S[1, 1] .+ 2 .* x .* S[1, 2] .+ x .^ 2 .* S[2, 2]
    theory = exp.(predict(fit, d; type = :link) .+ v ./ 2)
    emp = vec(mean(simulate(fit; nsim = 4000, rng = Random.Xoshiro(32), data = d); dims = 2))
    # both ends of x, because S01 moves them in opposite directions
    for rows in (x .< -0.5, x .> 0.5)
        @test mean(emp[rows]) ≈ mean(theory[rows]) rtol = 0.03
    end
end

@testset "slope draws take sigma from the rows of `data` (#1496)" begin
    d = _slope1496_data(41)
    r = Random.Xoshiro(42)
    y = d.eta .+ exp.(-0.7 .+ 0.6 .* d.x) .* randn(r, length(d.x))
    d1 = (; d.x, d.g, y)
    fit = drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ x)), Gaussian(); data = d1)
    p = sortperm(d.x)   # another row order that mixes the groups; not a random one (#1378)
    d2 = map(v -> v[p], d1)
    S = vc(fit)[:g]
    s2 = DRModels._scale_vector(fit, :sigma)[p] .^ 2
    theory = s2 .+ S[1, 1] .+ 2 .* d2.x .* S[1, 2] .+ d2.x .^ 2 .* S[2, 2]
    emp = vec(var(simulate(fit; nsim = 3000, rng = Random.Xoshiro(44), data = d2); dims = 2))
    @test maximum(abs, emp ./ theory .- 1) < 0.2
end

@testset "slope draws with missing responses (#1496)" begin
    d = _slope1496_data(12)
    y = Vector{Union{Missing,Float64}}(rand.(Random.Xoshiro(3), DRModels.Distributions.Poisson.(exp.(d.eta))))
    y[[3, 50, 111]] .= missing
    dm = merge(d, (; y))
    keep = .!ismissing.(y)
    dk = (; x = d.x[keep], g = d.g[keep], y = Float64.(y[keep]))
    f = bf(@formula(y ~ x + (1 + x | g)))
    fm = drm(f, Poisson(); data = dm)
    fk = drm(f, Poisson(); data = dk)
    ym = simulate(fm; rng = Random.Xoshiro(4), data = dm)
    # the same draw as from a fit on the rows with a response
    @test filter(isfinite, ym) == simulate(fk; rng = Random.Xoshiro(4), data = dk)
end

@testset "a random effect the draw would leave out is refused, not dropped (#1496)" begin
    d = _slope1496_data(12)
    fit = drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1)), Gaussian(); data = d)
    # swap in a sigma random slope; only the formula is read before the refusal
    f2 = bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1 + (0 + x | g)))
    fit2 = DRModels.DrmFit((k === :formula ? f2 : getfield(fit, k) for k in fieldnames(typeof(fit)))...)
    re = DRModels._split_ranef(Dict(f2.forms)[:mu])[2]
    @test DRModels._ordinary_slope_marginal_simulator(fit, d, re) isa Function
    @test DRModels._ordinary_slope_marginal_simulator(fit2, d, re) === nothing
end
