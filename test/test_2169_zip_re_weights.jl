# Prior `weights` on Poisson + `zi` + one `(1 | g)` (#2169). They were accepted and then ignored.
# References: replicated rows (integer weights), and drmTMB 0.9.0 on the same data with `weights = w`
# (values quoted in issue #2169).
using DRModels, Test

@testset "weights: Poisson zi with (1 | g) (#2169)" begin
    n = 200
    gi = [mod(i, 10) + 1 for i in 1:n]
    x = [sin(i) for i in 1:n]
    y = [mod(i, 4) == 0 ? 0 : floor(Int, exp(0.8 + 0.5x[i] + 0.6sin(3gi[i]))) + mod(i, 3) for i in 1:n]
    w = [1 + mod(i, 3) for i in 1:n]
    d = (y = y, x = x, g = ["g$k" for k in gi])
    rep(d, w) = map(v -> v[reduce(vcat, [fill(i, w[i]) for i in eachindex(w)])], d)
    f = bf(@formula(y ~ x + (1 | g)), @formula(zi ~ x))

    function same(a, b)
        @test a.converged && b.converged
        @test loglikelihood(a) ≈ loglikelihood(b) atol = 1e-6
        @test a.theta ≈ b.theta atol = 1e-5
        @test stderror(a) ≈ stderror(b) rtol = 1e-4
    end

    fw = drm(f, Poisson(); data = d, weights = w)
    same(fw, drm(f, Poisson(); data = rep(d, w)))
    @test DRModels.weights(fw) == w

    # drmTMB 0.9.0
    @test abs(loglikelihood(fw) - (-701.532985)) <= 1e-4
    se = stderror(fw)
    for (k, est) in enumerate((1.06882, 0.39888, -1.22764, 0.22209))
        @test abs(fw.theta[k] - est) <= 1e-3 * se[k]
    end
    @test abs(fw.theta[5] - (-1.28160)) <= 5e-3
    @test se[2] ≈ 0.05337 rtol = 1e-3

    # other spellings of the same route
    for ff in (bf(@formula(y ~ x + (1 | g)), @formula(zi ~ 1)),
               bf(@formula(y ~ x + offset(x) + (1 | g)), @formula(zi ~ 1)))
        same(drm(ff, Poisson(); data = d, weights = w), drm(ff, Poisson(); data = rep(d, w)))
    end
    same(drm(f, Poisson(); data = d, weights = w, marginal = :Laplace), fw)
    nose = drm(f, Poisson(); data = d, weights = w, control = DRMControl(se = false))
    @test loglikelihood(nose) ≈ loglikelihood(fw) atol = 1e-6

    # unit weights are no weights; a zero weight drops the row
    same(drm(f, Poisson(); data = d, weights = ones(n)), drm(f, Poisson(); data = d))
    w0 = [i % 7 == 0 ? 0 : 1 for i in 1:n]
    same(drm(f, Poisson(); data = d, weights = w0), drm(f, Poisson(); data = rep(d, w0)))

    # the weights follow their rows when a missing response is dropped
    ym = Vector{Union{Missing,Int}}(y); ym[1] = missing
    fm = drm(f, Poisson(); data = merge(d, (y = ym,)), weights = w)
    same(fm, drm(f, Poisson(); data = map(v -> v[2:end], d), weights = w[2:end]))

    # the other families on this route still refuse
    nbzi = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(zi ~ 1))
    @test_throws ArgumentError drm(nbzi, NegBinomial2(); data = d, weights = w)
end
