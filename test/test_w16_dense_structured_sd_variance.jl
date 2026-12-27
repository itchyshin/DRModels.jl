# W16D-11-F1: the dense structured Gaussian SD-regression likelihood formed
# V = D + B*S*B' and factored it directly. With a large structured loading the
# residual variance is rounded away, the Cholesky reports a singular V and the
# objective returned 1e18 although V is positive definite. The oracle is the
# analytic per-group marginal: for two rows in one group with loading x and an
# identity kernel, the block is I + sd^2 x^2 * 11', with eigenvalues 1 and
# 1 + 2 sd^2 x^2.
using DRModels, Test, Random, LinearAlgebra

@testset "W16D-11-F1 dense structured SD likelihood keeps the residual variance" begin
    G = 6
    labels = ["g$i" for i in 1:G]
    K = Matrix(1.0I, G, G)
    g = repeat(labels, inner = 2)
    x = fill(2.0^27, 2G)
    y = 0.1 .* randn(MersenneTwister(1), 2G)
    f = bf(@formula(y ~ 1 + relmat(0 + x | g)), @formula(sd(g, relmat) ~ 1))
    fit = drm(f, Gaussian(); data = (y = y, x = x, g = g), K = K)
    th = copy(fit.theta); th[2] = 0.0; th[3] = 0.0   # log sigma = 0, log sd = 0
    ref = 0.0
    for k in 1:G
        rows = findall(==(labels[k]), g)
        a = 2.0^54
        s = sum(y[rows] .- th[1]); ss = sum(abs2, y[rows] .- th[1])
        ref += 0.5 * (log1p(2a) + ss - a / (1 + 2a) * s^2)
    end
    ref += 0.5 * 2G * log(2pi)
    @test isfinite(fit.nll(th))
    @test fit.nll(th) < 1e17
    @test fit.nll(th) ≈ ref rtol = 1e-10

    # ordinary inputs (small loadings) are unchanged and finite
    xs = fill(0.5, 2G)
    fits = drm(bf(@formula(y ~ 1 + relmat(0 + x | g)), @formula(sd(g, relmat) ~ 1)), Gaussian();
               data = (y = y, x = xs, g = g), K = K)
    @test isfinite(fits.nll(fits.theta))

    # residual aligned with the structured loading: the fallback must not lose the
    # quadratic form by subtracting two large terms
    Ga = 3
    la = ["h$i" for i in 1:Ga]
    ga = repeat(la, inner = 4)
    xa = fill(2.0^27, 4Ga)
    ya = fill(2.0^27, 4Ga)
    fa = drm(f, Gaussian(); data = (y = ya, x = xa, g = ga), K = Matrix(1.0I, Ga, Ga))
    ta = copy(fa.theta); ta[1] = 0.0; ta[2] = 0.0; ta[3] = 0.0
    a = 2.0^54
    refa = Ga * 0.5 * (log1p(4a) + 4a / (1 + 4a)) + 0.5 * 4Ga * log(2pi)
    @test fa.nll(ta) ≈ refa rtol = 1e-10


    # ordinary inputs: the direct Cholesky succeeds, and the objective equals the
    # dense Gaussian log density built independently
    Go = 5
    lo_ = ["o$i" for i in 1:Go]
    go = repeat(lo_, inner = 3)
    rngo = MersenneTwister(9)
    xo = 0.3 .+ 0.2 .* randn(rngo, 3Go)
    zo = randn(rngo, 3Go)
    yo = 0.5 .+ 0.4 .* zo .+ 0.3 .* randn(rngo, 3Go)
    Ko = [0.5^abs(i - j) for i in 1:Go, j in 1:Go]
    fo = drm(bf(@formula(y ~ z + relmat(0 + x | g)), @formula(sd(g, relmat) ~ 1)), Gaussian();
             data = (y = yo, x = xo, z = zo, g = go), K = Matrix(Ko))
    to = [0.4, 0.3, log(0.6), log(0.8)]
    gi = [findfirst(==(g_), lo_) for g_ in go]
    B = zeros(3Go, Go)
    for i in 1:3Go
        B[i, gi[i]] = xo[i]
    end
    V = exp(2 * to[4]) .* (B * Ko * B') + exp(2 * to[3]) .* I
    rr = yo .- to[1] .- to[2] .* zo
    ref = 0.5 * (logdet(Symmetric(V)) + dot(rr, Symmetric(V) \ rr)) + 0.5 * 3Go * log(2pi)
    @test fo.nll(to) ≈ ref rtol = 1e-10
end
