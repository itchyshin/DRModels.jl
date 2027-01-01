# #1804: CumulativeLogit fits. (1) crossed random intercepts get standard errors, cutpoints
# included; (2) the `sd(g)` and `phylo(1 | g)` fits keep the fitted random effects, so that
# `fitted(fit)` is conditional; (3) the phylogenetic SD slope is 0 past the clamp.

module Test1804OrdinalSeModes

using DRModels
using Test, StableRNGs, LinearAlgebra

_lgs(x) = 1 / (1 + exp(-x))
_ordinal(rng, η, cuts) = [1 + count(<(e + log(u / (1 - u))), cuts) for (e, u) in zip(η, rand(rng, length(η)))]
# expected category score at linear predictor η
_score(η, cuts) = [1 + sum(1 - _lgs(c - e) for c in cuts) for e in η]

@testset "crossed ordinal fit: joint covariance as in drmTMB" begin
    rng = StableRNG(1804); G = 8; H = 8; m = 8
    g = Int[]; h = Int[]
    for a in 1:G, b in 1:H, _ in 1:m
        push!(g, a); push!(h, b)
    end
    n = length(g); x = randn(rng, n); u = 0.8 .* randn(rng, G); v = 0.6 .* randn(rng, H)
    η = 0.5 .* x .+ u[g] .+ v[h]
    e = η .+ log.(1 ./ rand(rng, n) .- 1)
    y = [ei < -1 ? 1.0 : ei < 1 ? 2.0 : 3.0 for ei in e]
    f = bf(@formula(y ~ x + (1 | g) + (1 | h)))
    fit = drm(f, CumulativeLogit(); data = (; y, x, g, h))

    # drmTMB 0.9.0, `drmTMB(bf(y ~ x + (1 | g) + (1 | h)), family = cumulative_logit())` on
    # these data: order x, log SD g, log SD h, cutpoint 1, log increment.
    @test loglik(fit) ≈ -484.595110662 atol = 1e-6
    @test fit.theta ≈ [0.5332680224, -0.0587462944, -0.2858352748, -1.1654573453, 0.7800185647] atol = 1e-4
    se_r = [0.0932902113, 0.2764303286, 0.2894338618, 0.4416625162, 0.0648242460]
    @test stderror(fit) ≈ se_r rtol = 1e-4
    @test vcov(fit)[1, 4] ≈ -0.00104344640 rtol = 1e-3
    @test vcov(fit)[2, 5] ≈ 0.00236958425 rtol = 1e-3
    @test convergence_status(fit) === :converged
    @test fit.nll(fit.theta) ≈ -loglik(fit) atol = 1e-6

    # `se = false` still skips the covariance and leaves the estimates alone.
    fit0 = drm(f, CumulativeLogit(); data = (; y, x, g, h), se = false)
    @test all(isinf, stderror(fit0))
    @test fit0.theta == fit.theta && loglik(fit0) == loglik(fit)
end

@testset "ordinal sd(g) and phylo(1 | g) fits keep the fitted random effects" begin
    rng = StableRNG(18042); G = 16; m = 15; n = G * m
    sp = repeat(1:G, inner = m); x = randn(rng, n); z = repeat([0.0, 1.0], G ÷ 2)[sp]
    phy = random_balanced_tree(G; branch_length = 0.3)
    C = sigma_phy_dense(phy; σ²_phy = 1.0)
    b = cholesky(Symmetric(C)).L * randn(rng, G)
    y = Float64.(_ordinal(rng, 0.4 .* x .+ b[sp], [-1.0, 0.8]))
    data = (; y, x, z, sp)

    fits = (drm(bf(@formula(y ~ x + (1 | sp)), @formula(sd(sp) ~ z)), CumulativeLogit(); data),
            drm(bf(@formula(y ~ x + phylo(1 | sp))), CumulativeLogit(); data, tree = phy))
    for (k, fit) in enumerate(fits)
        η0 = x .* only(coef(fit, :mu)); cuts = fit.scales[:ordinal_cuts]
        @test fitted(fit; re = :zero) ≈ _score(η0, cuts) atol = 1e-12
        re = fit.scales[:cond_fit_eta_re]
        @test fitted(fit) ≈ _score(η0 .+ re, cuts) atol = 1e-12
        @test maximum(abs, re) > 0.1
        modes = re[1:m:end]
        @test re == modes[sp]
        # The modes solve the score equations of the joint density.
        dl = map(1:n) do i
            c = Int(y[i]); e = η0[i] + re[i]
            hi = c == 3 ? 1.0 : _lgs(cuts[c] - e); lo = c == 1 ? 0.0 : _lgs(cuts[c-1] - e)
            hi + lo - 1                                  # d log P(y = c) / d eta, logistic link
        end
        s = [sum(dl[sp .== j]) for j in 1:G]
        if k == 1
            sdg = exp.(hcat(ones(G), z[1:m:end]) * coef(fit, :sd))
            @test maximum(abs, s .- modes ./ sdg .^ 2) < 1e-5
        else
            sd2 = exp(2 * only(fit.theta[last(last(fit.blocks))]))
            @test maximum(abs, C * s .* sd2 .- modes) < 1e-4
        end
    end
end

@testset "phylogenetic ordinal SD slope is 0 where the objective is flat" begin
    y = [1]; X = zeros(1, 0); Q = DRModels.SparseArrays.sparse([1], [1], [1.0], 1, 1)
    fg(l; grad) = DRModels._cumulative_phylo_laplace_fg(y, 3, 2, 1, X, [1], Q, 0.0, [0.0, 0.0, l]; grad)
    for l in (4.0, -9.0, 2.5, 0.0)
        fd = (fg(l + 1e-4; grad = false)[1] - fg(l - 1e-4; grad = false)[1]) / 2e-4
        @test fg(l; grad = true)[2][3] ≈ fd atol = 1e-6
    end
    @test fg(4.0; grad = true)[2][3] == 0.0
end

end # module
