# #2046: one structured marker beside `(1 | h)` was refused when a response was
# missing. Reference values are drmTMB 99bb72f65, REML = TRUE, default
# observed-response rule, on the crossed table below.
using DRModels
using Test, LinearAlgebra

function _mmr2046_data()
    phy_effect = [-1.8346643600852663, -0.31398088106335004, -0.84687632140059055,
                  -0.94107324955127258, -0.52815383379211189, 0.42371807888044938,
                  1.6061616395128244, -0.062689573456985392]
    i = 1:224
    g = repeat(1:8; inner = 28)
    h = repeat(repeat(1:7; inner = 4), 8)
    x = sin.(i .* 0.73)
    y = 1.2 .+ 0.47 .* x .+ 0.76 .* phy_effect[g] .+ 0.54 .* cos.(h) .+
        0.32 .* cos.(i .* 0.31) .+ 0.18 .* sin.(i .* 1.13)
    return (; y, x, g = string.(g), h = string.(h))
end

@testset "structured + (1 | h) with missing responses (#2046)" begin
    data = _mmr2046_data()
    tree = "(((1:0.4,2:0.4):0.3,(3:0.4,4:0.4):0.3):0.2,((5:0.4,6:0.4):0.3,(7:0.4,8:0.4):0.3):0.2);"
    K = DRModels._phylo_correlation(DRModels.augmented_phy(tree))
    ids = string.(1:8)
    masked(rows) = merge(data, (; y = [j in rows ? missing : data.y[j] for j in eachindex(data.y)]))
    complete(d) = (keep = .!ismissing.(d.y); map(v -> collect(skipmissing(v[keep])), d))
    sig = @formula(sigma ~ 1)
    phylo = bf(@formula(y ~ x + (1 | h) + phylo(1 | g)), sig)
    relmat = bf(@formula(y ~ x + (1 | h) + relmat(1 | g)), sig)
    animal = bf(@formula(y ~ x + (1 | h) + animal(1 | g)), sig)
    two_rows = masked([4, 132])                       # two scattered rows
    no_h7 = masked(findall(==("7"), data.h))          # an ordinary level lost
    no_g1 = masked(findall(==("1"), data.g))          # a relatedness level lost
    # case: formula, data, keywords, nobs, logLik, mu intercept, mu slope, log sigma
    cases = (
        (phylo, two_rows, (; tree), 222, -53.449257693364927, 1.0049896178981994, 0.47598281518496666, -1.3436187911432202),
        (phylo, no_h7, (; tree), 192, -51.092737839855133, 0.94624080936084021, 0.47614775918724067, -1.3295062778622531),
        (phylo, no_g1, (; tree), 196, -47.198325379853912, 1.1398669291359438, 0.47049114466825709, -1.3441332522800169),
        (relmat, no_g1, (; K), 196, -47.198325379853841, 1.1398669291359436, 0.47049114466825714, -1.3441332522800171),
        (animal, no_g1, (; A = K, ids), 196, -47.198325379853841, 1.1398669291359436, 0.47049114466825714, -1.3441332522800171),
    )
    for (form, rows, kw, n, ll, b0, b1, logσ) in cases
        fit = drm(form, Gaussian(); data = rows, method = :REML, kw...)
        @test is_converged(fit)
        @test nobs(fit) == n
        @test dof(fit) == 5
        @test loglik(fit) ≈ ll atol = 1e-7
        @test coef(fit, :mu) ≈ [b0, b1] atol = 1e-5
        @test only(coef(fit, :sigma)) ≈ logσ atol = 1e-5
    end
    # A level with no observed row leaves the model (the single-marker rule).
    lost = drm(relmat, Gaussian(); data = no_g1, K, method = :REML)
    @test length(ranef(lost)[:g]) == 7
    # ML too: the same fit as dropping the rows by hand.
    ml = drm(phylo, Gaussian(); data = two_rows, tree)
    byhand = drm(phylo, Gaussian(); data = complete(two_rows), tree)
    @test loglik(ml) ≈ loglik(byhand) atol = 1e-10
    @test coef(ml) ≈ coef(byhand) atol = 1e-8
    # Shuffled rows change the order levels first appear once rows drop; `K`
    # and a labelled `A` must still pair with the right groups.
    perm = sortperm([mod(j * 37, 224) for j in 1:224])
    mixed = map(v -> v[perm], data)
    first_g = findall(==(mixed.g[1]), mixed.g)[1:3]
    shuffled = merge(mixed, (; y = [j in first_g ? missing : mixed.y[j] for j in 1:224]))
    order = [6, 3, 8, 2, 5, 7, 1, 4]
    want = drm(phylo, Gaussian(); data = complete(shuffled), tree, method = :REML)
    seen = unique(mixed.g)
    positions = [parse(Int, l) for l in seen]
    got_K = drm(relmat, Gaussian(); data = shuffled, K = K[positions, positions], method = :REML)
    got_A = drm(animal, Gaussian(); data = shuffled, A = K[order, order], ids = ids[order], method = :REML)
    @test loglik(got_K) ≈ loglik(want) atol = 1e-7
    @test loglik(got_A) ≈ loglik(want) atol = 1e-7
    # `response = "include"` is not available on this route.
    @test_throws ArgumentError drm(phylo, Gaussian(); data = two_rows, tree, method = :REML,
                                   missing = miss_control(response = "include"))
end
