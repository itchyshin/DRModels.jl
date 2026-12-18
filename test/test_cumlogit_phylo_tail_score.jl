# D08-F2: the phylo cumulative-logit kernel's top-category score used to round
# to zero in the logistic tail. For the top category (k = K) the active
# boundary is b = cuts[K-1] - eta; at b = 40, `_logistic(b)` rounds to exactly 1.0
# so `g * (1 - g)` was 0 and the score d1 was 0 instead of about -1 (the NLL
# is v = log(1 + exp(b)), whose slope in eta is -logistic(b)).
using DRModels
using ForwardDiff
using Test

const _K = DRModels._cumulative_phylo_kernel

# Reference NLL for the top category, computed in the stable log1p-exp form.
_ref_top_nll(eta, c) = (b = c - eta; b > 0 ? b + log1p(exp(-b)) : log1p(exp(b)))

@testset "phylo CumulativeLogit top-category score in the logistic tail (D08-F2)" begin
    cuts = [-1.0, 40.0]            # K = 3, nc = 2; top category has b = cuts[2] - eta
    K, nc = 3, 2
    v, d1, d2, d3 = _K(3, 0.0, cuts, K, nc)[1:4]
    @test v ≈ _ref_top_nll(0.0, 40.0) rtol = 1e-14
    @test d1 ≈ -1.0 atol = 1e-12          # was exactly 0.0 on main
    @test abs(d2) < 1e-12
    @test abs(d3) < 1e-12

    # Same check across a range of tail depths and both signs, against ForwardDiff
    # of the stable reference NLL.
    for c in (20.0, 30.0, 37.0, 40.0, 50.0, 120.0, -40.0, -120.0)
        cc = [-1.0, c]
        out = _K(3, 0.0, cc, K, nc)
        f = e -> _ref_top_nll(e, c)
        r1 = ForwardDiff.derivative(f, 0.0)
        r2 = ForwardDiff.derivative(e -> ForwardDiff.derivative(f, e), 0.0)
        @test out[2] ≈ r1 atol = 1e-12 rtol = 1e-10
        @test out[3] ≈ r2 atol = 1e-12 rtol = 1e-8
    end

    # The cut-point partial of the top category is minus the eta partial.
    out = _K(3, 0.0, cuts, K, nc)
    @test out[7] ≈ 1.0 atol = 1e-12       # nval_lo = d(NLL)/d(cuts[K-1]) = +logistic(b)

    # Ordinary (non-tail) values are unchanged: compare with the textbook
    # 1 - g forms, which are accurate there.
    for η in (-2.0, -0.3, 0.0, 0.7, 2.5), k in 1:3
        cc = [-0.5, 1.2]
        out = _K(k, η, cc, K, nc)
        D = k == 1 ? 1 / (1 + exp(-(cc[1] - η))) :
            k == 2 ? 1 / (1 + exp(-(cc[2] - η))) - 1 / (1 + exp(-(cc[1] - η))) :
                     1 - 1 / (1 + exp(-(cc[2] - η)))
        @test out[1] ≈ -log(D) rtol = 1e-13
        fk = e -> (a = 1 / (1 + exp(-(cc[1] - e))); b2 = 1 / (1 + exp(-(cc[2] - e)));
                   -log(k == 1 ? a : k == 2 ? b2 - a : 1 - b2))
        @test out[2] ≈ ForwardDiff.derivative(fk, η) rtol = 1e-10
        @test out[3] ≈ ForwardDiff.derivative(e -> ForwardDiff.derivative(fk, e), η) rtol = 1e-9
    end
end
