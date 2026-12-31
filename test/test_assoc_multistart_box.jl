# W7D-W01-F2: the association multistart must be able to reach the whole [-8, 8] box.
# Each golden-section search was confined to start ± 4, so with starts -1, 0, 1 an
# optimum in (5, 8) or (-8, -5) was unreachable (R's nlminb searches the full box).
# Frozen Gaussian-Bernoulli rows: p = 0.5, z = ±0.005, 90% of labels follow sign(z);
# the optimum solves Φ(η·0.005/sqrt(1-η²)) = 0.9, alpha ≈ 6.31.
using DRModels, Test

@testset "associate_pairs multistart reaches the box (W7D-W01-F2)" begin
    n = 2000
    z = repeat([0.005, -0.005], n ÷ 2)
    for sgn in (1, -1)
        b = [(i % 10 == 0) ? Int(sgn * z[i] < 0) : Int(sgn * z[i] > 0) for i in 1:n]
        c = (gaussian_y = z, gaussian_mu = zeros(n), gaussian_sigma = ones(n),
             binary_y = b, binary_p = fill(0.5, n))
        ll(a) = DRModels._assoc_loglik_gaussian_bernoulli(a, c)
        obj(a) = (v = ll(a); isfinite(v) ? -v : prevfloat(Inf))
        grid = range(-8, 8, length = 3201)
        astar = grid[argmax(ll.(grid))]
        @test abs(astar) > 6
        for s in (-1.0, 0.0, 1.0)
            a = DRModels._assoc_optimise_scalar(obj, s)
            @test abs(a - astar) < 0.01
            @test ll(a) >= maximum(ll.(grid)) - 1e-6
        end
    end
    # An interior optimum inside the start bracket is unchanged.
    q(a) = (a - 0.7)^2
    @test abs(DRModels._assoc_optimise_scalar(q, 0.0) - 0.7) < 1e-8
    @test abs(DRModels._assoc_optimise_scalar(q, -1.0) - 0.7) < 1e-8
    # Optima beyond the box still stop at the box edge.
    @test DRModels._assoc_optimise_scalar(a -> -a, 0.0) > 8 - 1e-6
    @test DRModels._assoc_optimise_scalar(a -> a, 1.0) < -8 + 1e-6
end

@testset "associate_pairs multistart: flat likelihood keeps the start-bracket result" begin
    flat(a) = 1.0
    @test abs(DRModels._assoc_optimise_scalar(flat, -1.0)) < 8 - 1e-3
    @test abs(DRModels._assoc_optimise_scalar(flat, 1.0)) < 8 - 1e-3
end
