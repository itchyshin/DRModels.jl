using Test, DRModels, LinearAlgebra, SparseArrays

# W15D-06-F3: the Poisson intercept-slope mode formed load^2 * mu with load^2 overflowing even
# when the curvature load^2 * mu is finite.
@testset "W15D-06-F3: Poisson q2 mode Hessian with huge slope loadings" begin
    Q = sparse([1.0;;])
    b, ch, ok = DRModels._poisson_animal_intercept_slope_mode(
        [0.0, 0.0], [-600.0, -600.0], [1.0, 1.0], [-1e155, 1e155], [1, 1], Q)
    @test ok
    @test all(isfinite, b)
    @test maximum(abs, b) < 1e-3
    # the Laplace log-determinant uses this factor: it must be finite (was Inf on main)
    @test isfinite(logdet(ch))
end

@testset "W15D-06-F3: scaled products fall back at the edge of the range" begin
    mu = prevfloat(81.0 / 64.0); l = ldexp(8.0 / 9.0, 512)
    @test isfinite(l^2 * mu)
    @test DRModels._scaled_sq(l, mu) == l^2 * mu
    @test DRModels._scaled_prod(l, l, mu) == l * l * mu
    @test DRModels._scaled_sq(1e155, exp(-600.0)) > 1e49
end

@testset "W15D-06-F3: ordinary loadings give a stationary mode" begin
    G = 2; Q = sparse(Matrix(1.0I, G, G))
    y = [1.0, 2.0, 0.0, 3.0]; eta0 = [0.1, -0.2, 0.3, 0.0]
    load0 = [1.0, 0.8, 1.2, 0.9]; load1 = [0.5, -0.4, 0.3, 0.7]; gidx = [1, 1, 2, 2]
    b, ch, ok = DRModels._poisson_animal_intercept_slope_mode(y, eta0, load0, load1, gidx, Q)
    @test ok
    grad = DRModels._q2_joint_precision(Q, 0.0) * b
    for i in eachindex(y)
        mu = exp(eta0[i] + load0[i] * b[gidx[i]] + load1[i] * b[G + gidx[i]])
        grad[gidx[i]] += load0[i] * (mu - y[i]); grad[G + gidx[i]] += load1[i] * (mu - y[i])
    end
    @test maximum(abs, grad) < 1e-8
end
