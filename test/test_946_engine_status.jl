# refs #946: the four fitters that return a NamedTuple gave only the raw optimiser flag.
# `status` applies the rules `convergence_status(fit)` applies to a `drm` fit; the flag and
# the stopping rules are unchanged.
using DRModels
using Test, LinearAlgebra, Random

@testset "status rule of the direct fitters (#946)" begin
    Λ = [0.5 0.1; 0.1 0.4]
    H = [40.0 1.0; 1.0 30.0]
    θ = [0.2, -0.3]
    rule(; g = [0.0, 0.0], hess = H, kw...) = DRModels._engine_fit_status(
        _ -> g, _ -> hess, θ; optimizer_ok = true, loglik = -100.0, Λ, kw...)
    @test rule() === :converged
    @test rule(optimizer_ok = false) === :not_converged
    @test rule(loglik = -Inf) === :not_converged
    # The shared tolerance: a Newton step of 1e-3 standard errors, here g[2] * sqrt(inv(H)[2, 2]).
    cut = 1e-3 / sqrt(inv(H)[2, 2])
    @test rule(g = [0.0, 0.99cut]) === :converged
    @test rule(g = [0.0, 1.01cut]) === :not_converged
    @test rule(g = nothing) === :not_converged
    # A singular, an indefinite and an unavailable Hessian are not an identified optimum.
    @test rule(hess = [1.0 1.0; 1.0 1.0]) === :degenerate
    @test rule(hess = [1.0 0.0; 0.0 -1.0]) === :degenerate
    @test rule(hess = nothing) === :degenerate
    # Boundaries: SD below 1e-4, |correlation| above 0.98, |rho12| above 0.98.
    @test rule(Λ = [0.5 0.0; 0.0 (0.9e-4)^2]) === :boundary
    @test rule(Λ = [0.5 0.0; 0.0 (1.1e-4)^2]) === :converged
    @test rule(Λ = [1.0 0.99; 0.99 1.0]) === :boundary
    @test rule(rho12 = [0.1, -0.99]) === :boundary
    @test rule(Λ = [1.0 0.99; 0.99 1.0], g = [0.0, 1.0]) === :not_converged
end

@testset "coevolution fitters report the status of the drm() route (#946)" begin
    rng = MersenneTwister(946)
    G = 12
    group = repeat(1:G, inner = 6)
    n = length(group)
    x = randn(rng, n)
    b = 0.8 .* randn(rng, G, 2)
    e = 0.4 .* randn(rng, n, 2)
    K = Matrix(1.0I, G, G)
    form = bf(mu1 = @formula(y1 ~ x + relmat(1 | g)), mu2 = @formula(y2 ~ x + relmat(1 | g)),
              sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
              rho12 = @formula(rho12 ~ 1))
    # Independent group effects, and the same effect in both responses (correlation 1).
    for (b2, expected) in ((b[:, 2], :converged), (b[:, 1], nothing))
        y1 = 0.2 .+ 0.3 .* x .+ b[group, 1] .+ e[:, 1]
        y2 = -0.1 .+ 0.2 .* x .+ b2[group] .+ e[:, 2]
        prob, Q = make_coevo_problem_from_covariance(K, hcat(y1, y2), hcat(ones(n), x); group)
        direct = fit_coevolution_q2_residual(prob, Q)
        fit = drm(form, Gaussian(); data = (; y1, y2, x, g = group), K)
        @test loglik(fit) ≈ direct.loglik atol = 1e-5
        @test direct.status === convergence_status(fit)
        expected === nothing ? (@test direct.status !== :converged) :
            (@test direct.status === expected)

        plain = fit_coevolution(prob, Q)
        expected === nothing || @test plain.status === expected
        # Stopped at once: not converged, whatever the raw flag says.
        @test fit_coevolution(prob, Q; iterations = 1).status === :not_converged
        # The check changes nothing else, and can be skipped.
        for fitter in (fit_coevolution, fit_coevolution_q2_residual)
            full, skipped = fitter(prob, Q), fitter(prob, Q; check_status = false)
            @test skipped.status === :not_assessed
            @test full.θ == skipped.θ && full.loglik == skipped.loglik &&
                full.converged === skipped.converged
        end
    end
end

@testset "q=4 fitters report a status (#946)" begin
    rng = MersenneTwister(7)
    p, nrep = 40, 8
    phy = random_balanced_tree(p; branch_length = 0.2)
    species = repeat(1:p, inner = nrep)
    n = length(species)
    x = randn(rng, n)
    C = Matrix(cholesky(Symmetric(sigma_phy_dense(phy; σ²_phy = 1.0))).L)
    U = C * randn(rng, p, 4) * Diagonal([1.0, 0.9, 0.6, 0.6])
    z = randn(rng, n, 2)
    y1 = 0.5 .+ 0.3 .* x .+ U[species, 1] .+ exp.(-0.5 .+ U[species, 3]) .* z[:, 1]
    y2 = -0.2 .+ 0.4 .* x .+ U[species, 2] .+ exp.(-0.4 .+ U[species, 4]) .*
         (0.3 .* z[:, 1] .+ sqrt(1 - 0.09) .* z[:, 2])
    X, o = hcat(ones(n), x), ones(n, 1)
    prob, Q = make_problem(phy, y1, y2, X, X, o, o, o; species)
    β0 = (mu1 = X \ y1, mu2 = X \ y2, s1 = [-0.5], s2 = [-0.4], rho = [0.0])
    Λ0 = Matrix(Diagonal([0.5, 0.5, 0.2, 0.2]))
    tight = fit_q4_sparse_tmb(prob, Q; β0, Λ0, g_tol = 1e-6, f_reltol = 1e-13, iterations = 500)
    form = bf(mu1 = @formula(y1 ~ x + phylo(1 | s)), mu2 = @formula(y2 ~ x + phylo(1 | s)),
              sigma1 = @formula(sigma1 ~ 1 + phylo(1 | s)), sigma2 = @formula(sigma2 ~ 1 + phylo(1 | s)),
              rho12 = @formula(rho12 ~ 1))
    fit = drm(form, Gaussian(); data = (; y1, y2, x, s = species), tree = phy,
              q4_g_tol = 1e-6, q4_f_reltol = 1e-13, q4_iterations = 500, q4_vcov = true)
    @test tight.loglik ≈ loglik(fit) atol = 1e-4
    @test tight.status === convergence_status(fit)
    @test tight.status === :converged
    # The same point in the D·R·D coordinates gets the same status.
    ψ = vcat(tight.θ[1:(end - 10)], fz_init_from_Sigma(tight.Λ))
    @test fit_q4_sparse_fisherz(prob, Q; ψ0 = ψ).status === tight.status

    stopped = fit_q4_sparse_tmb(prob, Q; β0, Λ0, iterations = 1)
    @test stopped.status === :not_converged
    @test fit_q4_sparse_fisherz(prob, Q; β0, Λ0, iterations = 1).status === :not_converged

    for (fitter, key) in ((fit_q4_sparse_tmb, :θ), (fit_q4_sparse_fisherz, :ψ))
        full, skipped = fitter(prob, Q; β0, Λ0), fitter(prob, Q; β0, Λ0, check_status = false)
        @test skipped.status === :not_assessed
        @test full[key] == skipped[key] && full.converged === skipped.converged
    end
    # Entries pinned at zero are left out of the check, not read as flat directions.
    pinned = fit_q4_sparse_tmb(prob, Q; β0, Λ0, lc_zero = [3, 4, 6, 7],
                               g_tol = 1e-6, f_reltol = 1e-13, iterations = 500)
    @test pinned.status === :converged
end

# The raw flag can be set while the gradient is still large; `status` does not follow it.
@testset "raw flag set, gradient large: not converged (#946)" begin
    rng = MersenneTwister(946)
    G = 10
    group = repeat(1:G, inner = 4)
    n = length(group)
    x = randn(rng, n)
    b = 0.6 .* randn(rng, G, 2)
    y1 = 0.2 .+ 0.3 .* x .+ b[group, 1] .+ 0.4 .* randn(rng, n)
    y2 = -0.1 .+ 0.2 .* x .+ b[group, 2] .+ 0.4 .* randn(rng, n)
    K = Matrix(1.0I, G, G)
    prob, Q = DRModels.make_coevo_problem_from_covariance(K, hcat(y1, y2), hcat(ones(n), x); group)

    for f in (fit_coevolution, fit_coevolution_q2_residual)
        ok = f(prob, Q)
        @test ok.converged
        @test ok.status === :converged
        early = f(prob, Q; g_tol = 10.0)          # raw flag true, gradient large
        @test early.converged
        @test early.status === :not_converged
        # No iteration: the start is reported, and it is not an optimum. The step
        # `fd_h` of the optimiser's gradient plays no part in `status`.
        walled = f(prob, Q; iterations = 0, fd_h = 400.0)
        @test isfinite(walled.loglik)
        @test walled.status === :not_converged
    end

    phy = random_balanced_tree(16; branch_length = 0.3)
    species = repeat(1:16, inner = 5)
    m = length(species)
    z = randn(rng, m)
    Xd = hcat(ones(m), z)
    one1 = reshape(ones(m), m, 1)
    u = 0.6 .* randn(rng, 16, 2)
    w1 = 0.3 .+ 0.4 .* z .+ u[species, 1] .+ 0.5 .* randn(rng, m)
    w2 = -0.2 .+ 0.3 .* z .+ u[species, 2] .+ 0.5 .* randn(rng, m)
    aug, Qa = DRModels.make_problem(phy, w1, w2, Xd, Xd, one1, one1, one1; species)
    β0 = (mu1 = [0.3, 0.4], mu2 = [-0.2, 0.3], s1 = [log(0.5)], s2 = [log(0.5)], rho = [0.0])
    for f in (DRModels.fit_q4_sparse_tmb, fit_q4_sparse_fisherz)
        early = f(aug, Qa; β0, Λ0 = Matrix(0.3 * I(4)), g_tol = 1e6)   # stops at the start
        @test early.converged
        @test early.status === :not_converged
    end
end
