# test_q4_warm_restart.jl: the bivariate phylo q4 ML fit restarts ONCE from its first
# stop when that stop is not converged, with tighter controls, and records that it did.
#
# Context: on a flat q4 likelihood the default controls (q4_f_reltol = 1e-7,
# q4_g_tol = 1e-3) can stop short with converged = false; tight controls reach the
# optimum. The restart is automatic, bounded (one restart, same iteration budget),
# never worsens the log-likelihood, and is recorded in `fit.ranef.q4_restart`.
#
#   julia --project=. -e 'using DRModels, Test; include("test/test_q4_warm_restart.jl")'

module TestQ4WarmRestart

using DRModels
using Test, LinearAlgebra, Random

function _data(; p::Int = 12, nrep::Int = 3, seed::Int = 1203)
    rng = MersenneTwister(seed)
    phy = random_balanced_tree(p; branch_length = 0.2)
    Σ = Matrix(Symmetric([0.25 0.10 0.05 0.00; 0.10 0.25 0.00 0.04;
                          0.05 0.00 0.09 0.02; 0.00 0.04 0.02 0.09]))
    keep = setdiff(1:phy.n_total, [phy.root_index])
    Q_cond = phy.Q_topology[keep, keep]
    F = cholesky(Symmetric(prior_precision(Q_cond, inv(Σ))))
    u_aug = F.UP \ randn(rng, size(Q_cond, 1) * 4)
    pos = Dict(node => i for (i, node) in enumerate(keep))
    sp = repeat(1:p, inner = nrep)
    n = length(sp)
    x = randn(rng, n)
    y1 = zeros(n); y2 = zeros(n)
    for i in 1:n
        lp = pos[phy.leaf_indices[sp[i]]]
        u = u_aug[(4lp - 3):(4lp)]
        y1[i] = 1.0 + 0.5x[i] + u[1] + exp(-0.4 + u[3]) * randn(rng)
        y2[i] = -0.3 + 0.4x[i] + u[2] + exp(-0.5 + u[4]) * randn(rng)
    end
    return (; data = (; y1, y2, x, species = [phy.leaf_names[k] for k in sp]), phy)
end

const FORM = bf(mu1 = @formula(y1 ~ x + phylo(1 | species)),
                mu2 = @formula(y2 ~ x + phylo(1 | species)),
                sigma1 = @formula(sigma1 ~ 1 + phylo(1 | species)),
                sigma2 = @formula(sigma2 ~ 1 + phylo(1 | species)),
                rho12 = @formula(rho12 ~ 1))

@testset "q4 phylo ML: one bounded warm restart when the first stop is not converged" begin
    (; data, phy) = _data()
    # A deliberately short budget forces an unconverged first stop.
    fit = drm(FORM, Gaussian(); data = data, tree = phy, q4_vcov = false, q4_iterations = 6)
    rr = fit.ranef.q4_restart
    @test rr.attempted
    @test rr.first_converged == false
    @test rr.trigger === :optimiser
    @test 0 <= rr.restart_iterations <= 6            # the restart ran (-1 = it did not); same budget, one restart only
    @test rr.kept in (:first, :restart)
    # Never worse than the first stop.
    @test loglik(fit) >= rr.first_loglik - 1e-9
    if rr.kept === :restart
        @test loglik(fit) ≈ rr.restart_loglik
        @test rr.restart_loglik >= rr.first_loglik
    end
    # Deterministic: a second identical fit gives the identical result.
    fit2 = drm(FORM, Gaussian(); data = data, tree = phy, q4_vcov = false, q4_iterations = 6)
    @test loglik(fit2) == loglik(fit)

    # Explicit (non-default) controls are never overridden: no restart is attempted.
    fit_tight = drm(FORM, Gaussian(); data = data, tree = phy, q4_vcov = false,
                    q4_iterations = 6, q4_f_reltol = 1e-12, q4_g_tol = 1e-6)
    rt = fit_tight.ranef.q4_restart
    @test !rt.attempted
    @test rt.kept === :first
    @test isnan(rt.restart_loglik)
    @test rt.restart_iterations == -1

    # An explicitly loose tolerance (stop early on purpose) is kept as asked.
    fit_loose = drm(FORM, Gaussian(); data = data, tree = phy, q4_vcov = false, q4_f_reltol = 1e-1)
    @test !fit_loose.ranef.q4_restart.attempted
end

@testset "q4 phylo ML: a flat-ridge stop that Optim calls converged is restarted on the gradient" begin
    # The relative-objective rule can stop with `converged = true` and a relative gradient
    # above the public bar (1e-4). That is the case the restart exists for.
    (; data, phy) = _data(; p = 12, nrep = 3, seed = 1203)
    fit = drm(FORM, Gaussian(); data = data, tree = phy, q4_vcov = false)
    rr = fit.ranef.q4_restart
    @test rr.first_converged                       # Optim stopped on the f_reltol rule ...
    @test rr.first_rel_grad > 1e-4                 # ... with the gradient still above the public bar
    @test rr.attempted
    @test rr.trigger === :relative_gradient
    @test loglik(fit) >= rr.first_loglik - 1e-9
    @test 0 <= rr.restart_iterations <= 300        # the restart ran (-1 = it did not)
end

@testset "q4 phylo ML: a gradient-converged first stop is not restarted" begin
    (; data, phy) = _data()
    fit = drm(FORM, Gaussian(); data = data, tree = phy, q4_vcov = false,
              q4_f_reltol = 1e-12, q4_g_tol = 1e-5, q4_iterations = 600)
    rr = fit.ranef.q4_restart
    @test rr.first_converged
    @test rr.first_rel_grad <= 1e-4
    @test rr.trigger === :none
    @test !rr.attempted
    @test rr.kept === :first
    @test loglik(fit) == rr.first_loglik
end

@testset "q4 phylo REML carries no ML warm-restart record" begin
    (; data, phy) = _data()
    fit = drm(FORM, Gaussian(); data = data, tree = phy, q4_vcov = false, method = :REML)
    @test fit.ranef.q4_restart === nothing
end

end # module
