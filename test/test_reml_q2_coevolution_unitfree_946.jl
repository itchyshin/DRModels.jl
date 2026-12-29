module TestRemlQ2CoevolutionUnitfree946

using Test, DRModels, Random, LinearAlgebra

const DM = DRModels

# Balanced replication separates the among-group and residual covariances.
# Strong, orthogonal group contrasts keep both fitted variances interior.
function fixture()
    rng = Random.Xoshiro(9461430)
    G = 12
    group = repeat(1:G, inner = 4)
    n = length(group)
    X = ones(n, 1)
    a = 2π .* collect(1:G) ./ G
    U = hcat(0.85 .* cos.(a), 0.65 .* sin.(a) .+ 0.15 .* cos.(a))
    Y = U[group, :] .+ [0.3 -0.2] .+ 0.24 .* randn(rng, n, 2)
    return DM.make_coevo_problem_from_covariance(Matrix{Float64}(I, G, G), Y, X; group)
end

# Independently difference the summed objective, without the optimizer's
# zero-fill convention. A failed probe must fail the assertion, not vanish.
function check_score(f, x; h = 1e-6)
    value = f(x)
    @test isfinite(value)
    g = similar(x, Float64)
    for j in eachindex(x)
        xp = copy(x); xm = copy(x)
        xp[j] += h; xm[j] -= h
        fp = f(xp); fm = f(xm)
        @test isfinite(fp) && isfinite(fm)
        g[j] = (fp - fm) / (2h)
    end
    @test all(isfinite, g)
    @test DM._scale_relative_stationary(g, x, value)
    @test maximum(abs.(g) .* max.(1.0, abs.(x))) / max(1.0, abs(value)) <= 1e-4
end

function ml_nll(prob, Q, θ, correlated)
    first_lc = prob.k * prob.q + 1
    last_lc = first_lc + DM.lc_len(prob.q) - 1
    chΛ = DM.lc_to_chol(θ[first_lc:last_lc], prob.q)
    if correlated
        β, _, D, _, _ = DM.coevo_q2_residual_unpack(prob, θ)
        return -first(DM.coevo_marginal_cov(prob, Q, β, chΛ, D))
    end
    β, _, σ = DM.coevo_unpack(prob, θ)
    return -first(DM.coevo_marginal(prob, Q, β, chΛ, σ))
end

function reml_nll(prob, Q, β, phi)
    Λ, D, chΛ = DM._q2_reml_unpack_phi(phi)
    return -first(DM._q2_reml_ll(prob, Q, Λ, D, chΛ, β))
end

@testset "#946 / #1430: coevolution and q2 REML convergence" begin
    prob, Q = fixture()
    start = (; Λ0 = [0.32 0.04; 0.04 0.25], σ0 = [0.25, 0.25])

    @testset "ML: fresh summed scores and iteration limits" begin
        for (driver, correlated) in ((DM.fit_coevolution, false),
                                     (DM.fit_coevolution_q2_residual, true))
            fit = driver(prob, Q; start..., iterations = 150, check_status = false)
            @test fit.converged
            @test fit.status === :not_assessed
            @test isfinite(fit.loglik)
            objective = θ -> ml_nll(prob, Q, θ, correlated)
            @test objective(fit.θ) ≈ -fit.loglik atol = 1e-8
            check_score(objective, fit.θ)

            capped = driver(prob, Q; start..., iterations = 1, g_tol = 1e-12,
                            check_status = false)
            @test capped.iterations == 1
            @test !capped.converged
            @test capped.status === :not_assessed

            # An intentionally loose stopping threshold makes Optim accept
            # the initial point even though its true score is large.
            loose = driver(prob, Q; start..., g_tol = 1e6, iterations = 10)
            @test isfinite(loose.loglik)
            @test !loose.converged
            @test loose.status === :not_converged

            # The center remains finite but log-SD probes overflow/underflow.
            # A large stopping tolerance isolates the final certification step.
            broken = driver(prob, Q; start..., fd_h = 800.0, g_tol = 1e6,
                            iterations = 10, check_status = false)
            @test isfinite(broken.loglik)
            @test !broken.converged
            @test broken.status === :not_assessed
        end
    end

    @testset "REML: unnormalised likelihood and profiled score" begin
        fit = DM.fit_coevolution_q2_reml(prob, Q; start..., iterations = 150)
        @test fit.converged
        @test !fit.restarted
        @test fit.status === :converged
        phi = vcat(DM.cov_to_lc(fit.Λ), log.(fit.σ_res),
                   atanh(fit.rho12 / DM.RHO_GUARD))
        objective = x -> reml_nll(prob, Q, fit.β, x)
        @test -objective(phi) + 0.5 * length(fit.β) * log(2π) ≈ fit.reml_loglik atol = 1e-8
        check_score(objective, phi)

        capped = DM.fit_coevolution_q2_reml(prob, Q; start..., iterations = 1,
                                            g_tol = 1e-12)
        @test capped.iterations == 1
        @test !capped.converged
        @test capped.status === :not_converged

        loose = DM.fit_coevolution_q2_reml(prob, Q; start..., iterations = 10,
                                           g_tol = 1e6)
        @test isfinite(loose.reml_loglik)
        @test !loose.converged
        @test loose.status === :not_converged
    end

    @testset "REML: finite center with a rejected covariance probe" begin
        # cond(Λ) is just below 1e12, but decreasing the second log-Cholesky
        # diagonal by h crosses the admissibility wall deterministically.
        h = 1e-4
        Λ0 = [1.0 0.0; 0.0 1e-12 * exp(h)]
        phi = DM._q2_reml_pack_phi(Λ0, start.σ0, 0.0)
        β0 = prob.X \ prob.Y
        objective = x -> reml_nll(prob, Q, β0, x)
        @test isfinite(objective(phi))
        outside = copy(phi); outside[3] -= h
        @test !isfinite(objective(outside))
        g = similar(phi)
        @test DM._fd_central_zero_filled!(g, objective, phi, h)
        @test g[3] == 0.0
        fit = DM.fit_coevolution_q2_reml(prob, Q; β0, Λ0, σ0 = start.σ0,
                                         fd_h = h, g_tol = 1e6, iterations = 10)
        @test isfinite(fit.reml_loglik)
        @test !fit.restarted
        @test !fit.converged
        @test fit.status === :boundary
    end

    @testset "Zero-filled scores and mean-to-sum scaling" begin
        x = zeros(2)
        h = 1e-6
        g = similar(x)
        for bad in (Inf, -Inf, NaN)
            barrier = t -> t[1] > 0 ? bad : 1.0 + sum(abs2, t)
            @test DM._fd_central_zero_filled!(g, barrier, x, h)
            @test iszero(g)
            @test DM._scale_relative_stationary(g, x, 1.0)
            @test !DM._coevo_fd_stationary(barrier, x, h, 10, 10.0)
        end
        flat = t -> 1.0 + sum(abs2, t)
        @test DM._coevo_fd_stationary(flat, x, h, 10, 10.0)
        # A rounded-away perturbation is not a valid stationary score.
        @test !DM._coevo_fd_stationary(t -> t[1], ones(2), eps(Float64) / 4, 1, 1.0)
        @test !DM._coevo_fd_stationary(t -> 1.0, x, floatmax(Float64), 1, 1.0)
        @test !DM._coevo_fd_stationary(flat, [NaN, 0.0], h, 10, 10.0)
        @test !DM._coevo_fd_stationary(flat, x, 0.0, 10, 10.0)
        @test_throws InterruptException DM._coevo_fd_stationary(t -> throw(InterruptException()), x, h, 10, 10.0)
        @test !DM._coevo_fd_stationary(flat, x, h, 10, Inf)
        @test !DM._coevo_fd_stationary(flat, x, h, 10, NaN)
        # With a small objective the max(1, |NLL|) floor matters. The mean
        # score alone would pass; its summed counterpart must fail.
        slope = t -> 0.01 + 5e-5 * t[1]
        @test DM._scale_relative_stationary([5e-5, 0.0], x, 0.01)
        @test !DM._coevo_fd_stationary(slope, x, h, 10, 0.1)
        # Finite probes can still produce a non-finite difference.
        overflow = t -> t[1] > 0 ? floatmax(Float64) :
                        t[1] < 0 ? -floatmax(Float64) : 1.0
        @test !DM._coevo_fd_stationary(overflow, x, h, 1, 1.0)
        @test DM._reml_fd_status(true, true) === :boundary
        @test DM._reml_fd_status(false, true) === :boundary
        @test DM._reml_fd_status(false, false) === :not_converged
    end
end

end # module TestRemlQ2CoevolutionUnitfree946
