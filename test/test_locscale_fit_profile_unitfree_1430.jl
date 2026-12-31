module TestLocscaleFitProfileUnitfree1430

using Test, DRModels, Random, LinearAlgebra
using SparseArrays
import Distributions

const D = DRModels

function score_at(v)
    return (g, x) -> (g .= v; g)
end

# Quadratic objective with minimum `m` and curvatures `a`, judged at `x`.
function candidate(x, m, a; kwargs...)
    f = u -> 100.0 + sum(a .* abs2.(u .- m)) / 2
    g!(g, u) = (g .= a .* (u .- m); g)
    return D._ls_profile_candidate_status(f, g!, x, true; kwargs...)
end

@testset "Location-scale fit flag uses the Newton step in SE units (#1430)" begin
    x = [0.5, -0.2]
    for (a, step, ok) in ((1e6, 5e-4, true), (1e6, 2e-3, false),
                          (1e-6, 5e-4, true), (1e-6, 2e-3, false))
        g!(g, u) = (g .= [step * sqrt(a), 0.0]; g)
        h!(H, u) = (H .= [a 0.0; 0.0 1.0]; H)
        @test D._ls_converged_flag(g!, h!, x, 100.0, false) == ok
    end
    zero_score = score_at(zeros(2))
    unit!(H, u) = (H .= [1.0 0.0; 0.0 1.0]; H)
    @test !D._ls_converged_flag(zero_score, unit!, x, 100.0, true)
    @test !D._ls_converged_flag(zero_score, unit!, [Inf, 0.0], 100.0, false)
    # An unusable information matrix is replaced by differences of the score.
    linear = (g, u) -> (g .= u .- x; g)
    nan_info = (H, u) -> (H .= NaN; H)
    @test D._ls_converged_flag(linear, nan_info, x, 100.0, false)
    @test !D._ls_converged_flag((g, u) -> (g .= u .- x .+ 1.0; g), nan_info, x, 100.0, false)
    interrupted = (g, u) -> throw(InterruptException())
    @test_throws InterruptException D._ls_converged_flag(interrupted, unit!, x, 100.0, false)
end

@testset "Profile inner solves use the Newton step in SE units" begin
    for a in (1e-6, 1.0, 1e6), (step, ok) in ((5e-4, true), (2e-3, false))
        r = candidate([1.0 + step / sqrt(a)], [1.0], [a])
        @test r.accepted == (ok || abs(a * (step / sqrt(a))) <= 1e-7)
    end
    # A saddle has no standard errors, so only the absolute test can pass it.
    @test !candidate([1.0 + 1e-4, 2.0], [1.0, 2.0], [1.0, -1.0]).accepted
    @test candidate([1.0, 2.0], [1.0, 2.0], [1.0, -1.0]).accepted
end

@testset "Boundary exemptions keep the retained coordinates' test" begin
    x = [0.2, -9.0]
    m = [0.2 - 5e-4, -19.0]
    a = [1.0, 1.0]
    @test !candidate(x, m, a).accepted
    ex = candidate(x, m, a; logchol_diag = [2], fallback = true)
    @test ex.accepted && ex.reason === :accepted_boundary_exempt && ex.fallback
    @test ex.gradient_maxabs ≈ 5e-4
    bad = candidate(x, [0.1, -19.0], a; logchol_diag = [2])
    @test !bad.accepted && bad.reason === :not_stationary
end

@testset "Profile failure and interrupt disclosure" begin
    x = [0.0, -9.0]
    zero_score = score_at(zeros(2))
    for value in (NaN, Inf, -Inf, 1e18)
        r = D._ls_profile_candidate_status(u -> value, zero_score, x, true)
        @test !r.accepted && r.reason === :nonfinite_objective
    end
    for value in (NaN, Inf, -Inf)
        r = D._ls_profile_candidate_status(u -> 100.0, score_at([0.0, value]), x,
                                           true; logchol_diag=[2])
        @test !r.accepted && r.reason === :nonfinite_gradient
        badx = D._ls_profile_candidate_status(u -> 100.0, zero_score, [0.0, value], true)
        @test !badx.accepted && badx.reason === :nonfinite_minimizer
    end
    unfinished = D._ls_profile_candidate_status(u -> error("must not evaluate"),
                                                zero_score, x, false)
    @test !unfinished.accepted && !unfinished.converged
    @test unfinished.reason === :not_converged
    failed = D._ls_profile_candidate_status(u -> error("objective"), zero_score, x, true)
    @test !failed.accepted && failed.reason === :exception
    badscore = (g, x) -> error("score")
    failed = D._ls_profile_candidate_status(u -> 1.0, badscore, x, true)
    @test !failed.accepted && failed.reason === :exception
    @test_throws InterruptException D._ls_profile_candidate_status(
        u -> throw(InterruptException()), zero_score, x, true)
    @test_throws InterruptException D._ls_profile_candidate_status(
        u -> 1.0, (g, x) -> throw(InterruptException()), x, true)
end

@testset "NB2 fit and nuisance acceptance under predictor rescaling" begin
    rng = Random.Xoshiro(1430)
    G, m = 12, 24
    n = G * m
    groups = repeat(1:G; inner=m)
    x = randn(rng, n)
    # Crossed, balanced mean and dispersion effects keep both variance
    # components away from zero on this small deterministic fixture.
    a = repeat([-0.65, 0.65]; outer=6)
    b = repeat([-0.45, -0.45, 0.45, 0.45]; outer=3)
    y = map(1:n) do i
        mu = exp(1.2 + 0.35 * x[i] + a[groups[i]])
        shape = exp(0.4 - 2 * b[groups[i]])
        Float64(rand(rng, Distributions.NegativeBinomial(shape, shape / (shape + mu))))
    end
    Q = sparse(1.0 * I, G, G)
    Xψ = ones(n, 1)
    kind = Val(:nb2)
    function run_fit(scale, start)
        Xμ = hcat(ones(n), scale .* x)
        fit = D._fit_locscale(kind, y, Xμ, Xψ, groups, G, Q;
                              βμ0=[start[1], start[2] / scale], βψ0=start[3:3],
                              λ0=start[4:6], iterations=150, g_tol=1e-6)
        @test fit.converged
        @test isfinite(fit.nll) && fit.nll < 1e17
        gr = D._ls_marginal_grad(kind, y, Xμ, Xψ, groups, G, Q, fit.θ)
        H = D._ls_obs_information(kind, y, Xμ, Xψ, groups, G, Q, fit.θ,
                                  D._ls_canonical_Zeta(length(y)),
                                  D._ls_canonical_Zpsi(length(y)))
        @test D._unitfree_converged(H, gr)
        # Fix the intercept so the rescaled slope remains a nuisance coordinate.
        r = D._ls_profile_nll_result(kind, y, Xμ, Xψ, groups, G, Q,
                                     fit.θ, 1, fit.θ[1]; iterations=100)
        @test r.accepted && r.converged
        @test isfinite(r.value) && isfinite(r.gradient_maxabs)
        @test r.value ≈ fit.nll atol=1e-4 rtol=0
        return fit, r
    end
    start = [1.2, 0.35, -0.2, log(0.65), 0.0, log(0.45)]
    original, p1 = run_fit(1.0, start)
    scaled, p2 = run_fit(10.0, original.θ)
    @test original.converged == scaled.converged
    @test p1.accepted == p2.accepted
    @test scaled.nll ≈ original.nll atol=1e-4 rtol=0
    @test 10 * scaled.beta_mu[2] ≈ original.beta_mu[2] atol=1e-4 rtol=0
    @test p1.value ≈ p2.value atol=1e-4 rtol=0
end

end # module TestLocscaleFitProfileUnitfree1430
