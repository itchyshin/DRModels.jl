module TestLocscaleFitProfileUnitfree1430

using Test, DRModels, Random, LinearAlgebra
using SparseArrays
import Distributions

const D = DRModels

function score_at(v)
    return (g, x) -> (g .= v; g)
end

function candidate(x, gr, value; converged=true, kwargs...)
    # An affine objective whose value and score agree exactly at the trial point.
    f = u -> value + dot(gr, u .- x)
    return D._ls_profile_candidate_status(f, score_at(gr), x, converged; kwargs...)
end

@testset "Location-scale relative fit certification (#1430)" begin
    x = [0.5, -0.2]
    small = score_at([1e-5, -2e-5])
    large = score_at([0.1, 0.0])
    for method in (:newton_trust_region, :lbfgs, :nelder_mead, :certified_refinement)
        @test D._ls_converged_flag(method, true, small, x, 1e-8, 100.0, false)
        @test !D._ls_converged_flag(method, true, large, x, 1.0, 100.0, false)
        @test !D._ls_converged_flag(method, false, small, x, 1e-8, 100.0, false)
        @test !D._ls_converged_flag(method, true, small, x, 1e-8, 100.0, true)
        @test !D._ls_converged_flag(method, true, small, x, 1e-8, Inf, false)
        @test !D._ls_converged_flag(method, true, small, x, 1e-8, NaN, false)
        @test !D._ls_converged_flag(method, true, small, x, 1e-8, 1e18, false)
        @test !D._ls_converged_flag(method, true, score_at([NaN, 0.0]), x, 1e-8, 100.0)
        @test !D._ls_converged_flag(method, true, small, [Inf, 0.0], 1e-8, 100.0)
        # Tiny absolute score, but a large coordinate makes it nonstationary.
        @test !D._ls_converged_flag(method, true, score_at([5e-8]), [1e6], 1e-6, 1.0)
    end

    # The old five-argument entry point has no objective scale.
    never_called = (g, x) -> error("legacy gradient route must not call g!")
    @test D._ls_converged_flag(:lbfgs, true, never_called, x, 1e-6)
    @test !D._ls_converged_flag(:lbfgs, false, never_called, x, 1e-6)
    @test D._ls_converged_flag(:nelder_mead, true, score_at(zeros(2)), x, 1e-6)
    @test !D._ls_converged_flag(:nelder_mead, true, small, x, 1e-6)
    @test !D._ls_converged_flag(:nelder_mead, false, never_called, x, 1e-6)
    @test !D._ls_gradient_certified(never_called, x, 1e-6, 100.0)
    interrupted = (g, x) -> throw(InterruptException())
    @test_throws InterruptException D._ls_gradient_certified(interrupted, x, 1e-6, 100.0)
end

@testset "Profile relative scores and predictor units" begin
    # An equivalent reparameterization with both coefficients above the unit
    # floor preserves |g_i| * |theta_i|, despite changing the absolute score.
    a = candidate([2000.0, 0.3], [5e-8, 0.0], 100.0)
    b = candidate([2.0, 0.3], [5e-5, 0.0], 100.0)
    @test a.accepted && b.accepted
    @test a.reason === b.reason === :accepted
    @test a.gradient_maxabs == 5e-8
    @test b.gradient_maxabs == 5e-5
    @test b.gradient_maxabs > 1e-7
    @test b.method === :lbfgs && b.converged && !b.fallback
    @test b.minimizer == [2.0, 0.3]
    @test b.value == 100.0
    @test b isa D._LSProfileNuisanceResult

    for scale in (1.0, 1000.0)
        x = [2000.0 / scale, 0.3]
        gr = [1e-4 * scale, 0.0]
        r = candidate(x, gr, 100.0)
        @test !r.accepted && r.reason === :not_stationary
        @test r.converged && r.gradient_maxabs == maximum(abs, gr)
    end
    tiny = candidate([1e6], [5e-8], 1.0)
    @test !tiny.accepted && tiny.reason === :not_stationary
    @test candidate([0.0], [1e-4], 1.0).accepted
    @test !candidate([0.0], [nextfloat(1e-4)], 1.0).accepted
    @test candidate([0.0], [1e-3], -100.0).accepted
    @test !candidate([0.0], [1e-3], 0.0).accepted
    @test candidate(Float64[], Float64[], 1.0).accepted
end

@testset "Boundary exemptions preserve retained-score diagnostics" begin
    x = [0.2, -9.0]
    gr = [2e-5, 1.0]
    strict = candidate(x, gr, 100.0)
    @test !strict.accepted && strict.reason === :not_stationary
    ex = candidate(x, gr, 100.0; logchol_diag=[2], fallback=true)
    @test ex.accepted && ex.reason === :accepted_boundary_exempt
    @test ex.gradient_maxabs == 2e-5 && ex.fallback
    bad = candidate(x, [0.1, 1.0], 100.0; logchol_diag=[2])
    @test !bad.accepted && bad.reason === :not_stationary
    @test bad.gradient_maxabs == 1.0
    weighted = candidate([1e6, -9.0], [5e-8, 1.0], 1.0; logchol_diag=[2])
    @test !weighted.accepted && weighted.reason === :not_stationary
    at_cutoff = candidate([0.2, -8.0], gr, 100.0; logchol_diag=[2])
    @test !at_cutoff.accepted
    all_exempt = candidate([-10.0], [1.0], 1.0; logchol_diag=[1])
    @test all_exempt.accepted && all_exempt.gradient_maxabs == 0.0
    @test all_exempt.reason === :accepted_boundary_exempt
    row = candidate([0.2, 0.1, -10.0], [1e-5, 0.5, 1.0], 100.0;
                    logchol_diag=[3], l21_pos=2, l22_pos=3)
    @test row.accepted && row.reason === :accepted_boundary_exempt
    @test row.gradient_maxabs == 1e-5
    fixed = candidate([0.2, 0.1], [1e-5, 0.5], 100.0;
                      l21_pos=2, l22_fixed=-10.0)
    @test fixed.accepted && fixed.reason === :accepted_boundary_exempt
    @test fixed.gradient_maxabs == 1e-5
    no_need = candidate([0.2, -9.0], zeros(2), 100.0; logchol_diag=[2])
    @test no_need.accepted && no_need.reason === :accepted

    # Existing standalone status callers can use a synthetic score unrelated
    # to the quadratic objective. Its objective scale must not mask that fact.
    f = u -> sum(abs2, u)
    gb = score_at([0.0, 5e-7])
    raw = D._ls_profile_candidate_status(f, gb, [0.0, -9.0], true)
    @test !raw.accepted && raw.reason === :not_stationary
    exempt = D._ls_profile_candidate_status(f, gb, [0.0, -9.0], true; logchol_diag=[2])
    @test exempt.accepted && exempt.reason === :accepted_boundary_exempt
    @test exempt.gradient_maxabs == 0.0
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
        @test D._scale_relative_stationary(gr, fit.θ, fit.nll)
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
