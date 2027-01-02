# Issue #2205: convergence_status must not report :converged for an effectively
# singular (pseudo-inverse) covariance whose smallest eigenvalue is positive
# only by Float64 roundoff (e.g. 7e-16 with correlation -1.000 between two
# coordinates), while keeping unit-scaled and uncentred predictors converged.
using DRModels
using Test, LinearAlgebra, Logging, Random

using DRModels: _twin_vcov_positive_definite, _wald_unreliable

function _cs_fit_2205(V::AbstractMatrix; theta = zeros(size(V, 1)), loglik = -100.0)
    p = size(V, 1)
    blocks = Pair{Symbol,UnitRange{Int}}[:mu => 1:p]
    names = Pair{Symbol,Vector{String}}[:mu => ["b$i" for i in 1:p]]
    fit = DrmFit(Poisson(), blocks, names, Float64.(theta), Matrix{Float64}(V),
                 loglik, 180, true, Dict(:mu => fill(1.0, 180)),
                 Dict(:mu => Float64.(mod.(1:180, 5))), Dict{Symbol,Vector{Float64}}())
    objective = θ -> -Float64(loglik) + sum(abs2, θ .- theta) / 2
    objective_gradient = (g, θ) -> (g .= θ .- theta)
    return DRModels._withnll(fit, objective, objective_gradient)
end

@testset "#2205 effectively singular (pseudo-inverse) covariance is not positive definite" begin
    # Exact shape reported in #2205: a rank-deficient correlation block with
    # cor(nu1, nu2) = -1.000 and smallest eigenvalue ~7e-16 from roundoff.
    V_tiny = [1.0 -1.0 + 7e-16; -1.0 + 7e-16 1.0]
    @test minimum(eigvals(Symmetric(V_tiny, :L))) > 0
    @test !_twin_vcov_positive_definite(V_tiny)

    V_15 = [0.05 0.0 0.0 0.0;
            0.0 0.04 0.0 0.0;
            0.0 0.0 10.0 -10.0 + 1e-14;
            0.0 0.0 -10.0 + 1e-14 10.0]
    @test minimum(eigvals(Symmetric(V_15, :L))) > 0
    @test !_twin_vcov_positive_definite(V_15)

    fit_tiny = _cs_fit_2205(V_15)
    @test convergence_status(fit_tiny) === :degenerate
    @test !is_converged(fit_tiny)
    @test !convergence_info(fit_tiny).pd_hessian
    @test _wald_unreliable(fit_tiny) !== nothing

    # Direct pinv of a rank-deficient Hessian (what _vcov_from_hessian falls back to).
    u = [1.0, 2.0, -1.5, 0.7]
    v = [0.3, -0.5, 1.2, 2.1]
    w = [0.8, 0.2, 0.4, -0.9]
    H_sing = u * u' + v * v' + w * w'   # 4x4 of rank 3
    V_pinv = with_logger(NullLogger()) do
        DRModels._vcov_from_hessian(H_sing)
    end
    @test all(isfinite, V_pinv)
    @test !_twin_vcov_positive_definite(V_pinv)
    fit_pinv = _cs_fit_2205(V_pinv)
    @test convergence_status(fit_pinv) === :degenerate
    @test !is_converged(fit_pinv)

    # Diagonal scaling does not break genuinely well-conditioned covariances.
    S = Diagonal([1.0, 1e-6, 1e6])
    R_good = [1.0 0.3 -0.2; 0.3 1.0 0.1; -0.2 0.1 1.0]
    V_scaled = Matrix(S * R_good * S)
    @test _twin_vcov_positive_definite(V_scaled)

    # Uncentred predictor (Dates.value over one year: min_ev(R) ~ 1e-8) stays converged.
    rng = MersenneTwister(2205)
    n = 160
    t = 738156.0 .+ rand(rng, 0:364, n)
    c = t .- sum(t) / n
    y = 0.5 .+ 0.004 .* c .+ 0.7 .* randn(rng, n)
    fit_dates = with_logger(NullLogger()) do
        drm(bf(@formula(y ~ t), @formula(sigma ~ 1)), Gaussian(); data = (; y, t))
    end
    @test convergence_status(fit_dates) === :converged
    @test is_converged(fit_dates)
end
