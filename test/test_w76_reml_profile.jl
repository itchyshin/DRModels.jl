module TestW76REMLProfile

using DRModels, Test, LinearAlgebra, DelimitedFiles
import ForwardDiff

# The intercept has eigenvalue 1. Three orthogonal contrasts carry all the
# response variation, so we can locate the missed peak independently of GLS.
function example(r)
    B = [1 1; 1 -1]
    H = kron(kron(B, B), B) ./ sqrt(8)
    λ = [fill(.001, 2); fill(r[1], 3); fill((7 - .002 - 3r[1]) / 2, 2)]
    energy = [r[2], r[3], 1 - r[2] - r[3]]
    K = H * Diagonal([1; λ]) * H'
    y = 1 .+ 4 .* H[:, [2, 4, 7]] * sqrt.(energy)
    function profile(h)
        d = 1 .+ exp(2h) .* λ
        s2 = 16 * sum(energy ./ d[[1, 3, 6]]) / 7
        return (log(8) + sum(log, d) + 7 * (1 + log(2π * s2))) / 2
    end
    return (; y, id = collect(1:8)), K, profile
end

function fit_example(data, K, kind; request = :fast)
    engine = DRModels._REMLEngine(request)
    fit = DRModels._with_reml_engine(engine) do
        if kind === :relmat
            drm(bf(@formula(y ~ 1 + relmat(1 | id)), @formula(sigma ~ 1)),
                Gaussian(); data, K, method = :REML)
        else
            drm(bf(@formula(y ~ 1 + animal(1 | id)), @formula(sigma ~ 1)),
                Gaussian(); data, A = K, ids = unique(data.id), method = :REML)
        end
    end
    return fit, engine.finished
end

@testset "#2065 structured REML profile" begin
    reference = readdlm(joinpath(@__DIR__, "fixtures", "w76_reml_profile", "reference.csv"),
                         ',', Float64; skipstart = 1)
    @test size(reference) == (3, 10)
    @testset "two turning points inside a scan step, case $i" for i in 1:3
        r = reference[i, :]
        data, K, profile = example(r)
        ll, μ, logs, group_sd, seμ, selogs, other = r[4:end]
        h = log(group_sd) - logs
        slope(t) = ForwardDiff.derivative(profile, t)
        @test slope(1.0) * slope(2.0) > 0
        @test slope(h - .01) < 0 < slope(h + .01)
        @test profile(h) ≈ -ll atol = 1e-9
        @test ll > other + .001
        @test all(t -> profile(t) > -ll, -8:12)
        # The first pair is entirely inside the first half of the interval.
        i == 1 && @test slope(1.0) > 0 > slope(1.25) && slope(1.5) > 0

        s = DRModels._decompose_relmat(data.y, ones(8, 1), data.id, K)
        v = DRModels._decomposed_search(s)
        @test v ≈ [logs, log(group_sd)] atol = 2e-7
        @test abs(slope(v[2] - v[1])) < 1e-8
        for kind in (:relmat, :animal)
            f, finished = fit_example(data, K, kind)
            @test finished === :decomposed
            @test f.converged
            @test f.reml_loglik ≈ ll atol = 1e-8
            @test f.theta ≈ [μ, logs, log(group_sd)] atol = 2e-7
            @test sqrt(f.vcov[1, 1]) ≈ seμ atol = 1e-7
            # R inverts a numerical Hessian, Julia differentiates the objective.
            @test sqrt(f.vcov[2, 2]) ≈ selogs rtol = 1e-5
            @test -f.nll(f.theta) ≈ ll atol = 1e-8
            @test norm(ForwardDiff.gradient(f.nll, f.theta), Inf) < 1e-7
        end
    end

    @testset "profile scale and slope on small responses" begin
        data, K, profile = example(reference[1, :])
        for c in (1.0, 1e-12, 1e6)
            s = DRModels._decompose_relmat(c .* data.y, ones(8, 1), data.id, K)
            for h in (-3.1, 1.25, 2.4, 13.0)
                f, g, v = DRModels._decomposed_profile(s, h)
                @test f ≈ profile(h) + 7log(c) atol = 1e-9
                @test g ≈ ForwardDiff.derivative(profile, h) atol = 1e-9
                @test v[2] - v[1] ≈ h atol = 1e-12
            end
        end
    end

    @testset "interior optimum beyond the initial scan" begin
        id = repeat(1:5, inner = 2)
        δ = 1e-6
        y = (id .- 3) .+ repeat([-δ, δ], 5)
        s = DRModels._decompose_relmat(y, ones(10, 1), id, Matrix(1.0I, 5, 5))
        # Balanced random intercepts: within and between mean squares.
        v = DRModels._decomposed_search(s)
        @test v ≈ log.([sqrt(2) * δ, sqrt(2.5 - δ^2)]) atol = 1e-8
        @test norm(DRModels._decomposed_reml(s, v)[2], Inf) < 1e-7
    end

    @testset "zero group variance and fallback" begin
        id = repeat(1:5, inner = 2)
        K = Matrix(1.0I, 5, 5)
        y = repeat([-1.0, 1.0], 5)
        s = DRModels._decompose_relmat(y, ones(10, 1), id, K)
        v = DRModels._decomposed_search(s)
        @test all(isfinite, v)
        @test exp(v[2]) < 1e-5
        @test exp(2v[1]) ≈ 10 / 9 atol = 1e-9
        @test norm(DRModels._decomposed_reml(s, v)[2], Inf) < 1e-8

        # There is no scale to profile when the fixed effects span all rows.
        full = Matrix(1.0I, 5, 5)
        saturated = DRModels._decompose_relmat(collect(1.:5.), full, 1:5, K)
        @test_throws "no finite REML profile" DRModels._decomposed_search(saturated)

        # Force the existing fallback on a regular problem with a known answer.
        data = (; id, y = id .- 3 .+ 0.5 .* y)
        fit, engine = fit_example(data, K, :relmat; request = :fast_fail)
        @test engine === :lbfgs
        @test fit.converged
        @test fit.theta ≈ [0.0, log(.5) / 2, log(1.5)] atol = 1e-6
    end
end

end
