# #1961. REML optimises log-scale coefficients after integrating out the mean.
# A separate ML fit provides the wrong-objective control at the REML estimate.
using DRModels, Test, DelimitedFiles, LinearAlgebra
import ForwardDiff

@testset "#1961 fixed Gaussian REML curvature and likelihood profiles" begin
    # The API candidate adds REML=true and an explicit drmTMB rule. On main the
    # same 0.001 SE rule is part of the native convergence report.
    # `DRModels.R` also exists for other R-style names, so ask for the function.
    explicit_rule = isdefined(DRModels, :R) && isdefined(DRModels.R, :_curvature)
    reml(form, data) = explicit_rule ? drm(form; data, REML=true) :
                                       drm(form, Gaussian(); data, method=:REML)
    report(fit) = explicit_rule ? convergence_info(fit; rule=:drmtmb) : convergence_info(fit)
    step(g, H) = maximum(abs.(H \ g) ./ sqrt.(diag(inv(H))))

    function check_reml(fit, ml)
        @test fit.estim_method === :REML
        @test convergence_status(fit) === :converged
        μ, σ = last.(fit.blocks)
        θ = fit.theta
        # Differentiate only the fitted coordinates. The full restricted
        # objective has zero rows for the integrated-out mean coefficients.
        restricted(b) = fit.nll.objective(vcat(θ[μ], b))
        g = ForwardDiff.gradient(restricted, θ[σ])
        H = Symmetric(ForwardDiff.hessian(restricted, θ[σ]))
        @test restricted(θ[σ]) ≈ -fit.reml_loglik atol=1e-10
        @test norm(g, Inf) < 1e-6
        @test isposdef(H)
        @test inv(H) ≈ fit.vcov[σ, σ] rtol=1e-8
        @test DRModels._fit_objective_gradient(fit) ≈ vcat(zeros(length(μ)), g) atol=1e-10
        @test step(g, H) < 1e-6

        # Reproduce the bug using the full ML score at the very same estimate.
        # For a log-scale intercept, the difference in scores is exactly p_mu.
        gml = ForwardDiff.gradient(ml.nll, θ)
        Hml = Symmetric(ForwardDiff.hessian(ml.nll, θ))
        @test fit.nll(θ) ≈ -fit.reml_loglik atol=1e-10
        @test ml.nll(θ) ≈ -fit.ml_loglik atol=1e-10
        @test !isapprox(fit.ml_loglik, fit.reml_loglik)
        @test gml[first(σ)] - g[1] ≈ length(μ) atol=1e-8
        wrong_step = step(gml, Hml)
        @test wrong_step > 1e-3

        if explicit_rule
            pd, reported = DRModels.R._curvature(fit)
            @test pd === true
            @test reported ≈ step(g, H) atol=1e-11
            @test convergence_status(fit; rule=:drmtmb) === convergence_status(fit)
        end
        info = report(fit)
        @test info.converged
        @test info.pd_hessian === true
        @test info.max_gradient ≈ step(g, H) atol=1e-10
        return wrong_step
    end

    @testset "parity_1208_checkdrm, with and without the factor" begin
        path = joinpath(@__DIR__, "fixtures", "parity_1208_checkdrm", "data.csv")
        raw, header = readdlm(path, ','; header=true)
        names = vec(header)
        data = NamedTuple{Tuple(Symbol.(names))}(Tuple(
            name in ("f", "g") ? String.(raw[:, i]) : Float64.(raw[:, i])
            for (i, name) in enumerate(names)
        ))
        # drmTMB 99bb72f65, logLik on this fixture. The last column gives the
        # spurious ML steps reported by the original candidate (3d8d607f).
        for (form, ll, old_step) in (
            (bf(@formula(y ~ x + f), @formula(sigma ~ z)), -421.61360454806231, 0.1258976952),
            (bf(@formula(y ~ x),     @formula(sigma ~ z)), -425.03115403760279, 0.0834902409),
        )
            @testset "restricted log likelihood $ll" begin
                fit = reml(form, data)
                @test loglik(fit) ≈ ll atol=2e-6
                ml = drm(form, Gaussian(); data)
                @test check_reml(fit, ml) ≈ old_step atol=1e-6
            end
        end
    end

    @testset "balanced Gaussian data, constant and modelled sigma" begin
        # Each design cell contains paired residuals, so the fitted mean and
        # the profile over a constant log sigma have closed forms.
        x = repeat([-1.0, 0.0, 1.0]; inner=24)
        z = repeat([-1.0, 1.0]; inner=12, outer=3)
        e = exp.(-0.25 .+ 0.4 .* z) .* repeat([-1.0, 1.0], 36)
        data = (; x, z, y=1.2 .+ 0.7 .* x .+ e)
        constant = bf(@formula(y ~ x), @formula(sigma ~ 1))
        varying = bf(@formula(y ~ x), @formula(sigma ~ z))
        n = length(x)
        @testset "sigma with $(length(b)) coefficient(s)" for (form, b) in (
            (constant, [0.2]), (varying, [0.2, -0.1]),
        )
            fit = reml(form, data)
            ml = drm(form, Gaussian(); data)
            check_reml(fit, ml)
            # At a different scale the balanced design still has the same
            # weighted mean fit. X'WX is diagonal, so the REML adjustment is
            # known even when the supplied mean coefficients are wrong.
            η = length(b) == 1 ? fill(b[1], n) : b[1] .+ b[2] .* z
            w = exp.(-2 .* η)
            base = n / 2 * log(2π) + sum(η) + dot(w, e .^ 2) / 2
            adjustment = log(sum(w) * dot(w, x .^ 2)) / 2 - log(2π)
            moved = vcat(1.5, 0.7, b)
            @test fit.nll.objective(moved) ≈ base + adjustment atol=1e-10
            @test ml.nll(moved) ≈ base + 0.3^2 * sum(w) / 2 atol=1e-10
            @test fit.nll(moved) ≈ base + adjustment + 0.3^2 * sum(w) / 2 atol=1e-10

            @test ml.estim_method === :ML
            @test convergence_status(ml) === :converged
            gml = ForwardDiff.gradient(ml.nll, ml.theta)
            Hml = Symmetric(ForwardDiff.hessian(ml.nll, ml.theta))
            @test norm(gml, Inf) < 1e-6
            @test report(ml).max_gradient ≈ step(gml, Hml) atol=1e-10
            @test ml.nll(ml.theta) ≈ -loglik(ml) atol=1e-10
            @test ml.nll(ml.theta) < ml.nll(fit.theta)
            @test fit.nll(ml.theta) > fit.nll(fit.theta)
            if length(b) == 1
                rss = sum(abs2, e)
                @test exp(2 * fit.theta[end]) ≈ rss / (n - 2) rtol=1e-8
                @test exp(2 * ml.theta[end]) ≈ rss / n rtol=1e-8
                for (model, df) in ((ml, n), (fit, n - 2))
                    profile = b -> df * b + rss * exp(-2b) / 2
                    curve = profile_curve(model, 3; npoints=5, span=2.0)
                    expected = 2 .* (profile.(curve.x) .- profile(model.theta[3]))
                    @test curve.deviance ≈ expected atol=1e-8
                end
            end
        end

        # A check that simply trusts every REML optimum would miss this stop.
        stopped = drm(constant, Gaussian(); data, method=:REML, g_tol=1e6)
        @test convergence_status(stopped) === :not_converged
        info = report(stopped)
        @test !info.converged
        @test info.max_gradient ≈ inv(sqrt(2 * (length(x) - 1))) atol=1e-10
    end
end
