module TestPostfitR2BiasCorrectGuardsW13A

using DRModels, Test, Random, LinearAlgebra, Statistics

const D = DRModels
const rng = Random.Xoshiro(130101)

# Direct numerical tests avoid invoking an optimiser or compiling a model fit.
const r2obs = D._r2_observed
const bc = D.bias_correct

@testset "Wave 13A numerical promotion regressions" begin
    # RSS overflows Float64, but TSS = 2 and the final R² is finite.
    y = repeat([0.0, 1.0], 4)
    yhat = copy(y)
    yhat[1] = 1.5e154
    r = D._r2_observed(y, yhat)
    @test isfinite(r)
    @test r ≈ -1.125e308

    # A finite wrapped integer predictor must not pass validation.
    fit = (; β1 = [2], β2 = [2], fam1 = D.Gaussian(), fam2 = D.Gaussian())
    X = reshape([typemax(Int)], 1, 1)
    pred = D.mf_fitted(fit, X, X)
    @test only(pred.mu1) == 2.0 * typemax(Int)
    @test only(pred.mu2) == 2.0 * typemax(Int)

    # A zero-width interval retains the ordinary Wald arithmetic promotion.
    out = bc(Float32[1], zeros(Float32, 1, 1), θ -> θ[1])
    @test out.se == 0
    @test out.ci.lower == out.ci.upper == out.corrected
    @test typeof(out.ci.lower) == typeof(out.corrected - 1.0 * out.se)
end

@testset "Wave 13A: post-fit numerical and input guards" begin
    @testset "Constant-sigma R²: observed-row arithmetic" begin
        y = [-3.0, -1.0, 1.0, 3.0]
        @test r2obs(y, y) == 1.0
        @test r2obs(y, zeros(4)) == 0.0
        @test r2obs(y, -y) == -3.0
        @test r2obs(y, y ./ 2) ≈ 0.75
        @test r2obs([-1, 1], [0, 0]) == 0.0
        @test r2obs([1, 2, 3], [1, 2, 3]) == 1.0
        @test r2obs(view(y, 1:3), view(y, 1:3)) == 1.0
        @test r2obs([NaN, -1.0, 1.0], [9.0, 0.0, 0.0]) == 0.0
        @test r2obs([-1.0, 1.0, 99.0], [-1.0, 1.0, NaN]) == 1.0
        @test r2obs([Inf, -1.0, 1.0], [0.0, -1.0, 1.0]) == 1.0
        @test r2obs([-1.0, 1.0, 1.0], [-1.0, 1.0, -Inf]) == 1.0
        @test r2obs([NaN, -1.0, 1.0, Inf], [Inf, 0.0, 0.0, NaN]) == 0.0
        for bad in (Float64[], [NaN], [Inf, -Inf], [1.0], fill(0.0, 6),
                    fill(0.1, 10), fill(floatmax(Float64), 3), fill(1e-300, 4))
            @test_throws ArgumentError r2obs(bad, copy(bad))
        end
        @test_throws ArgumentError r2obs([1.0, NaN], [1.0, 2.0])
        @test_throws ArgumentError r2obs([1.0, 2.0], [Inf, NaN])
        @test_throws ArgumentError r2obs([1.0], Float64[])
        @test_throws ArgumentError r2obs(ones(2, 1), ones(2))
        @test_throws ArgumentError r2obs(ones(2), ones(2, 1))
        @test_throws ArgumentError r2obs(Any[1, missing], [1, 2])
        @test_throws ArgumentError r2obs([1, 2], Any[1, "2"])
        @test_throws ArgumentError r2obs([1 + im, 2 + im], [1, 2])
        for s in (1e-300, 1e-200, 1.0, 1e200, 1e300)
            @test r2obs(s .* y, s .* y) == 1.0
            @test r2obs(s .* y, zeros(4)) ≈ 0.0 atol=1e-14
            @test r2obs(s .* y, (s .* y) ./ 2) ≈ 0.75
        end
        tiny = nextfloat(0.0)
        @test r2obs([-tiny, tiny], [0.0, 0.0]) == 0.0
        @test r2obs([0.0, tiny], [0.0, tiny]) == 1.0
        huge = floatmax(Float64)
        @test r2obs([-huge, huge], [0.0, 0.0]) == 0.0
        @test r2obs([-huge, huge], [huge, -huge]) == -3.0
        @test r2obs([prevfloat(huge), huge], [huge, huge]) ≈ -1.0
        @test r2obs([1.0, nextfloat(1.0)], [1.0, 1.0]) == -1.0
        @test_throws ArgumentError r2obs([-tiny, tiny], [huge, huge])
        for n in (2, 3, 8, 31, 100)
            a = randn(rng, n)
            b = randn(rng, n)
            expected = 1 - sum(abs2, a - b) / sum(abs2, a .- mean(a))
            @test r2obs(a, b) ≈ expected rtol=1e-12 atol=1e-13
            @test r2obs(a .+ 8, b .+ 8) ≈ expected rtol=1e-11 atol=1e-12
            @test r2obs(vcat(a, NaN), vcat(b, 1.0)) ≈ expected rtol=1e-12 atol=1e-13
        end
        @test D._r2_marker(()) === nothing
        @test D._r2_marker((1, [2, 3], (:x,))) === nothing
        @test D._r2_marker(nothing) === nothing
    end

    @testset "Bias correction: exact delta-method anchors" begin
        θ = [0.3, -0.4]
        V = [0.09 0.02; 0.02 0.16]
        identity_map = t -> t[1]
        affine_map = t -> 2t[1] - 3t[2] + 1
        quadratic_map = t -> t[1]^2 + t[1] * t[2] + 2t[2]^2
        exp_map = t -> exp(t[1])
        constant_map = t -> 3.0
        a = bc(θ, V, identity_map)
        @test keys(a) == (:estimate, :corrected, :bias, :se, :ci, :level)
        @test keys(a.ci) == (:lower, :upper)
        @test a.estimate == θ[1]
        @test a.corrected == a.estimate
        @test a.bias == 0.0
        @test a.se ≈ 0.3
        @test a.level == 0.95
        @test a.ci.lower ≈ θ[1] - 1.959963984540054 * 0.3
        @test a.ci.upper ≈ θ[1] + 1.959963984540054 * 0.3
        b = bc(θ, V, affine_map; level=0.9)
        @test b.estimate == affine_map(θ)
        @test b.bias == 0.0
        @test b.corrected == b.estimate
        @test b.se ≈ sqrt(dot([2.0, -3.0], V * [2.0, -3.0]))
        @test b.level == 0.9
        @test b.ci.lower ≈ b.corrected - 1.6448536269514722 * b.se
        @test b.ci.upper ≈ b.corrected + 1.6448536269514722 * b.se
        q = bc(θ, V, quadratic_map)
        grad = [2θ[1] + θ[2], θ[1] + 4θ[2]]
        @test q.estimate ≈ quadratic_map(θ)
        @test q.bias ≈ V[1, 1] + V[1, 2] + 2V[2, 2]
        @test q.corrected ≈ q.estimate + q.bias
        @test q.se ≈ sqrt(dot(grad, V * grad))
        e = bc(θ, V, exp_map)
        @test e.estimate ≈ exp(θ[1])
        @test e.bias ≈ exp(θ[1]) * V[1, 1] / 2
        @test e.corrected ≈ exp(θ[1]) * (1 + V[1, 1] / 2)
        @test e.se ≈ exp(θ[1]) * 0.3
        c = bc(θ, V, constant_map)
        @test c.bias == 0.0
        @test c.se == 0.0
        @test c.ci == (lower=3.0, upper=3.0)
        z = bc(zeros(2), V, quadratic_map)
        @test z.se == 0.0
        @test z.corrected == z.bias
        @test z.ci.lower == z.ci.upper == z.corrected
        for covariance in (zeros(2, 2), Diagonal(zeros(2)), Symmetric(zeros(2, 2)))
            out = bc(θ, covariance, exp_map)
            @test out.bias == 0.0
            @test out.se == 0.0
            @test out.corrected == out.estimate
            @test out.ci.lower == out.ci.upper == out.estimate
        end
        @test bc([1, 2], Matrix{Int}(I, 2, 2), identity_map).se == 1.0
        @test bc(Real[1, 2.0], V, identity_map).estimate == 1.0
        @test bc(Any[1, 2.0], V, identity_map).estimate == 1.0
        @test bc(view(θ, :), view(V, :, :), identity_map) == a
        @test bc(θ, Symmetric(V), identity_map) == a
        for level in (0.01, 0.5, 0.8, 0.95, 0.999, prevfloat(1.0))
            out = bc(θ, V, identity_map; level=level)
            @test out.level == level
            @test isfinite(out.ci.lower) && isfinite(out.ci.upper)
            @test out.ci.lower < out.corrected < out.ci.upper
            @test out.ci.lower + out.ci.upper ≈ 2out.corrected
        end
        edge = bc(θ, V, constant_map; level=prevfloat(1.0))
        @test edge.ci.lower == edge.ci.upper == 3.0
    end

    @testset "Bias correction: validation and covariance boundaries" begin
        θ = [1.0, 2.0]
        V = Matrix{Float64}(I, 2, 2)
        first_map = t -> t[1]
        second_map = t -> t[2]
        for level in (-Inf, -1.0, 0.0, 1.0, 1.1, Inf, NaN)
            @test_throws ArgumentError bc(θ, V, first_map; level=level)
        end
        @test_throws ArgumentError bc(Float64[], zeros(0, 0), first_map)
        for badV in (zeros(1, 1), zeros(2, 1), zeros(1, 2), zeros(3, 3), zeros(0, 0))
            @test_throws DimensionMismatch bc(θ, badV, first_map)
        end
        for x in (NaN, Inf, -Inf, missing, "bad", 1 + im)
            @test_throws ArgumentError bc(Any[1.0, x], V, first_map)
        end
        for x in (missing, "bad", 1 + im)
            badV = Matrix{Any}(V)
            badV[1, 2] = x
            @test_throws ArgumentError bc(θ, badV, first_map)
        end
        for x in (NaN, Inf, -Inf, missing, nothing, "bad", 1 + im, [1.0], (1.0, 2.0))
            @test_throws ArgumentError bc(θ, V, t -> x)
        end
        @test_throws ArgumentError bc([0.0], ones(1, 1), t -> sqrt(t[1]))
        @test_throws ArgumentError bc([0.0], ones(1, 1), t -> t[1]^1.5)
        @test_throws ArgumentError bc([1000.0], ones(1, 1), t -> exp(t[1]))
        @test_throws ArgumentError bc([1.0], fill(floatmax(Float64), 1, 1), t -> t[1]^2)
        flagged = [0.25 NaN; NaN NaN]
        original = copy(flagged)
        out = bc(θ, flagged, first_map)
        @test out.estimate == 1.0
        @test out.bias == 0.0
        @test out.corrected == 1.0
        @test out.se == 0.5
        @test isequal(flagged, original)
        @test bc(θ, Diagonal([0.25, NaN]), first_map).se == 0.5
        @test bc(θ, Symmetric(flagged), first_map).se == 0.5
        @test isnan(bc(θ, flagged, second_map).se)
        @test isnan(bc(θ, flagged, second_map).bias)
        @test isnan(bc([1.0, 0.0], flagged, t -> t[2]^2).se)
        @test isnan(bc(zeros(2), flagged, t -> t[1] * t[2]).se)
        skipped = bc(θ, fill(NaN, 2, 2), first_map)
        @test isinf(skipped.se)
        @test isnan(skipped.bias)
        allflag = D._bias_correct(first_map, θ, fill(NaN, 2, 2); level=0.95, all_flagged=true)
        @test isnan(allflag.se)
        invalid = bc(θ, [-1.0 0.0; 0.0 1.0], first_map)
        @test isinf(invalid.se)
        @test invalid.ci.lower == -Inf
        @test invalid.ci.upper == Inf
        singular = bc(θ, ones(2, 2), t -> t[1] - t[2])
        @test singular.se == 0.0
        @test singular.ci.lower == singular.ci.upper == -1.0
    end

    @testset "Mixed-family post-fit: table and criteria" begin
        fit = (; β1=[0.5, -0.25], β2=[0.1], βσ1=[-0.7], βσ2=Float64[],
               λ1=0.8, λ2=-0.3, rho_latent=-0.25, fam1=D.Gaussian(), fam2=D.Poisson(),
               loglik=-12.5, converged=true, iterations=9,
               rho_ci_wald=(-0.6, 0.1), rho_ci_profile=(NaN, NaN),
               rho_ci_boot=(-0.7, 0.2))
        @test D._mf_nparams(fit) == 6
        tbl = D.mf_coef(fit)
        @test tbl.axis == [:y1, :y1, :y2, :y1, :shared, :shared, :shared]
        @test tbl.term == ["b1[1]", "b1[2]", "b2[1]", "bsig1[1]", "lambda1", "lambda2", "rho"]
        @test tbl.estimate == [0.5, -0.25, 0.1, -0.7, 0.8, -0.3, -0.25]
        @test eltype(tbl.estimate) == Float64
        @test length(tbl.estimate) == D._mf_nparams(fit) + 1
        @test D.rho_latent(fit) == -0.25
        @test D.mf_aic(fit) == 37.0
        @test D.mf_bic(fit; nobs=1) == 25.0
        @test D.mf_bic(fit; nobs=20) ≈ 25 + 6log(20)
        @test D.mf_bic(fit; nobs=Int32(20)) ≈ 25 + 6log(20)
        @test D.mf_aic(merge(fit, (; loglik=-10))) == 32.0
        @test D.mf_aic(merge(fit, (; loglik=0.0))) == 12.0
        @test isfinite(D.mf_aic(merge(fit, (; loglik=nextfloat(-1e9)))))
        for rho in (-1.0, -0.5, 0.0, 0.5, 1.0)
            f = merge(fit, (; rho_latent=rho))
            @test D.rho_latent(f) == rho
            @test last(D.mf_coef(f).estimate) == rho
        end
        for rho in (NaN, Inf, -Inf, nextfloat(1.0), prevfloat(-1.0), missing, "bad", 1 + im)
            f = merge(fit, (; rho_latent=rho))
            @test_throws ArgumentError D.rho_latent(f)
            @test_throws ArgumentError D.mf_coef(f)
        end
        @test_throws ArgumentError D.rho_latent((; other=0.0))
        @test_throws ArgumentError D.mf_coef((; β1=[1.0]))
        @test_throws ArgumentError D._mf_nparams((; β1=[1.0]))
        without_loadings = (; β1=[1.0], β2=[0.0], βσ1=Float64[], βσ2=Float64[])
        @test_throws ArgumentError D.mf_coef(without_loadings)
        @test_throws ArgumentError D.mf_coef(merge(fit, (; λ1=Inf)))
        @test_throws ArgumentError D.mf_coef(merge(fit, (; λ2=missing)))
        @test_throws ArgumentError D.mf_coef(merge(fit, (; β1=[NaN, 0.0])))
        @test_throws ArgumentError D.mf_coef(merge(fit, (; β2=Any[missing])))
        @test_throws ArgumentError D.mf_coef(merge(fit, (; βσ1=[Inf])))
        @test_throws ArgumentError D.mf_coef(merge(fit, (; βσ2=[-Inf])))
        @test_throws ArgumentError D.mf_coef(merge(fit, (; β1=ones(1, 2))))
        @test_throws ArgumentError D._mf_nparams(merge(fit, (; βσ1=1.0)))
        @test_throws ArgumentError D.mf_coef(merge(fit, (; λ1=big"1e500")))
        two_disp = merge(fit, (; βσ2=[0.2, -0.4]))
        @test D._mf_nparams(two_disp) == 8
        @test D.mf_coef(two_disp).term[5:6] == ["bsig2[1]", "bsig2[2]"]
        @test D.mf_coef(two_disp).axis[5:6] == [:y2, :y2]
        warnmsg = "cross-family fit is non-converged or on the objective sentinel; information criterion is NaN"
        for bad in (merge(fit, (; converged=false)), merge(fit, (; loglik=-1e9)),
                    merge(fit, (; loglik=-1e18)), merge(fit, (; loglik=NaN)),
                    merge(fit, (; loglik=Inf)), merge(fit, (; loglik=-Inf)))
            @test isnan(@test_logs (:warn, warnmsg) D.mf_aic(bad))
            @test isnan(@test_logs (:warn, warnmsg) D.mf_bic(bad; nobs=2))
        end
        for bad in (merge(fit, (; converged=1)), merge(fit, (; converged=missing)),
                    merge(fit, (; loglik=missing)), merge(fit, (; loglik="-1")),
                    (; converged=true), (; loglik=0.0))
            @test_throws ArgumentError D.mf_aic(bad)
            @test_throws ArgumentError D.mf_bic(bad; nobs=2)
        end
        for n in (0, -1, true, false)
            @test_throws ArgumentError D.mf_bic(fit; nobs=n)
            @test_throws ArgumentError D.mf_bic(merge(fit, (; converged=false)); nobs=n)
        end
        overflow = merge(fit, (; loglik=floatmax(Float64)))
        @test_throws ArgumentError D.mf_aic(overflow)
        @test_throws ArgumentError D.mf_bic(overflow; nobs=3)

        @testset "Designs and response-scale means" begin
            X1 = hcat(ones(5), randn(rng, 5))
            X2 = ones(5, 1)
            got = D.mf_fitted(fit, X1, X2)
            @test keys(got) == (:mu1, :mu2)
            @test got.mu1 ≈ X1 * fit.β1
            @test got.mu2 ≈ exp.(X2 * fit.β2)
            @test length(got.mu1) == 5
            @test length(got.mu2) == 5
            stored = merge(fit, (; X1, X2))
            @test D.mf_fitted(stored) == got
            @test D.mf_fitted(fit, view(X1, :, :), view(X2, :, :)) == got
            @test D.mf_fitted(fit, X1, X2[1:3, :]).mu2 == got.mu2[1:3]
            @test isempty(D.mf_fitted(fit, zeros(0, 2), zeros(0, 1)).mu1)
            @test_throws ArgumentError D.mf_fitted(fit)
            @test_throws ArgumentError D.mf_fitted(merge(fit, (; X1)))
            @test_throws ArgumentError D.mf_fitted(merge(fit, (; X2)))
            @test_throws DimensionMismatch D.mf_fitted(fit, ones(5, 1), X2)
            @test_throws DimensionMismatch D.mf_fitted(fit, X1, ones(5, 2))
            @test_throws DimensionMismatch D.mf_fitted(merge(stored, (; X1=ones(5, 3))))
            @test_throws ArgumentError D.mf_fitted(fit, ones(5), X2)
            @test_throws ArgumentError D.mf_fitted(fit, X1, ones(5))
            @test_throws ArgumentError D.mf_fitted(fit, X1, nothing)
            @test_throws ArgumentError D.mf_fitted(fit, ones(5, 2, 1), X2)
            for x in (NaN, Inf, -Inf, missing, "x", 1 + im)
                bad1 = Matrix{Any}(X1)
                bad2 = Matrix{Any}(X2)
                bad1[2, 1] = x
                bad2[3, 1] = x
                @test_throws ArgumentError D.mf_fitted(fit, bad1, X2)
                @test_throws ArgumentError D.mf_fitted(fit, X1, bad2)
            end
            @test_throws ArgumentError D.mf_fitted(merge(fit, (; β1=[Inf, 0.0])), X1, X2)
            @test_throws ArgumentError D.mf_fitted(merge(fit, (; β2=[NaN])), X1, X2)
            @test_throws ArgumentError D.mf_fitted((; β1=fit.β1, β2=fit.β2), X1, X2)
            @test_throws ArgumentError D.mf_fitted(merge(fit, (; β1=[floatmax(Float64), 0.0])), fill(2.0, 5, 2), X2)
            @test_throws ArgumentError D.mf_fitted(merge(fit, (; β2=[floatmax(Float64)])), X1, fill(2.0, 5, 1))
            # Some family kernels clamp the exponential internally; preserve
            # that convention and reject overflow only when it actually occurs.
            extreme = merge(fit, (; β2=[1000.0]))
            if isfinite(D._mf_mean(fit.fam2, 1000.0))
                @test all(isfinite, D.mf_fitted(extreme, X1, X2).mu2)
            else
                @test_throws ArgumentError D.mf_fitted(extreme, X1, X2)
            end
        end

        @testset "Summary validation before output" begin
            io = IOBuffer()
            @test D.mf_summary(fit; io=io, nobs=5) === fit
            text = String(take!(io))
            @test occursin("Cross-family bivariate fit", text)
            @test occursin("converged: true", text)
            @test occursin("iterations: 9", text)
            @test occursin("lambda1", text)
            @test occursin("Wald", text)
            @test occursin("bootstrap", text)
            @test !occursin("profile", text)
            @test occursin("AIC = ", text)
            @test occursin("BIC = ", text)
            @test D.mf_summary(fit; io=io) === fit
            @test !occursin("BIC = ", String(take!(io)))
            for n in (0, -1, 1.5, true, false, "5", missing, Inf, NaN)
                @test_throws ArgumentError D.mf_summary(fit; io=io, nobs=n)
                @test position(io) == 0
            end
            for ci in ((), (1.0,), (0.0, 1.0, 2.0), (0.5, -0.5),
                       (missing, 0.0), ("bad", 1.0), nothing, Float64[])
                @test_throws ArgumentError D._mf_print_ci(io, "CI", ci)
                @test position(io) == 0
                @test_throws ArgumentError D.mf_summary(merge(fit, (; rho_ci_boot=ci)); io=io)
                @test position(io) == 0
            end
            for ci in ((NaN, NaN), (NaN, 1.0), (-Inf, 1.0), (0.0, Inf))
                @test D._mf_print_ci(io, "CI", ci) === nothing
                @test position(io) == 0
            end
            for ci in ((0.0, 0.0), [-0.2, 0.8], (lower=-0.1, upper=0.2))
                @test D._mf_print_ci(io, "CI", ci) === nothing
                @test occursin("CI: (", String(take!(io)))
            end
            @test_throws ArgumentError D.mf_summary(merge(fit, (; converged=1)); io=io)
            @test position(io) == 0
            @test_throws ArgumentError D.mf_summary(merge(fit, (; loglik=missing)); io=io)
            @test position(io) == 0
            @test_throws ArgumentError D.mf_summary(merge(fit, (; rho_latent=1.2)); io=io)
            @test position(io) == 0
            incomplete = (; β1=fit.β1, β2=fit.β2, βσ1=fit.βσ1, βσ2=fit.βσ2,
                          λ1=fit.λ1, λ2=fit.λ2, rho_latent=fit.rho_latent)
            @test_throws ArgumentError D.mf_summary(incomplete; io=io)
            @test position(io) == 0
            @test D._mf_fmt(1.234567) == "1.2346"
            @test D._mf_fmt(NaN) == "NaN"
            @test D._mf_fmt(Inf) == "Inf"
            @test D._mf_fmt(-Inf) == "-Inf"
        end
    end
end

end # module TestPostfitR2BiasCorrectGuardsW13A
