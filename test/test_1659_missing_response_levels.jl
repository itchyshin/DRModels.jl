# test_1659_missing_response_levels.jl — issue #1659.
#
# A factor level that occurs only on rows with a missing response is not part of the fit
# (complete cases first, then the level set, as in drmTMB / R's `model.frame`): the
# coefficients name only the remaining levels, and `predict` of the dropped level raises the
# unseen-level error. It no longer becomes an all-zero dummy (Gaussian) or a drm-time error
# that names `predict` (other families).

using DRModels
using Test, Random, LinearAlgebra
import Distributions
using StatsModels: @formula

function _data_1659(family_y)
    f = repeat(["a", "b", "gone"], 15)
    y = Vector{Union{Missing,Float64}}(family_y(f))
    y[f .== "gone"] .= missing
    return (; y, f), f
end

@testset "#1659: a level seen only on missing-response rows" begin
    @testset "Gaussian: the issue's repro" begin
        Random.seed!(20)
        f = repeat(["a", "b", "gone"], 15)
        y0 = (f .== "b") .+ 0.1 .* randn(length(f))
        y = Vector{Union{Missing,Float64}}(y0)
        y[f .== "gone"] .= missing
        fit = @test_logs (:warn, r"missing/NaN response") match_mode = :any drm(bf(@formula(y ~ f)), Gaussian(); data = (; y, f))
        @test DRModels._block_coefnames(fit, :mu) == ["(Intercept)", "f: b"]
        @test_throws ArgumentError predict(fit, (; f = ["gone"]))
        @test_throws r"not seen when the model was fitted" predict(fit, (; f = ["gone"]))
        @test isfinite(predict(fit, (; f = ["a"]))[1])

        keep = f .!= "gone"
        ref = drm(bf(@formula(y ~ f)), Gaussian(); data = (; y = y0[keep], f = f[keep]))
        @test coef(fit, :mu) ≈ coef(ref, :mu)
        @test coef(fit, :sigma) ≈ coef(ref, :sigma)
        @test fit.loglik ≈ ref.loglik
        @test predict(fit, (; f = ["b"])) ≈ predict(ref, (; f = ["b"]))
    end

    @testset "Poisson: drm no longer throws a predict error" begin
        Random.seed!(21)
        d, f = _data_1659(f -> rand.(Distributions.Poisson.(exp.(0.5 .+ 0.4 .* (f .== "b")))))
        fit = @test_logs (:warn, r"missing/NaN response") match_mode = :any drm(bf(@formula(y ~ f)), Poisson(); data = d)
        @test DRModels._block_coefnames(fit, :mu) == ["(Intercept)", "f: b"]
        @test_throws r"not seen when the model was fitted" predict(fit, (; f = ["gone"]))
        @test isfinite(predict(fit, (; f = ["b"]))[1])
    end

    @testset "every other affected family keeps only the observed levels" begin
        f = repeat(["a", "b", "gone"], 30)
        n = length(f)
        Random.seed!(5)
        mk(v) = (y = Vector{Union{Missing,Float64}}(v); y[f .== "gone"] .= missing; y)
        cases = [
            ("Gamma", Gamma(), mk(rand(Distributions.Gamma(3, 1), n)), ["(Intercept)", "f: b"]),
            ("Beta", Beta(), mk(rand(n) .* 0.8 .+ 0.1), ["(Intercept)", "f: b"]),
            ("NegBinomial2", NegBinomial2(), mk(Float64.(rand(Distributions.Poisson(4), n))), ["(Intercept)", "f: b"]),
            ("Binomial", Binomial(), mk(Float64.(rand(Bool, n))), ["(Intercept)", "f: b"]),
            ("Student", Student(), mk(randn(n)), ["(Intercept)", "f: b"]),
            ("LogNormal", LogNormal(), mk(exp.(randn(n))), ["(Intercept)", "f: b"]),
            ("CumulativeLogit", CumulativeLogit(), mk(Float64.(rand(1:3, n))), ["f: b"]),
        ]
        for (nm, fam, y, expected) in cases
            @testset "$nm" begin
                fit = redirect_stderr(devnull) do
                    drm(bf(@formula(y ~ f)), fam; data = (; y, f))
                end
                @test DRModels._block_coefnames(fit, :mu) == expected
                @test_throws r"not seen when the model was fitted" predict(fit, (; f = ["gone"]))
            end
        end
    end
    @testset "Gaussian phylo mean: level only on missing rows == rows dropped" begin
        Random.seed!(30)
        p = 12; m = 5
        phy = random_balanced_tree(p; branch_length = 1.0)
        species = repeat(1:p, inner = m)
        n = length(species)
        f = [("a", "b", "gone")[mod1(i, 3)] for i in 1:n]
        x = randn(n)
        u = cholesky(Symmetric(sigma_phy_dense(phy; σ²_phy = 0.36))).L * randn(p)
        y0 = 0.2 .+ 0.4 .* x .+ 0.5 .* (f .== "b") .+ u[species] .+ 0.3 .* randn(n)
        y = Vector{Union{Missing,Float64}}(y0)
        y[f .== "gone"] .= missing
        keep = f .!= "gone"
        form = bf(@formula(y ~ x + f + phylo(1 | species)), @formula(sigma ~ 1))
        fit = redirect_stderr(devnull) do
            drm(form, Gaussian(); data = (; y, x, f, species), tree = phy)
        end
        ref = drm(form, Gaussian(); data = (; y = y0[keep], x = x[keep], f = f[keep], species = species[keep]), tree = phy)
        @test fit.converged
        @test DRModels._block_coefnames(fit, :mu) == DRModels._block_coefnames(ref, :mu)
        @test isapprox(fit.loglik, ref.loglik; atol = 1e-8)
    end

    # Structured routes: a level only on missing-response rows must give the same fit as
    # physically dropping those rows (mu-side factor, and a factor in the sigma formula).
    @testset "Gaussian sigma-phylo: level only on missing rows == rows dropped" begin
        for (label, sigf) in (("factor in mu", @formula(sigma ~ 1 + phylo(1 | species))),
                              ("factor in sigma", @formula(sigma ~ 1 + f + phylo(1 | species))))
            Random.seed!(31)
            p = 12; m = 6
            phy = random_balanced_tree(p; branch_length = 1.0)
            species = repeat(1:p, inner = m)
            n = length(species)
            f = [("a", "b", "gone")[mod1(i, 3)] for i in 1:n]
            x = randn(n)
            u = cholesky(Symmetric(sigma_phy_dense(phy; σ²_phy = 0.36))).L * randn(p)
            y0 = 0.2 .+ 0.4 .* x .+ 0.5 .* (f .== "b") .+ u[species] .+ 0.3 .* randn(n)
            y = Vector{Union{Missing,Float64}}(y0)
            y[f .== "gone"] .= missing
            keep = f .!= "gone"
            form = label == "factor in mu" ? bf(@formula(y ~ x + f + phylo(1 | species)), sigf) :
                                             bf(@formula(y ~ x + phylo(1 | species)), sigf)
            fit = redirect_stderr(devnull) do
                drm(form, Gaussian(); data = (; y, x, f, species), tree = phy)
            end
            ref = redirect_stderr(devnull) do
                drm(form, Gaussian(); data = (; y = y0[keep], x = x[keep], f = f[keep], species = species[keep]), tree = phy)
            end
            @testset "$label" begin
                @test fit.converged == ref.converged   # the small tree fit may not converge; fit and reference must agree
                @test DRModels._block_coefnames(fit, :mu) == DRModels._block_coefnames(ref, :mu)
                @test DRModels._block_coefnames(fit, :sigma) == DRModels._block_coefnames(ref, :sigma)
                @test isapprox(fit.loglik, ref.loglik; atol = 1e-6)
            end
        end
    end

    @testset "Gaussian spatial: missing responses are dropped before the design is built (no NaN design rows reached)" begin
        Random.seed!(32)
        G = 20; m = 6
        coords = rand(G, 2) .* 10.0
        site = repeat(1:G, inner = m)
        n = G * m
        f = [("a", "b", "gone")[mod1(i, 3)] for i in 1:n]
        y = Vector{Union{Missing,Float64}}(randn(n) .+ 0.5 .* (f .== "b"))
        y[f .== "gone"] .= missing
        for fm in (@formula(y ~ f + spatial(1 | site)), @formula(y ~ spatial(1 | site)))
            fit = redirect_stderr(devnull) do
                drm(bf(fm, @formula(sigma ~ 1 + f)), Gaussian(); data = (; y, f, site), coords = coords)
            end
            kept = f .!= "gone"
            hand = drm(bf(fm, @formula(sigma ~ 1 + f)), Gaussian();
                data = (; y = Float64.(y[kept]), f = f[kept], site = site[kept]), coords = coords)
            @test nobs(fit) == count(kept)
            @test fit.loglik == hand.loglik && fit.theta == hand.theta
        end
    end
end

@testset "#1659: Tweedie relmat sd() design refuses a level carried only by groups without observed responses" begin
    rng = Random.MersenneTwister(7)
    G = 12; m = 6
    gl = ["g$(i)" for i in 1:G]
    gi = repeat(1:G, inner = m)
    group = gl[gi]
    f = repeat(["a", "b", "gone"], 4)[gi]
    x = rand(rng, G * m) .* 2 .- 1
    y = Vector{Union{Missing,Float64}}(abs.(randn(rng, G * m)) .* (rand(rng, G * m) .> 0.3))
    y[f .== "gone"] .= missing
    K = 0.4 .^ abs.(reshape(1:G, :, 1) .- reshape(1:G, 1, :))
    form = bf(@formula(y ~ x + relmat(1 | group)), @formula(sigma ~ 1), @formula(nu ~ 1),
              @formula(sd(group, relmat) ~ f))
    err = redirect_stderr(devnull) do
        try
            drm(form, Tweedie(); data = (; y, x, group, f), K, g_tol = 1e-5)
            nothing
        catch e
            e
        end
    end
    @test err isa ArgumentError
    @test occursin("f: gone", sprint(showerror, err))
    @test occursin("occur only in groups with no observed responses", sprint(showerror, err))
end
