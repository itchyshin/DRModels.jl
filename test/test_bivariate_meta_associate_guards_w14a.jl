module TestBivariateMetaAssociateGuardsW14A

using Test
using Random
import DRModels
using StatsModels: @formula

const D = DRModels

@testset "Wave 14A: bivariate, meta and association contracts" begin
    @testset "Association kernel, intercept and scalar search" begin
        @test D.latent_normal() isa D.LatentNormal
        @test D._assoc_eta(0.0) == 0.0
        @test D._assoc_eta(0.8) ≈ -D._assoc_eta(-0.8)
        @test abs(D._assoc_eta(100.0)) < 1
        for bad in (NaN, Inf, -Inf, missing, "alpha")
            @test_throws ArgumentError D._assoc_eta(bad)
        end
        f = @formula(association ~ 1)
        @test D._assoc_intercept_only(f) === f
        @test_throws ArgumentError D._assoc_intercept_only(@formula(association ~ 0))
        @test_throws ArgumentError D._assoc_intercept_only(@formula(association ~ x))
        @test_throws ArgumentError D._assoc_intercept_only(:intercept)
        @test D._assoc_same_rows(3, 3) === nothing
        for ns in ((3, 2), (0, 0), (-1, -1))
            @test_throws ArgumentError D._assoc_same_rows(ns...)
        end
        @test_throws ArgumentError D._assoc_check_rows("test", ones(2, 1), ones(2))
        @test_throws ArgumentError D._assoc_check_rows("test", Float64[], Float64[])
        @test D._assoc_check_rows("test", [1, 2], [3.0, 4.0]) == 2
        objective(x) = (x - 1.25)^2
        @test D._assoc_golden(objective, -2.0, 2.0) ≈ 1.25 atol=1e-7
        @test D._assoc_optimise_scalar(objective, 0.0) ≈ 1.25 atol=1e-7
        @test D._assoc_optimise_scalar(x -> (x - 6.0)^2, 0.0) ≈ 6.0 atol=1e-7
        for start in (NaN, Inf, -Inf, 9.0, -9.0)
            @test_throws ArgumentError D._assoc_optimise_scalar(objective, start)
        end
        for bounds in ((2.0, 1.0), (NaN, 1.0), (-1.0, Inf))
            @test_throws ArgumentError D._assoc_golden(objective, bounds...)
        end
        @test_throws ArgumentError D._assoc_loglik_for(:unknown, (;))
    end

    @testset "Association public option guards before fitting" begin
        # A minimal stored margin suffices: unsupported options are checked
        # before convergence diagnostics or pair likelihood evaluation.
        fit = D.DrmFit(D.Gaussian(), [:mu => 1:1, :sigma => 2:2],
            [:mu => ["(Intercept)"], :sigma => ["(Intercept)"]],
            [0.0, 0.0], [1.0 0.0; 0.0 1.0], -2.0, 2, true,
            Dict(:mu => [0.0, 0.0]), Dict(:mu => [-1.0, 1.0]),
            Dict(:sigma => [1.0, 1.0]))
        @test_throws ArgumentError D.associate_pairs(fit, fit)
        @test_throws ArgumentError D.associate_pairs(fit, fit; kernel = :latent_normal)
        @test_throws ArgumentError D.associate_pairs(fit, fit; kernel = D.latent_normal(), marginal = :AGHQ)
        @test_throws ArgumentError D.associate_pairs(fit, fit; kernel = D.latent_normal(), marginal = :unknown)
        @test_throws ArgumentError D.associate_pairs(fit, fit; kernel = D.latent_normal(), association = @formula(association ~ 0))
        @test_throws ArgumentError D.associate_pairs(fit, fit; kernel = D.latent_normal(), association = @formula(association ~ x))
        @test D._assoc_gaussian_parts(fit) == ([-1.0, 1.0], [0.0, 0.0], [1.0, 1.0])
        fit.scales[:sigma] = [2.0]
        @test last(D._assoc_gaussian_parts(fit)) == [2.0, 2.0]
        fit.scales[:sigma] = [0.0]
        @test_throws ArgumentError D._assoc_gaussian_parts(fit)
        fit.scales[:sigma] = [1.0, 1.0, 1.0]
        @test_throws ArgumentError D._assoc_gaussian_parts(fit)
    end

    @testset "Discrete endpoints and response domains" begin
        b = D._assoc_bernoulli_endpoints([0, 1], [0.5, 0.5])
        @test b.lower[1] == -Inf
        @test b.upper[2] == Inf
        @test b.lower[2] ≈ 0.0 atol=1e-14
        @test b.upper[1] ≈ 0.0 atol=1e-14
        @test D._assoc_check_bernoulli([0, 1], [0.0, 1.0]) === nothing
        @test_throws ArgumentError D._assoc_bernoulli_endpoints([0, 1], [0.5])
        @test_throws ArgumentError D._assoc_bernoulli_endpoints(Int[], Float64[])
        for bad in (-1.0, 0.5, 2.0, NaN, Inf, missing)
            @test_throws ArgumentError D._assoc_bernoulli_endpoints([bad], [0.5])
        end
        for bad in (-0.1, 1.1, NaN, Inf, -Inf, missing)
            @test_throws ArgumentError D._assoc_bernoulli_endpoints([0], [bad])
        end
        nb = D._assoc_nb2_endpoints([0, 1, 2], ones(3), ones(3))
        @test nb.lower[1] == -Inf
        @test nb.upper[1] ≈ 0.0 atol=1e-12
        @test nb.lower[2:end] ≈ nb.upper[1:2]
        @test all(nb.lower .< nb.upper)
        @test_throws ArgumentError D._assoc_nb2_endpoints([0, 1], [1.0], ones(2))
        @test_throws ArgumentError D._assoc_nb2_endpoints([0, 1], ones(2), [1.0])
        for bad in (-1.0, 0.25, Inf, -Inf, NaN, missing)
            @test_throws ArgumentError D._assoc_nb2_endpoints([bad], [1.0], [1.0])
        end
        for bad in (0.0, -1.0, NaN, Inf, -Inf, missing)
            @test_throws ArgumentError D._assoc_nb2_endpoints([0], [bad], [1.0])
            @test_throws ArgumentError D._assoc_nb2_endpoints([0], [1.0], [bad])
        end
        @test_throws ArgumentError D._assoc_nb2_endpoints([0], [1.0], [1e-300])
        @test_throws ArgumentError D._assoc_nb2_endpoints([0], [1.0], [1e300])
    end

    @testset "Conditional and rectangle probabilities" begin
        @test D._assoc_logdiffexp(0.0, -Inf) == 0.0
        @test D._assoc_logdiffexp(-1.0, -1.0) == -Inf
        @test D._assoc_logdiffexp(log(0.75), log(0.25)) ≈ log(0.5)
        @test D._assoc_cond_interval_logprob(-Inf, Inf, 0.0, 0.0, 1.0) ≈ 0.0 atol=1e-14
        @test D._assoc_cond_interval_logprob(-Inf, 0.0, 2.0, 0.0, 1.0) ≈ log(0.5)
        @test D._assoc_cond_interval_logprob(0.0, Inf, -2.0, 0.0, 1.0) ≈ log(0.5)
        @test D._assoc_cond_interval_logprob(1.0, 1.0, 0.0, 0.0, 1.0) == -Inf
        @test isfinite(D._assoc_cond_interval_logprob(8.0, 9.0, 0.0, 0.0, 1.0))
        for args in ((1.0, -1.0, 0.0, 0.0, 1.0),
                     (NaN, 1.0, 0.0, 0.0, 1.0),
                     (-1.0, 1.0, Inf, 0.0, 1.0),
                     (-1.0, 1.0, 0.0, 1.2, 1.0),
                     (-1.0, 1.0, 0.0, NaN, 1.0),
                     (-1.0, 1.0, 0.0, 0.0, 0.0),
                     (-1.0, 1.0, 0.0, 0.0, Inf))
            @test_throws ArgumentError D._assoc_cond_interval_logprob(args...)
        end
        rect = D._assoc_rectangle_prob(-Inf, 0.0, -Inf, 0.0, 0.0)
        @test rect.value ≈ 0.25 atol=1e-9
        @test isfinite(rect.abs_error) && rect.abs_error >= 0
        @test D._assoc_rectangle_prob(0.0, 0.0, -Inf, Inf, 0.0) == (value = 0.0, abs_error = 0.0)
        @test D._assoc_rectangle_prob(-Inf, Inf, -Inf, Inf, 1.0) == (value = 0.0, abs_error = Inf)
        for rho in (NaN, Inf, -Inf, 1.01, -1.01)
            @test_throws ArgumentError D._assoc_rectangle_prob(-Inf, Inf, -Inf, Inf, rho)
        end
        @test_throws ArgumentError D._assoc_rectangle_prob(1.0, 0.0, -Inf, Inf, 0.0)
        @test_throws ArgumentError D._assoc_rectangle_prob(-Inf, Inf, NaN, Inf, 0.0)
    end

    @testset "Frozen pair likelihoods and result shape" begin
        c = (gaussian_y = [0.0, 0.0], gaussian_mu = zeros(2),
             gaussian_sigma = ones(2), binary_y = [0.0, 1.0], binary_p = fill(0.5, 2))
        ll, n = D._assoc_loglik_for(:gaussian_bernoulli, c)
        @test n == 2
        @test ll(0.0) ≈ -log(2π) + 2log(0.5)
        @test ll(0.4) ≈ ll(-0.4)
        for change in ((gaussian_mu = [0.0],), (gaussian_y = [NaN, 0.0],),
                       (gaussian_sigma = [0.0, 1.0],), (gaussian_sigma = [Inf, 1.0],),
                       (binary_y = [0.0],), (binary_p = [0.5, 1.2],),
                       (binary_y = [0.0, 0.5],))
            @test_throws ArgumentError D._assoc_loglik_gaussian_bernoulli(0.0, merge(c, change))
        end
        ep = (lower = [-Inf, -Inf], upper = [0.0, 0.0])
        cn = (gaussian_y = zeros(2), gaussian_mu = zeros(2), gaussian_sigma = ones(2), nb_endpoints = ep)
        @test D._assoc_loglik_gaussian_nbinom2(0.0, cn) ≈ ll(0.0)
        short = (lower = [-Inf], upper = [0.0])
        @test_throws ArgumentError D._assoc_loglik_gaussian_nbinom2(0.0, merge(cn, (nb_endpoints = short,)))
        @test_throws ArgumentError D._assoc_loglik_rectangle(0.0, (e1 = ep, e2 = short))
        @test D._assoc_loglik_rectangle(0.0, (e1 = short, e2 = short)) ≈ log(0.25) atol=1e-9
        makepair(comp; coef = [0.0], n = 1) = D.PairAssociation(:bernoulli_bernoulli,
            coef, ["(Intercept)"], 0.0, log(0.25), [NaN], [NaN], false, false, n, comp)
        a = makepair((e1 = short, e2 = short))
        summary = D.association(a)
        @test summary.alpha == 0.0
        @test summary.nobs == 1
        @test isnan(summary.score) && isnan(summary.curvature)
        @test occursin("conditional", summary.uncertainty)
        diag = D.integration_diagnostics(a)
        @test only(diag.probability) ≈ 0.25 atol=1e-9
        @test diag.worst_relative_error == only(diag.relative_error)
        @test D.integration_diagnostics(makepair(nothing)) === nothing
        @test_throws ArgumentError D.integration_diagnostics(makepair((e1 = ep, e2 = short)))
        @test_throws ArgumentError D.integration_diagnostics(makepair((e1 = short, e2 = short); n = 2))
        @test_throws ArgumentError D.association(makepair(nothing; coef = Float64[]))
    end

    @testset "Lognormal masks, transformations and observed cells" begin
        y1 = [1.0, NaN, exp(2.0)]
        y2 = [exp(1.0), 2.0, NaN]
        m1 = BitVector([true, false, true])
        m2 = BitVector([true, true, false])
        data = (a = copy(y1), b = copy(y2), x = [4, 5, 6])
        @test D._check_positive_response(y1, m1, :a) === nothing
        @test D._check_positive_response(Union{Missing, Float64}[1.0, missing], [true, false], :a) === nothing
        @test D._check_lognormal_pair(y1, y2, m1, m2, :a, :b) === nothing
        logged = D._with_logged_responses(data, :a, :b, y1, y2, m1, m2)
        @test logged.a[[1, 3]] ≈ [0.0, 2.0]
        @test logged.b[1:2] ≈ [1.0, log(2.0)]
        @test isnan(logged.a[2]) && isnan(logged.b[3])
        @test logged.x === data.x
        @test isequal(data.a, y1) && isequal(data.b, y2)
        for bad in (0.0, -1.0, Inf, -Inf, NaN, missing)
            @test_throws ArgumentError D._check_positive_response([bad], [true], :a)
        end
        # Unobserved (missing or zero-weight) rows are not read.
        @test D._check_positive_response([Inf], [false], :a) === nothing
        @test_throws ArgumentError D._check_positive_response([1.0], Bool[], :a)
        @test_throws ArgumentError D._check_positive_response([1.0], [1], :a)
        @test_throws ArgumentError D._check_positive_response(ones(2, 1), trues(2), :a)
        @test_throws ArgumentError D._check_lognormal_pair([1.0], [1.0, 2.0], [true], trues(2), :a, :b)
        @test_throws ArgumentError D._check_lognormal_pair([1.0, NaN], [NaN, 1.0], [true, false], [false, true], :a, :b)
        @test_throws ArgumentError D._with_logged_responses(data, :a, :a, y1, y2, m1, m2)
        @test_throws ArgumentError D._with_logged_responses(data, :a, :absent, y1, y2, m1, m2)
        @test_throws ArgumentError D._with_logged_responses((a = [1.0], b = y2), :a, :b, y1, y2, m1, m2)
    end

    @testset "Shared bivariate draw parameter contracts" begin
        mu = zeros(3)
        sigma = ones(3)
        rho = [-0.9, 0.0, 0.9]
        nu = [2.01, 8.0, 1e16]
        check(a = mu, b = mu, c = sigma, d = sigma, e = rho; df = nothing) =
            D._check_bivariate_draw_inputs(a, b, c, d, e; nu = df)
        @test check() === nothing
        @test check(; df = nu) === nothing
        @test_throws ArgumentError check(zeros(2))
        @test_throws ArgumentError check(mu, zeros(3, 1))
        @test_throws ArgumentError check(mu, mu, ones(2))
        @test_throws ArgumentError check(mu, mu, sigma, ones(2))
        @test_throws ArgumentError check(mu, mu, sigma, sigma, zeros(2))
        @test_throws ArgumentError check(; df = [8.0])
        @test_throws ArgumentError check(; df = 8.0)
        @test_throws ArgumentError D._check_bivariate_draw_inputs(Float64[], Float64[], Float64[], Float64[], Float64[])
        for bad in (NaN, Inf, -Inf)
            @test_throws ArgumentError check([bad, 0.0, 0.0])
            @test_throws ArgumentError check(mu, [0.0, bad, 0.0])
        end
        for bad in (NaN, Inf, -Inf, 0.0, -0.5)
            @test_throws ArgumentError check(mu, mu, [bad, 1.0, 1.0])
            @test_throws ArgumentError check(mu, mu, sigma, [1.0, bad, 1.0])
        end
        for bad in (NaN, Inf, -Inf, -1.0, 1.0, -1.1, 1.1)
            @test_throws ArgumentError check(mu, mu, sigma, sigma, [bad, 0.0, 0.0])
        end
        @test check(; df = [2.0, 8.0, 8.0]) === nothing
        for bad in (NaN, Inf, -Inf, 1.9, 1.0, -1.0)
            @test_throws ArgumentError check(; df = [bad, 8.0, 8.0])
        end
    end

    @testset "Bivariate correlation integer overflow" begin
        mu = zeros(2)
        sigma = ones(2)
        rho = [typemin(Int), 0]
        @test_throws ArgumentError D._check_bivariate_draw_inputs(mu, mu, sigma, sigma, rho)
        @test_throws ArgumentError D._check_bivariate_draw_inputs(mu, mu, sigma, sigma, rho; nu = fill(5.0, 2))
        @test D._check_bivariate_draw_inputs(mu, mu, sigma, sigma, zeros(Int, 2)) === nothing
    end

    @testset "Student-t designs preserve partial response rows" begin
        y1 = [1.0, NaN, -2.0]
        y2 = [0.0, 3.0, NaN]
        X = ones(3, 1)
        designs = (mu1 = X, mu2 = X, sigma1 = X, sigma2 = X, nu = X, rho12 = X)
        @test D._check_bivariate_student_design(y1, y2, designs) === nothing
        @test D._check_bivariate_student_design(y1, y2, merge(designs, (mu1 = zeros(3, 0),))) === nothing
        @test_throws ArgumentError D._check_bivariate_student_design(y1, y2[1:2], designs)
        @test_throws ArgumentError D._check_bivariate_student_design(reshape(y1, 3, 1), y2, designs)
        @test_throws ArgumentError D._check_bivariate_student_design(Float64[], Float64[], designs)
        @testset "Student-t missing-cell representations" begin
            y1_missing = Union{Missing, Float64}[1.0, missing, 3.0]
            y2_missing = Union{Missing, Float64}[1.0, 2.0, missing]
            y2_nan = [1.0, 2.0, NaN]
            @test D._check_bivariate_student_design(y1_missing, y2_nan, designs) === nothing
            @test D._check_bivariate_student_design(y1, y2_missing, designs) === nothing
            @test D._check_bivariate_student_design(y1_missing, y2_missing, designs) === nothing
            @test D._check_bivariate_student_design([missing, 0.0, 1.0], y2, designs) === nothing
            @test D._check_bivariate_student_design(y1, [missing, 0.0, 1.0], designs) === nothing
            @test_throws ArgumentError D._check_bivariate_student_design([1.0, Inf, 3.0], y2_nan, designs)
            @test_throws ArgumentError D._check_bivariate_student_design(y1_missing, [1.0, -Inf, 3.0], designs)
            @test D._check_bivariate_student_design([1.0, Inf, 3.0], y2_nan, designs;
                                                    w = [1.0, 0.0, 1.0]) === nothing
        end
        for bad in (Inf, -Inf, nothing, "invalid")
            @test_throws ArgumentError D._check_bivariate_student_design([bad, 0.0, 1.0], y2, designs)
            @test_throws ArgumentError D._check_bivariate_student_design(y1, [bad, 0.0, 1.0], designs)
        end
        for name in keys(designs)
            for invalid in (ones(2, 1), ones(3))
                changed = merge(designs, NamedTuple{(name,)}((invalid,)))
                @test_throws ArgumentError D._check_bivariate_student_design(y1, y2, changed)
            end
        end
        # A predictor on a row with both responses missing is never used.
        rng = Random.Xoshiro(20270101)
        x = randn(rng, 40); a = 1 .+ 0.5 .* x .+ randn(rng, 40); b = randn(rng, 40)
        a1 = Vector{Union{Missing,Float64}}(a); b1 = Vector{Union{Missing,Float64}}(b)
        a1[1] = missing; b1[1] = missing
        f = D.bf(mu1 = D.@formula(a ~ x), mu2 = D.@formula(b ~ x))
        include_missing = D.miss_control(response = "include")
        xn = copy(x); xn[1] = NaN
        fit = D.drm(f, D.Student(); data = (a = a1, b = b1, x = xn), missing = include_missing)
        @test isfinite(D.loglik(fit))
        @test_throws ArgumentError D.drm(f, D.Student(); data = (; a, b, x = xn))
        for name in (:sigma1, :sigma2, :nu)
            changed = merge(designs, NamedTuple{(name,)}((zeros(3, 0),)))
            @test_throws ArgumentError D._check_bivariate_student_design(y1, y2, changed)
        end
    end

    @testset "Gaussian meta random-component guards" begin
        y = [1.0, 2.0, 3.0, 4.0]
        X = ones(4, 1)
        vv = fill(0.1, 4)
        nm = ["(Intercept)"]
        check_component(c) = D._fit_meta_gaussian_re(D.Gaussian(), y, X, X, vv, [c], nm, nm, 1e-6)
        @test_throws ArgumentError check_component((ones(Int, 4), true, nothing, :g))
        @test_throws ArgumentError check_component(([1, 1, 2, 3], 2, nothing, :g))
        @test_throws ArgumentError check_component(([1, 1, 2, 2], 2, ones(2, 1), :g))
        @test_throws ArgumentError check_component(([1, 1, 2, 2], 2, [1.0 0.0; NaN 1.0], :g))
    end

    @testset "Gaussian meta-analysis input and known-variance contracts" begin
        rng = Random.Xoshiro(20261225)
        y = randn(rng, 5)
        X = hcat(ones(5), collect(1.0:5.0))
        S = ones(5, 1)
        v = [0.0, 0.1, 0.2, 0.05, 0.3]
        tol = 1e-8
        checkmeta(a = y, b = X, c = S, d = v, t = tol; w = nothing) =
            D._check_meta_gaussian_inputs(a, b, c, d, t; prior_w = w)
        @test D.meta_V(v) === v
        @test checkmeta() === nothing
        @test checkmeta(y, X, S, zeros(5)) === nothing
        @test checkmeta(; w = [0, 1, 2, 0, 1]) === nothing
        @test checkmeta(; w = fill(0.5, 5)) === nothing
        @test checkmeta(view(y, :), view(X, :, :), view(S, :, :), view(v, :)) === nothing
        @test checkmeta(y, zeros(5, 0)) === nothing
        @test_throws ArgumentError checkmeta(Float64[])
        @test_throws ArgumentError checkmeta([1.0])
        @test_throws ArgumentError checkmeta(reshape(y, 5, 1))
        @test_throws ArgumentError checkmeta(y, ones(4, 2))
        @test_throws ArgumentError checkmeta(y, ones(5))
        @test_throws ArgumentError checkmeta(y, X, ones(4, 1))
        @test_throws ArgumentError checkmeta(y, X, zeros(5, 0))
        @test_throws ArgumentError checkmeta(y, X, S, v[1:4])
        @test_throws ArgumentError checkmeta(y, X, S, reshape(v, 5, 1))
        @test_throws ArgumentError checkmeta(y, X, S, nothing)
        for bad in (Inf, -Inf, NaN, missing)
            @test_throws ArgumentError checkmeta([bad, 1.0, 2.0, 3.0, 4.0])
            @test_throws ArgumentError checkmeta(y, fill(bad, 5, 2))
            @test_throws ArgumentError checkmeta(y, X, fill(bad, 5, 1))
        end
        for bad in (-1.0, Inf, -Inf, NaN, missing)
            @test_throws Union{ArgumentError,DomainError} checkmeta(y, X, S, [bad, 0.0, 0.0, 0.0, 0.0])
        end
        @test checkmeta(y, X, S, v, 0.0) === nothing
        for bad in (-1.0, Inf, -Inf, NaN, nothing)
            @test_throws ArgumentError checkmeta(y, X, S, v, bad)
        end
        for w in (ones(4), ones(6), ones(5, 1), zeros(5), fill(-1.0, 5),
                  fill(NaN, 5), fill(Inf, 5), fill(missing, 5), fill(floatmax(Float64), 5))
            @test_throws ArgumentError checkmeta(; w = w)
        end
        # Exercise the actual fitting entry points only on invalid inputs;
        # these calls must stop before an optimizer or factorization runs.
        fitmeta(a, b, c, d, t; w = nothing) = D._fit_meta_gaussian(
            D.Gaussian(), a, b, c, d, ["(Intercept)", "x"], ["(Intercept)"], t; prior_w = w)
        @test_throws ArgumentError fitmeta(y, X, S, v, NaN)
        @test_throws ArgumentError fitmeta(y, X, S, v, tol; w = ones(4))
        @test_throws ArgumentError fitmeta(y, X, S, v[1:4], tol)
        @test_throws ArgumentError fitmeta(y, X[1:4, :], S, v, tol)
        @test_throws ArgumentError fitmeta(fill(Inf, 5), X, S, v, tol)
        @test_throws Union{ArgumentError,DomainError} fitmeta(y, X, S, fill(-1.0, 5), tol)
        fitre(comps; variance = v, t = tol) = D._fit_meta_gaussian_re(
            D.Gaussian(), y, X, S, variance, comps, ["(Intercept)", "x"], ["(Intercept)"], t)
        idx = [1, 1, 2, 2, 2]
        @test_throws ArgumentError fitre([(idx, 2, nothing, :g)]; t = Inf)
        @test_throws ArgumentError fitre([(idx, 2, nothing, :g)]; variance = v[1:4])
        @test_throws ArgumentError fitre([([1, 2], 2, nothing, :g)])
        @test_throws ArgumentError fitre([([1, 1, 2, 2, 3], 2, nothing, :g)])
        @test_throws ArgumentError fitre([([0, 1, 2, 2, 2], 2, nothing, :g)])
        @test_throws ArgumentError fitre([(idx, 0, nothing, :g)])
        @test_throws ArgumentError fitre([(idx, 2, ones(1, 1), :g)])
        @test_throws ArgumentError fitre([(idx, 2, fill(NaN, 2, 2), :g)])
        @test_throws ArgumentError fitre([(idx, 2, nothing)])
    end
end

end # module TestBivariateMetaAssociateGuardsW14A
