using Test
using Random: Xoshiro
using DRModels
using StatsModels: @formula
import Distributions

@testset "jo_integration_diagnostics: staged latent-normal integration parity" begin
    rng = Xoshiro(13782026)
    n = 120
    eta_true = 0.5
    normal = Distributions.Normal()

    # Stratify a bivariate standard normal in polar coordinates. Each ring has
    # twelve equally spaced angles and an independent seeded rotation. Rotating
    # the second projection by pi/3 gives latent correlation 1/2 and an exact
    # balanced Bernoulli contingency table within each covariate group. This
    # also supplies an independent analytic oracle for rectangle probabilities.
    x = repeat([-1.0, 1.0]; inner = 60)
    radial_p = ((1:5) .- 0.5) ./ 5
    radius = repeat(sqrt.(-2 .* log.(radial_p)); inner = 12, outer = 2)
    offsets = (0.1 .+ 0.8 .* rand(rng, 10)) .* (pi / 6)
    theta = repeat(collect(0:11) .* (pi / 6), 10) .+
            repeat(offsets; inner = 12)
    z1 = radius .* cos.(theta)
    z2 = radius .* cos.(theta .- pi / 3)

    y1 = 0.4 .+ 0.65 .* x .+ z1
    y2 = -0.2 .+ 0.45 .* x .+ 1.2 .* z2
    b1 = Float64.(z1 .> 0)
    b2 = Float64.(z2 .> 0)
    mu1 = exp.(1.1 .+ 0.4 .* x)
    mu2 = exp.(1.2 .- 0.35 .* x)
    size_nb = 1.5
    c1 = Float64.([Distributions.quantile(
        Distributions.NegativeBinomial(size_nb, size_nb / (size_nb + mu1[i])),
        Distributions.cdf(normal, z1[i])) for i in 1:n])
    c2 = Float64.([Distributions.quantile(
        Distributions.NegativeBinomial(size_nb, size_nb / (size_nb + mu2[i])),
        Distributions.cdf(normal, z2[i])) for i in 1:n])
    p1 = Float64.([rand(rng, Distributions.Poisson(m)) for m in mu1])
    p2 = Float64.([rand(rng, Distributions.Poisson(m)) for m in mu2])
    data = (; x, y1, y2, b1, b2, c1, c2, p1, p2)
    original_data = deepcopy(data)

    @test count(==(1.0), b1) == n ÷ 2
    @test count(==(1.0), b2) == n ÷ 2
    @test count(identity, b1 .== b2) == 2 * n ÷ 3

    fg1 = drm(bf(@formula(y1 ~ x), @formula(sigma ~ 1)),
              DRModels.Gaussian(); data = data)
    fg2 = drm(bf(@formula(y2 ~ x), @formula(sigma ~ 1)),
              DRModels.Gaussian(); data = data)
    fb1 = drm(bf(@formula(b1 ~ x)), DRModels.Binomial(); data = data)
    fb2 = drm(bf(@formula(b2 ~ x)), DRModels.Binomial(); data = data)
    fb2_intercept = drm(bf(@formula(b2 ~ 1)), DRModels.Binomial(); data = data)
    fc1 = drm(bf(@formula(c1 ~ x), @formula(sigma ~ 1)),
              DRModels.NegBinomial2(); data = data)
    fc2 = drm(bf(@formula(c2 ~ x), @formula(sigma ~ 1)),
              DRModels.NegBinomial2(); data = data)
    fp1 = drm(bf(@formula(p1 ~ x)), DRModels.Poisson(); data = data)
    fp2 = drm(bf(@formula(p2 ~ x)), DRModels.Poisson(); data = data)

    # Snapshot the response, fitted mean and (where present) fitted scale
    # actually consumed by the staged association margin extractors.
    margin_state(f) = (response = f.obs[:mu], mean = f.means[:mu],
                       scale = haskey(f.scales, :sigma) ? f.scales[:sigma] : nothing)
    margins = (fg1, fg2, fb1, fb2, fb2_intercept, fc1, fc2, fp1, fp2)
    original_margins = deepcopy(map(margin_state, margins))

    @testset "unreviewed classes are rejected before integration" begin
        # Gaussian-Gaussian belongs to biv_gaussian, not associate_pairs.
        # Poisson is not a reviewed staged margin. Neither case has a staged
        # PairAssociation on which integration_diagnostics could be called.
        @test_throws ArgumentError associate_pairs(fg1, fg2; kernel = latent_normal())
        @test_throws ArgumentError associate_pairs(fg1, fp1; kernel = latent_normal())
        @test_throws ArgumentError associate_pairs(fp1, fp2; kernel = latent_normal())
    end

    check_summary = function (a, expected_class)
        s = association(a)
        @test s.pair_class === expected_class
        @test s.nobs == n
        @test isfinite(s.eta)
        @test -1 < s.eta < 1
        @test isapprox(s.eta, eta_true; atol = 0.15)
        @test isfinite(s.alpha)
        @test isfinite(s.loglik)
        @test isfinite(s.score)
        @test isfinite(s.curvature)
        @test s.curvature < 0
        @test !s.near_boundary
        @test occursin("conditional", s.uncertainty)
        @test occursin("frozen", s.uncertainty)
        return s
    end

    @testset "observed Gaussian latent: closed-form conditional probabilities" begin
        # A non-Gaussian partner alone does not require quadrature. The
        # Gaussian latent is observed, leaving a univariate conditional CDF
        # or interval probability, respectively.
        for (f2, cls) in ((fb2, :gaussian_bernoulli),
                          (fc2, :gaussian_nbinom2))
            @testset "$cls" begin
                a = associate_pairs(fg1, f2; kernel = latent_normal())
                before = check_summary(a, cls)
                @test integration_diagnostics(a) === nothing
                @test !isempty(strip(sprint(show, a; context = :limit => true)))
                @test sprint(show, integration_diagnostics(a)) == "nothing"
                @test integration_diagnostics(a) === nothing
                @test isequal(association(a), before)
            end
        end
    end

    endpoint_state(a) = (a.components.e1.lower, a.components.e1.upper,
                         a.components.e2.lower, a.components.e2.upper)
    expected_fields = (:probability, :abs_error, :relative_error,
                       :worst_relative_error)

    @testset "both-censored classes: exact rectangle diagnostic contract" begin
        for (f1, f2, cls) in ((fb1, fb2, :bernoulli_bernoulli),
                              (fb1, fc2, :bernoulli_nbinom2),
                              (fc1, fc2, :nbinom2_nbinom2))
            @testset "$cls" begin
                a = associate_pairs(f1, f2; kernel = latent_normal())
                before = check_summary(a, cls)
                original_endpoints = deepcopy(endpoint_state(a))
                d = integration_diagnostics(a)
                @test d isa NamedTuple
                @test keys(d) == expected_fields

                for values in (d.probability, d.abs_error, d.relative_error)
                    @test values isa Vector{Float64}
                    @test length(values) == n
                    @test all(isfinite, values)
                end
                @test all(v -> 0 < v <= 1, d.probability)
                @test all(e -> e >= 0, d.abs_error)
                @test all(e -> e >= 0, d.relative_error)
                @test d.relative_error == d.abs_error ./ d.probability
                @test d.worst_relative_error isa Float64
                @test isfinite(d.worst_relative_error)
                @test d.worst_relative_error == maximum(d.relative_error)
                @test 0 <= d.worst_relative_error < 1e-6

                # The rectangle likelihood sums exactly these rowwise log
                # probabilities, evaluated at the fitted latent correlation.
                @test isapprox(sum(log, d.probability), before.loglik;
                               rtol = 1e-9, atol = 1e-9)

                if cls === :bernoulli_bernoulli
                    # For two balanced binary margins, the bivariate normal
                    # orthant identity is independent of the QuadGK routine.
                    @test all(v -> isapprox(v, 0.5; atol = 1e-7), fb1.means[:mu])
                    @test all(v -> isapprox(v, 0.5; atol = 1e-7), fb2.means[:mu])
                    correction = asin(before.eta) / (2 * pi)
                    expected = ifelse.(b1 .== b2, 0.25 + correction,
                                      0.25 - correction)
                    @test all(isapprox.(d.probability, expected; atol = 5e-7))
                    @test isapprox(before.eta, eta_true; atol = 1e-4)
                end

                # Printing and repeated extraction must preserve both the fit
                # and its endpoints. Each extraction owns its result vectors.
                @test !isempty(strip(sprint(show, a; context = :limit => true)))
                rendered = sprint(show, d; context = :limit => true)
                for field in expected_fields
                    @test occursin(string(field), rendered)
                end
                again = integration_diagnostics(a)
                @test isequal(again, d)
                @test again.probability !== d.probability
                @test again.abs_error !== d.abs_error
                @test again.relative_error !== d.relative_error
                @test isequal(endpoint_state(a), original_endpoints)
                @test isequal(association(a), before)
            end
        end
    end

    @testset "equivalent frozen marginal specifications preserve integration path" begin
        # Integration is selected by censoring class, not by a marginal-mode
        # keyword or a method field. The balanced fixture makes the fitted
        # intercept-only and covariate Bernoulli means equivalent.
        @test all(isapprox.(fb2.means[:mu], fb2_intercept.means[:mu];
                            atol = 1e-7))
        for (f1, cls) in ((fg1, :gaussian_bernoulli),
                          (fb1, :bernoulli_bernoulli))
            @testset "$cls" begin
                ax = associate_pairs(f1, fb2; kernel = latent_normal())
                a0 = associate_pairs(f1, fb2_intercept; kernel = latent_normal())
                sx = association(ax)
                s0 = association(a0)
                @test sx.pair_class === s0.pair_class === cls
                @test isapprox(sx.eta, s0.eta; atol = 1e-5)
                @test isapprox(sx.loglik, s0.loglik; atol = 1e-5)
                dx = integration_diagnostics(ax)
                d0 = integration_diagnostics(a0)
                if cls === :gaussian_bernoulli
                    @test dx === nothing
                    @test d0 === nothing
                else
                    @test dx isa NamedTuple
                    @test d0 isa NamedTuple
                    @test keys(dx) == keys(d0) == expected_fields
                    @test all(isapprox.(dx.probability, d0.probability;
                                        atol = 1e-5))
                    @test 0 <= dx.worst_relative_error < 1e-6
                    @test 0 <= d0.worst_relative_error < 1e-6
                end
            end
        end
    end

    @testset "input data and frozen margins remain unchanged" begin
        @test isequal(data, original_data)
        for (fit, original) in zip(margins, original_margins)
            @test isequal(margin_state(fit), original)
        end
    end
end
