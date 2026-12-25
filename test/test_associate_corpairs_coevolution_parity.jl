# Value-level parity contracts for ft_associate_pairs, ft_corpairs and
# bx_coevolution_summary. All random fixtures use local, independent streams.
using Test
using DRModels
using Random: Xoshiro
using LinearAlgebra: Diagonal, Symmetric, cholesky, diag, isposdef, issymmetric
import Distributions

@testset "Association, residual correlation and coevolution parity" begin
    # Give each column exactly zero empirical mean and unit ML variance, with
    # zero empirical cross-covariances. This removes sampling noise from the
    # residual-correlation targets without removing variation in the data.
    function standardized_columns(rng, n, p)
        z = randn(rng, n, p)
        z .-= sum(z; dims = 1) ./ n
        return z / cholesky(Symmetric((z' * z) / n)).U
    end

    function check_noncoevolution(fit)
        @test_throws ErrorException DRModels.coevolution_vc(fit)
        @test_throws ErrorException DRModels.coevolution_cor(fit)
        @test_throws ErrorException DRModels.coevolution_summary(fit)
    end

    @testset "ft_associate_pairs — frozen-margin latent-normal association" begin
        rng = Xoshiro(2026122301)
        n = 128
        x = repeat(collect(range(-1.0, 1.0; length = n ÷ 8)); inner = 8)

        # Within every x stratum the Gaussian residual is balanced at ±1,
        # and the Bernoulli margin has four successes in eight observations.
        # P(b=1 | z1=+1) = 3/4 and P(b=1 | z2=+1) = 1/4. Consequently the
        # conditional-normal likelihood has an independently known optimum:
        # Phi(eta / sqrt(1-eta^2)) = 3/4 or 1/4, respectively.
        z1 = repeat([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], n ÷ 8)
        z2 = repeat([1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0], n ÷ 8)
        b = repeat([0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0], n ÷ 8)
        y1 = 0.3 .+ 0.7 .* x .+ 0.8 .* z1
        y2 = -0.2 .+ 0.4 .* x .+ 0.6 .* z2
        counts = [rand(rng, Distributions.Poisson(exp(1.1 + 0.35 * xi))) for xi in x]
        data = (; x, y1, y2, b, counts)

        fg1 = drm(bf(@formula(y1 ~ x), @formula(sigma ~ 1)),
                  DRModels.Gaussian(); data = data)
        fg2 = drm(bf(@formula(y2 ~ x), @formula(sigma ~ 1)),
                  DRModels.Gaussian(); data = data)
        fb = drm(bf(@formula(b ~ x)), DRModels.Binomial(); data = data)
        fp = drm(bf(@formula(counts ~ x)), DRModels.Poisson(); data = data)
        kernel = latent_normal()

        @testset "unsupported Gaussian–Gaussian and Gaussian–Poisson classes" begin
            # These are explicitly outside the five admitted pair classes.
            # Neither argument order should silently select another likelihood.
            @test_throws ArgumentError associate_pairs(fg1, fg2; kernel = kernel)
            @test_throws ArgumentError associate_pairs(fg2, fg1; kernel = kernel)
            @test_throws ArgumentError associate_pairs(fg1, fp; kernel = kernel)
            @test_throws ArgumentError associate_pairs(fp, fg1; kernel = kernel)
        end

        q = Distributions.quantile(Distributions.Normal(), 0.75)
        eta_target = q / sqrt(1 + q^2)
        for (label, fg, target) in (("positive", fg1, eta_target),
                                    ("negative", fg2, -eta_target))
            @testset "Gaussian–Bernoulli: $label association" begin
                a = associate_pairs(fg, fb; kernel = kernel)
                reversed = associate_pairs(fb, fg; kernel = kernel)
                s = association(a)
                sr = association(reversed)

                for (result, report) in ((a, s), (reversed, sr))
                    @test report.pair_class === :gaussian_bernoulli
                    @test report.nobs == n
                    @test result.nobs == report.nobs
                    @test report.eta == result.eta
                    @test -1 < report.eta < 1
                    @test report.eta ≈ target atol = 0.01
                    @test length(result.coefficients) == 1
                    @test result.eta ≈ 0.999999 * tanh(only(result.coefficients)) atol = 1e-12
                    @test isfinite(result.loglik)

                    # PairAssociation exposes optimum diagnostics rather than
                    # a converged flag. Curvature is that of the log likelihood.
                    @test report.score == only(result.score)
                    @test report.curvature == only(result.curvature)
                    @test abs(report.score) < 1e-3
                    @test isfinite(report.curvature)
                    @test report.curvature < 0
                    @test report.near_boundary === false
                    @test report.multistart_disagreement === false
                end

                @test sr.eta ≈ s.eta atol = 1e-8
                @test reversed.loglik ≈ a.loglik atol = 1e-8
                @test reversed.coefficients ≈ a.coefficients atol = 1e-8
            end
        end

        @testset "mismatched observation counts on an admitted pair" begin
            short_data = (; x = x[1:end-8], b = b[1:end-8])
            fb_short = drm(bf(@formula(b ~ x)), DRModels.Binomial(); data = short_data)
            @test_throws ArgumentError associate_pairs(fg1, fb_short; kernel = kernel)
            @test_throws ArgumentError associate_pairs(fb_short, fg1; kernel = kernel)
        end

        @testset "univariate fits have no coevolution covariance" begin
            check_noncoevolution(fg1)
        end
    end

    # Extract the rho12 block by its formula parameter label. For a flat
    # coefficient vector, the two mean models contribute two coefficients
    # each, followed by the two intercept-only log scales and then rho12.
    function rho_coefficients(fit, p)
        coefficients = DRModels.coef(fit)
        if coefficients isa AbstractVector{<:Real}
            @test length(coefficients) == 6 + p
            return coefficients[(end-p+1):end]
        end
        block = only(value for (parameter, value) in pairs(coefficients)
                     if string(parameter) == "rho12")
        if block isa Real
            return [block]
        elseif block isa AbstractDict || block isa NamedTuple
            intercept = only(value for (term, value) in pairs(block) if string(term) != "x")
            p == 1 && return [intercept]
            slope = only(value for (term, value) in pairs(block) if string(term) == "x")
            return [intercept, slope]
        end
        return collect(block)
    end

    # Compare the actual fitted column, including observation order, without
    # depending on a plotting-table column spelling or a particular container.
    function check_corpairs_data(fit, expected)
        table = DRModels.corpairs_data(fit)
        if table isa AbstractVector{<:Real}
            @test table == expected
        elseif table isa AbstractVector{<:NamedTuple}
            @test length(table) == length(expected)
            @test any(k -> isequal([row[k] for row in table], expected), keys(first(table)))
        else
            columns = if table isa AbstractDict || table isa NamedTuple || table isa Tuple
                values(table)
            else
                (getproperty(table, k) for k in propertynames(table))
            end
            @test any(column -> isequal(column, expected), columns)
        end
    end

    @testset "ft_corpairs — fitted between-response correlations" begin
        n = 128
        x = repeat([-1.0, 1.0], n ÷ 2)
        cases = (("Gaussian, positive constant", DRModels.Gaussian(), false, false, 0.60, 0.60),
                 ("Gaussian, sign-changing rho12 ~ x", DRModels.Gaussian(), true, false, -0.50, 0.70),
                 ("LogNormal, negative constant", DRModels.LogNormal(), false, true, -0.55, -0.55))

        for (case_number, (label, family, varying, logscale, low, high)) in enumerate(cases)
            @testset "$label" begin
                rng = Xoshiro(2026122310 + case_number)
                z = zeros(n, 2)
                # Exact residual moments separately at each design point make
                # both the constant and varying rho12 targets identifiable.
                z[1:2:end, :] .= standardized_columns(rng, n ÷ 2, 2)
                z[2:2:end, :] .= standardized_columns(rng, n ÷ 2, 2)
                truth = ifelse.(x .< 0, low, high)
                u1 = 0.3 .+ 0.45 .* x .+ 0.45 .* z[:, 1]
                u2 = -0.1 .+ 0.25 .* x .+ 0.55 .* (truth .* z[:, 1] .+
                     sqrt.(1 .- truth .^ 2) .* z[:, 2])
                y1 = logscale ? exp.(u1) : u1
                y2 = logscale ? exp.(u2) : u2
                rho_formula = varying ? (@formula(rho12 ~ x)) : (@formula(rho12 ~ 1))
                model = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
                           sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
                           rho12 = rho_formula)
                fit = drm(model, family; data = (; y1, y2, x))
                fitted_rho = corpairs(fit)

                @test fitted_rho isa Vector{Float64}
                @test length(fitted_rho) == n
                @test all(isfinite, fitted_rho)
                @test all(-1 .< fitted_rho .< 1)
                @test all(sign.(fitted_rho) .== sign.(truth))
                @test maximum(abs.(fitted_rho .- truth)) < 0.01
                check_corpairs_data(fit, fitted_rho)

                p = varying ? 2 : 1
                beta = rho_coefficients(fit, p)
                @test length(beta) == p
                @test all(isfinite, beta)
                eta = varying ? (beta[1] .+ beta[2] .* x) : fill(beta[1], n)
                # Allow the one-part-per-million guard on the inverse link.
                @test maximum(abs.(fitted_rho .- tanh.(eta))) < 1.1e-6
                if varying
                    @test beta[2] > 0
                    @test all(fitted_rho[1:2:end] .< 0)
                    @test all(fitted_rho[2:2:end] .> 0)
                    @test all(isapprox.(fitted_rho[1:2:end], fitted_rho[1]; atol = 1e-12))
                    @test all(isapprox.(fitted_rho[2:2:end], fitted_rho[2]; atol = 1e-12))
                    @test fitted_rho[2] - fitted_rho[1] > 1.0
                else
                    @test all(isapprox.(fitted_rho, fitted_rho[1]; atol = 1e-12))
                    @test sign(only(beta)) == sign(low)
                end

                # A residual rho12 is not an among-species four-axis covariance.
                check_noncoevolution(fit)
            end
        end
    end

    @testset "bx_coevolution_summary — q=4 phylogenetic location–scale fit" begin
        rng = Xoshiro(2026122320)
        nspecies = 16
        replicates = 8
        n = nspecies * replicates
        labels = ["s$i" for i in 1:nspecies]
        species = repeat(labels; inner = replicates)

        # Pair adjacent nodes at each level to build a balanced 16-tip
        # Newick tree with unit branch lengths and matching species labels.
        nodes = copy(labels)
        while length(nodes) > 1
            nodes = ["($(nodes[i]):1,$(nodes[i + 1]):1)"
                     for i in 1:2:length(nodes)]
        end
        newick_str = only(nodes) * ";"

        # Normalized Brownian shared-path covariance for simulation only.
        # Each root-to-tip path has four unit-length branches, and each
        # shared branch contributes one quarter of the marginal variance.
        phy_cov = [0.25 * ((i-1) ÷ 8 == (j-1) ÷ 8) +
                   0.25 * ((i-1) ÷ 4 == (j-1) ÷ 4) +
                   0.25 * ((i-1) ÷ 2 == (j-1) ÷ 2) +
                   0.25 * (i == j) for i in 1:nspecies, j in 1:nspecies]
        @test issymmetric(phy_cov)
        @test isposdef(Symmetric(phy_cov))
        @test diag(phy_cov) == ones(nspecies)

        # Full-rank, moderately correlated species effects. Both log scales
        # vary appreciably, and all four axes have independent innovations.
        loading = [0.90  0.00  0.00  0.00;
                   0.32  0.85  0.00  0.00;
                   0.10 -0.08  0.52  0.00;
                  -0.08  0.10  0.15  0.50]
        effects = cholesky(Symmetric(phy_cov)).L *
                  standardized_columns(rng, nspecies, 4) * loading'

        # Simulate paired responses with species-specific means and scales
        # and a common within-species residual correlation.
        x = zeros(n)
        y1 = zeros(n)
        y2 = zeros(n)
        residual_rho = 0.20
        for g in 1:nspecies
            rows = ((g-1) * replicates + 1):(g * replicates)
            z = standardized_columns(rng, replicates, 3)
            xg = z[:, 1]
            e1 = z[:, 2]
            e2 = residual_rho .* e1 .+ sqrt(1 - residual_rho^2) .* z[:, 3]
            mu1 = 0.35 .+ 0.40 .* xg .+ effects[g, 1]
            mu2 = -0.20 .+ 0.30 .* xg .+ effects[g, 2]
            sd1 = exp(-0.85 + effects[g, 3])
            sd2 = exp(-0.70 + effects[g, 4])
            x[rows] .= xg
            y1[rows] .= mu1 .+ sd1 .* e1
            y2[rows] .= mu2 .+ sd2 .* e2
        end

        model = bf(mu1 = @formula(y1 ~ x + phylo(1 | species)),
                   mu2 = @formula(y2 ~ x + phylo(1 | species)),
                   sigma1 = @formula(sigma1 ~ 1 + phylo(1 | species)),
                   sigma2 = @formula(sigma2 ~ 1 + phylo(1 | species)),
                   rho12 = @formula(rho12 ~ 1))
        fit = drm(model, DRModels.Gaussian(); data = (; y1, y2, x, species), tree = newick_str)
        components = DRModels.coevolution_vc(fit)
        correlations = DRModels.coevolution_cor(fit)
        summary = DRModels.coevolution_summary(fit)
        axis_labels = (:mu1, :mu2, :sigma1, :sigma2)

        @testset "variance components reproduce the stored covariance" begin
            @test components isa NamedTuple
            @test keys(components) == (:axes, :variance, :sd, :cov)
            @test components.axes == axis_labels
            @test Tuple(fit.ranef.axes) == axis_labels
            @test components.cov isa Matrix{Float64}
            @test size(components.cov) == (4, 4)
            @test components.cov == fit.ranef.Sigma_a
            @test all(isfinite, components.cov)
            @test issymmetric(components.cov)
            @test isposdef(Symmetric(components.cov))
            @test components.variance isa Dict{Symbol,Float64}
            @test components.sd isa Dict{Symbol,Float64}
            @test Set(keys(components.variance)) == Set(axis_labels)
            @test Set(keys(components.sd)) == Set(axis_labels)
            for (i, axis) in enumerate(axis_labels)
                @test components.variance[axis] == components.cov[i, i]
                @test components.variance[axis] > 0
                @test components.sd[axis] == sqrt(components.cov[i, i])
                @test components.sd[axis] > 0
            end
        end

        @testset "correlation is the normalized among-axis covariance" begin
            @test correlations isa NamedTuple
            @test keys(correlations) == (:cor, :axes)
            @test correlations.axes == axis_labels
            R = correlations.cor
            @test R isa Matrix{Float64}
            @test size(R) == (4, 4)
            @test all(isfinite, R)
            @test issymmetric(R)
            @test diag(R) == ones(4)
            @test isposdef(Symmetric(R))
            Dinvhalf = Diagonal(1.0 ./ sqrt.(diag(components.cov)))
            @test R ≈ Dinvhalf * components.cov * Dinvhalf rtol = 1e-10
            for i in 1:4, j in (i+1):4
                @test -1 < R[i, j] < 1
                @test R[i, j] == R[j, i]
                expected = components.cov[i, j] /
                           (components.sd[axis_labels[i]] * components.sd[axis_labels[j]])
                @test R[i, j] ≈ expected rtol = 1e-10 atol = 1e-14
            end
        end

        @testset "summary preserves every axis and upper-triangle value" begin
            @test summary isa NamedTuple
            @test keys(summary) == (:axes, :variance, :sd, :pair, :correlation,
                                    :covariance, :cor, :cov)
            @test summary.axes == components.axes == correlations.axes == axis_labels
            @test summary.variance == [components.variance[a] for a in axis_labels]
            @test summary.sd == [components.sd[a] for a in axis_labels]
            @test summary.cov == components.cov
            @test summary.cor == correlations.cor
            @test summary.pair == [(:mu1, :mu2), (:mu1, :sigma1), (:mu1, :sigma2),
                                   (:mu2, :sigma1), (:mu2, :sigma2), (:sigma1, :sigma2)]
            @test length(summary.correlation) == 6
            @test length(summary.covariance) == 6
            indices = [(i, j) for i in 1:3 for j in (i+1):4]
            @test summary.correlation == [correlations.cor[i, j] for (i, j) in indices]
            @test summary.covariance == [components.cov[i, j] for (i, j) in indices]
            for (k, (i, j)) in enumerate(indices)
                @test summary.pair[k] == (summary.axes[i], summary.axes[j])
                @test summary.correlation[k] == summary.cor[i, j]
                @test summary.covariance[k] == summary.cov[i, j]
            end
        end
    end
end
