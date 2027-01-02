using DRModels, Test
using LinearAlgebra: isposdef, Symmetric
import Distributions, ForwardDiff

@testset "SkewNormal SD regression in response units (#2049)" begin
    dir = joinpath(@__DIR__, "fixtures", "w74_skewnormal_sd")
    rows = split.(readlines(joinpath(dir, "data.tsv"))[2:end], '\t')
    reference = split.(readlines(joinpath(dir, "reference.tsv"))[2:end], '\t')
    column(j) = parse.(Float64, getindex.(rows, j))
    x, g, z = column(3), Int.(column(4)), column(5)
    n = length(x)
    forms = (
        intercept = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1),
                       @formula(nu ~ 1), @formula(sd(g) ~ 1)),
        varying = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1),
                     @formula(nu ~ 1), @formula(sd(g) ~ z)),
        slope = bf(@formula(y ~ x + (0 + x | g)), @formula(sigma ~ 1),
                   @formula(nu ~ 1), @formula(sd(g, coef(x)) ~ z)),
        hetero = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1 + x),
                    @formula(nu ~ 1), @formula(sd(g) ~ 1)),
    )

    # One adaptive node is the Laplace approximation used by drmTMB.
    # Compare each coefficient and SE in the original response units, so
    # a tiny mean or SE cannot agree solely through an absolute tolerance.
    function check_R(fit, model, a)
        ref = filter(r -> r[1] == string(model) && parse(Float64, r[2]) == a, reference)
        @test length(ref) == length(fit.theta)
        ll = parse(Float64, first(ref)[3])
        theta_R = parse.(Float64, getindex.(ref, 5))
        @test fit.loglik ≈ ll atol = 1e-7
        @test fit.nll(theta_R) ≈ -ll atol = 1e-7
        for (i, r) in enumerate(ref)
            scale = startswith(r[4], "mu:") ? a : 1.0
            se = parse(Float64, r[6])
            # At 1e-6 the R optimizer stops at slightly different slants
            # even on round-tripped inputs. Measure that gap in Wald SEs.
            @test abs(fit.theta[i] - theta_R[i]) / se < 5e-5
            if a != 1e-6
                @test fit.theta[i] / scale ≈ theta_R[i] / scale atol = 1e-6
            end
            @test sqrt(fit.vcov[i, i]) / scale ≈ se / scale atol = 1e-6
        end
    end

    @testset "$model, $k node(s)" for model in keys(forms), k in (1, 9)
        y = column(model == :slope ? 2 : 1)
        f = forms[model]
        base = drm(f, SkewNormal(); data = (; y, x, g, z), nAGQ = k)
        @test is_converged(base)
        @test isposdef(Symmetric(base.vcov))
        @test base.scales[:aghq_nodes] == [k]
        @test maximum(abs, ranef(base)[:g]) > 0.1
        k == 1 && check_R(base, model, 1.0)

        # The derivative of the conditional log density, including the
        # Gaussian prior, vanishes at the reported mode in each group.
        modes = copy(ranef(base)[:g])
        normal = Distributions.Normal()
        alpha = only(coef(base, :nu))
        delta = alpha / hypot(1, alpha)
        omega = base.scales[:sigma] ./ sqrt(1 - 2 * delta^2 / pi)
        group_score = -modes ./ base.scales[:sd_group].^2
        for i in eachindex(y)
            j = Int(base.scales[:sd_group_index][i])
            loading = model == :slope ? x[i] : 1.0
            t = (y[i] - base.means[:mu][i] - loading * modes[j]) / omega[i] +
                delta * sqrt(2 / pi)
            mills = Distributions.pdf(normal, alpha*t) / Distributions.cdf(normal, alpha*t)
            group_score[j] += loading * (t - alpha * mills) / omega[i]
        end
        @test maximum(abs, group_score) < 1e-6

        # A moved point checks the stored objective and score away from the MLE.
        moved = base.theta .+ range(-0.15, 0.12; length = length(base.theta))
        value = base.nll(moved)
        score = ForwardDiff.gradient(base.nll, moved)
        @test value > -base.loglik
        @test ranef(base)[:g] == modes
        @testset "multiply y by $a" for a in (1e-4, 1e-6, 1e6, 1e-8)
            data = (; y = a .* y, x, g, z)
            fit = drm(f, SkewNormal(); data, nAGQ = k)
            @test fit.converged
            @test isposdef(Symmetric(fit.vcov))
            # At 1e-8 the raw covariance has condition number above 1e18.
            # A raw eigenvalue can round negative. Check the full status for
            # the issue's units and the optimizer and Cholesky at every scale.
            if a != 1e-8
                @test is_converged(fit)
            end
            @test fit.loglik + n * log(a) ≈ base.loglik atol = 1e-7
            if k == 1 && ((model != :intercept && a == 1e-4) ||
                          (model in (:slope, :hetero) && a == 1e-6))
                check_R(fit, model, a)
            end

            # Both log-SD intercepts shift. Slant and group contrasts stay fixed.
            jac = ones(length(base.theta))
            jac[1:2] .= a
            shift = zeros(length(base.theta))
            shift[3] = shift[model == :hetero ? 6 : 5] = log(a)
            @test (fit.theta .- shift) ./ jac ≈ base.theta atol = 1e-6
            @test fit.vcov ./ (jac * jac') ≈ base.vcov atol = 1e-6
            @test fit.means[:mu] ./ a ≈ base.means[:mu] rtol = 1e-6
            @test fit.scales[:sigma] ./ a ≈ base.scales[:sigma] rtol = 1e-6
            @test ranef(fit)[:g] ./ a ≈ ranef(base)[:g] rtol = 1e-6
            @test predict_parameters(fit, data)[:sd] ./ a ≈
                base.scales[:sd_group][Int.(base.scales[:sd_group_index])] rtol = 1e-6
            @test fit.nll(fit.theta) ≈ -fit.loglik atol = 1e-8
            point = moved .* jac .+ shift
            @test fit.nll(point) - n * log(a) ≈ value atol = 1e-7
            @test ForwardDiff.gradient(fit.nll, point) .* jac ≈ score rtol = 1e-6
        end
    end

    @testset "implicit scale and slant intercepts" begin
        f = bf(@formula(y ~ x + (1 | g)), @formula(sd(g) ~ z))
        fit = fetch(Threads.@spawn drm(f, SkewNormal();
            data = (; y = column(1), x, g, z), nAGQ = 1))
        check_R(fit, :varying, 1.0)
        @test maximum(abs, ranef(fit)[:g]) > 0.1
    end

    @testset "a group design without an intercept retains its constraint" begin
        data = (; y = 3 .* column(1), x, g, z)
        f = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1),
               @formula(nu ~ 1), @formula(sd(g) ~ 0 + z))
        restricted = drm(f, SkewNormal(); data, nAGQ = 1)
        full = drm(forms.varying, SkewNormal(); data, nAGQ = 1)
        @test length(coef(restricted, :sd)) == 1
        @test restricted.loglik ≈ -full.nll([restricted.theta[1:4]; 0.0;
                                              restricted.theta[5]]) atol = 1e-8
    end

    @testset "a residual design without an intercept retains its constraint" begin
        data = (; y = column(1), x, g, z)
        f = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 0 + x),
               @formula(nu ~ 1), @formula(sd(g) ~ 1))
        restricted = drm(f, SkewNormal(); data, nAGQ = 1)
        full = drm(forms.hetero, SkewNormal(); data, nAGQ = 1)
        @test length(coef(restricted, :sigma)) == 1
        point = [1.1, 0.7, 0.1, 2.0, -0.4]
        @test restricted.nll(point) ≈ full.nll([point[1:2]; 0.0; point[3:end]]) atol = 1e-8
    end

    @testset "other scale terms cannot silently disappear" begin
        data = (; y = column(1), x, g, z)
        for rhs in (@formula(sigma ~ 1 + (1 | g)), @formula(sigma ~ offset(x)))
            f = bf(@formula(y ~ x + (1 | g)), rhs, @formula(nu ~ 1), @formula(sd(g) ~ 1))
            @test_throws ArgumentError drm(f, SkewNormal(); data)
        end
        f = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1 + x),
               @formula(nu ~ x), @formula(sd(g) ~ 1))
        @test_throws ArgumentError drm(f, SkewNormal(); data)
    end
end
