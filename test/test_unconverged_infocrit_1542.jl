# refs #1542, #1543: loglik / aic / bic / deviance / aicc keep a finite value and warn once
# when the fit is `:not_converged` or `:degenerate`. A `:boundary` fit stays quiet.
module TestUnconvergedInfocrit1542

using DRModels
using DRModels: Poisson, Binomial, Gaussian
using Test, Random, Logging, LinearAlgebra
import Distributions

_quiet(f) = with_logger(f, NullLogger())
const ACCESSORS = (("loglik", loglik), ("aic", aic), ("bic", bic), ("deviance", deviance),
                   ("aic", aicc))

function _warns_once(fit, status)
    for (nm, f) in ACCESSORS
        v = @test_logs (:warn, Regex("^$nm: .*convergence_status = $status")) f(fit)
        @test isfinite(v)
    end
    @test loglik_field(fit) == _quiet(() -> loglik(fit))
end
loglik_field(fit) = fit.loglik
_stays_quiet(fit) = for (_, f) in ACCESSORS
    @test isfinite(@test_logs f(fit))
end

# The #1542 fit: zero-inflated Poisson with a random intercept, standard errors off.
function _zip_fit(; se)
    Random.seed!(112613)
    n = 100
    x = randn(n)
    g = repeat(1:5, inner = 20)
    μ = exp.(0.2 .+ 0.5 .* x)
    y = [rand() < 0.25 ? 0 : rand(Distributions.Poisson(μ[i])) for i in 1:n]
    return _quiet(() -> drm(bf(@formula(y ~ x + (1 | g)), @formula(zi ~ 1)), Poisson();
                            data = (; y, x, g), se = se))
end

@testset "unconverged and degenerate fits warn (#1542, #1543)" begin
    @testset "optimiser did not finish (#1542)" begin
        zip = _zip_fit(se = false)
        # Its group SD is zero and the optimiser does finish: a boundary fit since #2060.
        @test convergence_status(zip) === :boundary
        _stays_quiet(zip)
        # The same fit with the optimiser flag cleared.
        unfinished = DRModels.DrmFit(zip.family, zip.blocks, zip.coefnames, zip.theta, zip.vcov,
            zip.loglik, zip.nobs, false, zip.means, zip.obs, zip.scales, zip.formula, zip.nll,
            zip.nllgrad, zip.ranef, zip.estim_method, zip.reml_loglik, zip.ml_loglik, zip.marginal,
            zip.phylo_penalty, zip.penalty, zip.iterations, zip.phylo_scale, zip.uncertainty,
            zip.geometry)
        @test convergence_status(unfinished) === :not_converged
        _warns_once(unfinished, "not_converged")
    end

    sep = (; y = [0, 0, 0, 0, 1, 1, 1, 1], x = collect(-4.0:3.0))
    degenerate(; kw...) = _quiet(() -> drm(bf(@formula(y ~ x)), Binomial(); data = sep, kw...))

    @testset "raw flag true but degenerate (#1543)" begin
        fit = degenerate()
        @test fit.converged
        @test convergence_status(fit) === :degenerate
        _warns_once(fit, "degenerate")
        @test_logs (:warn, r"infinite limit\(s\) for mu:\(Intercept\), mu:x") confint(fit)
        # no standard errors were asked for, so an infinite limit is not news
        @test_logs confint(degenerate(se = false))
        @test_logs confint(degenerate(control = DRMControl(se = false)))
    end

    @testset "lrtest gives its own warning only" begin
        full = degenerate()
        reduced = drm(bf(@formula(y ~ 1)), Binomial(); data = sep)
        @test_logs (:warn, r"^lrtest: the full fit did not converge") lrtest(reduced, full)
        @test_logs (:warn, r"^lrt_boundary: the full fit did not converge") lrt_boundary(full, reduced)
        @test_logs show(IOBuffer(), MIME"text/plain"(), full)
        @test_logs show(IOBuffer(), full)
    end

    @testset "converged and boundary fits stay quiet" begin
        rng = MersenneTwister(1543)
        x = randn(rng, 60)
        good = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian();
                   data = (; y = 0.2 .+ 0.5 .* x .+ 0.3 .* randn(rng, 60), x))
        @test is_converged(good)
        _stays_quiet(good)
        # a variance at zero: every group has the same mean count
        g = repeat(1:10, inner = 6)
        y = repeat([1, 2, 3, 2, 1, 3], 10)
        zero_var = _quiet(() -> drm(bf(@formula(y ~ 1 + (1 | g))), Poisson(); data = (; y, g)))
        @test convergence_status(zero_var) === :boundary
        _stays_quiet(zero_var)
    end
end

@testset "a temporal parameter at its limit is :boundary" begin
    L = readlines(joinpath(@__DIR__, "fixtures", "temporal", "ou_boundary_panel.csv"))
    h = split(L[1], ','); r = split.(L[2:end], ',')
    col(n) = getindex.(r, findfirst(==(n), h))
    d = (id = String.(col("id")), t = parse.(Float64, col("t")),
         x = parse.(Float64, col("x")), y = parse.(Float64, col("y")))
    fOU = bf(@formula(y ~ x + temporal(1 | id, t, ou)), @formula(sigma ~ 1))
    fit = _quiet(() -> drm(fOU, Gaussian(); data = d))
    @test convergence_status(fit) === :boundary
    @test !is_converged(fit)
    @test !_quiet(() -> check_drm(fit)).ok
    _stays_quiet(fit)
end

end # module
