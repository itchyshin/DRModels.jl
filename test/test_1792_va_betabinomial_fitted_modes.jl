# #1792 (ruling of 23 December 2026): `fitted(fit)` includes the group effects for the `marginal = :VA`
# fits and for the BetaBinomial mean random effect with an `sd(g)` formula. The stored means
# stay population values. The modes are compared with a maximisation written here, not with the
# package's own inner solver.
using Test, DRModels, Random, LinearAlgebra
import Distributions
const _D1792 = Distributions
const _O1792 = DRModels.Optim

# Physicists' Gauss-Hermite nodes and weights (Golub-Welsch), as many as the VA kernels use.
function _gh_1792(K)
    E = eigen(SymTridiagonal(zeros(K), sqrt.((1:(K - 1)) ./ 2)))
    return E.values, E.vectors[1, :] .^ 2       # weights divided by sqrt(pi)
end

# argmax over (m, r = log s) of E_q[sum log p(y | eta0 + b)] - KL(N(m, s) || N(0, sd^2))
function _va_mean_1792(ll, idx, eta0, sd)
    z, w = _gh_1792(12)
    function negelbo(u)
        m, s = u[1], exp(u[2])
        e = sum(w[k] * sum(ll(i, eta0[i] + m + sqrt(2 * s) * z[k]) for i in idx) for k in eachindex(z))
        return -(e - 0.5 * (s / sd^2 + m^2 / sd^2 - 1 - log(s / sd^2)))
    end
    r = _O1792.optimize(negelbo, [0.0, log(sd^2 / 2)], _O1792.NelderMead(),
                       _O1792.Options(g_tol = 1e-14, iterations = 5000))
    return _O1792.minimizer(r)[1]
end

@testset "#1792: VA fits keep the group modes for fitted()" begin
    rng = MersenneTwister(1792)
    G, m = 12, 8
    n = G * m
    g = repeat(1:G; inner = m); x = randn(rng, n)
    b = 0.8 .* randn(rng, G)
    eta = 0.6 .+ 0.3 .* x .+ b[g]
    p = 1 ./ (1 .+ exp.(-eta))
    s = Float64.([rand(rng, _D1792.Binomial(6, pi)) for pi in p]); f = 6 .- s
    data = (; x, g, s, f,
            yp = Float64.([rand(rng, _D1792.Poisson(exp(e))) for e in eta]),
            yn = Float64.([rand(rng, _D1792.NegativeBinomial(4.0, 4 / (4 + exp(e)))) for e in eta]),
            yg = [rand(rng, _D1792.Gamma(4.0, exp(e) / 4)) for e in eta],
            yb = [clamp(rand(rng, _D1792.Beta(12pi, 12 * (1 - pi))), 1e-6, 1 - 1e-6) for pi in p])
    sig = @formula(sigma ~ 1)
    lgt(e) = 1 / (1 + exp(-e))
    cells = [
        ("Poisson", Poisson(), bf(@formula(yp ~ x + (1 | g))), log, exp,
         phi -> (i, e) -> _D1792.logpdf(_D1792.Poisson(exp(e)), data.yp[i])),
        ("Binomial", Binomial(), bf(@formula(cbind(s, f) ~ x + (1 | g))), q -> log(q / (1 - q)), lgt,
         phi -> (i, e) -> _D1792.logpdf(_D1792.Binomial(6, lgt(e)), data.s[i])),
        ("NegBinomial2", NegBinomial2(), bf(@formula(yn ~ x + (1 | g)), sig), log, exp,
         k -> (i, e) -> _D1792.logpdf(_D1792.NegativeBinomial(k, k / (k + exp(e))), data.yn[i])),
        ("Gamma", Gamma(), bf(@formula(yg ~ x + (1 | g)), sig), log, exp,
         k -> (i, e) -> _D1792.logpdf(_D1792.Gamma(k, exp(e) / k), data.yg[i])),
        ("Beta", Beta(), bf(@formula(yb ~ x + (1 | g)), sig), q -> log(q / (1 - q)), lgt,
         k -> (i, e) -> _D1792.logpdf(_D1792.Beta(k * lgt(e), k * (1 - lgt(e))), data.yb[i])),
    ]
    for (label, fam, form, link, inv, mk) in cells
        @testset "$label" begin
            fit = drm(form, fam; data, marginal = :VA)
            @test fit.marginal === :VA && fit.converged
            eta0 = hcat(ones(n), x) * coef(fit, :mu)
            # the stored means and `re = :zero` stay at the population value
            @test fit.means[:mu] ≈ inv.(eta0) rtol = 1e-12
            @test fitted(fit; re = :zero) == fit.means[:mu]
            cond = fitted(fit)
            @test cond ≈ inv.(eta0 .+ fit.scales[:cond_fit_eta_re]) rtol = 1e-10
            @test residuals(fit) ≈ fit.obs[:mu] .- cond
            # one value per group, equal to an independent maximisation of the group ELBO
            u = link.(cond) .- eta0
            sd = re_sd(fit)[:g]
            ll = mk(haskey(Dict(fit.blocks), :sigma) ? exp(-2 * coef(fit, :sigma)[1]) : 1.0)
            ref = [_va_mean_1792(ll, findall(==(k), g), eta0, sd) for k in 1:G]
            @test maximum(abs, u .- ref[g]) < 1e-5
            @test maximum(abs, ref) > 0.3                 # the effects are not all near zero
            # `predict(fit)` uses the same modes; the bookkeeping does not leak into `sigma()`
            @test predict(fit; type = :link) ≈ eta0 .+ u rtol = 1e-6
            haskey(Dict(fit.blocks), :sigma) && @test sigma(fit) == fit.scales[:sigma]
        end
    end

    @testset "a group solve that is not stationary records no mode" begin
        scales = Dict{Symbol,Vector{Float64}}()
        DRModels._record_cond_fit_va!(scales, [0.1, 0.2], [1, 2, 2], false)
        @test scales == Dict(:cond_fit_failed => [1.0])
        DRModels._record_cond_fit_va!(empty!(scales), [0.1, 0.2], [1, 2, 2], true)
        @test scales == Dict(:cond_fit_eta_re => [0.1, 0.2, 0.2])
    end
end

@testset "#1792: BetaBinomial mean random effect with sd(g) keeps the modes" begin
    rng = MersenneTwister(17921)
    G, m = 24, 10
    n = G * m
    g = repeat(1:G; inner = m); x = randn(rng, n)
    z = repeat([-1.0, 1.0]; inner = n ÷ 2)
    b = exp.(-0.6 .+ 0.5 .* z[1:m:n]) .* randn(rng, G)
    lgt(e) = 1 / (1 + exp(-e))
    for (label, load, form) in (
            ("(1 | g)", ones(n), bf(@formula(cbind(s, f) ~ x + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ z))),
            ("(0 + x | g)", x, bf(@formula(cbind(s, f) ~ x + (0 + x | g)), @formula(sigma ~ 1), @formula(sd(g) ~ z))))
        @testset "$label" begin
            pr = lgt.(0.2 .+ 0.4 .* x .+ load .* b[g])
            s = Float64.([rand(rng, _D1792.BetaBinomial(15, 8q, 8 * (1 - q))) for q in pr])
            fit = drm(form, BetaBinomial(); data = (; s, f = 15 .- s, x, z, g))
            eta0 = hcat(ones(n), x) * coef(fit, :mu)
            @test fit.means[:mu] ≈ lgt.(eta0) rtol = 1e-12
            @test fitted(fit; re = :zero) == fit.means[:mu]
            phi = exp(-2 * coef(fit, :sigma)[1])
            sdg = fit.scales[:sd_group]
            ref = map(1:G) do k
                idx = findall(==(k), g)
                obj(u) = u^2 / (2 * sdg[k]^2) - sum(idx) do i
                    q = lgt(eta0[i] + load[i] * u)
                    _D1792.logpdf(_D1792.BetaBinomial(15, phi * q, phi * (1 - q)), Int(s[i]))
                end
                _O1792.minimizer(_O1792.optimize(obj, -8.0, 8.0; abs_tol = 1e-12, rel_tol = 1e-12))
            end
            @test fitted(fit) ≈ lgt.(eta0 .+ load .* ref[g]) atol = 1e-6
            @test maximum(abs, fitted(fit) .- fit.means[:mu]) > 0.05
            @test residuals(fit) ≈ s ./ 15 .- fitted(fit)
        end
    end
end
