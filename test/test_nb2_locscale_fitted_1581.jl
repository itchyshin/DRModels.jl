# Regression for #1581: coupled location-scale fits, `(1 | p | g)` on both the mean and
# `sigma`, keep their modes, so `fitted(fit)` and `residuals(fit)` work by default.
using DRModels, Random, LinearAlgebra, Test
using Distributions: NegativeBinomial, logpdf
import ForwardDiff

# Conditional modes from their definition, one group at a time: minimise
# `sum(nll(row, b_mu, b_sigma)) + b' inv(Lambda) b / 2` with a damped Newton solver that
# shares no code with the engine. Returns the mean component `b_mu` of each row.
function _modes_1581(nll, g, Lambda)
    L = cholesky(Symmetric(Lambda)).L
    out = zeros(length(g))
    for k in unique(g)
        rows = findall(==(k), g)
        obj(z) = (b = L * z; sum(nll(i, b[1], b[2]) for i in rows) + dot(z, z) / 2)
        z = zeros(2)
        for _ in 1:200
            gr = ForwardDiff.gradient(obj, z)
            norm(gr) < 1e-10 && break
            H = Symmetric(ForwardDiff.hessian(obj, z))
            step = isposdef(H) ? H \ gr : gr
            t = 1.0
            # near the mode a Newton step changes `obj` by less than its rounding error, which
            # must not count as an increase (the search would stall above the bound below)
            slack = 1e-12 * (1 + abs(obj(z)))
            while obj(z .- t .* step) > obj(z) + slack && t > 1e-10
                t /= 2
            end
            z = z .- t .* step
        end
        @test norm(ForwardDiff.gradient(obj, z)) < 1e-7
        out[rows] .= (L * z)[1]
    end
    return out
end

Random.seed!(2026)
G = 15
m = 8
n = G * m
species = repeat(1:G, inner = m)
x = randn(n)
Λ = [0.25 0.05; 0.05 0.16]
LΛ = cholesky(Symmetric(Λ)).L
A = [LΛ * randn(2) for _ in 1:G]

function _draw(i)
    r = exp(0.3 + A[species[i]][2])
    μ = exp(0.5 + 0.4 * x[i] + A[species[i]][1])
    return Float64(rand(NegativeBinomial(r, r / (r + μ))))
end

data = (; y = [_draw(i) for i in 1:n], x, species)

@testset "#1581 NB2 coupled location–scale fitted/residuals" begin
    fit = drm(
        bf(@formula(y ~ x + (1 | p | species)), @formula(sigma ~ 1 + (1 | p | species))),
        NegBinomial2(); data = data)
    @test fit.converged
    @test haskey(fit.scales, :cond_fit_eta_re)
    μ = fitted(fit)
    @test length(μ) == nobs(fit)
    @test all(isfinite, μ)
    r = residuals(fit)
    @test length(r) == nobs(fit)
    @test r ≈ data.y[1:nobs(fit)] .- μ
    μ0 = fitted(fit; re = :zero)
    @test length(μ0) == length(μ)
    @test all(isfinite, μ0)
    @test predict(fit, data) ≈ μ0 rtol = 1e-6
    # the modes are not zero, and they are the conditional modes at the fitted parameters
    @test maximum(abs.(log.(μ ./ μ0))) > 0.1
    βμ = coef(fit, :mu); βσ = coef(fit, :sigma)
    nb2(i, bμ, bσ) = begin
        size_ = exp(-2 * (βσ[1] + bσ))           # sigma = 1 / sqrt(size)
        mean_ = exp(βμ[1] + βμ[2] * x[i] + bμ)
        -logpdf(NegativeBinomial(size_, size_ / (size_ + mean_)), Int(data.y[i]))
    end
    b = _modes_1581(nb2, species, DRModels.vc(fit)[:species])
    @test maximum(abs.(log.(μ ./ μ0) .- b)) < 1e-6
end

# Gamma is the other family on this route. The per-row likelihood is the engine's kernel; the
# mode solve is the independent one above.
@testset "#1581 Gamma coupled location–scale fitted" begin
    rng = MersenneTwister(1581)
    u = 0.7 .* randn(rng, G)
    d = (; y = exp.(0.2 .+ 0.4 .* x .+ u[species] .+ 0.5 .* randn(rng, n)), x, species)
    fit = drm(
        bf(@formula(y ~ x + (1 | p | species)), @formula(sigma ~ 1 + (1 | p | species))),
        DRModels.Gamma(); data = d)
    βμ = coef(fit, :mu); βσ = coef(fit, :sigma)
    nll(i, bμ, bσ) = DRModels._ls_nll(Val(:gamma), d.y[i], βμ[1] + βμ[2] * x[i] + bμ, βσ[1] + bσ)
    shift = log.(fitted(fit) ./ fitted(fit; re = :zero))
    @test maximum(abs.(shift)) > 0.1
    @test maximum(abs.(shift .- _modes_1581(nll, species, DRModels.vc(fit)[:species]))) < 1e-6
end
