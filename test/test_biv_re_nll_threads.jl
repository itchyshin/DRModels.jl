# Bivariate Gaussian with an ordinary `(1 | p | g)` pair: the stored objective `fit.nll` must be safe to
# call from several threads at once (`confint(...; method = :profile, threads = true)` does so).
using DRModels
using Test, LinearAlgebra, Random

const _BRO_F = bf(mu1 = @formula(y1 ~ x1 + (1 | p | g)), mu2 = @formula(y2 ~ x2 + (1 | p | g)),
                  sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))

function _bro_data()
    rng = MersenneTwister(11)
    G, m = 8, 10; n = G * m
    gi = repeat(1:G, inner = m)
    x1 = randn(rng, n); x2 = randn(rng, n)
    U = randn(rng, 2, G) .* [0.8, 0.6]
    e1 = 0.7 .* randn(rng, n)
    e2 = 0.5 .* (0.4 .* e1 ./ 0.7 .+ sqrt(1 - 0.16) .* randn(rng, n))
    y1 = 1.0 .+ 0.5 .* x1 .+ U[1, gi] .+ e1
    y2 = -0.5 .+ 0.3 .* x2 .+ U[2, gi] .+ e2
    return (; g = ["g$k" for k in gi], x1, x2, y1, y2), gi
end

# The stored objective `fit.nll` is evaluated concurrently by `confint(...; method = :profile, threads = true)`.
# It must not write to state shared between calls. A closure local that has the same name as a variable
# assigned later in the enclosing fitting function is captured (as a `Core.Box`) and shared by every call,
# so two threads overwrite each other's partial sums.
_bro_boxes(x, seen = Base.IdSet{Any}()) = begin
    (x in seen) && return 0
    push!(seen, x)
    x isa Core.Box && return 1 + _bro_boxes(x.contents, seen)
    startswith(string(nameof(typeof(x))), "#") || return 0
    return sum((_bro_boxes(getfield(x, i), seen) for i in 1:nfields(x) if isdefined(x, i)); init = 0)
end

@testset "bivariate (1|p|g): the stored objective shares no state between calls" begin
    d0, gi = _bro_data()
    for method in (:ML, :REML)
        f = drm(_BRO_F, Gaussian(); data = d0, method = method)
        @test _bro_boxes(f.nll) == 0
        rng = MersenneTwister(5)
        θs = [f.theta .+ 0.01 .* randn(rng, length(f.theta)) for _ in 1:48]
        ser = [f.nll(t) for t in θs]
        par = zeros(length(θs))
        Threads.@threads for i in eachindex(θs)
            par[i] = f.nll(θs[i])
        end
        @test par == ser
    end
end

# The same for the sigma random-effect route, `(1 | p | g)` on sigma1 and sigma2 (Laplace objective).
@testset "bivariate sigma (1|p|g): the stored objective shares no state between calls" begin
    rng = MersenneTwister(5)
    G, m = 10, 12; n = G * m
    gi = repeat(1:G, inner = m)
    x1 = randn(rng, n); x2 = randn(rng, n); U = randn(rng, 2, G) .* 0.4
    y1 = 1 .+ 0.5 .* x1 .+ exp.(-0.2 .+ U[1, gi]) .* randn(rng, n)
    y2 = -0.5 .+ 0.3 .* x2 .+ exp.(-0.3 .+ U[2, gi]) .* randn(rng, n)
    d = (; g = ["g$k" for k in gi], x1, x2, y1, y2)
    F = bf(mu1 = @formula(y1 ~ x1), mu2 = @formula(y2 ~ x2),
           sigma1 = @formula(sigma1 ~ 1 + (1 | p | g)), sigma2 = @formula(sigma2 ~ 1 + (1 | p | g)),
           rho12 = @formula(rho12 ~ 1))
    f = drm(F, Gaussian(); data = d)
    @test _bro_boxes(f.nll) == 0
    θs = [f.theta .+ 0.01 .* randn(rng, length(f.theta)) for _ in 1:32]
    ser = [f.nll(t) for t in θs]
    par = zeros(length(θs))
    Threads.@threads for i in eachindex(θs)
        par[i] = f.nll(θs[i])
    end
    @test par == ser
end
