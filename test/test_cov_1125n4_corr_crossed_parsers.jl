# test_cov_1125n4_corr_crossed_parsers.jl — crossed Gaussian RE parsing (src/gaussian_corr_crossed_sd.jl).
using DRModels
using Test, StatsModels, Random, LinearAlgebra

_msg(f) = try
    f()
    ""
catch e
    e isa ArgumentError ? e.msg : sprint(showerror, e)
end

function _re_lhs(sym::AbstractString)
    t = Core.eval(@__MODULE__, Meta.parse("@formula(y ~ $sym)"))
    rhs = t.rhs
    return rhs isa FunctionTerm && rhs.f === (|) ? rhs.args[1] : rhs
end

@testset "cov 1125n4: _cc_term_kind" begin
    i1 = _re_lhs("1")
    @test DRModels._cc_term_kind(i1) == (:intercept, nothing)
    s = _re_lhs("(0 + x | g)")
    @test DRModels._cc_term_kind(s) == (:slope, :x)
    blk = _re_lhs("(1 + x | g)")
    @test DRModels._cc_term_kind(blk) === nothing
    lab = _re_lhs("(1 + x | tag | g)")
    @test DRModels._cc_term_kind(lab) === nothing
end

@testset "cov 1125n4: _corr_crossed_split" begin
    blk = _re_lhs("(1 + x1 | g)")
    i1 = _re_lhs("1")
    re = [(blk, :g), (i1, :h)]
    sp = DRModels._corr_crossed_split(re)
    @test sp !== nothing
    @test sp[1] == [1]
    @test sp[2] == [2]
    re2 = [(blk, :g)]
    @test DRModels._corr_crossed_split(re2) === nothing
    s2 = _re_lhs("(0 + z | h)")
    re3 = [(blk, :g), (s2, :h), (i1, :k)]
    sp3 = DRModels._corr_crossed_split(re3)
    @test sp3 !== nothing
    @test length(sp3[1]) == 1 && length(sp3[2]) == 2
    two_blk = [(_re_lhs("(1 + x1 | g)"), :g), (_re_lhs("(1 + x1 | h)"), :h)]
    @test DRModels._corr_crossed_split(two_blk) == ([1, 2], Int[])
end

@testset "cov 1125n4: _re_multi_corr_vars (q34 block)" begin
    b2 = _re_lhs("(1 + x1 | g)")
    @test DRModels._re_multi_corr_vars(b2) == [:x1]
    b3 = _re_lhs("(1 + x1 + x2 | g)")
    @test DRModels._re_multi_corr_vars(b3) == [:x1, :x2]
    b4 = _re_lhs("(1 + x1 + x2 + x3 | g)")
    @test length(DRModels._re_multi_corr_vars(b4)) == 3
    @test DRModels._re_multi_corr_vars(_re_lhs("1")) === nothing
    @test DRModels._re_multi_corr_vars(_re_lhs("(1 | g)")) === nothing
end

# Exact Gaussian marginal loglik of (1 + x1 | g) + (1 | g2), built independently of src.
function _crossed_ll(p, y, x1, g, g2)
    β0, β1, lσ, ls0, ls1, t, lsh = p
    s0, s1, ρ = exp(ls0), exp(ls1), t / sqrt(1 + t^2)
    n = length(y)
    V = [(g[i] == g[j]) * (s0^2 + ρ * s0 * s1 * (x1[i] + x1[j]) + s1^2 * x1[i] * x1[j]) +
         (g2[i] == g2[j]) * exp(2lsh) + (i == j) * exp(2lσ) for i in 1:n, j in 1:n]
    r = y .- β0 .- β1 .* x1
    C = cholesky(Symmetric(V))
    return -0.5 * (n * log(2π) + logdet(C) + dot(r, C \ r))
end

@testset "cov 1125n4: Gaussian crossed block fit (tiny)" begin
    Random.seed!(1125)
    G, H, n = 12, 8, 240
    g = repeat(1:G, outer = n ÷ G)
    g2 = repeat(1:H, inner = n ÷ H)
    x1 = randn(n)
    a, b, c = randn(G), randn(G), randn(H)
    u0 = 0.6 .* a
    u1 = 0.4 .* (0.3 .* a .+ sqrt(1 - 0.3^2) .* b)
    y = 0.2 .+ 0.4 .* x1 .+ u0[g] .+ u1[g] .* x1 .+ 0.5 .* c[g2] .+ 0.5 .* randn(n)
    d = (; y, x1, g, g2)
    fit = drm(bf(@formula(y ~ 1 + x1 + (1 + x1 | g) + (1 | g2)), @formula(sigma ~ 1)),
              Gaussian(); data = d)
    θ = coef(fit)
    @test fit.converged
    @test nobs(fit) == n
    @test length(θ) == 7
    @test loglik(fit) ≈ _crossed_ll(θ, y, x1, g, g2) atol = 1e-6
    # a maximum: no worse than the truth, and every one-coordinate step goes down
    truth = [0.2, 0.4, log(0.5), log(0.6), log(0.4), 0.3 / sqrt(1 - 0.3^2), log(0.5)]
    @test loglik(fit) ≥ _crossed_ll(truth, y, x1, g, g2)
    for k in 1:7, h in (-0.05, 0.05)
        θk = copy(θ)
        θk[k] += h
        @test _crossed_ll(θk, y, x1, g, g2) < loglik(fit)
    end
    @test exp(θ[3]) ≈ 0.5 rtol = 0.15     # residual SD
end

@testset "cov 1125n4: crossed-route refusals" begin
    d = (; y = randn(40), x1 = randn(40), g = repeat(1:4, 10), g2 = repeat(1:5, 8))
    msg = _msg(() -> drm(bf(@formula(y ~ 1 + x1 + (1 + x1 | g) + (1 | g2) + phylo(1 | g)),
                          @formula(sigma ~ 1)), Gaussian(); data = d, tree = ones(4, 4)))
    @test occursin("cannot be combined with `phylo(1 | g)`", msg)
    msg2 = _msg(() -> drm(bf(@formula(y ~ 1 + (1 + x1 | g) + (1 | g)),
                           @formula(sigma ~ 1 + x1)), Gaussian(); data = d))
    @test occursin("overlapping random-effect terms on `g`", msg2)
    msg3 = _msg(() -> drm(bf(@formula(y ~ 1 + (1 + x1 | g) + (1 | g)),
                            @formula(sigma ~ 1)), Gaussian(); data = d, method = :REML))
    @test occursin("overlapping random-effect terms on `g`", msg3)   # the overlap, not REML
end
