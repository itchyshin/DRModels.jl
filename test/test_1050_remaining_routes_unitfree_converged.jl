# #1050 (routes left on `drm_optim_converged`): `converged` is the Newton step in SE
# units plus the iteration-cap check, not Optim's absolute `g_tol = 1e-8` gradient test.
# A predictor scaled up moves the gradient with it, so the same stationary fit stalls
# above the absolute bar and read unconverged. One scaled-predictor fit per route: the
# seed and scale of each cell read `converged = false` before the change (Totoro,
# Julia 1.13.5) with the log-likelihood of the unscaled fit.
# Routes: SkewNormal fixed and `sd(g) ~ z`; TruncatedPoisson fixed and `sd(g) ~ z`;
# ZeroOneBeta fixed, `(1 | g)` and `sd(g) ~ z`; Gaussian `meta_V` fixed and with `(1 | g)`;
# bivariate Student; `fit_phylo_interaction`.
using DRModels
using Test, LinearAlgebra, Logging, StableRNGs
import Distributions

const _R1050_D = Distributions
_r1050_quiet(f) = with_logger(f, NullLogger())

function _r1050_base(seed; G = 20, m = 10)
    rng = StableRNG(seed); n = G * m
    g = repeat(1:G, inner = m); x0 = randn(rng, n); z = randn(rng, n); zg = randn(rng, G)[g]
    b = 0.4 .* randn(rng, G)
    return (; rng, n, G, g, gs = string.("g", g), x0, z, zg, b)
end
_r1050_rtp(rng, mu) = (while true; v = rand(rng, _R1050_D.Poisson(mu)); v > 0 && return Float64(v); end)
function _r1050_zob(d; re = false)
    mu = [1 / (1 + exp(-(0.2 + 0.5 * d.x0[i] + (re ? d.b[d.g[i]] : 0.0)))) for i in 1:d.n]
    y = [clamp(rand(d.rng, _R1050_D.Beta(m * 8, (1 - m) * 8)), 1e-4, 1 - 1e-4) for m in mu]
    u = rand(d.rng, d.n)
    return [u[i] < 0.08 ? 0.0 : u[i] > 0.92 ? 1.0 : y[i] for i in 1:d.n]
end

# Each fitter takes (seed, scale) and returns the fit with `x` multiplied by `scale`.
function _r1050_skew(seed, s; sdreg = false)
    d = _r1050_base(seed); e = 0.8 .* abs.(randn(d.rng, d.n)) .+ 0.6 .* randn(d.rng, d.n)
    y = 1 .+ 0.5 .* d.x0 .+ (sdreg ? d.b[d.g] : 0.0) .+ exp(-0.2) .* e
    sdreg || return drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1)), SkewNormal();
                     data = (; y, x = d.x0 .* s))
    return drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(nu ~ 1), @formula(sd(g) ~ zg)),
               SkewNormal(); data = (; y, x = d.x0 .* s, zg = d.zg, g = d.gs))
end
function _r1050_tp(seed, s; sdreg = false)
    d = _r1050_base(seed)
    y = [_r1050_rtp(d.rng, exp(0.5 + 0.4 * d.x0[i] + (sdreg ? d.b[d.g[i]] : 0.0))) for i in 1:d.n]
    sdreg || return drm(bf(@formula(y ~ x)), TruncatedPoisson(); data = (; y, x = d.x0 .* s))
    return drm(bf(@formula(y ~ x + (1 | g)), @formula(sd(g) ~ zg)), TruncatedPoisson();
               data = (; y, x = d.x0 .* s, zg = d.zg, g = d.gs))
end
function _r1050_zobfit(seed, s; kind = :fixed)
    d = _r1050_base(seed); y = _r1050_zob(d; re = kind !== :fixed)
    parts = (@formula(sigma ~ 1), @formula(zoi ~ 1), @formula(coi ~ 1))
    kind === :fixed && return drm(bf(@formula(y ~ x), parts...), ZeroOneBeta(); data = (; y, x = d.x0 .* s))
    kind === :re && return drm(bf(@formula(y ~ x + (1 | g)), parts...), ZeroOneBeta();
                               data = (; y, x = d.x0 .* s, g = d.gs))
    return drm(bf(@formula(y ~ x + (1 | g)), parts..., @formula(sd(g) ~ zg)), ZeroOneBeta();
               data = (; y, x = d.x0 .* s, zg = d.zg, g = d.gs))
end
function _r1050_meta(seed, s; re = false)
    d = _r1050_base(seed); v = 0.05 .+ 0.2 .* rand(d.rng, d.n)
    y = 0.3 .+ 0.5 .* d.x0 .+ (re ? d.b[d.g] : 0.0) .+ sqrt.(v .+ 0.25) .* randn(d.rng, d.n)
    re || return drm(bf(@formula(y ~ x + meta_V(v)), @formula(sigma ~ 1)), Gaussian(); data = (; y, v, x = d.x0 .* s))
    return drm(bf(@formula(y ~ x + meta_V(v) + (1 | g)), @formula(sigma ~ 1)), Gaussian();
               data = (; y, v, x = d.x0 .* s, g = d.gs))
end
function _r1050_bivt(seed, s)
    d = _r1050_base(seed); e1 = rand(d.rng, _R1050_D.TDist(5), d.n)
    e2 = 0.5 .* e1 .+ sqrt(0.75) .* rand(d.rng, _R1050_D.TDist(5), d.n)
    y1 = 0.5 .+ 0.6 .* d.x0 .+ e1; y2 = -0.3 .+ 0.4 .* d.x0 .+ 0.7 .* e2
    return drm(bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ 1),
                  sigma2 = @formula(sigma2 ~ 1), nu = @formula(nu ~ 1), rho12 = @formula(rho12 ~ 1)),
               Student(); data = (; y1, y2, x = d.x0 .* s))
end
function _r1050_phylo(seed, s)
    rng = StableRNG(seed); nA = 6; nB = 5; n = nA * nB
    mk(k) = (A = randn(rng, k, k); C = A * A' + k * I; Dg = sqrt.(diag(C)); C ./ (Dg * Dg'))
    CA = mk(nA); CB = mk(nB); x0 = randn(rng, n)
    L = cholesky(Symmetric(kron(CA, CB))).L
    y = 1 .+ 0.5 .* x0 .+ 0.7 .* (L * randn(rng, n)) .+ 0.5 .* randn(rng, n)
    return fit_phylo_interaction(y, [ones(n) x0 .* s], CA, CB; munames = ["(Intercept)", "x"])
end

@testset "#1050 remaining routes: unit-free converged flag" begin
    cells = [
        ("SkewNormal fixed",               (seed, s) -> _r1050_skew(seed, s),               1, 1e6),
        ("SkewNormal sd(g) ~ z",           (seed, s) -> _r1050_skew(seed, s; sdreg = true),    2, 1e5),
        ("TruncatedPoisson fixed",         (seed, s) -> _r1050_tp(seed, s),                 5, 1e6),
        ("TruncatedPoisson sd(g) ~ z",     (seed, s) -> _r1050_tp(seed, s; sdreg = true),      1, 1e7),
        ("ZeroOneBeta fixed",              (seed, s) -> _r1050_zobfit(seed, s),             3, 1e6),
        ("ZeroOneBeta (1 | g)",            (seed, s) -> _r1050_zobfit(seed, s; kind = :re), 1, 1e6),
        ("ZeroOneBeta sd(g) ~ z",          (seed, s) -> _r1050_zobfit(seed, s; kind = :sd), 1, 1e7),
        ("Gaussian meta_V fixed",          (seed, s) -> _r1050_meta(seed, s),               1, 1e6),
        ("Gaussian meta_V (1 | g)",        (seed, s) -> _r1050_meta(seed, s; re = true),    1, 1e7),
        ("bivariate Student",              (seed, s) -> _r1050_bivt(seed, s),               2, 1e5),
        ("fit_phylo_interaction",          (seed, s) -> _r1050_phylo(seed, s),              3, 1e5),
    ]
    @testset "$name, x * $scale" for (name, fitter, seed, scale) in cells
        f1 = _r1050_quiet(() -> fitter(seed, 1.0))
        fs = _r1050_quiet(() -> fitter(seed, scale))
        @test fs.converged                       # read false on the absolute rule
        @test f1.converged                       # ordinary fit: unchanged
        # the same fit in other units of x
        @test fs.loglik ≈ f1.loglik atol = 1e-6
        @test fs.theta[2] * scale ≈ f1.theta[2] rtol = 1e-4
    end

    # A fit stopped at its start is still not converged: `g_tol = 1e6` ends the run
    # there, where Optim's gradient criterion fires trivially.
    @test !_r1050_quiet(() -> begin
        d = _r1050_base(1); y = [_r1050_rtp(d.rng, exp(0.5 + 0.4 * d.x0[i])) for i in 1:d.n]
        drm(bf(@formula(y ~ x)), TruncatedPoisson(); data = (; y, x = d.x0), g_tol = 1e6)
    end).converged
end
