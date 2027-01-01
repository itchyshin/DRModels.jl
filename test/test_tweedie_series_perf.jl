# #1544: the Dunn–Smyth series for a repeated power must stay allocation-light and
# agree with an independent sum. The nu~1 random-intercept fit below is the
# issue's n=25 reproducer (power at the upper clamp, window of several thousand
# terms).
using DRModels
using ForwardDiff
using Random
using SpecialFunctions: loggamma
using Test

function _series_ref_logpdf(y, μ, φ, p)
    λ = μ^(2 - p) / (φ * (2 - p))
    y == 0 && return -λ
    α = (2 - p) / (1 - p)
    γ = φ * (p - 1) * μ^(p - 1)
    z = log(λ) - α * log(y) + α * log(γ)
    win = DRModels._tweedie_window(DRModels._tw_value(z), DRModels._tw_value(α))
    win === nothing && return oftype(z, NaN)
    jl, jh = win
    logWj(j) = j * z - loggamma(Float64(j) + 1.0) - loggamma(-j * α)
    m = logWj(jl)
    for j in (jl + 1):jh
        t = logWj(j)
        m = t > m ? t : m
    end
    s = zero(m)
    for j in jl:jh
        s += exp(logWj(j) - m)
    end
    return -λ - y / γ - log(y) + m + log(s)
end

@testset "Tweedie series cache (#1544)" begin
    @testset "value, gradient, and nested derivative match an independent series" begin
        for (y, μ, φ, p) in ((1.2, 2.0, 1.5, 1.5),
                             (1.0, 1.0, 1.0, 1.8),
                             (0.4, 0.7, 2.5, 1.2),
                             (0.0, 2.0, 1.0, 1.5),
                             (1.0, 1.0, 1.0, 1 + 1 / (1 + exp(-12))))
            got = DRModels._logpdf_tweedie(y, μ, φ, p)
            ref = _series_ref_logpdf(y, μ, φ, p)
            @test abs(got - ref) < 1e-8
        end
        pack(θ) = (1.0, exp(θ[1]), exp(2 * θ[2]), 1 + 1 / (1 + exp(-θ[3])))
        for η in (0.0, 4.0, 8.0, 12.0)
            θ = [0.2, -0.1, η]
            g1 = ForwardDiff.gradient(th -> DRModels._logpdf_tweedie(pack(th)...), θ)
            g2 = ForwardDiff.gradient(th -> _series_ref_logpdf(pack(th)...), θ)
            @test maximum(abs, g1 .- g2) < 1e-8
        end
        for p in (1.5, 1.8, 1 + 1 / (1 + exp(-12)))
            d2 = ForwardDiff.derivative(u -> ForwardDiff.derivative(
                v -> DRModels._logpdf_tweedie(1.1, exp(v), 1.0, p), u), 0.2)
            d2r = ForwardDiff.derivative(u -> ForwardDiff.derivative(
                v -> _series_ref_logpdf(1.1, exp(v), 1.0, p), u), 0.2)
            @test abs(d2 - d2r) < 1e-8
        end
        # Order 4 is the parameter Hessian wrapped around the two η derivatives.
        # Degree 3 would drop those terms; this locks the degree-4 path.
        θ0 = [0.2, -0.1, 0.0]
        nest(th, pdf) = ForwardDiff.derivative(u -> ForwardDiff.derivative(
            v -> pdf(1.1, exp(th[1] + v), exp(2 * th[2]),
                     1 + 1 / (1 + exp(-th[3]))), u), 0.0)
        h1 = ForwardDiff.hessian(th -> nest(th, DRModels._logpdf_tweedie), θ0)
        h2 = ForwardDiff.hessian(th -> nest(th, _series_ref_logpdf), θ0)
        @test maximum(abs, h1 .- h2) < 1e-6
    end

    # Observations that share a power can peak far apart. The value must not
    # depend on what the slot stored before, and the gap must not be filled.
    # Each block runs in its own task, so it starts from an empty cache.
    @testset "small and very large peaks at one power, in turn" begin
        cases = ((1.2, 2.0, 1.5, 1.5), (1.0, 1.0, 4e-7, 1.5), (1.2, 2.0, 1.5, 1.5))
        logz(y, μ, φ, p) = (α = (2 - p) / (1 - p);
            log(μ^(2 - p) / (φ * (2 - p))) - α * log(y) + α * log(φ * (p - 1) * μ^(p - 1)))
        @test first(DRModels._tweedie_window(logz(cases[2]...), -1.0)) > 4_000_000
        got, grads, stored = fetch(Threads.@spawn begin
            v = [DRModels._logpdf_tweedie(c...) for c in cases]
            g = [ForwardDiff.gradient(q -> DRModels._logpdf_tweedie(c[1], q[1], q[2], q[3]),
                                      [c[2], c[3], c[4]]) for c in cases]
            v, g, maximum(length(s.logfact) for s in DRModels._tw_cache().slots)
        end)
        for (k, c) in pairs(cases)
            @test isfinite(got[k])
            @test got[k] ≈ _series_ref_logpdf(c...) rtol = 1e-10
            gref = ForwardDiff.gradient(q -> _series_ref_logpdf(c[1], q[1], q[2], q[3]),
                                        [c[2], c[3], c[4]])
            @test grads[k] ≈ gref rtol = 1e-7
        end
        @test stored < 100_000
    end

    @testset "a peak at the end of a long stored range" begin
        c = (1.0, 1.0, 2 / 3_500_000, 1.5)
        got = fetch(Threads.@spawn begin
            slot = DRModels._tw_slot!(DRModels._tw_cache(), -1.0)
            DRModels._tw_ensure!(slot, -1.0, 1, 3_500_000)
            DRModels._logpdf_tweedie(c...)
        end)
        @test got ≈ _series_ref_logpdf(c...) rtol = 1e-10
    end

    @testset "a window past the half-width limit is refused without storing it" begin
        c = (1.0, 1.0, 2e-13, 1.5)                       # peak near 1e13
        @test isnan(_series_ref_logpdf(c...))
        got, stored = fetch(Threads.@spawn (DRModels._logpdf_tweedie(c...),
                                            length(only(DRModels._tw_cache().slots).logfact)))
        @test isnan(got)
        @test stored < 1_000
    end

    @testset "a repeated clamp-window gradient does not allocate" begin
        f(θ) = DRModels._logpdf_tweedie(1.0, exp(θ[1]), exp(2 * θ[2]),
                                         1 + 1 / (1 + exp(-θ[3])))
        θ = [0.0, 0.0, 12.0]
        ForwardDiff.gradient(f, θ)
        @test (@allocated ForwardDiff.gradient(f, θ)) < 10_000
    end

    @testset "nu ~ 1 random intercept stays fast and matches the pre-cache fit" begin
        # Identified coefficients and loglik from main before this cache
        # (seed 1, G = m = 5). The power coefficient sits on the flat upper
        # clamp, so its working-scale value is not an estimand.
        loglik_ref = -23.19665797878853
        theta_id = [0.2446586845787763, 0.17005189682598912,
                    -0.7825094834662828, -1.459577933931878]
        Random.seed!(1)
        G, m = 5, 5
        g = repeat(1:G; inner = m)
        data = (; y = abs.(randn(G * m)) .+ 0.5, x = randn(G * m), g)
        fml = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(nu ~ 1))
        drm(fml, Tweedie(); data = data)
        timed = @timed drm(fml, Tweedie(); data = data)
        # A busy shared runner can hold one fit past the limit; a slow fit is slow every time.
        for _ in 1:2
            timed.time < 40 && break
            timed = @timed drm(fml, Tweedie(); data = data)
        end
        fit = timed.value
        @test abs(fit.loglik - loglik_ref) < 1e-8
        @test maximum(abs, fit.theta[[1, 2, 3, 5]] .- theta_id) < 1e-6
        @test fit.theta[4] > 12
        @test timed.time < 40
        @test timed.bytes < 50_000_000
    end
end
