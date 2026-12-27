# refs #1624 — R-style `:` interactions fail with ArgumentError, not MethodError
using DRModels, Random, Test

@testset "issue 1624: colon interactions" begin
    rng = MersenneTwister(42)
    n = 80
    x = randn(rng, n)
    g = rand(rng, ["a", "b", "c"], n)
    h = rand(rng, ["L1", "L2"], n)
    y = @. 0.3 + 0.5 * x + randn(rng)
    data_xg = (; y, x, g)
    data_gh = (; y, g, h)
    err_xg = try
        drm(bf(@formula(y ~ x + x:g), @formula(sigma ~ 1)), Gaussian(); data = data_xg)
        nothing
    catch e
        e
    end
    @test err_xg isa ArgumentError
    msg_xg = sprint(showerror, err_xg)
    @test occursin("x:g", msg_xg) || occursin("x & g", msg_xg)
    err_gh = try
        drm(bf(@formula(y ~ g + h + g:h), @formula(sigma ~ 1)), Gaussian(); data = data_gh)
        nothing
    catch e
        e
    end
    @test err_gh isa ArgumentError
    msg_gh = sprint(showerror, err_gh)
    @test occursin("g:h", msg_gh) || occursin("&", msg_gh)
    # Julia groups these differently: `(x:g) + z` is a tuple of terms, `x:g + z` is `x:(g + z)`.
    z = randn(rng, n)
    k = rand(rng, 1:3, n)
    data = (; y, x, g, h, z, k)
    for (f, r, amp, star) in (
            (@formula(y ~ x + x:g), "x:g", "x & g", "x * g"),
            (@formula(y ~ (x:g) + z), "x:g", "x & g", "x * g"),
            (@formula(y ~ x:g + z), "x:g", "x & g", "x * g"),
            (@formula(y ~ z + x:g + h), "x:g", "x & g", "x * g"),
            (@formula(y ~ x + x:g + (1 | h)), "x:g", "x & g", "x * g"),
            (@formula(y ~ x:g:h), "x:g:h", "x & g & h", "x * g * h"),
            (@formula(y ~ (x:g) & z), "x:g", "x & g", "x * g"))
        err = try
            drm(bf(f, @formula(sigma ~ 1)), Gaussian(); data)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test all(s -> occursin("`$s`", msg), (r, amp, star))
        @test occursin("looser", msg)
    end
    # `:` inside another call is an ordinary Julia range and stays allowed.
    fit_range = drm(bf(@formula(y ~ sum(1:k)), @formula(sigma ~ 1)), Gaussian(); data)
    fit_tri = drm(bf(@formula(y ~ t), @formula(sigma ~ 1)), Gaussian();
        data = (; y, t = k .* (k .+ 1) ./ 2))
    @test loglikelihood(fit_range) ≈ loglikelihood(fit_tri) rtol = 1e-10
    fit = drm(bf(@formula(y ~ x * g), @formula(sigma ~ 1)), Gaussian(); data = data_xg)
    @test isfinite(loglikelihood(fit))
end
