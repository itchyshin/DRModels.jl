# #1562: nested lrtest on the same response but perturbed predictors must be refused.
using DRModels, StatsModels, Random, Test

function _argmsg(f)
    try
        f()
        error("expected ArgumentError")
    catch err
        err isa ArgumentError || rethrow()
        return err.msg
    end
end

@testset "#1562 lrtest predictor fingerprint guard" begin
    Random.seed!(2020)
    n = 40
    x = randn(n)
    y = 1.0 .+ 0.5 .* x .+ 0.3 .* randn(n)

    reduced = drm(bf(@formula(y ~ x)), Gaussian(); data = (; y, x))
    x_bad = copy(x)
    x_bad[10:15] .= 1_000.0
    z = randn(n)
    full = drm(bf(@formula(y ~ x + z)), Gaussian(); data = (; y, x = x_bad, z))

    msg = _argmsg(() -> lrtest(reduced, full))
    @test occursin("lrtest", msg)
    @test occursin("different values of the predictor(s) x.", msg)
    @test occursin("lrt_boundary: the two fits used different values", _argmsg(() -> lrt_boundary(full, reduced)))

    # identical data still compares
    full_ok = drm(bf(@formula(y ~ x + z)), Gaussian(); data = (; y, x, z))
    t = lrtest(reduced, full_ok)
    @test t.dof == 1
    @test t.statistic > 0
end

@testset "#1562 only the rows the fit used are compared" begin
    rng = Random.MersenneTwister(1562)
    n = 60
    x = randn(rng, n); z = randn(rng, n)
    clean(y) = (; y, x, z)
    # one more row, with a missing response: every route drops it
    extra(y) = (; y = vcat(y, NaN), x = vcat(x, 9.0), z = vcat(z, 9.0))
    extra_missing(y) = merge(extra(y), (; y = vcat(Vector{Union{Missing,Float64}}(y), missing)))
    cases = ((Gaussian(), 1.0 .+ 0.5 .* x .+ randn(rng, n)),
             (DRModels.Poisson(), Float64.(rand(rng, 0:6, n))))
    for (fam, y) in cases
        small = drm(bf(@formula(y ~ x)), fam; data = clean(y))
        big = drm(bf(@formula(y ~ x + z)), fam; data = clean(y))
        want = lrtest(small, big).statistic
        for d in (extra(y), extra_missing(y))
            big_d = drm(bf(@formula(y ~ x + z)), fam; data = d)
            @test lrtest(small, big_d).statistic ≈ want rtol = 1e-6
        end
        # a different value in a used row is refused, with and without the extra row
        x2 = copy(x); x2[3] += 1.0
        for d in (merge(clean(y), (; x = x2)), merge(extra(y), (; x = vcat(x2, 9.0))))
            bad = drm(bf(@formula(y ~ x + z)), fam; data = d)
            @test occursin("different values of the predictor", _argmsg(() -> lrtest(small, bad)))
        end
        # a centred copy under the same name is refused, and the message says so
        centred = drm(bf(@formula(y ~ x + z)), fam; data = merge(clean(y), (; x = x .- sum(x) / n)))
        @test occursin("centred or rescaled", _argmsg(() -> lrtest(small, centred)))
    end
end

@testset "#1562 bivariate: complete cases and partly observed rows" begin
    rng = Random.MersenneTwister(15620)
    n = 60
    x = randn(rng, n); z = randn(rng, n)
    d = (; y1 = 0.5 .* x .+ randn(rng, n), y2 = randn(rng, n), x, z)
    small_f = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
                 sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    big_f = bf(mu1 = @formula(y1 ~ x + z), mu2 = @formula(y2 ~ x),
               sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    # a row with one missing response is dropped by default, so its predictors do not matter
    d_extra = (; y1 = vcat(d.y1, 0.3), y2 = vcat(d.y2, NaN), x = vcat(x, 9.0), z = vcat(z, 9.0))
    small = drm(small_f, Gaussian(); data = d)
    @test lrtest(small, drm(big_f, Gaussian(); data = d_extra)).dof == 1
    # and it is used under `response = "include"`, so there they do
    inc = miss_control(response = "include")
    small_i = drm(small_f, Gaussian(); data = d_extra, missing = inc)
    @test lrtest(small_i, drm(big_f, Gaussian(); data = d_extra, missing = inc)).dof == 1
    d_moved = merge(d_extra, (; x = vcat(x, 5.0)))
    moved = drm(big_f, Gaussian(); data = d_moved, missing = inc)
    @test occursin("different values of the predictor", _argmsg(() -> lrtest(small_i, moved)))
end
