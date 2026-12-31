# P53c: univariate Gaussian `missing = miss_control(response = "include")`.
# Design shared with the bivariate include (train 4, #1409): rows with a missing response keep a
# NaN in `fit.obs[:mu]` (read by `_used_row_mask`), contribute no likelihood term, and every
# per-row output returns the rows used (`nobs(fit)`). The likelihood of the kept rows is the
# likelihood of the observed rows, so each fit must equal the fit on the pre-dropped data exactly.
using DRModels
using Test, Random, Logging

function _uni_data(seed; n = 80, miss = (3, 11, 12, 40, 77))
    rng = MersenneTwister(seed)
    x = randn(rng, n); g = repeat(1:8, inner = n ÷ 8)
    u = randn(rng, 8)
    y = Vector{Union{Missing,Float64}}(1 .+ 0.5 .* x .+ 0.7 .* u[g] .+ exp.(0.1 .+ 0.2 .* x) .* randn(rng, n))
    y[collect(miss)] .= missing
    return (y = y, x = x, g = g)
end
_complete(d) = (k = findall(!ismissing, d.y); (y = Float64.(d.y[k]), x = d.x[k], g = d.g[k]))
const _INC = miss_control(response = "include")
const _quiet_logger = Logging.NullLogger()

@testset "univariate Gaussian response include (P53c)" begin
    d = _uni_data(1); dc = _complete(d); nmiss = count(ismissing, d.y)
    f = bf(@formula(y ~ x), @formula(sigma ~ x))

    @testset "fixed-effect location-scale: same fit as the complete cases, silent, used rows" begin
        fi = nothing; @test_logs min_level = Logging.Warn (fi = drm(f, Gaussian(); data = d, missing = _INC))
        fc = drm(f, Gaussian(); data = dc)
        @test nobs(fi) == length(dc.y) == nobs(fc)
        @test loglik(fi) ≈ loglik(fc) atol = 1e-9
        @test coef(fi, :mu) ≈ coef(fc, :mu) atol = 1e-7
        @test coef(fi, :sigma) ≈ coef(fc, :sigma) atol = 1e-7
        @test length(fitted(fi)) == length(residuals(fi)) == length(sigma(fi)) == nobs(fi)
        @test fitted(fi) ≈ fitted(fc) atol = 1e-7
        @test length(fi.obs[:mu]) == length(d.y) && count(isnan, fi.obs[:mu]) == nmiss   # the marker
        # the default policy gives the same fit but says so
        fdef = nothing; @test_logs (:warn, r"dropped") (fdef = drm(f, Gaussian(); data = d))
        @test loglik(fdef) ≈ loglik(fi) atol = 1e-12
        # `"drop"` is the default
        fdrop = nothing; @test_logs (:warn, r"dropped") (fdrop = drm(f, Gaussian(); data = d, missing = miss_control(response = "drop")))
        @test loglik(fdrop) ≈ loglik(fi) atol = 1e-12
    end

    @testset "no missing response: include changes nothing" begin
        a = drm(f, Gaussian(); data = dc, missing = _INC); b = drm(f, Gaussian(); data = dc)
        @test a.theta == b.theta && loglik(a) == loglik(b) && nobs(a) == nobs(b)
    end

    @testset "no missing response, response far from unit scale: same route as no control" begin
        # sd(y) outside [0.01, 100] is fitted on y / sd(y) (#936). The response policy must not
        # take the fit off that route.
        for s in (1e4, 1e-4), mc in (_INC, miss_control(response = "drop"))
            big = (y = dc.y .* s, x = dc.x, g = dc.g)
            for fm in (f, bf(@formula(y ~ x + (1 | g))))
                a = drm(fm, Gaussian(); data = big, missing = mc); b = drm(fm, Gaussian(); data = big)
                @test a.theta == b.theta && loglik(a) == loglik(b) && nobs(a) == nobs(b)
                @test a.vcov == b.vcov
            end
        end
    end

    @testset "offset(z) on the mean: include is silent there too" begin
        z = 0.3 .* randn(MersenneTwister(9), length(d.y))
        dz = (y = d.y, x = d.x, g = d.g, z = z); k = findall(!ismissing, d.y)
        fo = bf(@formula(y ~ x + offset(z)))
        fi = nothing; @test_logs min_level = Logging.Warn (fi = drm(fo, Gaussian(); data = dz, missing = _INC))
        fc = drm(fo, Gaussian(); data = (y = dc.y, x = dc.x, g = dc.g, z = z[k]))
        @test nobs(fi) == nobs(fc)
        @test loglik(fi) ≈ loglik(fc) atol = 1e-9
        @test_logs (:warn, r"dropped") drm(fo, Gaussian(); data = dz, missing = miss_control(response = "drop"))
    end

    @testset "weights follow their rows" begin
        w = 0.5 .+ rand(MersenneTwister(5), length(d.y)); k = findall(!ismissing, d.y)
        fi = drm(f, Gaussian(); data = d, weights = w, missing = _INC)
        fc = drm(f, Gaussian(); data = dc, weights = w[k])
        @test loglik(fi) ≈ loglik(fc) atol = 1e-9
        @test coef(fi, :mu) ≈ coef(fc, :mu) atol = 1e-7
    end

    @testset "REML on the observed rows" begin
        fi = drm(f, Gaussian(); data = d, method = :ML, missing = _INC)   # ML reference
        r1 = drm(bf(@formula(y ~ x)), Gaussian(); data = d, method = :REML, missing = _INC)
        r2 = drm(bf(@formula(y ~ x)), Gaussian(); data = dc, method = :REML)
        @test loglik(r1) ≈ loglik(r2) atol = 1e-9
        @test coef(r1, :mu) ≈ coef(r2, :mu) atol = 1e-7
    end

    @testset "mean random intercept (1 | g)" begin
        fr = bf(@formula(y ~ x + (1 | g)))
        fi = drm(fr, Gaussian(); data = d, missing = _INC)
        fc = drm(fr, Gaussian(); data = dc)
        @test loglik(fi) ≈ loglik(fc) atol = 1e-8
        @test coef(fi, :mu) ≈ coef(fc, :mu) atol = 1e-6
        @test length(fitted(fi)) == nobs(fi)
        fq = nothing; @test_logs min_level = Logging.Warn (fq = drm(fr, Gaussian(); data = d, missing = _INC))
        @test length(residuals(fq; type = :quantile)) == nobs(fq)
    end

    @testset "the NaN row marker is kept on every route" begin
        used = .!ismissing.(d.y)
        full = merge(d, (v = fill(0.2, length(d.y)), sp = "s" .* string.(d.g)))
        cc = map(col -> identity.(col[used]), full)
        cc = merge(cc, (y = Float64.(cc.y),))
        tree = "(((s1:0.25,s2:0.25):0.25,(s3:0.25,s4:0.25):0.25):0.5,((s5:0.25,s6:0.25):0.25,(s7:0.25,s8:0.25):0.25):0.5);"
        models = (
            (bf(@formula(y ~ x + (1 | g))), (;)),
            (bf(@formula(y ~ x + (1 + x | g))), (;)),
            (bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | g))), (;)),
            (bf(@formula(y ~ x + meta_V(v))), (;)),
            (bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ 1)), (;)),
            (bf(@formula(y ~ x + phylo(1 | sp))), (; tree)),
            (bf(@formula(y ~ x), @formula(sigma ~ 1 + phylo(1 | sp))), (; tree)),
        )
        for (fm, kw) in models
            fi = drm(fm, Gaussian(); data = full, missing = _INC, kw...)
            fc = drm(fm, Gaussian(); data = cc, kw...)
            @test isnan.(fi.obs[:mu]) == .!used
            @test fi.obs[:mu][used] == cc.y
            @test nobs(fi) == nobs(fc) == count(used)
            @test loglik(fi) ≈ loglik(fc) atol = 1e-8
            @test fitted(fi) ≈ fitted(fc) atol = 1e-6
            @test fitted(fi; re = :zero) ≈ fitted(fc; re = :zero) atol = 1e-6
            @test residuals(fi) ≈ residuals(fc) atol = 1e-6
            @test sigma(fi) ≈ sigma(fc) atol = 1e-6
            @test convergence_status(fi) === convergence_status(fc)
            sd_line(m) = filter(l -> occursin("Residual SD (response scale)", l), split(sprint(show, MIME("text/plain"), m), '\n'))
            @test length(sd_line(fi)) == length(sd_line(fc)) == 1
            sd_values(m) = [parse(Float64, r.match) for r in eachmatch(r"\d+\.\d+", only(sd_line(m)))]
            @test sd_values(fi) ≈ sd_values(fc) atol = 2e-4   # printed to 4 decimals
            @test length(simulate(fi; re = :zero, rng = MersenneTwister(1))) == nobs(fi)
            # the draw is centred on the population mean, on the used rows
            z = DRModels._fit_random_effects_zero(fi)
            @test z.means[:mu][used] ≈ fitted(fc; re = :zero) atol = 1e-6
            @test length(z.means[:mu]) == length(z.scales[:sigma]) == length(d.y)
        end
    end

    @testset "Pearson residuals are computed on the used rows" begin
        used = .!ismissing.(d.y)
        full = merge(d, (v = fill(0.2, length(d.y)), sp = "s" .* string.(d.g)))
        cc = map(col -> identity.(col[used]), full)
        cc = merge(cc, (y = Float64.(cc.y),))
        tree = "(((s1:0.25,s2:0.25):0.25,(s3:0.25,s4:0.25):0.25):0.5,((s5:0.25,s6:0.25):0.25,(s7:0.25,s8:0.25):0.25):0.5);"
        for fm in (f, bf(@formula(y ~ x + meta_V(v))))
            fi = drm(fm, Gaussian(); data = full, missing = _INC)
            fc = drm(fm, Gaussian(); data = cc)
            r = residuals(fi; type = :pearson)
            @test length(r) == nobs(fi) && all(isfinite, r)
            @test r ≈ residuals(fc; type = :pearson) atol = 1e-6
        end
        # A random effect on sigma is refused (#1365): `scales[:sigma]` is the population sigma, so
        # this route used to return residuals that ignored the effect (off by up to 1.2 from
        # drmTMB's on a 120-row example).
        fp = drm(bf(@formula(y ~ x), @formula(sigma ~ 1 + phylo(1 | sp))), Gaussian();
                 data = full, missing = _INC, tree)
        @test_throws "fixed-effect fits only" residuals(fp; type = :pearson)
    end

    @testset "simulate and bootstrap on a (1 | g) fit with the marker" begin
        fr = bf(@formula(y ~ x + (1 | g)))
        fi = drm(fr, Gaussian(); data = d, missing = _INC)
        ys = simulate(fi; data = d, rng = MersenneTwister(2))
        @test length(ys) == nobs(fi) && all(isfinite, ys)
        dh = merge(d, (h = repeat(1:10, 8),))   # two crossed random intercepts
        f2 = with_logger(() -> drm(bf(@formula(y ~ x + (1 | g) + (1 | h))), Gaussian(); data = dh, missing = _INC), _quiet_logger)
        y2 = simulate(f2; data = dh, rng = MersenneTwister(2))
        @test length(y2) == nobs(f2) && all(isfinite, y2)
        b = with_logger(() -> bootstrap_ci(fi; data = d, B = 10, rng = MersenneTwister(3)), _quiet_logger)
        @test all(r -> isfinite(r.lower) && isfinite(r.upper) && r.lower < r.upper, b)
    end

    @testset "REML: a factor level seen only on missing-response rows" begin
        df = (y = [0.1, 1.0, 0.6, 1.4, 1.7, 2.3, missing], h = ["a", "b", "a", "b", "a", "b", "c"])
        dfc = (y = Float64.(df.y[1:6]), h = df.h[1:6])
        fh = bf(@formula(y ~ h))
        fi = drm(fh, Gaussian(); data = df, method = :REML, missing = _INC)
        fc = drm(fh, Gaussian(); data = dfc, method = :REML)
        @test nobs(fi) == nobs(fc) == 6
        @test coef(fi) ≈ coef(fc) atol = 1e-7
        @test loglik(fi) ≈ loglik(fc) atol = 1e-9
        @test isnan.(fi.obs[:mu]) == ismissing.(df.y)
        @test convergence_status(fi) === convergence_status(fc)
    end

    @testset "default control refused; predictor = \"model\" needs mi(x)" begin
        err = try drm(f, Gaussian(); data = d, missing = miss_control()); nothing catch e; e end
        @test err isa ArgumentError && occursin("response = \"include\"", err.msg)
        ok = drm(f, Gaussian(); data = dc, missing = miss_control(response = "drop"))   # complete data passes
        @test nobs(ok) == length(dc.y)
        err2 = try drm(f, Gaussian(); data = d, missing = miss_control(response = "include", predictor = "model")); nothing catch e; e end
        @test err2 isa ArgumentError && occursin("mi(x)", err2.msg)
    end

    @testset "a missing predictor: error under include, dropped with a warning under drop" begin
        x2 = Vector{Union{Missing,Float64}}(d.x); x2[5] = missing
        d2 = (y = d.y, x = x2, g = d.g)
        err = try drm(f, Gaussian(); data = d2, missing = _INC); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("1 rows have a missing predictor value (x)", err.msg)
        dz = merge(d, (z = x2,))   # a missing offset value is a missing predictor too
        @test_throws ArgumentError drm(bf(@formula(y ~ x + offset(z))), Gaussian(); data = dz, missing = _INC)
        fd = nothing
        @test_logs (:warn, r"dropped 1 of 80 rows with a missing predictor value") match_mode = :any (fd = drm(f, Gaussian(); data = d2, missing = miss_control(response = "drop")))
        @test nobs(fd) == length(dc.y) - 1
    end
end
