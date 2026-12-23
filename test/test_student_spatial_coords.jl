# Student `spatial(1 | g, coords)` and `spatial(1 + x1 | g, coords)` (no SD formula): the coordinate route uses
# drmTMB's fixed-range kernel, exp(-d / r) + 1e-6 I with r the median positive pairwise distance, and
# TMB-convention Laplace, like the Poisson, Gamma and NB2 routes. The `+ x1` form is drmTMB's independent
# intercept and slope (two SDs, correlation fixed at 0). Before this slice Julia refused both cells (gap map
# cells `student|spatial|lab0|q1|sd-none|cm0|ML` and `...|q2|...`, R-only).
# Reference: drmTMB 0.8.1, ML (test/fixtures/student_spatial/reference_drmtmb.csv; script
# ref_student_spatial.R, same folder). Rule fixed before the Julia run:
#   |logLik diff| <= 1e-4; each fixed effect within 1e-3 R standard errors; each log SD within 5e-3;
#   R reports is_converged() = TRUE (otherwise the cell is flagged, not counted).
using DRModels, Test, DelimitedFiles, Logging

const _STS_DIR = joinpath(@__DIR__, "fixtures", "student_spatial")
const _STS_COORDS = joinpath(@__DIR__, "fixtures", "struct_sd_counts", "coords.csv")

@testset "Student spatial(coords) reproduces drmTMB's fixed-range fits" begin
    m, h = readdlm(joinpath(_STS_DIR, "data_student_spatial.csv"), ',', Any; header = true)
    h = String.(vec(h)); col(n) = m[:, findfirst(==(n), h)]
    d = (; y = Float64.(col("y")), x1 = Float64.(col("x1")), x2 = Float64.(col("x2")),
         x3 = Float64.(col("x3")), g = String.(col("g")))
    cm = readdlm(_STS_COORDS, ',', Any; skipstart = 1)
    coords = Dict(String(cm[i, 1]) => [Float64(cm[i, 2]), Float64(cm[i, 3])] for i in 1:size(cm, 1))
    r, rh = readdlm(joinpath(_STS_DIR, "reference_drmtmb.csv"), ',', Any; header = true)
    fits = Dict{String,Any}()
    for (cell, term, nsd) in (("q1", "spatial(1 | g)", 1), ("q2", "spatial(1 + x1 | g)", 2))
        rows = findall(==(cell), String.(r[:, 1]))
        est = Float64.(r[rows, 4]); llR = Float64(r[rows[1], 6])
        nfix = length(rows) - nsd
        se = Float64.(r[rows[1:nfix], 5])
        @test all(lowercase.(string.(r[rows, 7])) .== "true")              # R: is_converged() TRUE
        fml = cell == "q1" ? @formula(y ~ x1 + x2 + x3 + spatial(1 | g)) :
                             @formula(y ~ x1 + x2 + x3 + spatial(1 + x1 | g))
        fit = drm(bf(fml, @formula(sigma ~ 1)), Student(); data = d, coords = coords)
        fits[cell] = fit
        @testset "$term" begin
            @test fit.converged
            @test length(fit.theta) == length(rows)       # betas, log sigma, nu predictor, log SDs; no range parameter
            @test loglikelihood(fit) ≈ llR atol = 1e-4
            @test all(abs.(fit.theta[1:nfix] .- est[1:nfix]) .<= 1e-3 .* se)
            @test all(abs.(fit.theta[nfix+1:end] .- est[nfix+1:end]) .<= 5e-3)
        end
    end

    # Structure of the fit: names, nobs, finite uncertainty, SD labels use the slope variable name.
    q1, q2 = fits["q1"], fits["q2"]
    @test nobs(q2) == 400 && nobs(q1) == 400
    for f in (q1, q2)
        @test all(isfinite, stderror(f)) && all(isfinite, vcov(f))
        @test size(vcov(f)) == (length(f.theta), length(f.theta))
    end
    @test Dict(q2.blocks)[:resd] == 7:8 && Dict(q1.blocks)[:resd] == 7:7
    @test Dict(q2.coefnames)[:resd] == ["g", "g:x1"] && Dict(q1.coefnames)[:resd] == ["g"]
    @test sort(collect(keys(re_sd(q2))); by = string) == [:g, Symbol("g:x1")]
    @test collect(keys(re_sd(q1))) == [:g]
    @test re_sd(q2)[:g] ≈ exp(q2.theta[7]) && re_sd(q2)[Symbol("g:x1")] ≈ exp(q2.theta[8])

    # #1772: no fixed +-30 box on the spatial log SD or the residual log scale. The objective is
    # integrated over the scaled effect b / s, so it is finite and accurate however small the SD is:
    # the SD -> 0 limit is one value (505.2408904416 on this data, the value the earlier form gave at
    # log SD -25), where 1e18 was returned from log SD -30.1 down. The fit itself is unchanged
    # (logLik -470.1264024694 before the change).
    @test loglikelihood(q1) ≈ -470.1264024694 atol = 1e-6
    at(j, v) = (t = copy(q1.theta); t[j] = v; q1.nll(t))
    for v in (-25.0, -29.9, -30.1, -40.0, -100.0, -300.0, -800.0)
        @test at(7, v) ≈ 505.2408904416 atol = 1e-6
    end
    @test at(7, 29.0) ≈ 1624.46601288596 rtol = 1e-9      # as before, inside the old box
    @test at(7, 31.0) - at(7, 29.0) ≈ 2 * 40 atol = 1e-6  # G log s for the 40 sites
    @test isfinite(at(5, 31.0)) && at(5, 31.0) < 1e17     # residual log scale beyond the old box
    @test at(7, 400.0) - at(7, 29.0) ≈ 371 * 40 rtol = 1e-9
    @test at(7, NaN) == 1e18                              # really not finite: still rejected
    for k in (7, 8), v in (-30.1, -40.0, -800.0)          # both SDs of the slope form
        t = copy(q2.theta); t[k] = v
        t25 = copy(q2.theta); t25[k] = -25.0
        @test q2.nll(t) ≈ q2.nll(t25) rtol = 1e-9
        @test q2.nll(t) < 1e17
    end
    # Data without a spatial effect: the SD heads to zero and the fit ends as a boundary fit.
    # The response is stored in a file because MersenneTwister draws differ between Julia versions. It is
    # 0.3 + 0.5 x1 + 0.4 t_5 noise, drawn on Julia 1.13 with MersenneTwister(2).
    let y0 = vec(readdlm(joinpath(_STS_DIR, "y_no_spatial_effect.csv")))
        @test length(y0) == length(d.y)
        f0 = with_logger(NullLogger()) do
            drm(bf(@formula(y ~ x1 + spatial(1 | g)), @formula(sigma ~ 1)), Student();
                data = merge(d, (; y = y0)), coords = coords)
        end
        @test f0.converged && loglikelihood(f0) > -1e17
        @test re_sd(f0)[:g] < 1e-4
        @test DRModels.convergence_status(f0) === :boundary
    end

    # se = false: same point estimate, uncertainty skipped (NaN), still converged.
    q2n = drm(bf(@formula(y ~ x1 + x2 + x3 + spatial(1 + x1 | g)), @formula(sigma ~ 1)), Student();
              data = d, coords = coords, se = false)
    @test q2n.converged && all(isnan, vcov(q2n))
    @test maximum(abs.(q2n.theta .- q2.theta)) < 1e-6

    # A second structured marker is refused, not silently dropped (it used to fit spatial(1 | g) alone).
    h2 = String.(col("g2")); dh = merge(d, (; h = h2))
    for second in (:(relmat(1 | h)), :(animal(1 | h)), :(phylo(1 | h)), :(spatial(1 | h)))
        for lhs in (:(spatial(1 | g)), :(spatial(1 + x1 | g)))
            f = bf(@eval(@formula(y ~ x1 + $lhs + $second)), @formula(sigma ~ 1))
            err = try drm(f, Student(); data = dh, coords = coords); nothing catch e; e end
            @test err !== nothing
            @test occursin("one structured term per formula", sprint(showerror, err))
        end
    end

    # `sigma` / `nu` must be the constant intercept: a single non-intercept column is refused too.
    dz = merge(d, (; z = Float64.(col("z"))))
    for (sg, nu) in ((@formula(sigma ~ 0 + z), @formula(nu ~ 1)), (@formula(sigma ~ 1), @formula(nu ~ 0 + z)),
                     (@formula(sigma ~ z), @formula(nu ~ 1)))
        err = try drm(bf(@formula(y ~ x1 + spatial(1 | g)), sg, nu), Student(); data = dz, coords = coords); nothing catch e; e end
        @test err isa ArgumentError && occursin("requires `sigma ~ 1` and `nu ~ 1`", err.msg)
    end

    # Forgotten `coords`: a refusal that names the term (slope form) or the structured marker (intercept form).
    err1 = try drm(bf(@formula(y ~ x1 + spatial(1 | g)), @formula(sigma ~ 1)), Student(); data = d); nothing catch e; e end
    err2 = try drm(bf(@formula(y ~ x1 + spatial(1 + x1 | g)), @formula(sigma ~ 1)), Student(); data = d); nothing catch e; e end
    @test err1 !== nothing && occursin("structured", sprint(showerror, err1))
    @test err2 !== nothing && occursin("spatial(1 + x1 | g)", sprint(showerror, err2))

    # A missing value in the slope column drops that row (the shared complete-case rule), nobs 399.
    x1m = Union{Missing,Float64}[i == 5 ? missing : v for (i, v) in enumerate(d.x1)]
    dm = merge(d, (; x1 = x1m))
    fm = @test_logs (:warn, r"dropped 1 of 400") match_mode = :any drm(
        bf(@formula(y ~ x1 + x2 + x3 + spatial(1 + x1 | g)), @formula(sigma ~ 1)), Student(); data = dm, coords = coords)
    @test nobs(fm) == 399
end
