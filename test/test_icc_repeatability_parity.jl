# test_icc_repeatability_parity.jl — parity regression tests for `icc` and
# `repeatability` (scorecard rows `ft_icc` and `ft_repeatability`, D4/D11/D21).
#
# Pins:
#   1. All four outputs (`estimate`, `se`, `ci.lower`, `ci.upper`) against
#      drmTMB's recorded numerical outputs in
#      `test/fixtures/musigma_ranef_745/native_repeatability.tsv` (closes the
#      `lower`/`upper` gap left untested by `test_repeatability_logsigma_re.jl`).
#   2. Exact working-scale (log-SD) delta-method SE `2 R (1 - R) sqrt(V_gg + V_ee - 2 V_ge)`
#      and plug-in-centred Wald CI `clamp(estimate ± z * se, 0, 1)` on both ML
#      and REML Gaussian `(1 | g)` fits (`y ~ x + f + (1 | g)`) across levels,
#      plus exact identity between `icc` and `repeatability`.
#   3. Crossed `(1 | g) + (1 | h)` denominator contract (`icc`/`repeatability`
#      focal-vs-residual vs `heritability` total-variance share) with exact
#      delta SE and plug-in CI centre.
#   4. Clamping of plug-in Wald bounds to `[0, 1]` near both ratio boundaries.

using DRModels
using Test, Random, LinearAlgebra
using Distributions: Normal, quantile

function _icc_par_read_musigma_csv(path::AbstractString)
    lines = readlines(path)
    hdr = replace.(split(lines[1], ","), "\"" => "")
    cols = [String[] for _ in hdr]
    for l in lines[2:end], (j, v) in enumerate(split(l, ","))
        push!(cols[j], replace(v, "\"" => ""))
    end
    col(n) = cols[findfirst(==(n), hdr)]
    return (y = parse.(Float64, col("y")),
            x = parse.(Float64, col("x")),
            g = col("g"))
end

function _icc_par_read_tsv(path::AbstractString)
    d = Dict{String,Float64}()
    for l in readlines(path)[2:end]
        term, est = split(l, '\t')[1:2]
        d[term] = parse(Float64, est)
    end
    return d
end

@testset "ICC / repeatability parity (ft_icc, ft_repeatability)" begin
    @testset "native drmTMB 4-value parity (estimate, se, lower, upper)" begin
        fdir = joinpath(@__DIR__, "fixtures", "musigma_ranef_745")
        d = _icc_par_read_musigma_csv(joinpath(fdir, "data.csv"))
        nat = _icc_par_read_tsv(joinpath(fdir, "native_repeatability.tsv"))

        fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ (1 | g))),
                  Gaussian(); data = d)
        @test fit.converged

        for fn in (icc, repeatability, heritability)
            r = fn(fit; level = 0.95)
            @test r.estimate ≈ nat["estimate"] rtol = 1e-5 atol = 1e-6
            @test r.se       ≈ nat["se"]       rtol = 1e-5 atol = 1e-6
            @test r.ci.lower ≈ nat["lower"]    rtol = 1e-5 atol = 1e-6
            @test r.ci.upper ≈ nat["upper"]    rtol = 1e-5 atol = 1e-6
        end
    end

    @testset "exact working-scale delta SE and plug-in Wald CI (ML and REML)" begin
        rng = MersenneTwister(20261226)
        G = 25; n = 300
        g = [string("g", lpad(rand(rng, 1:G), 2, '0')) for _ in 1:n]
        x = randn(rng, n)
        f = [rand(rng) < 0.5 ? "a" : "b" for _ in 1:n]
        ug = Dict(string("g", lpad(j, 2, '0')) => 0.5 * randn(rng) for j in 1:G)
        y = [0.3 + 0.5 * x[i] + 0.3 * (f[i] == "b") + ug[g[i]] + 0.8 * randn(rng) for i in 1:n]
        dat = (; y, x, f, g)

        for meth in (:ML, :REML)
            fit = drm(bf(@formula(y ~ x + f + (1 | g))), Gaussian();
                      data = dat, method = meth)
            @test fit.converged

            have = Dict(fit.blocks)
            ig = only(have[:resd])
            ie = only(have[:sigma])
            V = vcov(fit)
            σg = re_sd(fit)[:g]
            σe = sigma(fit)[1]
            R_exact = σg^2 / (σg^2 + σe^2)
            # ∂R/∂(log σ_g) = +2 R (1 - R), ∂R/∂(log σ_e) = -2 R (1 - R)
            se_exact = 2 * R_exact * (1 - R_exact) * sqrt(V[ig, ig] + V[ie, ie] - 2 * V[ig, ie])

            for lvl in (0.90, 0.95, 0.99)
                z = -quantile(Normal(), (1 - lvl) / 2)
                ri = icc(fit; level = lvl)
                rr = repeatability(fit; level = lvl)

                # icc and repeatability are exact aliases.
                @test ri.estimate  == rr.estimate
                @test ri.corrected == rr.corrected
                @test ri.bias      == rr.bias
                @test ri.se        == rr.se
                @test ri.ci.lower  == rr.ci.lower
                @test ri.ci.upper  == rr.ci.upper
                @test ri.status   === :ok
                @test rr.status   === :ok

                @test ri.estimate ≈ R_exact atol = 1e-12
                @test ri.se       ≈ se_exact rtol = 1e-12
                @test ri.corrected ≈ ri.estimate + ri.bias atol = 1e-14
                @test ri.ci.lower ≈ clamp(R_exact - z * se_exact, 0.0, 1.0) atol = 1e-12
                @test ri.ci.upper ≈ clamp(R_exact + z * se_exact, 0.0, 1.0) atol = 1e-12
            end
        end
    end

    @testset "crossed (1 | g) + (1 | h): focal-vs-residual ICC vs full-variance heritability" begin
        rng = MersenneTwister(20261227)
        G = 25; H = 12; n = 360
        g = [string("g", lpad(rand(rng, 1:G), 2, '0')) for _ in 1:n]
        h = [string("h", lpad(rand(rng, 1:H), 2, '0')) for _ in 1:n]
        x = randn(rng, n)
        ug = Dict(string("g", lpad(j, 2, '0')) => 0.55 * randn(rng) for j in 1:G)
        uh = Dict(string("h", lpad(j, 2, '0')) => 0.45 * randn(rng) for j in 1:H)
        y = [0.2 + 0.4 * x[i] + ug[g[i]] + uh[h[i]] + 0.7 * randn(rng) for i in 1:n]
        fit = drm(bf(@formula(y ~ x + (1 | g) + (1 | h))), Gaussian();
                  data = (; y, x, g, h))
        @test fit.converged

        rs = re_sd(fit)
        σg, σh, σe = rs[:g], rs[:h], sigma(fit)[1]
        z = -quantile(Normal(), (1 - 0.95) / 2)

        ri = icc(fit; component = :g)
        rr = repeatability(fit; component = :g)
        rh = heritability(fit; component = :g)

        @test ri.estimate ≈ σg^2 / (σg^2 + σe^2) atol = 1e-12
        @test rr.estimate == ri.estimate
        @test rr.se == ri.se
        @test rr.ci == ri.ci
        @test rh.estimate ≈ σg^2 / (σg^2 + σh^2 + σe^2) atol = 1e-12
        @test rh.estimate < ri.estimate

        for r in (ri, rh)
            @test r.ci.lower ≈ clamp(r.estimate - z * r.se, 0.0, 1.0) atol = 1e-12
            @test r.ci.upper ≈ clamp(r.estimate + z * r.se, 0.0, 1.0) atol = 1e-12
        end
    end

    @testset "plug-in Wald CI clamps cleanly at 0 and 1" begin
        rng = MersenneTwister(20261228)
        z = -quantile(Normal(), (1 - 0.95) / 2)

        # Low ICC: estimate - z * se < 0 -> clamped at 0.0
        G = 20; m = 10; n = G * m
        g = repeat(string.("g", 1:G), inner = m)
        y_lo = 0.15 .* randn(rng, G)[repeat(1:G, inner = m)] .+ 1.0 .* randn(rng, n)
        fit_lo = drm(bf(@formula(y ~ 1 + (1 | g))), Gaussian(); data = (; y = y_lo, g))
        r_lo = icc(fit_lo; level = 0.95)
        @test r_lo.estimate - z * r_lo.se < 0.0
        @test r_lo.ci.lower == 0.0
        @test r_lo.ci.upper ≈ min(1.0, r_lo.estimate + z * r_lo.se) atol = 1e-12

        # High ICC with few groups (G = 6, R ≈ 0.88 ⇒ 1.96 * 2 R (1 - R) / 3 > 1 - R):
        # estimate + z * se > 1 -> clamped at 1.0
        G_hi = 6; m_hi = 5; n_hi = G_hi * m_hi
        g_hi = repeat(string.("h", 1:G_hi), inner = m_hi)
        b_hi = [-2.0, -1.2, -0.4, 0.4, 1.2, 2.0]
        y_hi = b_hi[repeat(1:G_hi, inner = m_hi)] .+ 0.5 .* randn(rng, n_hi)
        fit_hi = drm(bf(@formula(y ~ 1 + (1 | g))), Gaussian(); data = (; y = y_hi, g = g_hi))
        r_hi = repeatability(fit_hi; level = 0.95)
        @test r_hi.estimate + z * r_hi.se > 1.0
        @test r_hi.ci.upper == 1.0
        @test r_hi.ci.lower ≈ max(0.0, r_hi.estimate - z * r_hi.se) atol = 1e-12
    end
end
