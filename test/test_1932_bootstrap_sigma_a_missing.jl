# Regression test for issue #1932:
# `bootstrap_sigma_a` previously failed on every replicate refit when `fit` had
# dropped rows with missing values and the caller passed the original table used
# for the fit (producing a ragged table where simulated responses had length
# `nobs(fit)` while predictor/grouping columns retained the full row count).

module TestBootstrapSigmaAMissing1932

using DRModels
using Test, Random, LinearAlgebra, Logging

_quiet(f) = Logging.with_logger(f, Logging.NullLogger())

function _q4_missing_fixture()
    rng = MersenneTwister(20261226)
    p, m = 16, 6
    phy = random_balanced_tree(p; branch_length = 0.3)
    C = sigma_phy_dense(phy; σ²_phy = 1.0)
    LC = cholesky(Symmetric(C)).L
    Λ_true = [
        0.36 0.12 0.04 0.02
        0.12 0.36 0.02 0.04
        0.04 0.02 0.16 0.03
        0.02 0.04 0.03 0.16
    ]
    U = LC * randn(rng, p, 4) * cholesky(Symmetric(Λ_true)).L'
    sp_idx = repeat(1:p, inner = m)
    n = length(sp_idx)
    x = randn(rng, n)
    μ1 = 0.4 .+ 0.35 .* x .+ U[sp_idx, 1]
    μ2 = -0.2 .+ 0.45 .* x .+ U[sp_idx, 2]
    σ1 = exp.(-0.5 .+ U[sp_idx, 3])
    σ2 = exp.(-0.4 .+ U[sp_idx, 4])
    ρ = 0.3
    e1 = randn(rng, n)
    e2 = ρ .* e1 .+ sqrt(1 - ρ^2) .* randn(rng, n)
    y1 = μ1 .+ σ1 .* e1
    y2 = μ2 .+ σ2 .* e2
    species = phy.leaf_names[sp_idx]
    form = bf(
        mu1 = @formula(y1 ~ x + phylo(1 | species)),
        mu2 = @formula(y2 ~ x + phylo(1 | species)),
        sigma1 = @formula(sigma1 ~ 1 + phylo(1 | species)),
        sigma2 = @formula(sigma2 ~ 1 + phylo(1 | species)),
        rho12 = @formula(rho12 ~ 1),
    )
    return (; phy, form, y1, y2, x, species, sp_idx, n)
end

@testset "bootstrap_sigma_a with dropped missing rows (#1932)" begin
    fx = _q4_missing_fixture()

    @testset "default drm row drop (missing responses, predictor, co-occurring missing group)" begin
        y1 = Vector{Union{Missing,Float64}}(fx.y1)
        y2 = Vector{Union{Missing,Float64}}(fx.y2)
        x = Vector{Union{Missing,Float64}}(fx.x)
        species = Vector{Union{Missing,String}}(fx.species)
        # Unrelated column with missing values on kept rows must not trigger drops.
        note = Vector{Union{Missing,String}}(fill("ok", fx.n))
        note[[1, 10, 25]] .= missing

        # Drop 6 rows across 6 distinct species (each species keeps 5–6 rows):
        # y1 missing, y2 missing, y2 NaN, predictor x missing, and both y1 & species missing.
        y1[2] = missing
        y2[14] = missing
        y2[26] = NaN
        x[38] = missing
        x[50] = missing
        y1[62] = missing
        species[62] = missing

        dropped = [2, 14, 26, 38, 50, 62]
        keep = trues(fx.n)
        keep[dropped] .= false

        df_with_missing = (; y1, y2, x, species, note)
        df_complete = drm_listwise(fx.form, df_with_missing; verbose = false)
        # Manually sliced table that still carries Union{Missing,T} column eltypes
        df_sliced = (;
            y1 = y1[keep],
            y2 = y2[keep],
            x = x[keep],
            species = species[keep],
            note = note[keep],
        )

        fit = _quiet(() -> drm(fx.form, Gaussian(); data = df_with_missing, tree = fx.phy, q4_vcov = false))
        @test nobs(fit) == count(keep) == fx.n - length(dropped)

        B = 12
        br_miss = bootstrap_sigma_a(fit; data = df_with_missing, B = B,
                                    rng = MersenneTwister(1932), failures = :error)
        br_comp = bootstrap_sigma_a(fit; data = df_complete, B = B,
                                    rng = MersenneTwister(1932), failures = :error)
        br_slice = bootstrap_sigma_a(fit; data = df_sliced, B = B,
                                     rng = MersenneTwister(1932), failures = :error)

        @test br_miss.attempted == B
        @test br_miss.used == B
        @test br_miss.failed == 0
        @test isempty(br_miss.failures)
        @test br_miss.status == "bootstrap"

        # Identical bootstrap distribution under the same RNG seed
        @test br_miss.used == br_comp.used == br_slice.used
        @test br_miss.failed == br_comp.failed == br_slice.failed
        @test br_miss.status == br_comp.status == br_slice.status
        @test br_miss.draws == br_comp.draws
        @test br_miss.draws == br_slice.draws
        @test isequal(br_miss.cor_draws, br_comp.cor_draws)
        @test isequal(br_miss.cor_draws, br_slice.cor_draws)

        sd_fit = sqrt.(max.(diag(vc(fit)[:species]), 0.0))
        for (i, (rm, rc)) in enumerate(zip(br_miss.summary, br_comp.summary))
            @test rm.param == rc.param
            @test rm.estimate ≈ sd_fit[i] atol = 1e-8
            @test rm.estimate == rc.estimate
            @test isfinite(rm.lower) && isfinite(rm.upper)
            @test 0.0 <= rm.lower <= rm.upper
            @test isequal(rm.lower, rc.lower)
            @test isequal(rm.upper, rc.upper)
            @test isequal(rm.std_error, rc.std_error)
        end
        for (rm, rc) in zip(br_miss.cor_summary, br_comp.cor_summary)
            @test rm.param == rc.param
            @test isequal(rm.estimate, rc.estimate)
            @test isequal(rm.lower, rc.lower)
            @test isequal(rm.upper, rc.upper)
            @test isequal(rm.std_error, rc.std_error)
        end

        # Public bootstrap_result delegates to bootstrap_sigma_a and matches too
        br_res_miss = bootstrap_result(fit; data = df_with_missing, B = 4,
                                       rng = MersenneTwister(1933), failures = :error)
        br_res_comp = bootstrap_result(fit; data = df_complete, B = 4,
                                       rng = MersenneTwister(1933), failures = :error)
        @test br_res_miss.used == br_res_comp.used && br_res_miss.used >= 3 && br_res_miss.failed == br_res_comp.failed
        @test br_res_miss.draws == br_res_comp.draws
    end

    @testset "fit after drm_listwise dropping missing grouping column row" begin
        y1 = Vector{Union{Missing,Float64}}(fx.y1)
        y2 = Vector{Union{Missing,Float64}}(fx.y2)
        x = Vector{Union{Missing,Float64}}(fx.x)
        species = Vector{Union{Missing,Int}}(fx.sp_idx)

        y1[3] = missing
        x[15] = missing
        species[27] = missing   # grouping column alone missing

        df_raw = (; y1, y2, x, species)
        df_clean = drm_listwise(fx.form, df_raw; verbose = false)
        fit = drm(fx.form, Gaussian(); data = df_clean, tree = fx.phy, q4_vcov = false)
        @test nobs(fit) == fx.n - 3

        br_raw = bootstrap_sigma_a(fit; data = df_raw, B = 4,
                                   rng = MersenneTwister(1934), failures = :error)
        br_clean = bootstrap_sigma_a(fit; data = df_clean, B = 4,
                                     rng = MersenneTwister(1934), failures = :error)
        @test br_raw.used == 4 && br_raw.failed == 0
        @test br_raw.draws == br_clean.draws
        @test isequal(br_raw.cor_draws, br_clean.cor_draws)
    end

    @testset "miss_control(response = \"include\") with dropped missing predictor row" begin
        y1 = Vector{Union{Missing,Float64}}(fx.y1)
        y2 = Vector{Union{Missing,Float64}}(fx.y2)
        x = Vector{Union{Missing,Float64}}(fx.x)
        species = copy(fx.species)

        # Partially observed responses kept; missing predictor rows dropped
        y1[4] = missing
        y2[16] = missing
        x[28] = missing
        x[40] = missing

        df_inc = (; y1, y2, x, species)
        keep_pred = .!ismissing.(x)
        df_inc_pred_complete = (;
            y1 = y1[keep_pred],
            y2 = y2[keep_pred],
            x = Float64.(x[keep_pred]),
            species = species[keep_pred],
        )

        inc = miss_control(response = "include")
        fit_inc = _quiet(() -> drm(fx.form, Gaussian(); data = df_inc, tree = fx.phy,
                                   q4_vcov = false, missing = inc))
        @test nobs(fit_inc) == fx.n - 2

        br_inc_raw = bootstrap_sigma_a(fit_inc; data = df_inc, B = 4,
                                       rng = MersenneTwister(1935), failures = :error)
        br_inc_clean = bootstrap_sigma_a(fit_inc; data = df_inc_pred_complete, B = 4,
                                         rng = MersenneTwister(1935), failures = :error)
        @test br_inc_raw.used == 4 && br_inc_raw.failed == 0
        @test br_inc_raw.draws == br_inc_clean.draws
        @test isequal(br_inc_raw.cor_draws, br_inc_clean.cor_draws)
    end

    @testset "mismatched table validation" begin
        dat = (; y1 = fx.y1, y2 = fx.y2, x = fx.x, species = fx.species)
        fit = drm(fx.form, Gaussian(); data = dat, tree = fx.phy,
                  q4_iterations = 80, q4_vcov = false)

        short_dat = (; y1 = fx.y1[1:end-2], y2 = fx.y2[1:end-2],
                     x = fx.x[1:end-2], species = fx.species[1:end-2])
        @test_throws ArgumentError bootstrap_sigma_a(fit; data = short_dat, B = 2)

        # A complete-data fit takes a same-length table whose response columns hold
        # missing values: every replicate overwrites both responses.
        y1_holes = Vector{Union{Missing,Float64}}(fx.y1)
        y1_holes[1] = missing
        y2_holes = copy(fx.y2)
        y2_holes[3] = NaN
        holes = (; y1 = y1_holes, y2 = y2_holes, x = fx.x, species = fx.species)
        br_holes = bootstrap_sigma_a(fit; data = holes, B = 2,
                                     rng = MersenneTwister(1936), failures = :error)
        br_full = bootstrap_sigma_a(fit; data = dat, B = 2,
                                    rng = MersenneTwister(1936), failures = :error)
        @test br_holes.used == 2
        @test br_holes.draws == br_full.draws

        # A missing predictor leaves fewer usable rows than the fit has
        x_hole = Vector{Union{Missing,Float64}}(fx.x)
        x_hole[1] = missing
        bad_miss = (; y1 = fx.y1, y2 = fx.y2, x = x_hole, species = fx.species)
        @test_throws ArgumentError bootstrap_sigma_a(fit; data = bad_miss, B = 2)

        # Same length, wrong species order
        bad_sp = (; y1 = fx.y1, y2 = fx.y2, x = fx.x, species = reverse(fx.species))
        @test_throws ArgumentError bootstrap_sigma_a(fit; data = bad_sp, B = 2)
    end
end

end # module TestBootstrapSigmaAMissing1932
