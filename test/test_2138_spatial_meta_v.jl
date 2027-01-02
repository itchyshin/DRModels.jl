# Parity tests for `spatial(1 | site)` with known sampling variances `meta_V(...)`
# and as one of two structured components (Refs #2138; API map row 71: `spatial`).
#
# Reference values pinned against drmTMB 0.9.0 on Totoro (R 4.6.1, OPENBLAS_NUM_THREADS=1)
# using a deterministic dataset so both languages receive identical inputs without RNG drift.
using DRModels
using LinearAlgebra: I
using Statistics: median
using Test

function _spatial_meta_v_fixture()
    n_site = 12
    site_names = ["s" * lpad(string(i), 2, '0') for i in 1:n_site]
    cx = [cos(i * 0.9) * 3.0 for i in 1:n_site]
    cy = [sin(i * 1.3) * 2.0 for i in 1:n_site]
    coords_dict = Dict(site_names[i] => [cx[i], cy[i]] for i in 1:n_site)
    coords_mat = hcat(cx, cy)

    n_study = 8
    study_names = ["st" * string(i) for i in 1:n_study]

    n = 60
    idx = collect(1:n)
    site = [site_names[mod1(i, n_site)] for i in idx]
    study = [study_names[mod1(i, n_study)] for i in idx]
    x = [-1.5 + 3.0 * (i - 1) / (n - 1) for i in idx]
    z = [cos(i * 0.4) for i in idx]
    v = [0.04 + 0.08 * (mod(i, 5) / 4.0) for i in idx]

    u_sp = Dict(site_names[i] => 0.7 * sin(i * 0.7) + 0.3 * cos(i * 1.1) for i in 1:n_site)
    u_st = Dict(study_names[i] => 0.45 * cos(i * 1.2) for i in 1:n_study)
    eps = [0.4 * sin(i * 1.7) + 0.25 * cos(i * 2.9) for i in idx]
    y = [0.8 + 0.55 * x[i] + u_sp[site[i]] + u_st[study[i]] + eps[i] for i in idx]

    data = (; y, x, z, v, site, study)
    return (; data, coords_dict, coords_mat, site_names, study_names)
end

@testset "spatial(1 | site) alongside meta_V(v) matches drmTMB 0.9.0 (#2138)" begin
    fx = _spatial_meta_v_fixture()
    d = fx.data

    # Expected fixed median pairwise distance across the 12 sites
    dists = [hypot(fx.coords_mat[i, 1] - fx.coords_mat[j, 1],
                   fx.coords_mat[i, 2] - fx.coords_mat[j, 2])
             for i in 1:12 for j in (i + 1):12]
    expected_range = median(dists)

    @testset "Gaussian ML with constant residual scale" begin
        fit = drm(
            bf(@formula(y ~ x + spatial(1 | site) + meta_V(v)), @formula(sigma ~ 1)),
            Gaussian();
            data = d,
            coords = fx.coords_dict,
        )
        @test fit.converged
        @test nobs(fit) == 60
        @test loglikelihood(fit) ≈ -52.310082665101703 atol = 1e-6
        @test coef(fit, :mu) ≈ [0.683239538679858, 0.544676685767047] atol = 1e-5
        @test coef(fit, :sigma) ≈ [-0.907717577717365] atol = 1e-5
        @test re_sd(fit)[:site] ≈ 0.656655798322321 atol = 1e-5
        @test coef(fit, :range) ≈ [expected_range] atol = 1e-12

        # Positional matrix + ids gives the exact same fit as Dict coords
        fit_ids = drm(
            bf(@formula(y ~ x + spatial(1 | site) + meta_V(v)), @formula(sigma ~ 1)),
            Gaussian();
            data = d,
            coords = fx.coords_mat,
            ids = fx.site_names,
        )
        @test loglikelihood(fit_ids) ≈ loglikelihood(fit) atol = 1e-10
        @test re_sd(fit_ids)[:site] ≈ re_sd(fit)[:site] atol = 1e-10
    end

    @testset "Gaussian REML with constant residual scale" begin
        fit = drm(
            bf(@formula(y ~ x + spatial(1 | site) + meta_V(v)), @formula(sigma ~ 1)),
            Gaussian();
            data = d,
            coords = fx.coords_dict,
            method = :REML,
        )
        @test fit.converged
        @test nobs(fit) == 60
        @test loglikelihood(fit) ≈ -53.908260359455724 atol = 1e-6
        @test coef(fit, :mu) ≈ [0.677328968671586, 0.544835699744717] atol = 1e-5
        @test coef(fit, :sigma) ≈ [-0.903774620847116] atol = 1e-5
        @test re_sd(fit)[:site] ≈ 0.730097187375606 atol = 1e-5
        @test coef(fit, :range) ≈ [expected_range] atol = 1e-12
    end

    @testset "Gaussian ML with varying residual scale (sigma ~ z)" begin
        fit = drm(
            bf(@formula(y ~ x + spatial(1 | site) + meta_V(v)), @formula(sigma ~ z)),
            Gaussian();
            data = d,
            coords = fx.coords_dict,
        )
        @test fit.converged
        @test nobs(fit) == 60
        @test loglikelihood(fit) ≈ -52.219189615429045 atol = 1e-6
        @test coef(fit, :mu) ≈ [0.676854049565619, 0.542377625861212] atol = 1e-5
        @test coef(fit, :sigma) ≈ [-0.904737260999387, 0.094241357620626] atol = 1e-5
        @test re_sd(fit)[:site] ≈ 0.654244371343462 atol = 1e-5
    end

    @testset "Gaussian ML and REML with spatial(1 | site) + (1 | study) + meta_V(v)" begin
        fit_ml = drm(
            bf(@formula(y ~ x + spatial(1 | site) + (1 | study) + meta_V(v)), @formula(sigma ~ 1)),
            Gaussian();
            data = d,
            coords = fx.coords_dict,
        )
        @test fit_ml.converged
        @test loglikelihood(fit_ml) ≈ -48.997346231252692 atol = 1e-6
        @test coef(fit_ml, :mu) ≈ [0.698730580393768, 0.550747062083840] atol = 1e-5
        @test coef(fit_ml, :sigma) ≈ [-1.169980440367360] atol = 1e-5
        @test re_sd(fit_ml)[:study] ≈ 0.317085311815265 atol = 1e-5
        @test re_sd(fit_ml)[:site] ≈ 0.714101154518871 atol = 1e-5

        fit_reml = drm(
            bf(@formula(y ~ x + spatial(1 | site) + (1 | study) + meta_V(v)), @formula(sigma ~ 1)),
            Gaussian();
            data = d,
            coords = fx.coords_dict,
            method = :REML,
        )
        @test fit_reml.converged
        @test loglikelihood(fit_reml) ≈ -50.656306943909456 atol = 1e-6
        @test coef(fit_reml, :mu) ≈ [0.693880595633366, 0.550867419591572] atol = 1e-5
        @test coef(fit_reml, :sigma) ≈ [-1.161744681260885] atol = 1e-5
        @test re_sd(fit_reml)[:study] ≈ 0.321936174858761 atol = 1e-5
        @test re_sd(fit_reml)[:site] ≈ 0.780890526202056 atol = 1e-5
    end

    @testset "Gaussian ML spatial(1 | site) + meta_V(v) with missing responses" begin
        ym = Vector{Union{Missing,Float64}}(d.y)
        ym[[2, 17, 41]] .= missing
        dm = merge(d, (; y = ym))
        fit_m = @test_logs (:warn, r"3 of 60 rows have a missing/NaN response") match_mode = :any drm(
            bf(@formula(y ~ x + spatial(1 | site) + meta_V(v)), @formula(sigma ~ 1)),
            Gaussian();
            data = dm,
            coords = fx.coords_dict,
        )
        @test fit_m.converged
        @test nobs(fit_m) == 57
        @test loglikelihood(fit_m) ≈ -51.000220159884279 atol = 1e-6
        @test coef(fit_m, :mu) ≈ [0.686495257821563, 0.530713746729218] atol = 1e-5
        @test coef(fit_m, :sigma) ≈ [-0.878559485524434] atol = 1e-5
        @test re_sd(fit_m)[:site] ≈ 0.655330533492270 atol = 1e-5
    end

    @testset "spatial(1 | site) as one of two structured components matches relmat(K_sp)" begin
        K_study = Matrix{Float64}(I, 8, 8)
        for i in 1:8, j in 1:8
            i != j && (K_study[i, j] = 0.25^abs(i - j))
        end
        D_site = [hypot(fx.coords_mat[i, 1] - fx.coords_mat[j, 1],
                        fx.coords_mat[i, 2] - fx.coords_mat[j, 2])
                  for i in 1:12, j in 1:12]
        K_sp = exp.(-D_site ./ expected_range) + 1e-6 * I

        fit_sp_rm = drm(
            bf(@formula(y ~ x + relmat(1 | study) + spatial(1 | site)), @formula(sigma ~ 1)),
            Gaussian();
            data = d,
            K = K_study,
            coords = fx.coords_dict,
        )
        fit_an_rm = drm(
            bf(@formula(y ~ x + relmat(1 | study) + animal(1 | site)), @formula(sigma ~ 1)),
            Gaussian();
            data = d,
            K = K_study,
            A = K_sp,
            ids = fx.site_names,
        )
        @test fit_sp_rm.converged
        @test loglikelihood(fit_sp_rm) ≈ loglikelihood(fit_an_rm) atol = 1e-8
        @test coef(fit_sp_rm, :mu) ≈ coef(fit_an_rm, :mu) atol = 1e-7
        @test re_sd(fit_sp_rm)[:site] ≈ re_sd(fit_an_rm)[:site] atol = 1e-7
        @test re_sd(fit_sp_rm)[:study] ≈ re_sd(fit_an_rm)[:study] atol = 1e-7
    end

    @testset "validation errors on malformed coords alongside meta_V" begin
        @test_throws Exception drm(
            bf(@formula(y ~ x + spatial(1 | site) + meta_V(v)), @formula(sigma ~ 1)),
            Gaussian();
            data = d,
        )
        bad_coords = Dict(k => [0.0, 0.0] for k in fx.site_names)
        @test_throws ArgumentError drm(
            bf(@formula(y ~ x + spatial(1 | site) + meta_V(v)), @formula(sigma ~ 1)),
            Gaussian();
            data = d,
            coords = bad_coords,
        )
    end
end
