# Refs #2138, #1962: `corpairs(fit; format = :table, ...)` filter keywords
# (`level`, `group`, `block`, `class`) and opt-in profile confidence intervals
# (`conf_int = true`, `conf_level`, `method = :profile`) against drmTMB 0.9.0
# (Totoro R 4.6.1, OPENBLAS_NUM_THREADS=1).
using DRModels
using StableRNGs
using Tables
using Test

const _CORPAIRS_22_COLS = (
    :level, :group, :block, :from_dpar, :to_dpar,
    :from_coef, :to_coef, :from_response, :to_response,
    :class, :parameter,
    :estimate, :min, :max, :n_values,
    :link_estimate, :link_min, :link_max,
    :modelled, :constant,
    Symbol("conf.status"), :interval_source,
)

const _CORPAIRS_27_COLS = (
    _CORPAIRS_22_COLS...,
    :profile_target, Symbol("conf.low"), Symbol("conf.high"),
    Symbol("conf.level"), Symbol("conf.method"),
)

@testset "corpairs() filters and profile intervals against drmTMB (#2138, #1962)" begin
    # Issue #1962 deterministic Gaussian (1 + x | g) fixture
    G, m = 16, 12
    i = repeat(collect(1:m), G)
    j = repeat(collect(1:G); inner = m)
    g = string.(j)
    x = repeat(collect(range(-1, 1; length = m)), G)
    angle = 2pi .* j ./ G
    u = 0.6 .* cos.(angle)
    v = 0.42 .* (0.55 .* cos.(angle) .+ sqrt(1 - 0.55^2) .* sin.(angle))
    y = 0.2 .+ 0.5 .* x .+ u .+ v .* x .+ 0.28 .* sin.(i .* 1.81 .+ j .* 0.93)
    d_grp = (; y, x, g)
    fit_grp = drm(bf(@formula(y ~ x + (1 + x | g))), Gaussian(); data = d_grp)
    fit_blk = drm(bf(@formula(y ~ x + (1 + x | blk | g))), Gaussian(); data = d_grp)

    # Bivariate Gaussian constant and varying rho12 fixtures
    n_b = 120
    k_b = collect(1:n_b)
    xb = collect(range(-1.0, 1.0; length = n_b))
    z1 = sin.(k_b .* 1.13) .+ 0.6 .* cos.(k_b .* 2.71)
    z2 = cos.(k_b .* 1.73) .- 0.5 .* sin.(k_b .* 3.17)
    y1 = 0.3 .+ 0.5 .* xb .+ 0.6 .* z1
    y2 = -0.1 .+ 0.2 .* xb .+ 0.7 .* (0.45 .* z1 .+ sqrt(1 - 0.45^2) .* z2)
    db = (; y1, y2, x = xb)
    fb1 = drm(bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
                 sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
                 rho12 = @formula(rho12 ~ 1)), Gaussian(); data = db)
    fb2 = drm(bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
                 sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
                 rho12 = @formula(rho12 ~ x)), Gaussian(); data = db)

    @testset "filters: level, group, block, class and location aliases" begin
        t_grp = corpairs(fit_grp; format = :table, level = "group")
        @test keys(t_grp) == _CORPAIRS_22_COLS
        @test length(t_grp.estimate) == 1
        @test t_grp.level == ["group"]

        # Symbol filter accepted equivalently
        t_sym = corpairs(fit_grp; format = :table, level = :group, group = :g)
        @test length(t_sym.estimate) == 1
        @test t_sym.estimate == t_grp.estimate

        # Vector filter
        t_vec = corpairs(fit_grp; format = :table, level = ["residual", "group"])
        @test length(t_vec.estimate) == 1

        # Non-matching filters yield 0-row table with all 22 columns
        t_empty = corpairs(fit_grp; format = :table, level = "residual")
        @test Tables.istable(t_empty)
        @test keys(t_empty) == _CORPAIRS_22_COLS
        @test isempty(t_empty.estimate)

        # group filter drops missing-group residual rows
        t_res_g = corpairs(fb1; format = :table, group = "g")
        @test keys(t_res_g) == _CORPAIRS_22_COLS
        @test isempty(t_res_g.estimate)

        # block filter drops unlabelled rows and keeps matching labelled block
        @test isempty(corpairs(fit_grp; format = :table, block = "blk").estimate)
        t_blk = corpairs(fit_blk; format = :table, block = "blk")
        @test length(t_blk.estimate) == 1
        @test t_blk.block == ["blk"]

        # class filter and drmTMB location aliases
        @test length(corpairs(fit_grp; format = :table, class = "mean-slope").estimate) == 1
        @test length(corpairs(fit_grp; format = :table, class = "location-slope").estimate) == 1
        @test isempty(corpairs(fit_grp; format = :table, class = "location-scale").estimate)
        @test length(corpairs(fb1; format = :table, class = "residual").estimate) == 1
    end

    @testset "Issue #1962: Gaussian (1 + x | g) group correlation profile CI" begin
        # drmTMB 0.9.0: conf.level = 0.90 -> [0.209133816427829, 0.813419488288831]
        c90 = corpairs(fit_grp; format = :table, level = "group",
                       conf_int = true, conf_level = 0.90)
        @test Tables.istable(c90)
        @test keys(c90) == _CORPAIRS_27_COLS
        @test length(c90.estimate) == 1
        @test c90[Symbol("conf.status")] == ["profile"]
        @test c90.interval_source == ["profile"]
        @test c90.profile_target == ["cor:mu:cor((Intercept),x | g)"]
        @test isapprox(only(c90.estimate), 0.586236277748534; atol = 1e-6)
        @test isapprox(only(c90[Symbol("conf.low")]), 0.209133816427829; atol = 2e-4)
        @test isapprox(only(c90[Symbol("conf.high")]), 0.813419488288831; atol = 2e-4)
        @test c90[Symbol("conf.level")] == [0.90]
        @test c90[Symbol("conf.method")] == ["profile"]

        # drmTMB 0.9.0: conf.level = 0.95 -> [0.121787176737, 0.842333612198]
        c95 = corpairs(fit_grp; format = :table, level = "group",
                       conf_int = true, conf_level = 0.95)
        @test keys(c95) == _CORPAIRS_27_COLS
        @test isapprox(only(c95[Symbol("conf.low")]), 0.121787176737; atol = 2e-4)
        @test isapprox(only(c95[Symbol("conf.high")]), 0.842333612198; atol = 2e-4)
        @test c95[Symbol("conf.level")] == [0.95]

        # Labelled block preserves block label in profile_target and matches endpoints
        cblk = corpairs(fit_blk; format = :table, block = "blk",
                        conf_int = true, conf_level = 0.90)
        @test cblk.profile_target == ["cor:mu:cor((Intercept),x | blk | g)"]
        @test isapprox(only(cblk[Symbol("conf.low")]), 0.209133816427829; atol = 2e-4)
        @test isapprox(only(cblk[Symbol("conf.high")]), 0.813419488288831; atol = 2e-4)

        # Near-boundary correlation on a supported (1 + x | g) target reports
        # profile_unavailable (with profile_target preserved), not derived_interval_unavailable.
        rng_bnd = StableRNG(202)
        G_b = 15; m_b = 10; N_b = G_b * m_b
        g_b = repeat(["g$i" for i in 1:G_b], inner = m_b)
        x_b = randn(rng_bnd, N_b)
        u1_b = randn(rng_bnd, G_b) .* 0.8
        u2_b = 0.99 .* u1_b .+ sqrt(1 - 0.99^2) .* randn(rng_bnd, G_b) .* 0.8
        y_b = [0.5 + 0.4 * x_b[i] + u1_b[div(i - 1, m_b) + 1] +
               u2_b[div(i - 1, m_b) + 1] * x_b[i] + 0.5 * randn(rng_bnd) for i in 1:N_b]
        fit_bnd = drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1)),
                      Gaussian(); data = (; y = y_b, x = x_b, g = g_b))
        cp_bnd = corpairs(fit_bnd; format = :table, conf_int = true)
        @test cp_bnd[Symbol("conf.status")] == ["profile_unavailable"]
        @test cp_bnd.profile_target == ["cor:mu:cor((Intercept),x | g)"]
        @test cp_bnd.interval_source == ["not_available"]
        @test isnan(only(cp_bnd[Symbol("conf.low")]))
        @test isnan(only(cp_bnd[Symbol("conf.high")]))
    end

    @testset "Bivariate residual rho12 profile CI (constant vs varying)" begin
        # drmTMB 0.9.0: constant rho12 ~ 1 -> [0.294147988105, 0.579620242696]
        cb1 = corpairs(fb1; format = :table, level = "residual",
                       conf_int = true, conf_level = 0.95)
        @test keys(cb1) == _CORPAIRS_27_COLS
        @test cb1[Symbol("conf.status")] == ["profile"]
        @test cb1.interval_source == ["profile"]
        @test cb1.profile_target == ["rho12"]
        @test isapprox(only(cb1[Symbol("conf.low")]), 0.294147988105; atol = 2e-4)
        @test isapprox(only(cb1[Symbol("conf.high")]), 0.579620242696; atol = 2e-4)
        @test cb1[Symbol("conf.level")] == [0.95]
        @test cb1[Symbol("conf.method")] == ["profile"]

        # Varying rho12 ~ x: derived_interval_unavailable, NaN bounds
        cb2 = corpairs(fb2; format = :table, level = "residual",
                       conf_int = true, conf_level = 0.95)
        @test keys(cb2) == _CORPAIRS_27_COLS
        @test cb2[Symbol("conf.status")] == ["derived_interval_unavailable"]
        @test cb2.interval_source == ["not_available"]
        @test isequal(cb2.profile_target, Union{Missing,String}[missing])
        @test isnan(only(cb2[Symbol("conf.low")]))
        @test isnan(only(cb2[Symbol("conf.high")]))
        @test cb2[Symbol("conf.level")] == [0.95]
        @test isequal(cb2[Symbol("conf.method")], Union{Missing,String}[missing])

        # Empty table with conf_int = true keeps all 27 columns
        ce = corpairs(fit_grp; format = :table, level = "residual", conf_int = true)
        @test keys(ce) == _CORPAIRS_27_COLS
        @test isempty(ce.estimate)
    end

    @testset "Validation and default compatibility" begin
        @test isempty(corpairs(fit_grp))
        @test corpairs(fb1) isa Vector{Float64}
        @test_throws ArgumentError corpairs(fit_grp; level = "group")
        @test_throws ArgumentError corpairs(fit_grp; conf_int = true)
        @test_throws ArgumentError corpairs(fit_grp; format = :table, conf_int = true, method = :wald)
        @test_throws ArgumentError corpairs(fit_grp; format = :table, conf_int = true, conf_level = 1.5)
        @test_throws ArgumentError corpairs(fit_grp; format = :table, conf_int = true, conf_level = true)
        @test_throws ArgumentError corpairs(fit_grp; format = :table, level = 123)
    end
end
