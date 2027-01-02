# Refs #1962: `corpairs(fit; format = :table)` returns a column table matching drmTMB's 22
# columns, names, and order, including the group intercept-slope correlation of a Gaussian
# `y ~ x + (1 + x | g)` fit. The default return of `corpairs(fit)` is unchanged.
# R reference values computed on Totoro with drmTMB 0.9.0 (main 58d51ecda9, R 4.6.1).
using DRModels
using Tables
using Test

const _R_CORPAIRS_COLS = (
    :level, :group, :block, :from_dpar, :to_dpar,
    :from_coef, :to_coef, :from_response, :to_response,
    :class, :parameter,
    :estimate, :min, :max, :n_values,
    :link_estimate, :link_min, :link_max,
    :modelled, :constant,
    Symbol("conf.status"), :interval_source,
)

@testset "corpairs() — group intercept-slope correlation and table format (#1962)" begin
    G, m = 16, 12
    i = repeat(collect(1:m), G)
    j = repeat(collect(1:G); inner = m)
    g = string.(j)
    x = repeat(collect(range(-1, 1; length = m)), G)
    angle = 2pi .* j ./ G
    u = 0.6 .* cos.(angle)
    v = 0.42 .* (0.55 .* cos.(angle) .+ sqrt(1 - 0.55^2) .* sin.(angle))
    y = 0.2 .+ 0.5 .* x .+ u .+ v .* x .+ 0.28 .* sin.(i .* 1.81 .+ j .* 0.93)
    fit = drm(bf(@formula(y ~ x + (1 + x | g))), Gaussian(); data = (; y, x, g))

    # drmTMB 0.9.0 (58d51ecda9) group correlation row: `cor((Intercept),x | g)`.
    drmtmb_cor = 0.58623627774853393
    drmtmb_link = 0.6719130314778804

    # The correlation is opt-in: the default return is unchanged (empty), the table carries it.
    @testset "default stays empty; the table value agrees with vc(fit)" begin
        c = corpairs(fit)
        @test c isa Dict{Symbol,Vector{Float64}}
        @test isempty(c)
        @test isempty(corpairs(fit; format = :default))

        C = vc(fit)[:g]
        @test isapprox(only(corpairs(fit; format = :table).estimate),
                       C[1, 2] / sqrt(C[1, 1] * C[2, 2]); atol = 1e-12)
    end

    @testset "format = :table matches drmTMB 0.9.0 (58d51ecda9) on Gaussian (1 + x | g)" begin
        tbl = corpairs(fit; format = :table)
        @test Tables.istable(tbl)
        @test keys(tbl) == _R_CORPAIRS_COLS
        @test Tables.columnnames(tbl) == _R_CORPAIRS_COLS
        @test length(tbl.estimate) == 1
        @test tbl.level == ["group"]
        @test tbl.group == ["g"]
        @test isequal(tbl.block, Union{Missing,String}[missing])
        @test tbl.from_dpar == ["mu"]
        @test tbl.to_dpar == ["mu"]
        @test tbl.from_coef == ["(Intercept)"]
        @test tbl.to_coef == ["x"]
        @test tbl.from_response == ["y"]
        @test tbl.to_response == ["y"]
        @test tbl.class == ["mean-slope"]
        @test tbl.parameter == ["cor((Intercept),x | g)"]
        @test isapprox(only(tbl.estimate), drmtmb_cor; atol = 1e-8)
        @test isapprox(only(tbl.min), drmtmb_cor; atol = 1e-8)
        @test isapprox(only(tbl.max), drmtmb_cor; atol = 1e-8)
        @test tbl.n_values == [1]
        @test isapprox(only(tbl.link_estimate), drmtmb_link; atol = 1e-8)
        @test isapprox(only(tbl.link_min), drmtmb_link; atol = 1e-8)
        @test isapprox(only(tbl.link_max), drmtmb_link; atol = 1e-8)
        @test tbl.modelled == [false]
        @test tbl.constant == [true]
        @test tbl[Symbol("conf.status")] == ["not_requested"]
        @test tbl.interval_source == ["not_available"]
    end

    @testset "format = :table preserves block label on Gaussian (1 + x | blk | g)" begin
        fit_blk = drm(bf(@formula(y ~ x + (1 + x | blk | g))), Gaussian(); data = (; y, x, g))
        tbl = corpairs(fit_blk; format = :table)
        @test keys(tbl) == _R_CORPAIRS_COLS
        @test tbl.level == ["group"]
        @test tbl.group == ["g"]
        @test tbl.block == ["blk"]
        @test tbl.parameter == ["cor((Intercept),x | blk | g)"]
        @test isapprox(only(tbl.estimate), drmtmb_cor; atol = 1e-8)
        @test isapprox(only(tbl.link_estimate), drmtmb_link; atol = 1e-8)
    end

    @testset "format = :table matches drmTMB 0.9.0 (58d51ecda9) on bivariate rho12" begin
        n_b = 120
        k_b = collect(1:n_b)
        xb = collect(range(-1.0, 1.0; length = n_b))
        z1 = sin.(k_b .* 1.13) .+ 0.6 .* cos.(k_b .* 2.71)
        z2 = cos.(k_b .* 1.73) .- 0.5 .* sin.(k_b .* 3.17)
        y1 = 0.3 .+ 0.5 .* xb .+ 0.6 .* z1
        y2 = -0.1 .+ 0.2 .* xb .+ 0.7 .* (0.45 .* z1 .+ sqrt(1 - 0.45^2) .* z2)
        db = (; y1, y2, x = xb)

        # Constant rho12 ~ 1
        fb1 = drm(bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
                     sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
                     rho12 = @formula(rho12 ~ 1)), Gaussian(); data = db)
        @test corpairs(fb1) isa Vector{Float64}
        t1 = corpairs(fb1; format = :table)
        @test Tables.istable(t1)
        @test keys(t1) == _R_CORPAIRS_COLS
        @test length(t1.estimate) == 1
        @test t1.level == ["residual"]
        @test isequal(t1.group, Union{Missing,String}[missing])
        @test isequal(t1.block, Union{Missing,String}[missing])
        @test t1.from_dpar == ["residual"]
        @test t1.to_dpar == ["residual"]
        @test isequal(t1.from_coef, Union{Missing,String}[missing])
        @test isequal(t1.to_coef, Union{Missing,String}[missing])
        @test t1.from_response == ["y1"]
        @test t1.to_response == ["y2"]
        @test t1.class == ["residual"]
        @test t1.parameter == ["rho12"]
        @test isapprox(only(t1.estimate), 0.4482402437394753; atol = 1e-6)
        @test isapprox(only(t1.min), 0.4482402437394753; atol = 1e-6)
        @test isapprox(only(t1.max), 0.4482402437394753; atol = 1e-6)
        @test t1.n_values == [n_b]
        @test isapprox(only(t1.link_estimate), 0.48249643394276032; atol = 1e-6)
        @test isapprox(only(t1.link_min), 0.48249643394276032; atol = 1e-6)
        @test isapprox(only(t1.link_max), 0.48249643394276032; atol = 1e-6)
        @test t1.modelled == [false]
        @test t1.constant == [true]
        @test t1[Symbol("conf.status")] == ["not_requested"]
        @test t1.interval_source == ["not_available"]

        # Varying rho12 ~ x
        fb2 = drm(bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
                     sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
                     rho12 = @formula(rho12 ~ x)), Gaussian(); data = db)
        @test corpairs(fb2) isa Vector{Float64}
        t2 = corpairs(fb2; format = :table)
        @test keys(t2) == _R_CORPAIRS_COLS
        @test length(t2.estimate) == 1
        @test t2.level == ["residual"]
        @test t2.parameter == ["rho12"]
        @test isapprox(only(t2.estimate), 0.44827082814329489; atol = 1e-6)
        @test isapprox(only(t2.min), 0.44097299998312972; atol = 1e-6)
        @test isapprox(only(t2.max), 0.45552936561776913; atol = 1e-6)
        @test t2.n_values == [n_b]
        @test isapprox(only(t2.link_estimate), 0.48254731494012426; atol = 1e-6)
        @test isapprox(only(t2.link_min), 0.47343859055837534; atol = 1e-6)
        @test isapprox(only(t2.link_max), 0.49165603932187318; atol = 1e-6)
        @test t2.modelled == [true]
        @test t2.constant == [false]
        @test t2[Symbol("conf.status")] == ["not_requested"]
        @test t2.interval_source == ["not_available"]
    end

    @testset "the R bridge payload does not carry it" begin
        # drmTMB reads a non-empty `corpairs` payload as residual rho12.
        b = DRModels.drm_bridge(; formula = "y ~ x + (1 + x | g)", family = "gaussian",
                                data = Dict("y" => y, "x" => x, "g" => g))
        @test isempty(b["corpairs"])
    end

    @testset "other fits and invalid format" begin
        # Random intercept only: default stays empty Dict; table has 0 rows and all 22 columns.
        fit_int = drm(bf(@formula(y ~ x + (1 | g))), Gaussian(); data = (; y, x, g))
        @test corpairs(fit_int) isa Dict{Symbol,Vector{Float64}}
        @test isempty(corpairs(fit_int))
        t_int = corpairs(fit_int; format = :table)
        @test Tables.istable(t_int)
        @test keys(t_int) == _R_CORPAIRS_COLS
        @test isempty(t_int.estimate)

        # No random effect at all.
        fit_fix = drm(bf(@formula(y ~ x)), Gaussian(); data = (; y, x))
        @test isempty(corpairs(fit_fix))
        t_fix = corpairs(fit_fix; format = :table)
        @test keys(t_fix) == _R_CORPAIRS_COLS
        @test isempty(t_fix.estimate)

        @test_throws ArgumentError corpairs(fit; format = :unknown)
    end
end
