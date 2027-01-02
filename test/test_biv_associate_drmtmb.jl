# Refs #2138: `biv_associate()` API and numerical parity against drmTMB 0.9.0
# (Totoro R 4.6.1, OPENBLAS_NUM_THREADS=1).
using DRModels
import Distributions
using Test

@testset "biv_associate() against drmTMB (#2138)" begin
    # Deterministic 160-row dataset matching the Totoro drmTMB 0.9.0 reference run
    n = 160
    k = collect(1:n)
    x = collect(range(-1.2, 1.2; length = n))
    z1 = @. sin(k * 1.13) + 0.55 * cos(k * 2.41)
    z2 = @. 0.45 * z1 + sqrt(1 - 0.45^2) * (cos(k * 1.67) - 0.45 * sin(k * 2.93))
    z3 = @. -0.35 * z1 + sqrt(1 - 0.35^2) * (sin(k * 2.11) + 0.50 * cos(k * 3.07))

    N01 = Distributions.Normal()
    y_g = @. 0.3 + 0.5 * x + 0.7 * z1
    p_b1 = @. 1 / (1 + exp(-(0.1 + 0.4 * x)))
    y_b1 = Float64.([Distributions.cdf(N01, z2[i]) > (1 - p_b1[i]) ? 1 : 0 for i in 1:n])
    p_b2 = @. 1 / (1 + exp(-(-0.2 + 0.5 * x)))
    y_b2 = Float64.([Distributions.cdf(N01, z3[i]) > (1 - p_b2[i]) ? 1 : 0 for i in 1:n])

    # NB2 quantiles matching R qnbinom(p, size = r, mu = mu) where p_success = r / (r + mu)
    function _nb2_q(u, r, mu)
        d = Distributions.NegativeBinomial(r, r / (r + mu))
        return Float64(Distributions.quantile(d, clamp(u, 1e-6, 1 - 1e-6)))
    end
    y_nb1 = [_nb2_q(Distributions.cdf(N01, z2[i]), 2.0, exp(0.6 + 0.3 * x[i])) for i in 1:n]
    y_nb2 = [_nb2_q(Distributions.cdf(N01, z3[i]), 1.5, exp(0.4 - 0.25 * x[i])) for i in 1:n]

    dat = (; x, y_g, y_b1, y_b2, y_nb1, y_nb2)

    f_g   = bf(@formula(y_g ~ x), @formula(sigma ~ 1))
    f_b1  = bf(@formula(y_b1 ~ x))
    f_b2  = bf(@formula(y_b2 ~ x))
    f_nb1 = bf(@formula(y_nb1 ~ x), @formula(sigma ~ 1))
    f_nb2 = bf(@formula(y_nb2 ~ x), @formula(sigma ~ 1))

    @testset "positional data and all five reviewed pair classes match drmTMB 0.9.0" begin
        # Positional data signature matches R `biv_associate(f1, f2, family, data)`
        a_gb_pos = biv_associate(f_g, f_b1, (Gaussian(), Binomial()), dat)
        a_gb_kw  = biv_associate(f_g, f_b1, (Gaussian(), Binomial()); data = dat)
        @test a_gb_pos.pair_class === :gaussian_bernoulli
        @test a_gb_pos.nobs == n
        @test isapprox(a_gb_pos.eta, a_gb_kw.eta; atol = 1e-12)
        @test isapprox(a_gb_pos.loglik, a_gb_kw.loglik; atol = 1e-12)
        @test isapprox(a_gb_pos.eta, 0.457819630004; atol = 1e-5)
        @test isapprox(a_gb_pos.loglik, -232.353865282101; atol = 1e-5)

        a_gn = biv_associate(f_g, f_nb1, (Gaussian(), NegBinomial2()), dat)
        @test a_gn.pair_class === :gaussian_nbinom2
        @test isapprox(a_gn.eta, 0.447576649001; atol = 1e-5)
        @test isapprox(a_gn.loglik, -390.528549029119; atol = 1e-5)

        a_bb = biv_associate(f_b1, f_b2, (Binomial(), Binomial()), dat)
        @test a_bb.pair_class === :bernoulli_bernoulli
        @test isapprox(a_bb.eta, -0.207440622672; atol = 1e-5)
        @test isapprox(a_bb.loglik, -212.415017508720; atol = 1e-5)

        a_bn = biv_associate(f_b1, f_nb2, (Binomial(), NegBinomial2()), dat)
        @test a_bn.pair_class === :bernoulli_nbinom2
        @test isapprox(a_bn.eta, -0.122086673102; atol = 1e-5)
        @test isapprox(a_bn.loglik, -351.178321256776; atol = 1e-5)

        a_nn = biv_associate(f_nb1, f_nb2, (NegBinomial2(), NegBinomial2()), dat)
        @test a_nn.pair_class === :nbinom2_nbinom2
        @test isapprox(a_nn.eta, -0.145808680846; atol = 1e-5)
        @test isapprox(a_nn.loglik, -513.232460537566; atol = 1e-5)

        # Valid DRMControl objects are forwarded cleanly
        a_ctrl = biv_associate(f_g, f_b1, (Gaussian(), Binomial()), dat;
                               control_1 = DRMControl(), control_2 = DRMControl())
        @test isapprox(a_ctrl.eta, a_gb_pos.eta; atol = 1e-12)
    end

    @testset "univariate formula guard refuses BivariateDrmFormula up front" begin
        fbiv = bf(mu1 = @formula(y_g ~ x), mu2 = @formula(y_b1 ~ x),
                  sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
                  rho12 = @formula(rho12 ~ 1))
        e1 = try
            biv_associate(fbiv, f_b1, (Gaussian(), Binomial()), dat)
            nothing
        catch err
            err
        end
        @test e1 isa ArgumentError
        @test occursin("formula_1", sprint(showerror, e1))
        @test occursin("univariate", lowercase(sprint(showerror, e1)))

        e2 = try
            biv_associate(f_g, fbiv, (Gaussian(), Binomial()), dat)
            nothing
        catch err
            err
        end
        @test e2 isa ArgumentError
        @test occursin("formula_2", sprint(showerror, e2))
    end

    @testset "complete-row guard refuses margins that drop rows (silent misalignment)" begin
        # Separate missing predictors on row 1 (margin 1) and row 2 (margin 2):
        # both Binomial fits retain n - 1 rows, but DIFFERENT observations!
        x1 = Vector{Union{Missing,Float64}}(x); x1[1] = missing
        x2 = Vector{Union{Missing,Float64}}(x); x2[2] = missing
        dat_mis = (; x1, x2, y_b1, y_b2)
        @test_throws ArgumentError biv_associate(
            bf(@formula(y_b1 ~ x1)), bf(@formula(y_b2 ~ x2)),
            (Binomial(), Binomial()), dat_mis,
        )

        # Shared missing predictor row also refused (matching drmTMB)
        x_same = Vector{Union{Missing,Float64}}(x); x_same[1] = missing
        dat_same = (; x = x_same, y_b1, y_b2)
        @test_throws ArgumentError biv_associate(
            f_b1, f_b2, (Binomial(), Binomial()), dat_same,
        )
    end

    @testset "family and control argument validation" begin
        @test_throws ArgumentError biv_associate(f_g, f_b1, (Gaussian(), :binomial), dat)
        @test_throws ArgumentError biv_associate(f_g, f_b1, (Gaussian(), Binomial()), dat;
                                                 control_1 = Dict(:maxit => 100))
        @test_throws ArgumentError biv_associate(f_g, f_b1, (Gaussian(), Binomial()), dat;
                                                 control_2 = :bad)
    end

    @testset "Tables.jl row-table input works identically to column table" begin
        rows = [(x = x[i], y_g = y_g[i], y_b1 = y_b1[i]) for i in eachindex(x)]
        a_col = biv_associate(f_g, f_b1, (Gaussian(), Binomial()), dat)
        a_row = biv_associate(f_g, f_b1, (Gaussian(), Binomial()), rows)
        @test isapprox(a_row.eta, a_col.eta; atol = 1e-12)
        @test isapprox(a_row.loglik, a_col.loglik; atol = 1e-12)
    end
end
