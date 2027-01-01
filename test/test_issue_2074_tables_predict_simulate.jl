# Refs #2074: `predict(fit, newdata)` and `simulate(fit; data = d)` must accept
# any Tables.jl source (including DataFrame-like column tables without `keys`,
# pure column tables without `getproperty`, and row tables) identically to NamedTuple.
module TestIssue2074TablesPredictSimulate

using DRModels, Random, Tables, Test
import Distributions

# Mimics DataFrames.DataFrame: implements Tables.jl column access and
# getproperty/propertynames for columns, with no `Base.keys` / `Base.pairs` method.
struct _MockDataFrame
    cols::NamedTuple
end
Tables.istable(::Type{_MockDataFrame}) = true
Tables.columnaccess(::Type{_MockDataFrame}) = true
Tables.columns(df::_MockDataFrame) = getfield(df, :cols)
Tables.schema(df::_MockDataFrame) = Tables.schema(getfield(df, :cols))
Base.getproperty(df::_MockDataFrame, s::Symbol) = getproperty(getfield(df, :cols), s)
Base.propertynames(df::_MockDataFrame, private::Bool = false) = propertynames(getfield(df, :cols))

# Pure Tables.jl column table with neither `keys` nor `getproperty` for columns.
struct _PureColumnTable
    cols::NamedTuple
end
Tables.istable(::Type{_PureColumnTable}) = true
Tables.columnaccess(::Type{_PureColumnTable}) = true
Tables.columns(t::_PureColumnTable) = getfield(t, :cols)
Tables.schema(t::_PureColumnTable) = Tables.schema(getfield(t, :cols))

function _rowtable(nt::NamedTuple)
    ks = keys(nt)
    n = length(first(nt))
    return [NamedTuple{ks}(Tuple(nt[k][i] for k in ks)) for i in 1:n]
end

@testset "Refs #2074: predict and simulate accept Tables.jl sources" begin
    @testset "mock table reproduces missing keys(::DataFrame) behaviour" begin
        df = _MockDataFrame((; x = [1.0, 2.0]))
        @test Tables.istable(df)
        @test_throws MethodError keys(df)
        @test_throws MethodError pairs(df)

        pt = _PureColumnTable((; x = [1.0, 2.0]))
        @test Tables.istable(pt)
        @test !hasproperty(pt, :x)
        @test_throws MethodError keys(pt)
    end

    rng = MersenneTwister(2074)
    G = 12
    m = 15
    N = G * m
    id = repeat(string.(1:G), inner = m)
    x = randn(rng, N)
    b = repeat(0.5 .* randn(rng, G), inner = m)

    nt_new = (x = [-1.0, 0.0, 1.0],)
    df_new = _MockDataFrame(nt_new)
    pt_new = _PureColumnTable(nt_new)
    rt_new = _rowtable(nt_new)

    @testset "LogNormal (1 | id): DataFrame-like, pure column table, row table" begin
        y = exp.(0.3 .+ 0.6 .* x .+ b .+ 0.5 .* randn(rng, N))
        nt = (; id, x, y)
        df = _MockDataFrame(nt)
        pt = _PureColumnTable(nt)
        rt = _rowtable(nt)

        fit = drm(bf(@formula(y ~ x + (1 | id)), @formula(sigma ~ 1)), LogNormal(); data = df)

        for tbl_new in (df_new, pt_new, rt_new)
            @test predict(fit, tbl_new; type = :link) == predict(fit, nt_new; type = :link)
            @test predict(fit, tbl_new; type = :response) == predict(fit, nt_new; type = :response)
            @test predict(fit, tbl_new; type = :mean) == predict(fit, nt_new; type = :mean)
            @test predict(fit, tbl_new; type = :median) == predict(fit, nt_new; type = :median)

            p_se_tbl = predict(fit, tbl_new; type = :link, se = true)
            p_se_nt = predict(fit, nt_new; type = :link, se = true)
            @test p_se_tbl.prediction == p_se_nt.prediction
            @test p_se_tbl.se == p_se_nt.se

            pp_tbl = predict_parameters(fit, tbl_new)
            pp_nt = predict_parameters(fit, nt_new)
            @test keys(pp_tbl) == keys(pp_nt)
            for k in keys(pp_nt)
                @test pp_tbl[k] == pp_nt[k]
            end

            @test simulate(fit; newdata = tbl_new, nsim = 4, rng = MersenneTwister(11)) ==
                  simulate(fit; newdata = nt_new, nsim = 4, rng = MersenneTwister(11))
        end

        sim_nt = simulate(fit; nsim = 10, data = nt, rng = MersenneTwister(21))
        @test size(sim_nt) == (N, 10)
        for tbl in (df, pt, rt)
            @test simulate(fit; nsim = 10, data = tbl, rng = MersenneTwister(21)) == sim_nt
            @test simulate(fit; data = tbl, rng = MersenneTwister(22)) ==
                  simulate(fit; data = nt, rng = MersenneTwister(22))
            sim_fn = DRModels._marginal_simulator_build(fit, tbl)
            @test sim_fn isa Function
            @test sim_fn(MersenneTwister(23)) ==
                  DRModels._marginal_simulator_build(fit, nt)(MersenneTwister(23))
        end

        # Non-Tables Dict fallback and scalar/metadata NamedTuple inputs stay intact.
        @test predict(fit, Dict(:x => [-1.0, 0.0, 1.0]); type = :link) ==
              predict(fit, nt_new; type = :link)
        @test predict(fit, (; x = 0.0); type = :link) ==
              predict(fit, (; x = [0.0]); type = :link)
        @test predict(fit, (; x = [-1.0, 0.0, 1.0], n = 3); type = :link) ==
              predict(fit, nt_new; type = :link)

        # Edge cases on DataFrame-like tables: 1-row, 0-row, 0-column, missing columns.
        @test predict(fit, _MockDataFrame((; x = [0.5])); type = :link) ==
              predict(fit, (; x = [0.5]); type = :link)

        err_empty = try; predict(fit, _MockDataFrame((; x = Float64[]))); nothing; catch e; e; end
        @test err_empty isa ArgumentError
        @test occursin("no rows", sprint(showerror, err_empty))

        err_nocol = try; predict(fit, _MockDataFrame(NamedTuple())); nothing; catch e; e; end
        @test err_nocol isa ArgumentError
        @test occursin("no rows", sprint(showerror, err_nocol))

        @test_throws ArgumentError predict(fit, _MockDataFrame((; z = [1.0, 2.0])))
        @test_throws ArgumentError simulate(fit; data = _MockDataFrame((; x, y)))
    end

    @testset "NegBinomial2 (1 | id): predict and marginal simulate on DataFrame-like table" begin
        mu_nb = exp.(0.6 .+ 0.4 .* x .+ b)
        r_nb = 3.0
        y_nb = Float64[rand(rng, Distributions.NegativeBinomial(r_nb, r_nb / (r_nb + m_i)))
                       for m_i in mu_nb]
        nt = (; id, x, y = y_nb)
        df = _MockDataFrame(nt)

        fit = drm(bf(@formula(y ~ x + (1 | id)), @formula(sigma ~ 1)), NegBinomial2(); data = df)

        @test predict(fit, df_new; type = :link) == predict(fit, nt_new; type = :link)
        @test predict(fit, df_new; type = :response) == predict(fit, nt_new; type = :response)
        @test predict(fit, df_new; type = :mean) == predict(fit, nt_new; type = :mean)
        @test predict_parameters(fit, df_new) == predict_parameters(fit, nt_new)

        sim_df = simulate(fit; nsim = 10, data = df, rng = MersenneTwister(31))
        sim_nt = simulate(fit; nsim = 10, data = nt, rng = MersenneTwister(31))
        @test size(sim_df) == (N, 10)
        @test sim_df == sim_nt
        @test simulate(fit; newdata = df_new, nsim = 4, rng = MersenneTwister(32)) ==
              simulate(fit; newdata = nt_new, nsim = 4, rng = MersenneTwister(32))
    end

    @testset "Binomial (cbind, 1 | id): predict, marginal simulate, and newdata trials" begin
        p_bin = @. 1 / (1 + exp(-(0.2 + 0.5 * x + b)))
        ntr = fill(10, N)
        s = Float64[sum(rand(rng) < p_bin[i] for _ in 1:ntr[i]) for i in 1:N]
        fl = Float64.(ntr) .- s
        nt = (; id, x, s, fl)
        df = _MockDataFrame(nt)

        fit = drm(bf(@formula(cbind(s, fl) ~ x + (1 | id))), Binomial(); data = df)

        @test predict(fit, df_new; type = :link) == predict(fit, nt_new; type = :link)
        @test predict(fit, df_new; type = :response) == predict(fit, nt_new; type = :response)
        @test predict(fit, df_new; type = :mean) == predict(fit, nt_new; type = :mean)
        @test predict_parameters(fit, df_new) == predict_parameters(fit, nt_new)

        sim_df = simulate(fit; nsim = 10, data = df, rng = MersenneTwister(41))
        sim_nt = simulate(fit; nsim = 10, data = nt, rng = MersenneTwister(41))
        @test size(sim_df) == (N, 10)
        @test sim_df == sim_nt

        # `_simulate_newdata_trials` with both constant-trial recycling and explicit `trials`.
        @test simulate(fit; newdata = df_new, nsim = 4, rng = MersenneTwister(42)) ==
              simulate(fit; newdata = nt_new, nsim = 4, rng = MersenneTwister(42))
        nt_tr = (x = [-1.0, 0.0, 1.0], trials = [5, 8, 12])
        df_tr = _MockDataFrame(nt_tr)
        @test simulate(fit; newdata = df_tr, nsim = 4, rng = MersenneTwister(43)) ==
              simulate(fit; newdata = nt_tr, nsim = 4, rng = MersenneTwister(43))

        # Non-constant trials without `trials` column refuses with ArgumentError (not MethodError).
        ntr_var = [isodd(i) ? 6 : 12 for i in 1:N]
        s_var = Float64[sum(rand(rng) < p_bin[i] for _ in 1:ntr_var[i]) for i in 1:N]
        fl_var = Float64.(ntr_var) .- s_var
        fit_var = drm(bf(@formula(cbind(s, fl) ~ x)), Binomial();
                      data = _MockDataFrame((; x, s = s_var, fl = fl_var)))
        @test_throws ArgumentError simulate(fit_var; newdata = df_new, rng = MersenneTwister(44))
        @test simulate(fit_var; newdata = df_tr, rng = MersenneTwister(44)) ==
              simulate(fit_var; newdata = nt_tr, rng = MersenneTwister(44))
    end

    @testset "Student (1 | id): predict and marginal simulate on DataFrame-like table" begin
        y_st = 0.3 .+ 0.6 .* x .+ b .+ 0.5 .* rand(rng, Distributions.TDist(6), N)
        nt = (; id, x, y = y_st)
        df = _MockDataFrame(nt)

        fit = drm(bf(@formula(y ~ x + (1 | id)), @formula(sigma ~ 1)), Student(); data = df)

        @test predict(fit, df_new; type = :link) == predict(fit, nt_new; type = :link)
        @test predict(fit, df_new; type = :response) == predict(fit, nt_new; type = :response)
        @test predict(fit, df_new; type = :mean) == predict(fit, nt_new; type = :mean)
        @test predict_parameters(fit, df_new) == predict_parameters(fit, nt_new)

        sim_df = simulate(fit; nsim = 10, data = df, rng = MersenneTwister(51))
        sim_nt = simulate(fit; nsim = 10, data = nt, rng = MersenneTwister(51))
        @test size(sim_df) == (N, 10)
        @test sim_df == sim_nt
        @test simulate(fit; newdata = df_new, nsim = 4, rng = MersenneTwister(52)) ==
              simulate(fit; newdata = nt_new, nsim = 4, rng = MersenneTwister(52))
    end
end

end
