# cursor-cloud-1128: focused coverage for shared helper routes with clear,
# testable branches — ci_args.jl, design_rank.jl, finite_inputs.jl.
using DRModels
using Test, Logging, Tables

function _argmsg(f)
    try
        f()
        error("expected ArgumentError")
    catch err
        err isa ArgumentError || rethrow()
        return err.msg
    end
end

@testset "1128 ci_args bootstrap and validation branches" begin
    @testset "_validate_ci_level / _validate_bootstrap_B" begin
        @test DRModels._validate_ci_level(0.95) === 0.95
        @test DRModels._validate_ci_level(0.5; what = "profile") === 0.5
        for bad in (0.0, 1.0, -0.1, NaN, Inf, true, 95)
            msg = _argmsg(() -> DRModels._validate_ci_level(bad))
            @test occursin("level", msg)
        end
        msg = _argmsg(() -> DRModels._validate_ci_level(1.2; what = "confint"))
        @test occursin("confint", msg) && occursin("level", msg)
        @test DRModels._validate_bootstrap_B(12.0) === 12
        for bad in (0, -1, 1.5, NaN, true)
            msg = _argmsg(() -> DRModels._validate_bootstrap_B(bad))
            @test occursin("B must be an integer", msg)
        end
    end

    @testset "_bootstrap_status and boundary predicates" begin
        @test DRModels._bootstrap_status(0, 0, false) == "bootstrap_unavailable"
        @test DRModels._bootstrap_status(1, 0, false) == "bootstrap_unavailable"
        @test DRModels._bootstrap_status(10, 0, false) == "bootstrap"
        @test DRModels._bootstrap_status(10, 3, false) == "bootstrap_incomplete"
        @test DRModels._bootstrap_status(10, 0, true) == "bootstrap_at_boundary"
        small_sd = fill(log(1e-6), 25)
        @test DRModels._bootstrap_param_at_boundary(:sd, small_sd)
        @test DRModels._bootstrap_param_at_boundary(:sd_phylo, small_sd)
        @test !DRModels._bootstrap_param_at_boundary(:sd, fill(log(0.5), 25))
        @test DRModels._bootstrap_param_at_boundary(:rho12, fill(atanh(0.995), 25))
        @test DRModels._bootstrap_param_at_boundary(:cor_mu, fill(0.995, 25))
        @test !DRModels._bootstrap_param_at_boundary(:sigma, fill(1.0, 25))
        @test !DRModels._bootstrap_param_at_boundary(:sd, fill(log(1e-6), 5))  # min draws
    end

    @testset "_finish_bootstrap_status warnings" begin
        st = @test_logs min_level = Logging.Warn match_mode = :any DRModels._finish_bootstrap_status(30, 2, ["sd:g"])
        @test st == "bootstrap_at_boundary"
        st2 = @test_logs min_level = Logging.Warn match_mode = :any DRModels._finish_bootstrap_status(40, 5, String[])
        @test st2 == "bootstrap_incomplete"
        @test DRModels._finish_bootstrap_status(40, 0, String[]) == "bootstrap"
    end

    @testset "_bridge_bootstrap_status" begin
        row = (; used = 20, failed = 2, boundary_params = ["rho12:", "sd:g"])
        @test DRModels._bridge_bootstrap_status(row) == "bootstrap_at_boundary"
        @test DRModels._bridge_bootstrap_status(row, :sd, "g") == "bootstrap_at_boundary"
        @test DRModels._bridge_bootstrap_status(row, :mu, "(Intercept)") == "bootstrap_incomplete"
        plain = (; used = 20, failed = 0, boundary_params = String[])
        @test DRModels._bridge_bootstrap_status(plain) == "bootstrap"
    end
end

@testset "1128 design_rank helpers" begin
    @testset "_design_rank edge geometry" begin
        @test DRModels._design_rank(zeros(0, 2), ["a", "b"]) === nothing
        @test DRModels._design_rank(zeros(3, 0), String[]) === nothing
        @test DRModels._design_rank([1.0 NaN; 2.0 3.0], ["a", "b"]) === nothing
        X = [ones(4) collect(1.0:4)]
        @test DRModels._design_rank(X, ["(Intercept)", "x"]) === nothing
    end

    @testset "_design_rank_message" begin
        found = [(param = :sigma, rank = 2, ncol = 3, aliased = ["z"])]
        msg = DRModels._design_rank_message(found)
        @test occursin("fixed_effect_rank_deficiency", msg)
        @test occursin("sigma", msg)
        @test occursin("z", msg)
    end
end

@testset "1128 finite_inputs display and masks" begin
    @testset "sentinels and display log-likelihood" begin
        @test DRModels._loglik_is_sentinel(-1e18)
        @test DRModels._loglik_is_sentinel(NaN)
        @test !DRModels._loglik_is_sentinel(-42.0)
        @test DRModels._loglik_is_failed(-1e18, true)
        @test DRModels._loglik_is_failed(2e16, false)
        @test !DRModels._loglik_is_failed(2e16, true)
        blocks = Pair{Symbol,UnitRange{Int}}[:mu => 1:1]
        names = Pair{Symbol,Vector{String}}[:mu => ["(Intercept)"]]
        V = reshape([1.0], 1, 1)
        means = Dict(:mu => [0.0])
        obs = Dict(:mu => [0.0])
        scales = Dict(:sigma => [1.0])
        bad = DrmFit(Gaussian(), blocks, names, [0.2], V, -1e18, 1, true, means, obs, scales)
        @test isnan(DRModels._display_loglik(bad))
        ok = DrmFit(Gaussian(), blocks, names, [0.2], V, -3.5, 1, true, means, obs, scales)
        @test DRModels._display_loglik(ok) == -3.5
    end

    @testset "observed-row mask on predictors" begin
        DRModels._require_finite_inputs(;
            predictors = ([1.0, NaN], "x"),
            observed = [true, false],
        )
        e = try
            DRModels._require_finite_inputs(;
                predictors = ([1.0, NaN], "x"),
                observed = [true, true],
            )
            nothing
        catch err
            err
        end
        @test e isa ArgumentError
        @test occursin("predictor", e.msg)
    end

    @testset "table-shaped coords and data columns" begin
        tbl = (; east = [0.0, 1.0], north = [2.0, NaN])
        e = try
            DRModels._require_finite_inputs(; coords = tbl)
            nothing
        catch err
            err
        end
        @test e isa ArgumentError && occursin("coords", e.msg)
        data = (; w = [1.0, 2.0, NaN])
        e2 = try
            DRModels._require_finite_data_column(data, :w; label = "weight")
            nothing
        catch err
            err
        end
        @test e2 isa ArgumentError && occursin("weight", e2.msg)
    end
end