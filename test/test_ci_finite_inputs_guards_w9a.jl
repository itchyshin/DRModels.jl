module TestCiFiniteInputsGuardsW9a

using Test
using Random
using DRModels

const D = DRModels

function argmsg(f)
    try
        f()
        return ""
    catch err
        err isa ArgumentError || rethrow()
        return err.msg
    end
end

# Exercise arbitrary axes without adding an OffsetArrays test dependency.
struct ShiftVector{T} <: AbstractVector{T}
    data::Vector{T}
    start::Int
end
Base.size(v::ShiftVector) = size(v.data)
Base.axes(v::ShiftVector) = (v.start:(v.start + length(v.data) - 1),)
Base.getindex(v::ShiftVector, i::Int) = v.data[i - v.start + 1]

struct ShiftMatrix{T} <: AbstractMatrix{T}
    data::Matrix{T}
    row::Int
    col::Int
end
Base.size(m::ShiftMatrix) = size(m.data)
Base.axes(m::ShiftMatrix) = (m.row:(m.row + size(m, 1) - 1),
                             m.col:(m.col + size(m, 2) - 1))
Base.getindex(m::ShiftMatrix, i::Int, j::Int) = m.data[i - m.row + 1, j - m.col + 1]

struct BadFloat <: Real end
Base.Float64(::BadFloat) = throw(InexactError(:Float64, Float64, BadFloat()))
struct StopFloat <: Real end
Base.Float64(::StopFloat) = throw(InterruptException())
struct BadCount <: Real end
Base.Int(::BadCount) = 1
Base.:(==)(::BadCount, ::Int) = throw(MethodError(==, (BadCount(), 1)))
struct StopCount <: Real end
Base.Int(::StopCount) = throw(InterruptException())

@testset "CI and finite-input guards W9a" begin
    rng = Random.Xoshiro(0x9a1125)

    @testset "Float64 confidence levels and exact counts" begin
        for x in (Float16(0.5), 0.75f0, 1//3, BigFloat("0.95"), 0.1, rand(rng))
            @test D._validate_ci_level(x) === Float64(x)
        end
        for x in (true, false, missing, nothing, NaN, Inf, -Inf, 0, 1, -1//2,
                  1 + 0im, "0.95", BigFloat("1e-1000"),
                  BigFloat(1) - eps(BigFloat(1)), BadFloat())
            msg = argmsg(() -> D._validate_ci_level(x; what="profile"))
            @test occursin("profile: level must", msg)
            @test occursin(repr(x), msg)
        end
        @test D._validate_ci_level(nextfloat(0.0)) === nextfloat(0.0)
        @test D._validate_ci_level(prevfloat(1.0)) === prevfloat(1.0)
        @test_throws InterruptException D._validate_ci_level(StopFloat())

        for x in (1, 2.0, Float16(3), 4//1, BigFloat(5), UInt(6), Int128(7),
                  big(8), typemax(Int), UInt(typemax(Int)), BigFloat(typemax(Int)))
            @test D._validate_bootstrap_B(x) === Int(x)
        end
        limit = big(typemax(Int)) + 1
        for x in (true, false, missing, nothing, -1, 0, -0.0, 1.2, 3//2,
                  Inf, -Inf, NaN, 2 + 0im, "2", limit, Int128(limit),
                  UInt(limit), BigFloat(limit), Float64(limit), limit//big(1),
                  big(10)^400, BigFloat(2) + eps(BigFloat(2)))
            msg = argmsg(() -> D._validate_bootstrap_B(x))
            @test occursin("B must be an integer", msg)
            @test occursin(repr(x), msg)
        end
    end

    @testset "boundary evidence and valid interval rows" begin
        @test !D._bootstrap_param_at_boundary(:sd_x, fill(0.0, 19))
        @test D._bootstrap_param_at_boundary(:sd_x, [zeros(1); ones(19)])
        @test !D._bootstrap_param_at_boundary(:sd_x, [zeros(1); ones(20)])
        @test !D._bootstrap_param_at_boundary(:sd_x, fill(1e-4, 20))
        @test !D._bootstrap_param_at_boundary(:cor_x, fill(-0.98, 20))
        @test D._bootstrap_param_at_boundary(:cor_x, fill(-0.99, 20))
        @test D._bootstrap_param_at_boundary(:cor_x, fill(typemin(Int), 20))
        @test D._bootstrap_param_at_boundary(:resd, fill(log(1e-6), 20))
        @test D._bootstrap_param_at_boundary(:rho12, fill(atanh(-0.99), 20))
        @test !D._bootstrap_param_at_boundary(:sigma, zeros(25))
        invalid = Any[missing, nothing, NaN, Inf, -Inf, true, false, "x", 1 + 0im]
        @test !D._bootstrap_param_at_boundary(:sd_x, vcat(zeros(19), invalid))
        @test D._bootstrap_param_at_boundary(:sd_x, vcat(zeros(20), invalid))
        @test !D._bootstrap_share_at_bound(Any[], identity)

        row = (estimate=0.5, lower=0.1, upper=0.9)
        @test !D._bootstrap_estimate_outside(row, identity)
        @test D._bootstrap_estimate_outside(merge(row, (estimate=1.0,)), identity)
        @test D._bootstrap_estimate_outside((estimate=0.0, lower=0.0, upper=1.0), identity)
        @test !D._bootstrap_estimate_outside((estimate=1e-4, lower=0.0, upper=1.0), identity)
        @test D._bootstrap_estimate_outside((estimate=-12.0, lower=-13.0, upper=-11.0), exp)
        for bad in (NaN, Inf, -Inf, missing, nothing, true, 1 + 0im)
            @test !D._bootstrap_estimate_outside(merge(row, (estimate=bad,)), identity)
            @test !D._bootstrap_estimate_outside((estimate=0.0, lower=bad, upper=1.0), identity)
            @test !D._bootstrap_estimate_outside((estimate=0.0, lower=0.1, upper=bad), identity)
            @test !D._bootstrap_estimate_outside(row, _ -> bad)
        end
        @test !D._bootstrap_estimate_outside((estimate=0.5, lower=1.0, upper=0.0), identity)
    end

    @testset "bootstrap count invariants and status precedence" begin
        @test_throws ArgumentError D._validate_bootstrap_B(BadCount())
        @test_throws ArgumentError D._bridge_bootstrap_status((used=BadCount(),))
        @test_throws ArgumentError D._bridge_bootstrap_status((used=BadFloat(),))
        @test_throws InterruptException D._validate_bootstrap_B(StopCount())
        @test_throws InterruptException D._bridge_bootstrap_status((used=StopCount(),))
        @test D._bridge_bootstrap_status((used=10.0, failed=-0.0)) == "bootstrap"
        @test D._bootstrap_floor(0) == 10
        @test D._bootstrap_floor(21) == 10
        @test D._bootstrap_floor(22) == 11
        @test D._bootstrap_status(0, 0, false) == "bootstrap_unavailable"
        @test D._bootstrap_status(9, 0, true) == "bootstrap_unavailable"
        @test D._bootstrap_status(10, 11, false) == "bootstrap_incomplete"
        @test D._bootstrap_status(10, 12, true) == "bootstrap_unavailable"
        @test D._bootstrap_status(UInt(20), Int128(2), true) == "bootstrap_at_boundary"
        @test D._bootstrap_status(typemax(Int), 0, false) == "bootstrap"
        @test D._bootstrap_status(Int8(20), Int8(120), false) == "bootstrap_unavailable"
        @test D._bootstrap_status(UInt8(20), UInt8(250), false) == "bootstrap_unavailable"
        @test D._finish_bootstrap_status(12, 0, ()) == "bootstrap"
        @test_logs D._finish_bootstrap_status(0, 0, ())
        @test_logs (:warn,) D._finish_bootstrap_status(12, 2, ())
        @test_logs (:warn,) D._finish_bootstrap_status(3, 12, ("resd",))
        @test_logs (:warn,) (:warn,) D._finish_bootstrap_status(12, 2, ("resd",))
        for (used, failed) in ((-1, 12), (12, -1), (true, 0), (10, false),
                               (typemax(Int), 1), (UInt(1), typemax(Int)),
                               (big(typemax(Int)) + 1, 0))
            @test_throws ArgumentError D._bootstrap_status(used, failed, false)
            @test_throws ArgumentError D._finish_bootstrap_status(used, failed, ())
        end
        @test_throws ArgumentError D._bootstrap_floor(-1)
        @test_throws ArgumentError D._bootstrap_floor(true)
        @test_throws ArgumentError D._inform_small_bootstrap(0)
        @test_throws ArgumentError D._inform_small_bootstrap(false)
        @test_logs (:info,) D._inform_small_bootstrap(1)
        @test_logs D._inform_small_bootstrap(10)
        @test_throws ArgumentError D._bootstrap_refit_message(11, 10)
        @test_throws ArgumentError D._bootstrap_refit_message(-1, 10)
        @test_throws ArgumentError D._warn_bootstrap_unavailable(12, 10)
        @test_throws ArgumentError D._warn_bootstrap_incomplete(;
            status="bootstrap_incomplete", used=10, failed=2, attempted=11)
        @test D._bootstrap_refit_message(12, 12) == "12/12 successful refits"
        @test occursin("need at least 10", D._bootstrap_refit_message(2, 5))
        result = (used=20.0, failed=2.0, boundary_params=["sd:a"])
        @test D._bridge_bootstrap_status(result, :sd, "a") == "bootstrap_at_boundary"
        @test D._bridge_bootstrap_status(result, :mu, "a") == "bootstrap_incomplete"
        @test D._bridge_bootstrap_status((used=20,)) == "bootstrap"
        for bad in (true, -1, 1.5, missing, nothing, NaN, Inf, big(typemax(Int)) + 1)
            @test_throws ArgumentError D._bridge_bootstrap_status((used=bad,))
            @test_throws ArgumentError D._bridge_bootstrap_status((used=20, failed=bad))
        end
    end

    @testset "offenders, response omission and categorical inputs" begin
        for x in (1, false, true, 1//2, Float16(1), BigFloat(1), "ok", :category)
            @test D._input_offender(x; allow_missing=false) === nothing
        end
        for x in (missing, NaN, NaN32, BigFloat(NaN))
            @test D._input_offender(x; allow_missing=true) === nothing
            @test D._input_offender(x; allow_missing=false) !== nothing
        end
        for x in (nothing, Inf, -Inf32, BigFloat("1e1000"), 1 + 0im, 1 + Inf*im, BadFloat())
            @test D._input_offender(x; allow_missing=true) !== nothing
            @test D._input_offender(x; allow_missing=false) !== nothing
            @test_throws ArgumentError D._require_finite_inputs(; response=(Any[1, x], "y"))
        end
        @test_throws InterruptException D._input_offender(StopFloat(); allow_missing=false)
        @test D._require_finite_inputs(; response=(Any[missing, NaN, 1], :y)) === nothing
        @test D._require_finite_inputs(; response=(String["a", "b"], :y)) === nothing
        @test D._require_finite_inputs(; response=(Float64[], :y)) === nothing
        for x in (missing, NaN)
            @test_throws ArgumentError D._require_finite_inputs(;
                response=(Any[1, x], :y), response_allow_missing=false)
        end
        for x in (nothing, missing, 1.0, "category", :category)
            @test_throws ArgumentError D._require_finite_inputs(; response=(x, :y))
        end
        msg = argmsg(() -> D._require_finite_inputs(;
            response=([1.0, Inf], :y), context="example"))
        @test occursin("example", msg) && occursin("row 2", msg) && occursin("Inf", msg)
        @test D._require_finite_inputs(; predictors=(["a", "b"], :group)) === nothing
        @test D._require_finite_inputs(; predictors=(nothing, "optional")) === nothing
        @test_throws ArgumentError D._require_finite_inputs(; predictors=(zeros(2, 2, 2), "x"))
        @test_throws ArgumentError D._require_finite_inputs(; predictors=(missing, "x"))
    end

    @testset "mask validation, offset axes and prediction diagnostics" begin
        obs = BitVector([true, false])
        nullable = Union{Missing,Float64}[1.0, 2.0]
        @test D._require_finite_inputs(; response=(nullable, :y),
            response_allow_missing=false, predictors=(view(nullable, :), :x)) === nothing
        @test D._require_finite_inputs(; predictors=(view([:a, :b], :), :group)) === nothing
        @test D._require_finite_inputs(; predictors=(view(["a", "b"], :), :group)) === nothing
        @test D._require_finite_inputs(; predictors=(BitVector([true, false]), :x)) === nothing
        nullable[2] = missing
        for values in (view(nullable, :), view(reshape(nullable, 2, 1), :, :))
            @test D._require_finite_inputs(; predictors=(values, :x), observed=obs) === nothing
            @test_throws ArgumentError D._require_finite_inputs(;
                predictors=(values, :x), observed=trues(2))
        end
        @test !D._skip_unobserved_row(obs, 0)
        @test !D._skip_unobserved_row(obs, 3)
        @test !D._skip_unobserved_row(obs, true)
        @test !D._skip_unobserved_row(nothing, 2)
        @test D._skip_unobserved_row(obs, 2)
        shifted_obs = ShiftVector([true, false], -2)
        @test D._skip_unobserved_row(shifted_obs, -1)
        @test !D._skip_unobserved_row(shifted_obs, 1)
        @test_throws ArgumentError D._skip_unobserved_row(Any[missing], 1)
        for values in ([1.0, NaN], reshape([1.0, NaN], 2, 1),
                       ShiftVector([1.0, NaN], 0), ShiftMatrix([1.0 2.0; NaN Inf], -1, 0))
            for mask in (obs, shifted_obs, (true, false), Any[true, false])
                @test D._require_finite_inputs(; predictors=(values, "x"), observed=mask) === nothing
            end
            @test_throws ArgumentError D._require_finite_inputs(;
                predictors=(values, "x"), observed=trues(2))
            for mask in (Bool[], [true], trues(3), [1, 0], Any[true, missing],
                         reshape([true, false], 2, 1), false)
                @test_throws ArgumentError D._require_finite_inputs(;
                    predictors=(values, "x"), observed=mask)
            end
        end
        @test D._require_finite_inputs(; predictors=(zeros(0, 2), String[]), observed=Bool[]) === nothing
        @test_throws ArgumentError D._require_finite_inputs(;
            predictors=(zeros(2, 0), String[]), observed=Bool[])
        @test D._require_finite_inputs(; predictors=(zeros(2, 3), ["first"])) === nothing
        X = ShiftMatrix([1.0 2.0; 3.0 NaN], 0, -3)
        names = ShiftVector(["a", "b"], 0)
        msg = argmsg(() -> D._require_finite_inputs(; predictors=(X, names)))
        @test occursin("`b`", msg) && occursin("row 1", msg)
        msg = argmsg(() -> D._require_finite_inputs(; predictors=(X, "block")))
        @test occursin("block column 2", msg)
        for values in (Any[1, missing], reshape(Any[1, missing], 2, 1))
            msg = argmsg(() -> D._require_finite_inputs(;
                predictors=(values, :x), context="predict"))
            @test msg == D._predict_missing_required_predictor_msg("x")
        end
        @test_throws ArgumentError D._require_finite_data_column((x=[1.0, Inf],), :x)
    end

    @testset "numeric arrays, row tables and user matrices" begin
        @test D._require_finite_inputs(; weights=[-1, 0, 2], offset=Bool[true, false]) === nothing
        @test D._require_finite_inputs(; weights=Float64[], offset=0.0, coords=zeros(0, 2)) === nothing
        @test D._require_finite_inputs(; weights=Bool[true, false]) === nothing
        @test D._require_finite_inputs(; offset=fill(1.0)) === nothing
        @test_throws ArgumentError D._require_finite_inputs(; offset=fill(Inf))
        @test_throws ArgumentError D._require_finite_inputs(; offset=Inf)
        @test_throws ArgumentError D._require_finite_inputs(; weights=missing)
        for x in (nothing, missing, NaN, Inf, -Inf, "bad", 1 + 0im, BigFloat("1e1000"))
            a = Any[1, x]
            @test_throws ArgumentError D._require_finite_inputs(; weights=a)
            @test_throws ArgumentError D._require_finite_inputs(; offset=a)
            @test_throws ArgumentError D._require_finite_inputs(; coords=reshape(a, 1, 2))
            @test_throws ArgumentError D._finite_user_matrix(reshape(a, 1, 2), "K")
        end
        mixed = (x=[16_777_217, 2], y=Float32[0.5, 1])
        mixed_rows = [(x=16_777_217, y=0.5f0), (x=2, y=1.0f0)]
        for source in (mixed, mixed_rows)
            @test D._finite_user_matrix(source, "K") == [16_777_217.0 0.5; 2.0 1.0]
        end
        @test D._finite_user_matrix((x=Int[], y=Float32[]), "K") == zeros(0, 2)
        @test D._finite_user_matrix(NamedTuple(), "K") == zeros(0, 0)
        @test D._finite_user_matrix([(x=1, y=2.0f0)][1:0], "K") == zeros(0, 2)
        @test_throws ArgumentError D._finite_user_matrix((x=[1, 2], y=[1]), "K")
        @test_throws ArgumentError D._require_finite_inputs(; coords=(x=[1], y=[2, Inf]))
        nullable = Union{Missing,Float64}[1.0, 2.0]
        @test D._finite_user_matrix((x=nullable,), "K") == reshape([1.0, 2.0], 2, 1)
        table = (x=[1.0, 0.2], y=[0.2, 1.0])
        rows = [(x=1.0, y=0.2), (x=0.2, y=1.0)]
        expected = [1.0 0.2; 0.2 1.0]
        for source in (table, rows, expected, ShiftMatrix(expected, -3, 0))
            @test D._require_finite_inputs(; coords=source) === nothing
            K = D._finite_user_matrix(source, "K")
            @test K isa Matrix{Float64}
            @test K == expected
        end
        badrows = [(x=1.0, y=2.0), (x=3.0, y=NaN)]
        @test_throws ArgumentError D._require_finite_inputs(; coords=badrows)
        @test_throws ArgumentError D._finite_user_matrix(badrows, "A")
        @test_throws ArgumentError D._finite_user_matrix((x=[Inf], y=[1.0]), "A")
        @test D._finite_user_matrix(zeros(Int, 0, 2), "K") == zeros(0, 2)
        @test D._finite_user_matrix(reshape([1, 2], 1, 2), "K") == [1.0 2.0]
        for bad in (nothing, missing, 1, [1, 2], zeros(2, 2, 1))
            @test_throws ArgumentError D._finite_user_matrix(bad, "K")
        end
        @test D._finite_check_values(42) === nothing
        @test_throws ArgumentError D._require_finite_array(zeros(2, 2), "X"; observed=[true])
        @test D._require_finite_array(ShiftMatrix([1.0 2.0; Inf NaN], -2, 0), "X";
                                      observed=[true, false]) === nothing
    end

    @testset "failed-fit predicates are total on malformed values" begin
        for x in (nothing, missing, true, false, NaN, Inf, -Inf, 1 + 0im, 1 + 2im,
                  "-12", BigFloat("1e1000"), BadFloat())
            @test D._loglik_is_sentinel(x) === true
            @test D._loglik_is_failed(x, true) === true
            @test D._report_converged(true, x, [1.0]) === false
            @test D._coefficients_finite(Any[0.0, x]) === false
            @test D._report_converged(true, -10.0, Any[x]) === false
        end
        @test_throws InterruptException D._loglik_is_sentinel(StopFloat())
        @test_throws InterruptException D._coefficients_finite([StopFloat()])
        @test D._loglik_is_sentinel(-1e18 + 1e9)
        @test D._loglik_is_sentinel(-1e18 - 1e9)
        @test !D._loglik_is_sentinel(-1e18 + 2e9)
        @test D._loglik_is_sentinel(-floatmax(Float64))
        @test !D._loglik_is_sentinel(-2e18)
        @test !D._loglik_is_sentinel(BigFloat(-1e15))
        @test !D._loglik_is_failed(1e15, true)
        @test D._loglik_is_failed(-1e15, false)
        @test !D._loglik_is_failed(prevfloat(1e15), false)
        for flag in (missing, nothing, 0, 1, 1.0, :yes, "true")
            @test D._report_converged(flag, -10.0, [1.0]) === false
            @test D._loglik_is_failed(1e16, flag) === true
            @test D._loglik_is_failed(-10.0, flag) === false
        end
        for theta in (nothing, missing, 1.0, true, "", :invalid)
            @test D._coefficients_finite(theta) === false
            @test D._report_converged(true, -10.0, theta) === false
        end
        for theta in (Float64[], (), [0.0, 1.0], (1//2, BigFloat(2)), rand(rng, 3))
            @test D._coefficients_finite(theta) === true
            @test D._report_converged(true, BigFloat(-10), theta) === true
        end
        @test D._report_converged(false, -10.0, [1.0]) === false
        @test isnan(D._display_loglik((failed=true, loglik=-1e18)))
        @test D._display_loglik((failed=false, loglik=-1e15)) === -1e15
    end
end

end # module TestCiFiniteInputsGuardsW9a
