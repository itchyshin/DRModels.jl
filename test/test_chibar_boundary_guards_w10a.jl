module TestChibarBoundaryGuardsW10A

using Test
using Logging
using DRModels: chibar_pvalue, _chibar_shifted_pvalue, _chibar_ccdf,
                _blup_rms, _variance_boundary_summary, _variance_boundary_ratio,
                _variance_boundary_message, _without_boundary_warnings,
                _warn_at_clamp, _warn_variance_boundary, _warn_nb2_poisson_limit,
                _boundary_diagnostic_failed, _boundary_logsigma,
                _VARIANCE_BOUNDARY_RATIO, _CLAMP_ACTIVE_TOL
using Distributions: Chisq, Normal, ccdf

# Minimal unconventional vector axes without an OffsetArrays dependency.
struct ZeroBasedW10A{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::ZeroBasedW10A) = size(v.data)
Base.axes(v::ZeroBasedW10A) = (0:(length(v.data) - 1),)
Base.IndexStyle(::Type{<:ZeroBasedW10A}) = IndexLinear()
Base.getindex(v::ZeroBasedW10A, i::Int) = v.data[i + 1]

@testset "W10A chi-bar-square and boundary guards" begin
    @testset "fixed mixture orders, atoms and statistic domain" begin
        @test chibar_pvalue(0) === 0.5
        @test chibar_pvalue(0, 2) === 0.75
        for s in (-Inf, -0.0, -1, typemin(Int), -1 // 2, -big(10)^400)
            @test chibar_pvalue(s, 1) === 0.5
            @test chibar_pvalue(s, 2) === 0.75
        end
        for q in (1, 2)
            @test chibar_pvalue(Inf, q) === 0.0
            @test chibar_pvalue(floatmax(Float64), q) === 0.0
            @test chibar_pvalue(big(10)^400, q) === 0.0
            @test isnan(chibar_pvalue(NaN, q))
            @test isnan(chibar_pvalue(Float32(NaN), q))
            @test isnan(chibar_pvalue(BigFloat(NaN), q))
            @test chibar_pvalue(nextfloat(0.0), q) == chibar_pvalue(0.0, q)
            @test_throws ArgumentError chibar_pvalue(true, q)
            @test_throws ArgumentError chibar_pvalue(false, q)
        end
        for q in (true, false, 0, -1, 3, typemin(Int), typemax(UInt), big(10)^50)
            @test_throws ArgumentError chibar_pvalue(1.0, q)
            @test_throws ArgumentError _chibar_shifted_pvalue(Inf, q, 2)
            @test_throws ArgumentError _chibar_shifted_pvalue(NaN, q, 0)
        end
        @test_throws MethodError chibar_pvalue(1.0, 1.0)
        @test_throws MethodError chibar_pvalue(missing)
        @test_throws MethodError chibar_pvalue([1.0])
        @test_throws MethodError chibar_pvalue(1 + 2im)
        @test chibar_pvalue(2, UInt8(1)) == chibar_pvalue(2)
        @test chibar_pvalue(2, big(2)) == chibar_pvalue(2, 2)
    end

    @testset "Float64 contract and reference tails" begin
        p1 = 0.5 * ccdf(Chisq(1), 1.5)
        p2 = p1 + 0.25 * ccdf(Chisq(2), 1.5)
        for s in (Float16(1.5), 1.5f0, 1.5, big"1.5", 3 // 2, big(3) // big(2))
            @test chibar_pvalue(s) isa Float64
            @test chibar_pvalue(s, 2) isa Float64
            @test chibar_pvalue(s) ≈ p1 rtol = 1e-14
            @test chibar_pvalue(s, 2) ≈ p2 rtol = 1e-14
        end
        for s in (0.0, 1e-12, 0.2, 3.84, 20.0, 100.0, 1000.0)
            a = ccdf(Chisq(1), s)
            b = ccdf(Chisq(2), s)
            @test chibar_pvalue(s) ≈ 0.5a rtol = 1e-14
            @test chibar_pvalue(s, 2) ≈ 0.5a + 0.25b rtol = 1e-14
            @test 0.0 <= chibar_pvalue(s) <= chibar_pvalue(s, 2) <= b
        end
        @test chibar_pvalue(1000.0) > 0.0
        @test chibar_pvalue(1000.0, 2) > 0.0
        for q in (1, 2)
            ps = [chibar_pvalue(s, q) for s in (0.0, 0.1, 1.0, 5.0, 50.0, 500.0, Inf)]
            @test issorted(ps; rev = true)
            @test all(isfinite, ps)
        end
        # Exercise the generic Real tail path separately from Float64 dispatch.
        @test _chibar_ccdf(1.0, 1.5f0) ≈ 2 * p1 rtol = 1e-6
        @test _chibar_ccdf(2.0, 1.5f0) ≈ exp(-0.75) rtol = 1e-6
        @test _chibar_ccdf(3.0, 1.5f0) ≈ ccdf(Chisq(3), 1.5) rtol = 1e-6
        @test _chibar_ccdf(1.0, 0.0f0) == 1
        @test _chibar_ccdf(2.0, Float32(Inf)) == 0
        @test isnan(_chibar_ccdf(1.0, Float32(NaN)))
    end

    @testset "shifted mixtures and extreme regular df" begin
        for r in (true, false, -1, typemin(Int), -big(10)^100)
            @test_throws ArgumentError _chibar_shifted_pvalue(1.0, 1, r)
        end
        @test_throws ArgumentError _chibar_shifted_pvalue(0.0, 2, big(10)^400)
        @test_throws ArgumentError _chibar_shifted_pvalue(true, 1, 1)
        @test_throws ArgumentError _chibar_shifted_pvalue(false, 2, 0)
        for q in (1, 2)
            for s in (-1.0, 0.0, 1.0, 10.0, Inf)
                @test _chibar_shifted_pvalue(s, q, UInt8(0)) == chibar_pvalue(s, q)
            end
            @test isnan(_chibar_shifted_pvalue(NaN, q, 3))
            @test _chibar_shifted_pvalue(-Inf, q, 3) === 1.0
            @test _chibar_shifted_pvalue(Inf, q, 3) === 0.0
            @test _chibar_shifted_pvalue(-2.0, q, 3) === 1.0
            @test _chibar_shifted_pvalue(0.0, q, 3) === 1.0
            @test _chibar_shifted_pvalue(big"1.25", q, big(3)) isa Float64
            for r in (typemax(Int), typemax(UInt), big(10)^100)
                @test _chibar_shifted_pvalue(1.0, q, r) === 1.0
                @test _chibar_shifted_pvalue(Inf, q, r) === 0.0
            end
            @test _chibar_shifted_pvalue(big(10)^100, q, big(10)^100) ≈ 0.5
        end
        for r in (Int8(1), UInt8(2), Int16(10), typemax(Int8), typemax(UInt8), big(4))
            d = Int(r)
            s = d + 0.5
            tails = [ccdf(Chisq(d + k), s) for k in 0:2]
            p1 = _chibar_shifted_pvalue(s, Int8(1), r)
            p2 = _chibar_shifted_pvalue(s, UInt8(2), r)
            @test p1 ≈ (tails[1] + tails[2]) / 2 rtol = 1e-14
            @test p2 ≈ (tails[1] + 2tails[2] + tails[3]) / 4 rtol = 1e-14
            @test tails[1] <= p1 <= p2 <= tails[3]
        end
        @test _chibar_ccdf(1.0, floatmax(Float64)) === 0.0
        @test _chibar_ccdf(floatmax(Float64), 1.0) === 1.0
        @test _chibar_ccdf(floatmax(Float64), floatmax(Float64)) ≈ 0.5
        @test _chibar_ccdf(2.0, 1000.0) ≈ exp(-500.0) rtol = 1e-12
        df = 1e16
        @test _chibar_ccdf(df, df) ≈ 0.5 - 1 / (3 * sqrt(π * df)) atol = 1e-15
        for z in (-2.0, 2.0)
            s = df + z * sqrt(2 * df)
            @test _chibar_ccdf(df, s) ≈ ccdf(Normal(), z) atol = 1e-8
        end
    end

    @testset "finite numeric BLUP vectors only" begin
        for b in (nothing, missing, 1.0, (1.0, 2.0), Dict(:g => 1), zeros(2, 2),
                  Float64[], Int[], Bool[], [true, false], BitVector([true]),
                  Real[1, true], Any[1.0, 2.0], [1.0, missing], [1 + 2im],
                  [NaN], [0.0, Inf], [-Inf, 0.0], BigFloat[1, NaN])
            @test _blup_rms(b) === nothing
        end
        @test _blup_rms(view([1.0], 1:0)) === nothing
        @test _blup_rms(ZeroBasedW10A(Float64[])) === nothing
        @test _blup_rms(ZeroBasedW10A([3.0, 4.0])) ≈ sqrt(12.5)
        @test _blup_rms(ZeroBasedW10A([Inf, 1.0])) === nothing
        @test _blup_rms(view([NaN, 3.0, NaN, 4.0], 2:2:4)) ≈ sqrt(12.5)
        @test _blup_rms(view([1.0, NaN], 1:2)) === nothing
        @test _blup_rms(1:3) ≈ sqrt(14 / 3)
        @test _blup_rms([3 // 2, -3 // 2]) ≈ 1.5
        @test _blup_rms(Real[3, -4.0]) ≈ sqrt(12.5)
        @test _blup_rms([0.0, -0.0]) === 0.0
        @test _blup_rms([0, 0, 0]) === 0.0
        @test _blup_rms([-4]) == 4.0
        @test _blup_rms([typemin(Int)]) == abs(Float64(typemin(Int)))
        @test _blup_rms([typemax(Int), typemax(Int)]) ≈ Float64(typemax(Int))
        @test _blup_rms([typemax(UInt)]) ≈ Float64(typemax(UInt))
        @test _blup_rms([big(10)^400, -big(10)^400]) ≈ BigFloat(10)^400
        for T in (Float16, Float32, Float64, BigFloat)
            r = _blup_rms(T[3, -4])
            @test r isa T
            # Take the square root at the tested precision. Converting an
            # already-rounded Float64 root cannot provide a BigFloat reference.
            @test r ≈ sqrt(T(12.5))
            @test _blup_rms(T[0, 0]) == zero(T)
        end
        @test Float64(_blup_rms(BigFloat[3, -4])) == sqrt(12.5)
        for x in (1e-300, 1e300, floatmin(Float64), floatmax(Float64), nextfloat(0.0))
            @test _blup_rms([x, -x]) == x
            @test _blup_rms([x]) == x
        end
        @test _blup_rms([1e300, 0.0]) ≈ 1e300 / sqrt(2.0)
        @test _blup_rms([1e-300, 0.0]) ≈ 1e-300 / sqrt(2.0)
        @test _blup_rms([1e300, 1e-300]) ≈ 1e300 / sqrt(2.0)
        @test _blup_rms(Float32[1e30, -1e30]) ≈ 1f30
        @test _blup_rms(Float32[1e-30, -1e-30]) ≈ 1f-30
        @test _blup_rms(Float16[60000, -60000]) == Float16(60000)
        for T in (Float16, Float32)
            b = T[1, 3, -7, 11, 17, -23]
            reference = T(sqrt(sum(abs2, Float64.(b)) / length(b)))
            @test _blup_rms(b) === reference
            @test _blup_rms(reverse(b)) === reference
        end
    end

    @testset "threshold validation and unavailable scales" begin
        @test _VARIANCE_BOUNDARY_RATIO == 1e-3
        for cut in (true, false, 0, -1, -0.0, NaN, Inf, -Inf, BigFloat(NaN))
            @test_throws ArgumentError _variance_boundary_ratio(cut)
            @test_throws ArgumentError _variance_boundary_summary(1.0, [:a], [1.0], [1], 1; ratio = cut)
        end
        for cut in (1 // 10, 0.5f0, big"0.01", 1, nextfloat(0.0))
            @test _variance_boundary_ratio(cut) == cut
        end
        @test _variance_boundary_summary(1.0, Symbol[], Float64[], Int[], 0) === nothing
        @test _variance_boundary_summary(1.0, [:a], Float64[], [1], 1) === nothing
        @test _variance_boundary_summary(1.0, [:a], [1.0], Int[], 1) === nothing
        for bad in (NaN, Inf, -Inf, -1.0)
            @test _variance_boundary_summary(bad, [:a], [1.0], [1], 1) === nothing
            @test _variance_boundary_summary(1.0, [:a], [bad], [1], 1) === nothing
        end
        @test _variance_boundary_summary(true, [:a], [1.0], [1], 1) === nothing
        @test _variance_boundary_summary(big(10)^400, [:a], [1.0], [1], 1) === nothing
        @test _variance_boundary_summary(big"1e-400", [:a], [1.0], [1], 1) === nothing
        @test _variance_boundary_summary(1.0, [:a], [1.0], [0], 1) === nothing
        @test _variance_boundary_summary(1.0, [:a], [1.0], [-1], 1) === nothing
        @test _variance_boundary_summary(1.0, [:a], [1.0], [true], 1) === nothing
    end

    @testset "strict cuts, zero denominators and stable relative scales" begin
        cut = _VARIANCE_BOUNDARY_RATIO
        for (x, flag) in ((prevfloat(cut), true), (cut, false), (nextfloat(cut), false))
            a = _variance_boundary_summary(x, [:g], [1.0], [3], 3)
            @test a.residual_at_boundary == flag
            @test a.residual_ratio == x
            @test isempty(a.structured_at_boundary)
            @test a.one_obs_per_group
            b = _variance_boundary_summary(1.0, [:g], [x], [2], 3)
            @test !b.residual_at_boundary
            @test b.structured_ratios[:g] == x
            @test b.structured_at_boundary == (flag ? [:g] : Symbol[])
            @test !b.one_obs_per_group
        end
        custom = _variance_boundary_summary(0.1, [:g], [1.0], [2], 3; ratio = 1 // 5)
        @test custom.residual_at_boundary
        @test _variance_boundary_summary(0.125, [:g], [1.0], [2], 3; ratio = 0.125f0).residual_at_boundary == false
        z = _variance_boundary_summary(0.0, [:g], [0.0], [2], 3)
        @test z.residual_ratio == Inf
        @test z.structured_ratios[:g] == Inf
        @test !z.residual_at_boundary
        @test isempty(z.structured_at_boundary)
        @test _variance_boundary_message(z) === nothing
        a = _variance_boundary_summary(0.0, [:g], [1.0], [3], 3)
        @test a.residual_at_boundary
        @test a.residual_ratio == 0.0
        @test a.structured_ratios[:g] == Inf
        @test occursin("Residual σ", _variance_boundary_message(a))
        @test occursin("ONE observation", _variance_boundary_message(a))
        b = _variance_boundary_summary(1.0, [:g], [0.0], [2], 3)
        @test b.residual_ratio == Inf
        @test b.structured_at_boundary == [:g]
        @test b.structured_ratios[:g] == 0.0
        @test occursin("Structured SD", _variance_boundary_message(b))
        @test !occursin("ONE observation", _variance_boundary_message(b))
        ordinary = _variance_boundary_summary(12.0, [:a, :b], [3.0, 4.0], [2, 5], 5)
        @test ordinary.residual_ratio ≈ 12 / 5
        @test ordinary.structured_ratios[:a] ≈ 3 / hypot(12, 4)
        @test ordinary.structured_ratios[:b] ≈ 4 / hypot(12, 3)
        @test ordinary.one_obs_per_group
        @test _variance_boundary_message(ordinary) === nothing
        for x in (1e-300, 1e300, floatmax(Float64), nextfloat(0.0))
            v = _variance_boundary_summary(x, [:a, :b], [x, x], [1, 1], 2)
            @test v.residual_ratio ≈ inv(sqrt(2.0))
            @test v.structured_ratios[:a] ≈ inv(sqrt(2.0))
            @test v.structured_ratios[:b] ≈ inv(sqrt(2.0))
            @test !v.residual_at_boundary && isempty(v.structured_at_boundary)
        end
        # The first quotient overflows, but normalization by sqrt(2) brings
        # the answer back inside the finite Float64 range.
        huge = floatmax(Float64)
        rescued = _variance_boundary_summary(huge, [:a, :b], [0.75, 0.75], [1, 1], 2)
        @test isfinite(rescued.residual_ratio)
        @test rescued.residual_ratio ≈ huge / hypot(0.75, 0.75)
        # A normal numerator divided by sqrt(2) can become subnormal. Divide
        # the matching scales first rather than losing precision there.
        tiny = floatmin(Float64)
        near = _variance_boundary_summary(tiny, [:a, :b], [tiny / 2, tiny / 2], [1, 1], 2)
        @test near.residual_ratio ≈ sqrt(2.0) rtol = 1e-14
        dominant = _variance_boundary_summary(1.0, [:a, :b], [1e200, 1.0], [2, 3], 3)
        @test dominant.residual_ratio ≈ 1e-200
        @test dominant.structured_ratios[:a] ≈ 1e200 / sqrt(2.0)
        @test dominant.structured_ratios[:b] ≈ 1e-200
        @test dominant.structured_at_boundary == [:b]
        @test dominant.residual_at_boundary
        @test occursin("Structured SD", _variance_boundary_message(dominant))
        offset = _variance_boundary_summary(12.0, ZeroBasedW10A([:a, :b]),
            ZeroBasedW10A([3.0, 4.0]), ZeroBasedW10A([2, 5]), 5)
        @test offset == ordinary
        viewed = _variance_boundary_summary(12.0, view([:x, :a, :b], 2:3),
            view([NaN, 3.0, 4.0], 2:3), view([0, 2, 5], 2:3), 5)
        @test viewed == ordinary
    end

    @testset "dispersion scale guards" begin
        for x in (nothing, Float64[], [NaN], [Inf], [-Inf], [-1.0], [true], [missing], [0.0, -1.0])
            @test _boundary_logsigma(x) === nothing
        end
        @test _boundary_logsigma([0.0, 1.0]) == [-Inf, 0.0]
        @test _boundary_logsigma([-0.0, 0.0]) == [-Inf, -Inf]
        @test _boundary_logsigma([1, 2]) ≈ [0.0, log(2.0)]
        @test _boundary_logsigma(Float32[1, 2]) ≈ Float32[0, log(2.0)]
        @test _boundary_logsigma([1 // 2, 1 // 1]) ≈ [log(0.5), 0.0]
        @test _boundary_logsigma(view([-1.0, 1.0, 2.0], 2:3)) ≈ [0.0, log(2.0)]
        @test _boundary_logsigma(ZeroBasedW10A([1.0, 2.0])) ≈ [0.0, log(2.0)]
        offset_logs = _boundary_logsigma(ZeroBasedW10A([0.0, 2.0, 1.0]))
        @test offset_logs isa Vector{Float64}
        @test offset_logs == [-Inf, log(2.0), 0.0]
        @test _boundary_logsigma(ZeroBasedW10A([-1.0, 2.0])) === nothing
        @test _boundary_logsigma(ZeroBasedW10A(Float64[])) === nothing
        @test _warn_nb2_poisson_limit(nothing) === nothing
        @test _warn_variance_boundary(:not_a_fit) === :not_a_fit
    end

    @testset "scoped warning suppression and exception restoration" begin
        key = :drm_quiet_boundary
        tls = task_local_storage()
        existed = haskey(tls, key)
        saved = get(tls, key, nothing)
        try
            delete!(tls, key)
            @test _without_boundary_warnings(() -> tls[key]) === true
            @test !haskey(tls, key)
            @test_throws ErrorException _without_boundary_warnings(() -> error("intentional"))
            @test !haskey(tls, key)
            for old in (false, true, nothing, :sentinel)
                tls[key] = old
                result = _without_boundary_warnings() do
                    @test tls[key] === true
                    @test _without_boundary_warnings(() -> 42) == 42
                    @test tls[key] === true
                    @test_throws ArgumentError _without_boundary_warnings(() -> throw(ArgumentError("inner")))
                    @test tls[key] === true
                    :returned
                end
                @test result === :returned
                @test haskey(tls, key) && tls[key] === old
                @test_throws ErrorException _without_boundary_warnings(() -> error("outer"))
                @test haskey(tls, key) && tls[key] === old
            end
            tls[key] = false
            tol = _CLAMP_ACTIVE_TOL
            checks = ["lower" => ([-4.0 + tol], -4.0, 4.0),
                      "upper" => ([4.0 - tol], -4.0, 4.0),
                      "middle" => ([0.0], -4.0, 4.0),
                      "empty" => (Float64[], -4.0, 4.0),
                      "invalid" => ([NaN, Inf, -Inf], -4.0, 4.0)]
            hits = @test_logs (:warn, r"lower at its lower.*upper at its upper") _warn_at_clamp("unit", checks)
            @test length(hits) == 2
            quiet_hits = @test_logs _without_boundary_warnings(() -> _warn_at_clamp("unit", checks))
            @test quiet_hits == hits
            @test tls[key] === false
            @test_logs _warn_at_clamp("unit", checks[3:end])
            @test isempty(_warn_at_clamp("unit", Pair[]))
            inside = ["inside" => ([nextfloat(-4.0 + tol), prevfloat(4.0 - tol)], -4.0, 4.0)]
            @test_logs _warn_at_clamp("unit", inside)
            mixed = ["mixed" => ([NaN, -4.0, Inf, 0.0], -4.0, 4.0)]
            mixed_hits = @test_logs (:warn, r"mixed at its lower") _warn_at_clamp("unit", mixed)
            @test length(mixed_hits) == 1
            @test_throws ErrorException _without_boundary_warnings(() -> error("restore logging"))
            @test_logs (:warn, r"scale parameter ended at a clamp") _warn_at_clamp("unit", checks)
            @test_logs (:warn, r"diagnostic failed and was skipped") _boundary_diagnostic_failed("unit", ErrorException("bad scale"))
            @test_throws InterruptException try
                throw(InterruptException())
            catch err
                _boundary_diagnostic_failed("unit", err)
            end
        finally
            if existed
                tls[key] = saved
            else
                delete!(tls, key)
            end
        end
        @test haskey(tls, key) == existed
        @test get(tls, key, nothing) === saved
    end
end

end # module TestChibarBoundaryGuardsW10A
