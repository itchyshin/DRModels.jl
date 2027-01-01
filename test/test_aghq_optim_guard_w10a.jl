module TestAghqOptimGuardW10A

using Test
using DRModels
using DRModels: ForwardDiff, Optim

const D = DRModels
const FD = ForwardDiff
const quad = D._aghq_1d_logint
const mode_at = D._poisson_group_mode
const groupint = D._poisson_group_aghq_logint
const penalty = D._AGHQ_PENALTY_LOGINT
const fresh = D._objective_at_minimizer
const fresh_fg = D._objective_at_minimizer_fg
const stationary = D._unitfree_converged

quadratic(x) = -x^2 / 2
zero_log(x) = 0.0
must_not_run(args...) = error("unexpected callback evaluation")
dual(x, dx) = FD.Dual{Nothing}(x, dx)

# A local result type makes stale caches and all combinations of stopping
# flags deterministic, without running an optimizer or changing Optim types.
struct GuardResult{T}
    point::T
    cached::Float64
    converged::Bool
    gradient::Bool
    capped::Bool
end
GuardResult(x; cached = 1e18, converged = false, gradient = false, capped = false) =
    GuardResult(x, Float64(cached), converged, gradient, capped)
Optim.minimizer(r::GuardResult) = r.point
Optim.minimum(r::GuardResult) = r.cached
Optim.converged(r::GuardResult) = r.converged
Optim.g_converged(r::GuardResult) = r.gradient
Optim.iteration_limit_reached(r::GuardResult) = r.capped

# Exercise iteration over non-one-based axes without an OffsetArrays dependency.
struct Shifted{T,N} <: AbstractArray{T,N}
    data::Array{T,N}
end
Base.size(a::Shifted) = size(a.data)
Base.axes(a::Shifted) = map(n -> 0:(n - 1), size(a))
Base.IndexStyle(::Type{<:Shifted}) = IndexCartesian()
Base.getindex(a::Shifted{T,N}, I::Vararg{Int,N}) where {T,N} =
    getindex(a.data, map(i -> i + 1, I)...)
Base.copy(a::Shifted) = Shifted(copy(a.data))

@testset "W10A: adaptive quadrature and optimizer guards" begin
    @testset "Scalar dimension and representable rule orders" begin
        for dim in (1, Int8(1), UInt(1), big(1))
            @test D._aghq_require_1d(dim) === nothing
        end
        for dim in (true, false, 0, -1, 2, 1.0, 1 // 1, missing, nothing, :one)
            @test_throws ArgumentError D._aghq_require_1d(dim)
        end
        for k in (1, Int8(3), UInt16(5), big(7))
            @test D._aghq_order(k) === Int(k)
        end
        limit = isqrt(typemax(Int) ÷ sizeof(Float64))
        # Only validate this boundary; never allocate its dense rule.
        @test D._aghq_order(limit) === limit
        for k in (false, true, 0, -1, 2.0, 3 // 1, nothing, missing, :five,
                  limit + 1, typemax(Int), big(typemax(Int)) + 1, typemax(UInt))
            @test_throws ArgumentError D._aghq_order(k)
        end
        for k in (true, 0, -2, 1.0, limit + 1, big(typemax(Int)) + 1)
            @test_throws ArgumentError quad(must_not_run, 0.0, -1.0; k = k)
        end
    end

    @testset "Locations, primal decisions and vector dispatch" begin
        @test D._aghq_check_location(0, -1) === nothing
        @test D._aghq_check_location(1 // 2, -big(2)) === nothing
        @test D._aghq_check_location(0f0, -nextfloat(0.0)) === nothing
        for x in (true, false, NaN, Inf, -Inf, 1im, missing, nothing, [0.0])
            @test_throws ArgumentError D._aghq_check_location(x, -1.0)
        end
        for h in (true, false, 0, -0.0, 1, NaN, Inf, -Inf, -1 + 0im, missing, nothing)
            @test_throws ArgumentError D._aghq_check_location(0.0, h)
        end
        @test D._aghq_value(3 // 4) === 3 // 4
        nested = dual(dual(2.0, -3.0), dual(4.0, 5.0))
        @test D._aghq_value(nested) === 2.0
        @test D._optim_primal(nested) === 2.0
        @test D._aghq_check_location(dual(0.0, Inf), dual(-1.0, NaN)) === nothing
        @test_throws ArgumentError D._aghq_check_location(dual(NaN, 0.0), -1.0)
        @test_throws ArgumentError D._aghq_check_location(0.0, dual(0.0, -1.0))
        @test_throws ArgumentError D._aghq_check_location(0.0, dual(-0.0, -1.0))
        @test_throws ArgumentError quad(must_not_run, true, -1.0)
        @test_throws ArgumentError quad(must_not_run, 0.0, false, [0.0], [1.0])
        for μ in (Float64[], [0.0, 1.0], [true], [Inf], Any[missing], Any[1im])
            @test_throws ArgumentError quad(must_not_run, μ, -1.0)
        end
        for h in (zeros(0, 0), zeros(1, 2), zeros(2, 1), zeros(2, 2),
                  reshape([NaN], 1, 1), [-1.0], nothing, true)
            @test_throws ArgumentError quad(must_not_run, [0.0], h)
        end
        base = quad(quadratic, 0.0, -1.0; k = 3)
        @test quad(quadratic, [0.0], -1.0; k = 3) ≈ base
        @test quad(quadratic, [0.0], reshape([-1.0], 1, 1); k = 3) ≈ base
        @test quad(quadratic, view([2.0, 0.0], 2:2), -1.0; k = UInt8(3)) ≈ base
        @test quad(quadratic, Shifted([0.0]), Shifted(reshape([-1.0], 1, 1)); k = 3) ≈ base
        @test_throws ArgumentError quad(must_not_run, [0.0], -1.0; k = true)
    end

    @testset "Explicit rules, validation before evaluation and promotion" begin
        for (z, w) in ((Float64[], Float64[]), ([0.0], Float64[]),
                       (Float64[], [1.0]), ([0.0, 1.0], [1.0]))
            @test_throws ArgumentError quad(must_not_run, 0.0, -1.0, z, w)
        end
        for a in (true, false, NaN, Inf, -Inf, missing, nothing, 1 + 0im, "0")
            @test_throws ArgumentError quad(must_not_run, 0.0, -1.0, Any[0.0, a], [1.0, 1.0])
            @test_throws ArgumentError quad(must_not_run, 0.0, -1.0, [0.0, 1.0], Any[1.0, a])
        end
        for w in (0.0, -0.0, -1, -1 // 2, dual(0.0, 1.0))
            @test_throws ArgumentError quad(must_not_run, 0.0, -1.0, [0.0], [w])
        end
        @test_throws ArgumentError quad(must_not_run, 0.0, -1.0, [dual(Inf, 1.0)], [1.0])
        for bad in (true, false, missing, nothing, 1 + 0im, [0.0], "logf")
            @test_throws ArgumentError quad(x -> bad, 0.0, -1.0, [0.0], [1.0])
        end
        @test D._aghq_rule_type(0, -2, Float32[0], Float32[1]) === Float64
        @test D._aghq_rule_type(0, -2, Real[0, big"1.0"], Any[1, 2]) === BigFloat
        @test D._aghq_rule_type(0, -2, Any[0], Real[big"1.0"]) === BigFloat
        @test D._aghq_rule_type(0, -2, [dual(0.0, 1.0)], [1.0]) <: FD.Dual
        @test quad(zero_log, 0f0, -2f0, Float32[0], Float32[1]) === 0.0
        @test quad(zero_log, 0, -2, Any[0], Real[big"1.0"]) isa BigFloat
        wide = quad(x -> big"2.5", 0.0, -2.0, [0], [1])
        @test wide == big"2.5"
        @test wide isa BigFloat
        @test quad(zero_log, big"0.0", -2, [0], [1]) isa BigFloat
        @test quad(zero_log, 0, -2, 0:1, view([1.0, 2.0], :)) ≈ log(1 + 2exp(1.0))
        @test quad(zero_log, 0, -2, Shifted([0.0, 1.0]), [1.0, 2.0]) ≈ log(1 + 2exp(1.0))
        @test quad(zero_log, 0, -2, [0.0, 1.0], Shifted([1.0, 2.0])) ≈ log(1 + 2exp(1.0))

        # Directly select a narrower working type to exercise post-conversion
        # guards independently of the public entry point's type promotion.
        huge = big"1e1000"
        tiny = big"1e-1000"
        for (μ, h) in ((huge, -1), (0, -huge), (0, -tiny), (0, 0), (0, 1))
            @test_throws ArgumentError D._aghq_integrate(must_not_run, μ, h, [0], [1], Float64)
        end
        for w in (huge, tiny, 0, -1)
            @test_throws ArgumentError D._aghq_integrate(must_not_run, 0, -1, [0], [w], Float64)
        end
    end

    @testset "Adaptive map, shifted summation and exceptional terms" begin
        for k in (1, 2, 3, 5, 9)
            for (μ, c) in ((0.0, 1.0), (1.25, 2.0), (-3.0, 0.125))
                f = x -> 0.3 - c * (x - μ)^2 / 2
                expected = 0.3 + log(2π / c) / 2
                @test quad(f, μ, -c; k = k) ≈ expected atol = 2e-12
            end
        end
        @test quad(quadratic, 0.0, -1.0) ≈ quad(quadratic, 0.0, -1.0; k = 5)
        # Some eigensolvers return exactly zero for the smallest tail weights.
        # The identity must hold whether or not this happens on this platform.
        @test quad(quadratic, 0.0, -1.0; k = 64) ≈ log(2π) / 2 atol = 2e-12
        z, w = D._gauss_hermite(5)
        @test quad(quadratic, 0.0, -1.0, z, w) ≈ log(2π) / 2
        visited = Float64[]
        r = quad(x -> (push!(visited, x); -x^2), 2.0, -8.0, [-2, 0, 2], [1, 2, 3])
        @test visited ≈ [1.0, 2.0, 3.0]
        @test r ≈ log((exp(3.0) + 2exp(-4.0) + 3exp(-5.0)) / 2)
        for c in (nextfloat(0.0), floatmin(Float64), floatmax(Float64))
            v = quad(zero_log, 0.0, -c, [0.0], [1.0])
            @test isfinite(v)
            @test v ≈ (log(2.0) - log(c)) / 2 atol = 1e-12
        end
        for shift in (-10000.0, 10000.0)
            @test quad(x -> shift - x^2, 0.0, -2.0, [-1, 0, 1], [1, 2, 1]) ≈ shift + log(4.0)
        end
        for nodes in ([-1.0, 0.0, 1.0], [1.0, 0.0, -1.0])
            @test quad(x -> 1000x - x^2, 0.0, -2.0, nodes, ones(3)) ≈ 1000.0
            @test quad(x -> x == 0 ? 2.0 : -Inf, 0.0, -2.0, nodes, ones(3)) ≈ 2.0
            @test quad(x -> x < 0 ? -Inf : Inf, 0.0, -2.0, nodes, ones(3)) === Inf
            @test isnan(quad(x -> x < 0 ? NaN : Inf, 0.0, -2.0, nodes, ones(3)))
        end
        @test quad(x -> -Inf, 0.0, -1.0; k = 3) === -Inf
        @test quad(x -> Inf, 0.0, -1.0; k = 3) === Inf
        @test isnan(quad(x -> NaN, 0.0, -1.0; k = 3))
        @test isnan(quad(must_not_run, 0.0, -2.0, [1e200], [1.0]))
        @test isnan(quad(must_not_run, floatmax(Float64), -nextfloat(0.0), [1e150], [1.0]))
        @test quad(zero_log, 0.0, -2.0, [0.0], [nextfloat(0.0)]) ≈ log(nextfloat(0.0))
        @test_throws ErrorException quad(must_not_run, 0.0, -2.0, [0.0], [1.0])
    end

    @testset "Derivative storage, tied maxima and primal-only shifts" begin
        # The closure alone introduces Dual values. At t=0 the two terms tie;
        # log(exp(t)+exp(-t)) has zero slope and unit curvature there.
        tied = t -> quad(x -> t * x - x^2, 0.0, -2.0, [-1.0, 1.0], [1.0, 1.0])
        @test tied(0.0) ≈ log(2.0)
        @test FD.derivative(tied, 0.0) ≈ 0.0 atol = 1e-14
        @test FD.derivative(t -> FD.derivative(tied, t), 0.0) ≈ 1.0 atol = 1e-12
        @test FD.derivative(tied, 0.7) ≈ tanh(0.7) atol = 1e-12
        @test FD.derivative(tied, -0.7) ≈ tanh(-0.7) atol = 1e-12
        @test FD.derivative(t -> quad(x -> t, 0.0, -1.0; k = 1), 2.0) ≈ 1.0
        @test FD.derivative(t -> quad(quadratic, t, -1.0; k = 1), 2.0) ≈ -2.0
        @test FD.derivative(t -> quad(zero_log, 0.0, -t; k = 1), 2.0) ≈ -0.25
        @test FD.derivative(t -> quad(zero_log, 0.0, -2.0, [t], [1.0]), 0.5) ≈ 1.0
        @test FD.derivative(t -> quad(zero_log, 0.0, -2.0, [0.0], [t]), 2.0) ≈ 0.5
        for bad in (-Inf, Inf, NaN)
            value = quad(x -> dual(bad, 0.0), 0.0, -2.0, [0.0], [1.0])
            @test value isa FD.Dual
            @test isequal(FD.value(value), bad)
        end
        mixed = quad(x -> x < 0 ? dual(-Inf, 0.0) : 0.0, 0.0, -2.0, [-1.0, 0.0], [1.0, 1.0])
        @test mixed isa FD.Dual
        @test FD.value(mixed) == 0.0
        @test FD.partials(mixed)[1] == 0.0
        for bad in (Inf, NaN)
            mixed_bad = quad(x -> x < 0 ? dual(Inf, 0.0) : bad,
                             0.0, -2.0, [-1.0, 0.0], [1.0, 1.0])
            @test mixed_bad isa FD.Dual
            @test isequal(FD.value(mixed_bad), bad)
        end
    end

    @testset "Poisson primal mode: invalid probes, indexing and safeguarded roots" begin
        for precision in (0.0, -0.0, -1.0, Inf, -Inf, NaN)
            @test isnan(mode_at([1], [0.0], 1:1, precision))
        end
        for y in (-1.0, NaN, Inf, -Inf)
            @test isnan(mode_at([y], [0.0], 1:1, 1.0))
        end
        for η in (Inf, -Inf, NaN)
            @test isnan(mode_at([1], [η], 1:1, 1.0))
        end
        @test isnan(mode_at([1], [0.0], Int[], 1.0))
        @test isnan(mode_at(fill(floatmax(Float64), 2), zeros(2), 1:2, 1.0))
        @test_throws BoundsError mode_at([1], [0.0], [0], 1.0)
        @test_throws BoundsError mode_at([1], [0.0, 0.0], [2], 1.0)
        @test_throws BoundsError mode_at([1, 1], [0.0], [2], 1.0)
        @test mode_at([1], [0.0], 1:1, 1.0) === 0.0
        @test mode_at([1, -1], [0.0, NaN], [1], 1.0) === 0.0
        @test mode_at([dual(1.0, 7.0)], [dual(0.0, -4.0)], [1], 1.0) === 0.0
        @test mode_at([0], [1.0], 1:1, 1.0) ≈ -1.0 atol = 1e-13
        @test mode_at([3], [log(2.0) - 1], 1:1, 1.0) ≈ 1.0 atol = 1e-12
        @test mode_at([1], [log(2.0) + 1], 1:1, 1.0) ≈ -1.0 atol = 1e-12
        # The prior gives a tight upper bound even when the likelihood-only
        # mode is far beyond the reach of a fixed number of bisections.
        @test mode_at([3], [-1e200], 1:1, 2.0) === 1.5
        @test mode_at([2], [-floatmax(Float64)], 1:1, 1.0) === 2.0
        for (y, η, p) in (([0], [0.0], 1.0), ([0], [1000.0], 1.0),
                          ([1], [1000.0], 1.0), ([3], [-1000.0], 1.0),
                          ([0, 0], [2.0, -4.0], 0.01), ([2, 5], [1.0, -2.0], 4.0),
                          ([1, 2], [800.0, 799.0], 0.5), ([0], [-1000.0], 1.0))
            b = mode_at(y, η, eachindex(y), p)
            @test b isa Float64
            @test isfinite(b)
            fitted = sum(exp(e + b) for e in η)
            @test isapprox(sum(y) - b * p, fitted; atol = 1e-10, rtol = 1e-10)
            if sum(y) == 0
                @test b <= 0.0
            else
                m = maximum(η)
                blik = log(sum(y)) - (m + log(sum(exp(e - m) for e in η)))
                @test min(0.0, blik) - 1e-10 <= b <= max(0.0, blik) + 1e-10
            end
        end
        # The zero-count bracket cannot double this lower endpoint finitely.
        @test isnan(mode_at([0], [floatmax(Float64)], [1], nextfloat(0.0)))
    end

    @testset "Poisson group penalties, Laplace identity and AD" begin
        @test penalty === -1e8
        @test isfinite(penalty)
        y, η, lf, idx = [1], [0.0], [0.0], 1:1
        for σ in (true, false, 0.0, -0.0, -1.0, NaN, Inf, -Inf,
                  nextfloat(0.0), floatmax(Float64))
            @test groupint(y, η, lf, idx, σ, 1) === penalty
        end
        for k in (false, true, 0, -1, typemax(Int))
            @test_throws ArgumentError groupint(y, η, lf, idx, 0.0, k)
        end
        for bad in (Inf, -Inf, NaN)
            @test groupint(y, [bad], lf, idx, 1.0, 1) === penalty
            @test groupint([bad], η, lf, idx, 1.0, 1) === penalty
            @test groupint(y, η, [bad], idx, 1.0, 1) === penalty
        end
        @test groupint([-1], η, lf, idx, 1.0, 1) === penalty
        @test groupint(y, η, lf, Int[], 1.0, 1) === penalty
        @test_throws BoundsError groupint(y, η, lf, [2], 1.0, 1)
        @test_throws BoundsError groupint(y, η, Float64[], idx, 1.0, 1)
        wide_penalty = groupint(y, η, lf, idx, big"0.0", 1)
        @test wide_penalty isa BigFloat
        @test wide_penalty == penalty
        invalid_dual = groupint(y, η, lf, idx, dual(-1.0, 1.0), 1)
        @test invalid_dual isa FD.Dual
        @test FD.value(invalid_dual) == penalty
        @test FD.partials(invalid_dual)[1] == 0.0
        # Finite individual terms but non-finite curvature at the exact root.
        e = 709.5
        @test isfinite(exp(e))
        @test groupint([exp(e)], [e], lf, idx, 1e-154, 1) === penalty
        for σ in (0.25, 1.0, 3.0)
            # At y=1 and η=0 the mode is exactly zero for every σ.
            expected = -1.0 - log1p(σ^2) / 2
            @test groupint(y, η, lf, idx, σ, 1) ≈ expected atol = 2e-12
        end
        reference = groupint(y, η, lf, idx, 1.0, 1)
        @test groupint(y, Real[0], lf, idx, 1 // 1, 1) ≈ reference
        @test groupint(y, Any[0f0, missing], lf, idx, 1f0, UInt8(1)) ≈ reference
        @test groupint(y, view([0.0, 1.0], 1:1), lf, idx, 1, 1) ≈ reference
        @test groupint(y, Real[big"0.0"], lf, idx, 1.0, 1) isa BigFloat
        for k in (1, 3, 5)
            a = groupint(y, η, lf, idx, 1.0, k)
            @test isfinite(a) && a != penalty
            @test groupint(y, η, [2.0], idx, 1.0, k) ≈ a - 2.0 atol = 1e-12
            @test groupint([1, -1], [0.0, NaN], [0.0, Inf], [1], 1.0, k) ≈ a
        end
        for (count, predictor) in ((0, 1000.0), (1, 1000.0), (3, -1000.0), (0, -1000.0))
            a = groupint([count], [predictor], lf, idx, 1.0, 3)
            @test isfinite(a) && a != penalty
        end
        # Independent derivatives of the one-point formula at η=0, σ=1.
        # b'=-1/2 and b''=-1/8 from the implicit Poisson score.
        by_eta = t -> groupint(y, [t], lf, idx, 1.0, 1)
        by_sigma = t -> groupint(y, η, lf, idx, t, 1)
        @test FD.derivative(by_eta, 0.0) ≈ -0.125 atol = 1e-11
        @test FD.derivative(t -> FD.derivative(by_eta, t), 0.0) ≈ -0.5 atol = 1e-10
        @test FD.derivative(by_sigma, 1.0) ≈ -0.5 atol = 1e-11
        @test FD.derivative(t -> FD.derivative(by_sigma, t), 1.0) ≈ 0.0 atol = 1e-10
        @test FD.derivative(t -> groupint(y, [t], lf, idx, 0.0, 1), 0.0) == 0.0
    end

    @testset "Fresh objectives: scalar, array, private views and callback protocol" begin
        scalar = GuardResult(3f0; cached = -100)
        @test fresh(identity, scalar) === 3f0
        @test fresh(abs2, scalar) === 9f0
        @test fresh(abs2, scalar) != Optim.minimum(scalar)
        @test fresh(identity, GuardResult(3 // 4)) === 3 // 4
        @test fresh(identity, GuardResult(2 + 3im)) === 2 + 3im
        @test fresh(sum, GuardResult(Float64[])) === 0.0
        @test fresh(identity, GuardResult([1.0, 2.0])) == [1.0, 2.0]
        @test fresh(x -> :unchanged, scalar) === :unchanged
        @test fresh(x -> nothing, scalar) === nothing
        @test_throws ErrorException fresh(must_not_run, scalar)
        @test_throws ErrorException fresh_fg(must_not_run, scalar)
        for v in (NaN, Inf, -Inf, NaN32, 2f0, big"3.0", dual(2.0, 1.0))
            @test isequal(fresh(x -> v, scalar), v)
            @test isequal(fresh_fg((F, G, x) -> v, scalar), v)
        end
        d = dual(2.0, Inf)
        @test fresh(identity, GuardResult(d)) === d
        @test fresh_fg((F, G, x) -> only(x), GuardResult([d])) === d
        calls = Ref(0)
        fg! = function (F, G, x)
            calls[] += 1
            @test F === true
            @test G === nothing
            @test x === 3f0
            return x^2
        end
        @test fresh_fg(fg!, scalar) === 9f0
        @test calls[] == 1

        for point in ([1.0, 2.0], [1.0 2.0; 3.0 4.0], view([0.0, 1.0, 2.0, 3.0], 2:3))
            res = GuardResult(point; cached = -1e18, converged = true)
            original = copy(point)
            held = Any[]
            scratch = function (x)
                push!(held, x)
                value = sum(x)
                fill!(x, -99.0)
                return value
            end
            @test fresh(scratch, res) == sum(original)
            @test point == original
            @test fresh_fg((F, G, x) -> scratch(x), res) == sum(original)
            @test point == original
            @test length(held) == 2
            @test held[1] !== point
            @test held[1] !== held[2]
            @test axes(held[1]) == axes(point)
            fill!(held[1], 42.0)
            @test point == original
            @test all(==(-99.0), held[2])
        end
        backing = [10.0, 20.0, 30.0, 40.0]
        slice = view(backing, 2:3)
        private = fresh(identity, GuardResult(slice))
        @test private isa SubArray
        @test parent(private) !== backing
        @test parentindices(private) == parentindices(slice)
        parent(private)[1] = -1.0
        @test backing == [10.0, 20.0, 30.0, 40.0]
        shifted = Shifted([1.0, 2.0])
        copied = fresh(identity, GuardResult(shifted))
        @test axes(copied) == axes(shifted)
        @test copied.data !== shifted.data
        @test copied[0] == 1.0
    end

    @testset "Invalid minimizers never reach the objective" begin
        for T in (Float16, Float32, Float64, BigFloat)
            for bad in (T(NaN), T(Inf), T(-Inf))
                for point in (bad, T[1, bad], reshape(T[bad, 1], 1, 2))
                    res = GuardResult(point)
                    a = fresh(must_not_run, res)
                    b = fresh_fg(must_not_run, res)
                    @test a isa T && a == Inf
                    @test b isa T && b == Inf
                end
            end
        end
        for point in (ComplexF64(Inf, 0), ComplexF64(1, NaN), Any[1, Inf], Real[NaN],
                      (1.0, Inf), view([1.0, NaN], 1:2), Any[1, missing], Any[1, nothing])
            @test fresh(must_not_run, GuardResult(point)) === Inf
            @test fresh_fg(must_not_run, GuardResult(point)) === Inf
        end
        @test D._optim_invalid_value(Int) === Inf
        @test D._optim_invalid_value(ComplexF32) === Inf
        @test D._optim_invalid_value(Any) === Inf
        @test D._optim_invalid_point(Int[1, 2]) === Inf
        for point in (dual(Inf, 0.0), [dual(NaN, 1.0)])
            for result in (fresh(must_not_run, GuardResult(point)),
                           fresh_fg(must_not_run, GuardResult(point)))
                @test result isa typeof(dual(0.0, 0.0))
                @test FD.value(result) === Inf
                @test FD.partials(result)[1] == 0.0
            end
        end
    end

    @testset "Restart ranking and stopping flags" begin
        incumbent = GuardResult([1.0]; cached = -1e18)
        candidate = GuardResult([2.0]; cached = 1e18)
        for (a, b, take_candidate) in ((2.0, 1.0, true), (1.0, 2.0, false),
                                       (1.0, 1.0, false), (0.0, -0.0, false),
                                       (-2.0, -3.0, true),
                                       (dual(1.0, 1.0), dual(1.0, -1.0), false),
                                       (dual(2.0, -1.0), dual(1.0, 1.0), true))
            f = x -> x[1] == 1 ? a : b
            @test D._better_restart(f, incumbent, candidate) === (take_candidate ? candidate : incumbent)
        end
        for bad in (Inf, -Inf, NaN)
            @test D._better_restart(x -> x[1] == 1 ? bad : 1.0, incumbent, candidate) === candidate
            @test D._better_restart(x -> x[1] == 1 ? 1.0 : bad, incumbent, candidate) === incumbent
            for other in (Inf, -Inf, NaN)
                @test D._better_restart(x -> x[1] == 1 ? bad : other, incumbent, candidate) === incumbent
            end
        end
        order = Float64[]
        stateful = function (x)
            push!(order, x[1])
            v = -x[1]
            x[1] = 999.0
            return v
        end
        @test D._better_restart(stateful, incumbent, candidate) === candidate
        @test order == [2.0, 1.0]
        @test incumbent.point == [1.0]
        @test candidate.point == [2.0]
        invalid = GuardResult([NaN]; cached = -Inf)
        @test D._better_restart(sum, incumbent, invalid) === incumbent
        @test D._better_restart(sum, invalid, candidate) === candidate
        @test D._better_restart(must_not_run, invalid, GuardResult([Inf])) === invalid
        for c in (false, true), g in (false, true), cap in (false, true)
            r = GuardResult(0.0; converged = c, gradient = g, capped = cap)
            @test D.drm_optim_converged(r) === (c && g)
            @test D._optim_capped(r) === (cap && !c)
        end
    end

    @testset "Scale runoff: invalid observations, precision and units" begin
        runoff = σ -> D._scale_runoff(Dict(:sigma => σ))
        @test D._SCALE_RUNOFF_LOG_SPREAD == log(1e4)
        @test !D._scale_runoff(Dict())
        @test !D._scale_runoff(Dict(:other => [NaN]))
        @test !runoff(nothing)
        @test runoff(missing)
        @test !runoff(Float64[])
        @test !runoff([nextfloat(0.0)])
        @test !runoff([floatmax(Float64)])
        @test !runoff([2, 2, 2])
        for bad in (true, false, 0, -0.0, -1.0, Inf, -Inf, NaN, missing, nothing, 1im, "1")
            @test runoff(Any[1.0, bad, 2.0])
        end
        for T in (Float16, Float32, Float64)
            boundary = T(10000)
            @test !runoff(T[1, prevfloat(boundary)])
            @test !runoff(T[1, boundary])
            above = nextfloat(boundary)
            @test runoff(T[1, above])
            @test runoff(T[above, 1])
        end
        @test runoff([1.0, 10000.01])
        @test runoff([10000.01, 1.0])
        @test !runoff(Real[1, 2f0, 9999.0])
        @test runoff(Real[1, 2f0, 10001.0])
        @test !runoff(BigFloat[1, 9999])
        @test runoff(BigFloat[1, 10001])
        @test !runoff([1 // 2, 5000 // 1])
        @test !runoff([dual(1.0, -1.0), dual(10000.0, 1.0)])
        @test runoff([dual(0.0, 1.0), dual(1.0, 0.0)])
        @test runoff([nextfloat(0.0), floatmax(Float64)])
        for unit in (1e-200, 1.0, 1e200)
            @test !runoff(unit .* [1.0, 10.0, 9999.0])
            @test runoff(unit .* [1.0, 10.0, 10001.0])
        end
        # Powers of two make the rescaling exact, including the boundary.
        for exponent in (-900, -100, 100, 900)
            unit = ldexp(1.0, exponent)
            @test !runoff([unit, unit * 10000.0])
            @test runoff([unit, unit * nextfloat(10000.0)])
        end
    end

    @testset "Unit-free stationarity: shape, conversion and finite guards" begin
        @test D._UNITFREE_SE_TOL == 1e-3
        @test D._UNITFREE_ABS_TOL == 1e-3
        @test !stationary(zeros(0, 0), Float64[])
        @test !stationary(zeros(1, 1), Float64[])
        @test !stationary(zeros(2, 2), [0.0])
        @test !stationary(zeros(1, 2), zeros(2))
        @test !stationary(zeros(2, 1), zeros(2))
        H = [2.0 0.0; 0.0 3.0]
        for bad in (true, false, missing, nothing, 1 + 0im, "1", Inf, -Inf, NaN, big"1e1000")
            @test !stationary(H, Any[0.0, bad])
            Hb = Matrix{Any}(H)
            Hb[1, 2] = bad
            @test !stationary(Hb, zeros(2))
        end
        @test stationary(Real[2 0; 0 3], Real[0, 1 // 10000])
        @test stationary(Float32[2 0; 0 3], Float32[0, 1e-4])
        @test stationary(BigFloat[2 0; 0 3], BigFloat[0, 1e-4])
        @test stationary(Shifted(copy(H)), Shifted([0.0, 1e-4]))
        @test !stationary(Shifted(copy(H)), Shifted([0.0, 1.0]))
        @test stationary(view(H, :, :), view([0.0, 1e-4, 10.0], 1:2))
        Hd = dual.(H, NaN)
        gd = dual.([0.0, 1e-4], Inf)
        @test stationary(Hd, gd)
        @test !stationary(Hd, [dual(0.0, 1.0), dual(Inf, 0.0)])
        @test !stationary(reshape([dual(NaN, 1.0)], 1, 1), [0.0])
        @test !stationary(reshape([nextfloat(0.0)], 1, 1), [0.0])
        @test !stationary(reshape([floatmin(Float64)], 1, 1), [floatmax(Float64)])
    end

    @testset "Unit-free stationarity: Newton SE, singular fallback and saddles" begin
        tol = 1e-3
        oneH = reshape([1.0], 1, 1)
        for g in (0.0, prevfloat(tol), tol, -tol)
            @test stationary(oneH, [g])
            @test stationary(zeros(1, 1), [g])
        end
        for g in (nextfloat(tol), -nextfloat(tol), 1.0)
            @test !stationary(oneH, [g])
            @test !stationary(zeros(1, 1), [g])
        end
        @test stationary(reshape([4.0], 1, 1), [0.002])
        @test !stationary(reshape([4.0], 1, 1), [0.0021])
        @test !stationary(reshape([-1.0], 1, 1), [0.0])
        @test !stationary([1.0 2.0; 2.0 1.0], zeros(2))
        @test !stationary([1.0 0.0; 0.0 -1.0], zeros(2))
        @test !stationary([0.0 1.0; 1.0 0.0], zeros(2))
        @test stationary([1.0 0.0; 0.0 0.0], [tol, -tol])
        @test !stationary([1.0 0.0; 0.0 0.0], [0.0, 2tol])
        @test stationary([1.0 0.0; 0.0 -D._VCOV_RTOL / 2], [0.0, 0.0])
        @test !stationary([1.0 0.0; 0.0 -2 * D._VCOV_RTOL], zeros(2))
        rankone = [1.0 1.0; 1.0 1.0]
        @test stationary(rankone, [0.0009, -0.0009])
        @test !stationary(rankone, [0.0011, 0.0])
        # A rank-one Hessian needs the scaled rather than raw gradient test.
        @test stationary([1e8 1e4; 1e4 1.0], [9.0, 0.0])
        @test !stationary([1e-8 1e-4; 1e-4 1.0], [1.1e-7, 0.0])
        # For correlation 0.9, opposite gradients are amplified in SE units,
        # whereas equal gradients are attenuated despite exceeding abs_tol.
        corr = [1.0 0.9; 0.9 1.0]
        @test !stationary(corr, [0.0005, -0.0005])
        @test stationary(corr, [0.002, 0.002])
        @test stationary([1.0 1.0; 0.8 1.0], [0.002, 0.002])
        @test !stationary([1.0 0.8; 1.0 1.0], [0.0005, -0.0005])
        for units in ([1.0, 1.0], [1e-8, 1e8], [1000.0, 0.01])
            scaled = corr .* (units * units')
            @test stationary(scaled, units .* [0.002, 0.002])
            @test !stationary(scaled, units .* [0.0005, -0.0005])
            diagH = [units[1]^2 0.0; 0.0 units[2]^2]
            @test stationary(diagH, units .* [0.0009, -0.0009])
            @test !stationary(diagH, units .* [0.0011, 0.0])
        end
        # Overflow-safe midpoint symmetrization must not reject a finite,
        # well-conditioned diagonal solely because adding it to itself overflows.
        large = floatmax(Float64)
        @test stationary([large 0.0; 0.0 large], zeros(2))
        H = [2.0 0.3; 0.1 1.0]
        g = [0.0001, -0.0002]
        beforeH, beforeg = copy(H), copy(g)
        @test stationary(H, g)
        @test H == beforeH
        @test g == beforeg
    end
end

end # module TestAghqOptimGuardW10A
