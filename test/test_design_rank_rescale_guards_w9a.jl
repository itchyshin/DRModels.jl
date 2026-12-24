module TestDesignRankRescaleGuardsW9a

using DRModels
using Test
using Random
using Statistics
using LinearAlgebra
using SparseArrays

const D = DRModels
const rng = Random.Xoshiro(0x9a1125)

@testset "W9a: design rank guards" begin
    rankcheck = D._design_rank
    @test rankcheck(zeros(0, 2), ["a", "b"]) === nothing
    @test rankcheck(zeros(3, 0), String[]) === nothing
    @test rankcheck(zeros(0, 0), String[]) === nothing
    @test_throws DimensionMismatch rankcheck(ones(3, 2), ["a"])
    @test_throws DimensionMismatch rankcheck(ones(3, 1), ["a", "b"])
    @test_throws DimensionMismatch rankcheck(zeros(3, 0), ["a"])
    for bad in (NaN, Inf, -Inf)
        @test rankcheck([1.0 bad; 1.0 2.0], ["a", "b"]) === nothing
    end
    @test rankcheck(zeros(5, 3), ["a", "b", "c"]) ==
        (rank = 0, ncol = 3, aliased = ["a", "b", "c"])
    @test rankcheck([0.0 1.0 2.0], ["zero", "a", "b"]) ==
        (rank = 1, ncol = 3, aliased = ["zero", "b"])
    @test rankcheck([1 0 1; 0 1 1], ["a", "b", "sum"]).aliased == ["sum"]
    @test rankcheck([typemin(Int) 0; 0 typemax(Int)], ["a", "b"]) === nothing
    base = [1 1; 2 2; 3 3]
    for A in (Float32.(base), Rational{Int}.(base), sparse(base),
              adjoint(permutedims(base)), view(base, :, 1:2),
              Matrix{Union{Missing,Float64}}(base))
        original = copy(A)
        @test rankcheck(A, ["x", "dup"]) == (rank = 1, ncol = 2, aliased = ["dup"])
        @test A == original
    end
    @test rankcheck(Union{Missing,Float64}[1 1; missing 2], ["a", "b"]) === nothing
    tiny = nextfloat(0.0)
    huge = floatmax(Float64)
    for a in (tiny, floatmin(Float64), 1.0, 1e200, huge)
        X = [a a 0.0; -a -a 0.0; 0.0 0.0 a]
        original = copy(X)
        @test rankcheck(X, ["a", "dup", "b"]) ==
            (rank = 2, ncol = 3, aliased = ["dup"])
        @test X == original
        @test rankcheck(view(X, :, [1, 3]), ["a", "b"]) === nothing
    end
    for a in (BigFloat(2)^1200, BigFloat(2)^(-1200))
        X = [a a zero(a); -a -a zero(a); zero(a) zero(a) a]
        @test rankcheck(X, ["a", "dup", "b"]) ==
            (rank = 2, ncol = 3, aliased = ["dup"])
    end
    x = randn(rng, 12)
    z = randn(rng, 12)
    X = hcat(x, x .+ 1e-7 .* z, x, zeros(12))
    @test rankcheck(X, ["x", "near", "dup", "zero"]) ==
        (rank = 2, ncol = 4, aliased = ["dup", "zero"])
    @test rankcheck(hcat(ones(12), x, 2 .* x .+ 1), ["one", "x", "z"]).aliased == ["z"]
    @test rankcheck(hcat(x, z), ["x", "z"]) === nothing
    @test isfinite(D._DESIGN_RANK_RTOL) && 0 < D._DESIGN_RANK_RTOL < 1
end

@testset "W9a: independent rank findings and coordinate guards" begin
    key = D._DESIGN_RANK_KEY
    tls = task_local_storage()
    hadkey = haskey(tls, key)
    saved = get(tls, key, nothing)
    try
        X = ones(4, 2)
        @test_logs (:warn, r"fixed_effect_rank_deficiency") D._check_fixed_design_rank(
            (:mu, X, ["i", "dup"]), (:sigma, X, ["s", "dup_s"]))
        @test D._design_rank_pending()
        found = tls[key]
        @test length(found) == 2
        @test occursin("`sigma`", D._design_rank_message(found))
        fit = (blocks = [:mu => 1:2, :sigma => 3:4],
               coefnames = [:sigma => ["s", "dup_s"], :mu => ["i", "dup"]],
               vcov = zeros(4, 4))
        @test D._aliased_coords(fit, found) == [2, 4]
        @test D._aliased_coords(merge(fit, (vcov = zeros(4, 2),)), found) == [2]
        @test D._aliased_coords(merge(fit, (coefnames = [:mu => ["i", "dup"]],)), found) == [2]
        @test_throws DimensionMismatch D._check_fixed_design_rank((:mu, X, ["short"]))
        @test !D._design_rank_pending()
        task_local_storage(key, found)
        @test_logs D._check_fixed_design_rank()
        @test !D._design_rank_pending()
        task_local_storage(key, found)
        @test_logs D._check_fixed_design_rank((:mu, [NaN 1.0; 2.0 3.0], ["a", "b"]))
        @test !D._design_rank_pending()
        task_local_storage(key, found)
        @test D._apply_design_rank(nothing) === nothing
        @test !D._design_rank_pending()
    finally
        if hadkey
            task_local_storage(key, saved)
        else
            delete!(tls, key)
        end
    end
end

@testset "W9a: stable response plans" begin
    f = bf(@formula(y ~ 1 + x), @formula(sigma ~ 1))
    plan(y) = D._y_rescale_plan(f, Gaussian(), (; data = (; y, x = collect(1:length(y)))), (:data,))
    for y in (Float64[], [1.0], [1e8, -1e8], zeros(4), fill(0.1, 10),
              fill(floatmax(Float64), 4), [1.0, NaN, 1e6], [1.0, Inf, 1e6],
              [1.0, -Inf, 1e6], Union{Missing,Float64}[1.0, missing, 1e6],
              fill(missing, 4), [-1.0, 0.0, 1.0])
        @test plan(y) === nothing
    end
    for a in (0.01, 100.0)
        @test plan([-a, 0.0, a]) === nothing
    end
    for a in (nextfloat(0.0), floatmin(Float64), 1e-200, 1e-8, 1e6, 1e200, 1e308)
        y = [-a, 0.0, a]
        original = copy(y)
        p = plan(y)
        @test p !== nothing
        if p !== nothing
            @test isfinite(p.s) && p.s > 0
            @test p.s ≈ a rtol = 1e-12 atol = 0.0
            @test all(isfinite, p.data.y)
            @test p.data.y ≈ [-1.0, 0.0, 1.0]
            @test p.data.y .* p.s ≈ y
            @test p.data.x == [1, 2, 3]
        end
        @test y == original
    end
    a = 1e200
    y = [prevfloat(a), a, nextfloat(a)]
    p = plan(y)
    @test p !== nothing
    if p !== nothing
        @test p.s ≈ eps(a)
        @test all(isfinite, p.data.y)
        @test p.data.y .* p.s ≈ y
    end
    y = 1e6 .* randn(rng, 20)
    p = plan(y)
    @test p !== nothing
    if p !== nothing
        @test p.s ≈ std(y) rtol = 1e-12
        @test p.data.y .* p.s ≈ y
    end
    @test plan([nextfloat(0.0), 1e200, -1e200]) === nothing
    @test plan([BigFloat(2)^1200, BigFloat(1), BigFloat(0)]) === nothing
    @test plan([BigFloat(2)^(-1200), BigFloat(1e6), BigFloat(-1e6)]) === nothing
    for raw in (Float32[-1e6, 0, 1e6], [-1000000, 0, 1000000],
                [-1000000 // 1, 0 // 1, 1000000 // 1],
                Union{Missing,Float64}[-1e6, 0, 1e6])
        p = plan(raw)
        @test p !== nothing
        if p !== nothing
            @test p.s ≈ 1e6
            @test p.data.y ≈ [-1.0, 0.0, 1.0]
        end
    end
    @test D._y_rescale_spread([typemin(Int), 0, typemax(Int)]) ≈ Float64(typemax(Int))
    @test D._y_rescale_spread(Float32[-1e30, 0, 1e30]) ≈ Float64(1f30)
    @test D._y_rescale_spread(Union{Missing,Float64}[1, missing, 3]) === nothing
    @test plan([-floatmax(Float64), floatmax(Float64), floatmax(Float64)]) === nothing
    @test D._y_rescale_spread([0.0, 0.0, 0.0]) === nothing
    @test D._y_rescale_spread([NaN, 0.0, 1.0]) === nothing
    @test D._y_rescale_spread([1.0, 2.0]) === nothing
    d = (; y, x = randn(rng, 20))
    @test D._y_rescale_plan(f, Gaussian(), (; data = d), ()) === nothing
    @test D._y_rescale_plan(f, Gaussian(), (; data = d, method = :REML), (:data, :method)) === nothing
    @test D._y_rescale_plan(f, Gaussian(), (; data = d, marginal = :Laplace), (:data, :marginal)) === nothing
    @test D._y_rescale_plan(f, Gaussian(), NamedTuple(), (:data,)) === nothing
    ft = bf(@formula(y ~ 1 + x), @formula(sigma ~ 1), @formula(nu ~ 1))
    @test D._y_rescale_plan(ft, Student(), (; data = d), (:data,)) !== nothing
end

@testset "W9a: scale, start and layout validation" begin
    start = [2.0, -4.0, 3.0, 5.0]
    original = copy(start)
    unscaled = D._y_rescale_start((rescale = nothing,), start)
    @test unscaled == start && unscaled !== start
    for s in (true, false, 0.0, -1.0, Inf, -Inf, NaN, missing, BigFloat(2)^1200, BigFloat(2)^(-1200))
        @test D._y_rescale_scale(s) === nothing
        sc = (rescale = (; s, mu_idx = [1, 2], shift_idx = [3, 4]),)
        @test_throws ArgumentError D._y_rescale_start(sc, start)
        @test D._y_rescale_scoped(() -> error("invalid plan executed"), (; s)) === nothing
    end
    for s in (1e-200, 1.0, 1e200)
        sc = (rescale = (; s, mu_idx = [1, 2], shift_idx = [3, 4]),)
        x = D._y_rescale_start(sc, start)
        @test x[1:2] .* s ≈ start[1:2]
        @test x[3:4] .+ log(s) ≈ start[3:4] atol = 1e-12
        @test start == original
    end
    for (s, value) in ((nextfloat(0.0), 1.0), (1e200, nextfloat(0.0)))
        sc = (rescale = (; s, mu_idx = [1], shift_idx = [2]),)
        @test_throws ArgumentError D._y_rescale_start(sc, [value, 0.0])
    end
    for (mu, shift) in (([0], [3]), ([1, 2], [5]), ([1, 1], [3]), ([1, 2], [2]),
                        ([true], [3]), ([1], [true]), (Bool[], [3]), (1, [3]))
        sc = (rescale = (s = 2.0, mu_idx = mu, shift_idx = shift),)
        @test_throws DimensionMismatch D._y_rescale_start(sc, start)
    end
    @test_throws ErrorException D._y_rescale_start((rescale = (s = 2.0,),), start)
    @test_throws ErrorException D._y_rescale_start((rescale = (s = 2.0, mu_idx = [1]),), start)
    @test D._y_rescale_restore(nothing, (s = -1.0,)) === nothing
    fit = (theta = zeros(5), vcov = zeros(5, 5),
           blocks = [:mu => 1:2, :sigma => 3:4, :resd => 5:5],
           coefnames = [:mu => ["i", "x"], :sigma => ["x", "(Intercept)"], :resd => ["g"]])
    layout = (mu_idx = [1, 2], shift_idx = [4, 5])
    @test D._y_rescale_restore_layout(fit) == layout
    @test D._y_rescale_layout_matches(fit, layout)
    @test !D._y_rescale_layout_matches(fit, (mu_idx = [true, false], shift_idx = [4, 5]))
    @test !D._y_rescale_layout_matches(merge(fit, (vcov = zeros(5, 4),)), layout)
    duplicate = merge(fit, (blocks = [:mu => 1:2, :mu => 1:2, :sigma => 3:4, :resd => 5:5],))
    @test !D._y_rescale_layout_matches(duplicate, layout)
    boolfit = (theta = zeros(2), vcov = zeros(2, 2),
               blocks = [:mu => Integer[true], :sigma => Integer[2]],
               coefnames = [:mu => ["i"], :sigma => ["(Intercept)"]])
    @test D._y_rescale_restore_layout(boolfit) === nothing
    @test !D._y_rescale_layout_matches(fit, (mu_idx = [1, 2],))
    @test !D._y_rescale_layout_matches(fit, (mu_idx = [1, 2], shift_idx = [3, 5]))
    @test !D._y_rescale_layout_matches(merge(fit, (blocks = [:mu => 1:2],)), layout)
    @test !D._y_rescale_layout_matches(merge(fit, (coefnames = [:mu => ["i", "x"]],)), layout)
    for dims in ((5, 0), (5, 4), (4, 5), (6, 6))
        @test D._y_rescale_restore_layout(merge(fit, (vcov = zeros(dims),))) === nothing
    end
    for blocks in ([:mu => 1:2, :sigma => 2:3, :resd => 5:5],
                   [:mu => 1:2, :sigma => 3:4, :resd => 6:6],
                   [:mu => 1:2, :sigma => 3:4, :resd => 5:4],
                   [:mu => 1:2, :sigma => 3:4, :other => 5:5],
                   [:mu => 1:2, :sigma => 3:4],
                   [:mu => 1:2, :mu => 1:2, :sigma => 3:4, :resd => 5:5])
        @test D._y_rescale_restore_layout(merge(fit, (; blocks))) === nothing
    end
    for sigma_names in (["x"], ["x", "z"], ["(Intercept)", "(Intercept)"])
        coefnames = [:mu => ["i", "x"], :sigma => sigma_names, :resd => ["g"]]
        @test D._y_rescale_restore_layout(merge(fit, (; coefnames))) === nothing
    end
    student = (theta = zeros(4), vcov = zeros(4, 4),
               blocks = [:mu => 1:2, :sigma => 3:3, :nu => 4:4],
               coefnames = [:mu => ["i", "x"], :sigma => ["(Intercept)"], :nu => ["(Intercept)"]])
    @test D._y_rescale_restore_layout(student) == (mu_idx = [1, 2], shift_idx = [3])
    @test !D._y_rescale_layout_matches(student, layout)
end

@testset "W9a: covariance scaling and representability" begin
    for (s, v, expected) in ((1e200, 1e-300, 1e100), (1e-200, 1e300, 1e-100))
        V = [v 0.0 1.0; 0.0 v -1.0; 1.0 -1.0 2.0]
        original = copy(V)
        out = D._y_rescale_covariance(V, [s, s, 1.0])
        @test all(isfinite, out)
        @test out[1, 1] ≈ expected rtol = 1e-12 atol = 0.0
        @test out[2, 2] ≈ expected rtol = 1e-12 atol = 0.0
        @test out[1, 2] == 0.0
        @test out[1, 3] == s
        @test out[2, 3] == -s
        @test out[3, 3] == 2.0
        @test issymmetric(out)
        @test V == original
        @test D._y_rescale_representable(V, out)
    end
    V = [NaN NaN; NaN 1.0]
    out = D._y_rescale_covariance(V, [1e200, 1.0])
    @test isnan(out[1, 1]) && isnan(out[1, 2]) && out[2, 2] == 1.0
    @test D._y_rescale_representable(V, out)
    @test !D._y_rescale_representable([1.0], [Inf])
    @test !D._y_rescale_representable([1.0], [NaN])
    @test !D._y_rescale_representable([nextfloat(0.0)], [0.0])
    @test D._y_rescale_representable([0.0], [0.0])
    @test D._y_rescale_representable([-log(2.0)], [0.0]; multiplicative = false)
    tinycov = D._y_rescale_covariance(ones(1, 1), [1e-200])
    @test !D._y_rescale_representable(ones(1, 1), tinycov)
    @test !D._y_rescale_representable(zeros(2, 2), zeros(2, 1))
    A = randn(rng, 4, 4)
    C = A * transpose(A)
    factors = [1e4, 1e4, 1.0, 1.0]
    scaled = D._y_rescale_covariance(C, factors)
    @test scaled ≈ Diagonal(factors) * C * Diagonal(factors)
    @test D._y_rescale_covariance(scaled, 1.0 ./ factors) ≈ C
end

end
