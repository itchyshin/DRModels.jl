module TestFormulaTermsGuardsW9a

using Test
import Random
import DRModels
using LinearAlgebra: I
using StatsModels: modelcols, termvars, apply_schema
using StatsAPI: StatisticalModel, coefnames

const D = DRModels
const X = D.Term(:x)
const Z = D.Term(:z)

lit(v) = D.ConstantTerm(v)
expr(t::D.Term) = t.sym
expr(t::D.ConstantTerm) = t.n
expr(t::D.FunctionTerm) = t.exorig
function arithmetic(op, args...)
    D.FunctionTerm(op, D.AbstractTerm[args...], Expr(:call, nameof(op), map(expr, args)...))
end
asis(inner) = D.ITerm(inner, "I(test)")
function polycall(degree)
    D.FunctionTerm(D.poly, D.AbstractTerm[X, lit(degree)], Expr(:call, :poly, :x, degree))
end

@testset "Formula-term guards W9a" begin
    rng = Random.Xoshiro(20261224)
    d = (x = [1.0, 2.0, 4.0], z = [3.0, 5.0, 7.0])

    @testset "I: constants have the data's row count" begin
        inner = arithmetic(+, lit(1), lit(2))
        t = asis(inner)
        @test isempty(termvars(t))
        @test D._i_collect(inner, d) === 3.0
        @test modelcols(t, d) == fill(3.0, 3, 1)
        @test modelcols(t, d) isa Matrix{Float64}
        @test modelcols(asis(lit(2)), (y = 1:5,)) == fill(2.0, 5, 1)
        @test modelcols(asis(arithmetic(-, lit(2))), d) == fill(-2.0, 3, 1)
        @test size(modelcols(t, (y = Float64[],))) == (0, 1)
        @test size(modelcols(t, NamedTuple())) == (0, 1)
        @test_throws ArgumentError modelcols(t, (x = 1.0,))
        @test modelcols(asis(arithmetic(*, inner, X)), d) == reshape(3 .* d.x, :, 1)

        # The native schema path must also accept a literal-only expression.
        marked = D.FunctionTerm(D._i_asis, D.AbstractTerm[inner], :(I(1 + 2)))
        applied = apply_schema(marked, D.Schema(), StatisticalModel)
        @test modelcols(applied, d) == fill(3.0, 3, 1)
        @test coefnames(applied) == ["I(1 + 2)"]
        for args in (D.AbstractTerm[], D.AbstractTerm[X, Z])
            bad = D.FunctionTerm(D._i_asis, args, Expr(:call, :I, map(expr, args)...))
            @test_throws ArgumentError D._i_check_args(bad)
        end
    end

    @testset "I: supported operators, arities and column alignment" begin
        @test vec(modelcols(asis(arithmetic(+, X)), d)) == d.x
        @test vec(modelcols(asis(arithmetic(*, X)), d)) == d.x
        @test vec(modelcols(asis(arithmetic(-, X)), d)) == -d.x
        @test vec(modelcols(asis(arithmetic(-, X, Z)), d)) == d.x .- d.z
        @test vec(modelcols(asis(arithmetic(+, X, Z, lit(2))), d)) == d.x .+ d.z .+ 2
        @test vec(modelcols(asis(arithmetic(*, lit(2), X, Z)), d)) == 2 .* d.x .* d.z
        @test vec(modelcols(asis(arithmetic(/, lit(1), X)), d)) == 1 ./ d.x
        @test vec(modelcols(asis(arithmetic(^, X, lit(0.5))), d)) ≈ sqrt.(d.x)
        @test vec(modelcols(asis(arithmetic(^, X, lit(2))), (x = [-2, 0, 3],))) == [4, 0, 9]
        nested = arithmetic(-, arithmetic(-, X, Z), lit(1))
        @test vec(modelcols(asis(nested), d)) == d.x .- d.z .- 1
        @test termvars(asis(arithmetic(+, X, Z, X))) == [:x, :z]

        for op in (+, -, *, /, ^)
            bad = arithmetic(op)
            @test_throws ArgumentError D._i_collect(bad, d)
            @test_throws ArgumentError termvars(asis(bad))
        end
        for op in (-, /, ^)
            bad = arithmetic(op, X, Z, lit(2))
            @test_throws ArgumentError modelcols(asis(bad), d)
            @test_throws ArgumentError termvars(asis(bad))
        end
        for op in (/, ^)
            @test_throws ArgumentError D._i_collect(arithmetic(op, X), d)
        end
        unsupported = arithmetic(log, X)
        @test_throws ArgumentError modelcols(asis(unsupported), d)
        @test_throws ArgumentError termvars(asis(unsupported))
        marked = D.FunctionTerm(D._i_asis, D.AbstractTerm[unsupported], :(I(log(x))))
        @test_throws ArgumentError apply_schema(marked, D.Schema(), StatisticalModel)
        # An interaction is valid outside I, but not as an arithmetic operand.
        malformed = D.FunctionTerm(+, D.AbstractTerm[X & Z], :(+(x & z)))
        @test_throws ArgumentError termvars(asis(malformed))
        @test_throws ArgumentError modelcols(asis(malformed), d)
        @test_throws ArgumentError apply_schema(
            D.FunctionTerm(D._i_asis, D.AbstractTerm[malformed], :(I(+(x & z)))),
            D.Schema(), StatisticalModel)
        add = asis(arithmetic(+, X, Z))
        @test_throws ArgumentError modelcols(add, (x = [1.0], z = [2.0, 3.0]))
        @test_throws ArgumentError modelcols(add, (x = [1, 2], z = [1, 2, 3]))
        @test size(modelcols(add, (x = Float64[], z = Float64[]))) == (0, 1)
    end

    @testset "I: numeric input and arithmetic failures" begin
        @test_throws ArgumentError modelcols(asis(X), (z = [1.0],))
        for col in (1.0, reshape([1.0, 2.0], 1, 2), ["1", "2"], [1 + 2im],
                    Union{Missing,Float64}[1.0, missing], [Inf], [-Inf], [NaN])
            @test_throws ArgumentError modelcols(asis(X), (x = col,))
        end
        typed = Union{Missing,Float64}[1.0, 2.0]
        @test modelcols(asis(X), (x = typed,)) == reshape([1.0, 2.0], :, 1)
        @test modelcols(asis(X), (x = Bool[true, false],)) == reshape([1.0, 0.0], :, 1)
        @test eltype(modelcols(asis(X), (x = Int[],))) === Float64
        for col in (Float32[0.5, 1.5], [1//2, 3//2])
            result = modelcols(asis(arithmetic(+, X, lit(1//2))), (x = col,))
            @test result isa Matrix{Float64}
            @test vec(result) == [1.0, 2.0]
        end
        for v in (Inf, -Inf, NaN)
            @test_throws ArgumentError modelcols(asis(lit(v)), d)
        end
        # A non-finite row stays in its row; the fit and predict routes refuse it if used.
        @test vec(modelcols(asis(arithmetic(/, lit(1), X)), (x = [1.0, 0.0],))) == [1.0, Inf]
        @test all(isnan, modelcols(asis(arithmetic(/, X, X)), (x = [0.0],)))
        @test_throws ArgumentError modelcols(asis(arithmetic(^, X, lit(0.5))), (x = [-1.0],))
        @test_throws ArgumentError modelcols(asis(arithmetic(^, lit(-1), lit(0.5))), d)
        @test all(isinf, modelcols(asis(arithmetic(*, lit(1e200), X)), (x = [1e200],)))
        @test all(isinf, modelcols(asis(arithmetic(/, lit(1), lit(0))), d))
        x0 = [0.0; 1:9]
        y = Union{Missing,Float64}[missing; 1.0 ./ (1:9) .+ 0.1 .* (-1) .^ (1:9)]
        f = D.bf(D.@formula(y ~ I(1 / x)), D.@formula(sigma ~ 1))
        @test D.drm(f, D.Gaussian(); data = (y = y, x = x0)).converged
        @test_throws ArgumentError D.drm(f, D.Gaussian(); data = (y = [0.0; y[2:end]], x = x0))
        # An infinite intermediate that gives the right finite value is accepted.
        reciprocal = arithmetic(/, lit(1), arithmetic(/, lit(1), X))
        @test vec(modelcols(asis(reciprocal), (x = [0.0, 2.0],))) == [0.0, 2.0]
        saturating = arithmetic(/, lit(1), arithmetic(+, lit(1), arithmetic(/, lit(2), X)))
        @test vec(modelcols(asis(saturating), (x = [0.0, 2.0],))) == [0.0, 0.5]
    end

    @testset "poly: literal degree validation before Int conversion" begin
        for degree in (false, 0, -1, 0.0, -2.0, 1.5, NaN, Inf, -Inf, 1e30,
                       Float32(Inf), 2.0^(8 * sizeof(Int) - 1), Int128(typemax(Int)) + 1,
                       typemax(UInt), 3//2)
            @test_throws ArgumentError D._poly_args(polycall(degree))
        end
        for degree in (true, 1, 2.0, 3.0f0, UInt8(4), Int128(5), typemax(Int))
            parsed = D._poly_args(polycall(degree))
            @test parsed === (:x, Int(degree))
        end
        @test_throws ArgumentError D._poly_args(D.FunctionTerm(D.poly, D.AbstractTerm[X], :(poly(x))))
        @test_throws ArgumentError D._poly_args(D.FunctionTerm(D.poly, D.AbstractTerm[X, Z], :(poly(x, z))))
        transformed = arithmetic(+, X, lit(1))
        @test_throws ArgumentError D._poly_args(D.FunctionTerm(D.poly, D.AbstractTerm[transformed, lit(2)], :(poly(x + 1, 2))))
    end

    @testset "poly: training column conversion and schema fitting" begin
        typed = Union{Missing,Float64}[-1.0, 0.0, 1.0]
        expected = D._poly_fit([-1.0, 0.0, 1.0], :x, 2)
        for col in (typed, Float32[-1, 0, 1], [-1, 0, 1], [-1//1, 0//1, 1//1])
            original = copy(col)
            fitted = D._poly_fit(col, :x, 2)
            result = modelcols(fitted, (x = col,))
            @test result isa Matrix{Float64}
            @test result ≈ modelcols(expected, (x = col,))
            @test col == original
        end
        for col in (Union{Missing,Float64}[1.0, missing], [missing], ["1", "2"],
                    [1 + 2im], reshape([1.0, 2.0], 1, 2), 1.0)
            @test_throws ArgumentError D._poly_fit(col, :x, 1)
        end
        @test_throws ArgumentError D._poly_fit(Union{Missing,Float64}[], :x, 1)
        @test_throws ArgumentError D._poly_fit(Bool[false, true], :x, 2)
        binary = D._poly_fit(Bool[false, true], :x, 1)
        @test vec(modelcols(binary, (x = Bool[false, true],))) ≈ [-1, 1] ./ sqrt(2)

        call = polycall(2)
        sch = D.Schema()
        D._add_poly_schema!(sch, call, (x = typed,), Ref(Dict{Any,Any}()), true)
        applied = apply_schema(call, sch, StatisticalModel)
        @test modelcols(applied, d) ≈ modelcols(expected, d)
        @test modelcols(asis(Z) & applied, d) ≈ d.z .* modelcols(expected, d)
    end

    @testset "poly: degenerate and non-finite training recurrences" begin
        for degree in (-1, 0, 3, 4)
            @test_throws ArgumentError D._poly_fit([1.0, 2.0, 3.0], :x, degree)
        end
        @test_throws ArgumentError D._poly_fit(Float64[], :x, 1)
        @test_throws ArgumentError D._poly_fit(fill(2.0, 4), :x, 1)
        @test_throws ArgumentError D._poly_fit([-0.0, 0.0, 1.0], :x, 2)
        @test_throws ArgumentError D._poly_fit([0.0, Inf], :x, 1)
        @test_throws ArgumentError D._poly_fit([0.0, NaN], :x, 1)
        @test_throws ArgumentError D._poly_fit([1e308, 1.1e308], :x, 1) # mean overflows
        @test_throws ArgumentError D._poly_fit([0.0, 1e-200], :x, 1) # first norm underflows
        @test_throws ArgumentError D._poly_fit([-1e200, 1e200], :x, 1) # first norm overflows
        @test_throws ArgumentError D._poly_fit([-1e120, 0.0, 1e120], :x, 2) # alpha numerator
        @test_throws ArgumentError D._poly_fit([-1e80, 0.0, 1e80], :x, 2) # second norm overflows
        @test_throws ArgumentError D._poly_fit([-1e-100, 0.0, 1e-100], :x, 2) # second norm underflows

        # A subnormal squared norm is accepted: fitted values do not depend on the column
        # scale, so such data gave correct fits before.
        low = D._poly_fit([-2e-162, 2e-162], :x, 1)
        @test all(isfinite, modelcols(low, (x = [-2e-162, 2e-162],)))
        # Exactly representable subnormal squares still yield a valid basis.
        tiny = ldexp(1.0, -537)
        exact = D._poly_fit([-tiny, tiny], :x, 1)
        @test vec(modelcols(exact, (x = [-tiny, tiny],))) ≈ [-1, 1] ./ sqrt(2)

        # Small but representable norms must not be rejected by an arbitrary tolerance.
        small = D._poly_fit([-1e-100, 1e-100], :x, 1)
        @test vec(modelcols(small, (x = [-1e-100, 1e-100],))) ≈ [-1, 1] ./ sqrt(2)
        @test_throws ArgumentError modelcols(small, (x = [1e300],)) # final normalization overflows
    end

    @testset "poly: stored-basis prediction and column guards" begin
        t = D._poly_fit([-1.0, 0.0, 1.0], :x, 2)
        @test termvars(t) == [:x]
        @test coefnames(t) == ["poly(x, 2)1", "poly(x, 2)2"]
        @test t.norm2 ≈ [1.0, 3.0, 2.0, 2 / 3]
        @test all(isfinite, t.alpha)
        @test all(isfinite, t.alphac)
        @test_throws ArgumentError modelcols(t, (z = [1.0],))
        @test_throws ArgumentError modelcols(t, NamedTuple())
        for col in (1.0, reshape([1.0, 2.0], 1, 2), ["1", "2"], [1 + 2im],
                    Union{Missing,Float64}[1.0, missing], [missing])
            @test_throws ArgumentError modelcols(t, (x = col,))
        end
        # A non-finite prediction row does not spoil the others; `Any` columns of numbers work.
        P = modelcols(t, (x = [0.0, NaN, Inf, 1.0],))
        @test all(!isfinite, P[2:3, :])
        @test P[[1, 4], :] ≈ modelcols(t, (x = [0.0, 1.0],))
        @test modelcols(t, (x = Any[0, 1.0],)) ≈ modelcols(t, (x = [0.0, 1.0],))
        @test_throws ArgumentError modelcols(t, (x = [1e200],))
        @test size(modelcols(t, (x = Float64[],))) == (0, 2)
        @test eltype(modelcols(t, (x = Int[],))) === Float64
        for x in ([-3, 0, 4], Union{Missing,Float64}[0.5, 2.5], Bool[false, true], [7.0], [2.0, 2.0])
            v = Float64.(x)
            expected = hcat(v ./ sqrt(2), (v .^ 2 .- 2 / 3) ./ sqrt(2 / 3))
            @test modelcols(t, (x = x,)) ≈ expected
        end
        # The compatibility constructor uses absolute alpha and a zero center.
        old = D.PolyTerm(:x, 2, t.alpha, t.norm2)
        @test modelcols(old, d) ≈ modelcols(t, d)
        for norm in (0.0, -1.0, Inf, NaN)
            bad = D.PolyTerm(:x, 1, [0.0], [1.0, 3.0, norm])
            @test_throws ArgumentError modelcols(bad, d)
        end
        @test_throws ArgumentError modelcols(D.PolyTerm(:x, 1, [NaN], [1.0, 3.0, 2.0]), d)
        @test_throws ArgumentError modelcols(D.PolyTerm(:x, 2, [0.0], [1.0, 3.0, 2.0, 1.0]), d)
        @test_throws ArgumentError modelcols(D.PolyTerm(:x, 1, [0.0], [1.0, 3.0]), d)
        @test_throws ArgumentError modelcols(D.PolyTerm(:x, 0, Float64[], [1.0, 3.0]), d)

        @test_throws ArgumentError modelcols(
            D.PolyTerm(:x, 1, [NaN], [1.0, 3.0, 2.0], 0.0, [0.0]), d)
        @test_throws ArgumentError modelcols(
            D.PolyTerm(:x, 1, Float64[], [1.0, 3.0, 2.0], 0.0, [0.0]), d)
        @test_throws ArgumentError modelcols(
            D.PolyTerm(:x, 1, [0.0], [1.0, 3.0, 2.0], Inf, [0.0]), d)
        @test_throws ArgumentError modelcols(
            D.PolyTerm(:x, 1, [0.0], [NaN, 3.0, 2.0]), d)
        # Individually finite positive norms do not guarantee a usable ratio.
        for norms in ([1.0, 3.0, nextfloat(0.0), 1.0],
                      [1.0, 0.5, floatmax(Float64), 1.0])
            bad = D.PolyTerm(:x, 2, [0.0, 0.0], norms)
            @test_throws ArgumentError modelcols(bad, d)
            @test_throws ArgumentError modelcols(bad, (x = Float64[],))
        end

        # Large offsets retain the centered recurrence and orthonormal training columns.
        x = 1.7e9 .+ randn(rng, 24)
        shifted = D._poly_fit(x, :x, 3)
        P = modelcols(shifted, (x = x,))
        @test size(P) == (24, 3)
        @test all(isfinite, P)
        @test P' * P ≈ Matrix{Float64}(I, 3, 3) atol = 1e-12
        @test maximum(abs, sum(P; dims = 1)) < 1e-12
        @test modelcols(shifted, (x = x[2:4],)) ≈ P[2:4, :]
    end

    @testset "poly: complete-row masks" begin
        f = (forms = (), response = :y)
        empty_mask = D._poly_complete_rows(f, NamedTuple())
        @test empty_mask isa BitVector
        @test isempty(empty_mask)
        @test isempty(D._poly_complete_rows(f, (y = Float64[],)))
        y = Union{Missing,Float64}[1.0, missing, Inf, NaN, -Inf, 3.0]
        @test D._poly_complete_rows(f, (y = y,)) == Bool[true, false, false, false, false, true]
        @test D._poly_complete_rows(f, (unused = [NaN, NaN], y = [1, 2])) == trues(2)
        @test_throws ArgumentError D._poly_complete_rows(f, (unused = [1, 2], y = [1]))
        @test_throws ArgumentError D._poly_complete_rows(f, (unused = [1], y = [1, 2]))
    end
end

end # module TestFormulaTermsGuardsW9a
