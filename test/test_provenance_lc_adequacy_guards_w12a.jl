module TestProvenanceLcAdequacyGuardsW12A

using Test, DRModels, Random
using StatsModels: @formula

const D = DRModels

@testset "Provenance UTC boundaries" begin
    utc = D._utc_iso8601
    @test utc(0) == "1970-01-01T00:00:00Z"
    @test utc(0.999) == "1970-01-01T00:00:00Z"
    @test utc(-0.001) == "1969-12-31T23:59:59Z"
    @test utc(-1) == "1969-12-31T23:59:59Z"
    @test utc(-86400) == "1969-12-31T00:00:00Z"
    @test utc(-86400.25) == "1969-12-30T23:59:59Z"
    @test utc(86399) == "1970-01-01T23:59:59Z"
    @test utc(86400) == "1970-01-02T00:00:00Z"
    @test utc(951782400) == "2000-02-29T00:00:00Z"
    @test utc(951868800) == "2000-03-01T00:00:00Z"
    @test utc(1735689600) == "2025-01-01T00:00:00Z"
    @test utc(1 // 2) == utc(0)
    @test utc(-1 // 2) == utc(-1)
    if Sys.WORD_SIZE == 64
        @test utc(-2203891200) == "1900-03-01T00:00:00Z"
        @test utc(-62135596800) == "0001-01-01T00:00:00Z"
        @test utc(-62167219200) == "0000-01-01T00:00:00Z"
        @test utc(-62167219201) == "-0001-12-31T23:59:59Z"
    else
        @test_throws DomainError utc(-2203891200)
    end
    @test utc(typemin(Int)) isa String
    @test utc(typemax(Int)) isa String
    @test_throws DomainError utc(NaN)
    @test_throws DomainError utc(Inf)
    @test_throws DomainError utc(-Inf)
    @test_throws DomainError utc(floatmax(Float64))
    @test_throws DomainError utc(big(typemax(Int)) + 1)
    @test_throws DomainError utc(big(typemin(Int)) - 1)
    prov = D.drm_provenance()
    @test prov.package_version == string(pkgversion(D))
    @test prov.source == "unavailable"
    @test prov.git_sha === nothing && prov.git_dirty === nothing
    @test prov.build_time === nothing
    @test occursin(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", prov.queried_at)
end

@testset "LC metric preflight without gradient evaluations" begin
    rng = Random.Xoshiro(1201701)
    check = D._lc_metric_parameters
    θ = randn(rng, 17)
    original = copy(θ)
    t = check(θ, 1e-5)
    @test t == original
    @test t !== θ
    @test θ == original
    @test check(zeros(Int, 17), 1e-5) == zeros(17)
    @test eltype(check(zeros(Float32, 17), 1e-5)) === Float64
    @test check(view(θ, :), 2e-5) == θ
    @test check(view([θ; θ], 1:2:33), 1e-5) == [θ; θ][1:2:33]
    nullable = Union{Missing,Float64}[θ...]
    @test check(nullable, 1e-5) == θ
    nullable[8] = missing
    @test_throws ArgumentError check(nullable, 1e-5)
    optional = Union{Nothing,Float64}[θ...]
    @test check(optional, 1e-5) == θ
    optional[17] = nothing
    @test_throws ArgumentError check(optional, 1e-5)
    @test_throws DimensionMismatch check(Float64[], 1e-5)
    @test_throws DimensionMismatch check(zeros(16), 1e-5)
    @test_throws DimensionMismatch check(zeros(18), 1e-5)
    @test_throws ArgumentError check(θ, 0.0)
    @test_throws ArgumentError check(θ, -1e-5)
    @test_throws ArgumentError check(θ, NaN)
    @test_throws ArgumentError check(θ, Inf)
    @test_throws ArgumentError check(θ, -Inf)
    @test_throws ArgumentError check(θ, floatmax(Float64))
    @test_throws ArgumentError check(ones(17), eps(1.0) / 4)
    @test_throws ArgumentError check(ones(17), eps(1.0) / 2)
    @test check(ones(17), eps(1.0)) == ones(17)
    bad = copy(θ)
    bad[1] = NaN
    @test_throws ArgumentError check(bad, 1e-5)
    bad = copy(θ)
    bad[8] = -Inf
    @test_throws ArgumentError check(bad, 1e-5)
    bad = copy(θ)
    bad[17] = Inf
    @test_throws ArgumentError check(bad, 1e-5)
    bad[17] = floatmax(Float64)
    @test_throws ArgumentError check(bad, 1e-5)
    @test_throws ArgumentError check(bad, floatmax(Float64) / 4)
    # Fixed effects are not perturbed by the LC finite differences.
    fixed = zeros(17)
    fixed[7] = 1e100
    @test check(fixed, 1e-5) == fixed
    @test θ == original
end

@testset "R plotting positions and ragged adequacy envelopes" begin
    pp = D._ppoints
    @test_throws ArgumentError pp(-1)
    @test isempty(pp(0))
    @test pp(1) == [0.5]
    @test pp(2) ≈ [5 / 18, 13 / 18]
    @test first(pp(10)) ≈ 0.625 / 10.25
    @test last(pp(10)) ≈ 9.625 / 10.25
    @test first(pp(11)) ≈ 0.5 / 11
    @test last(pp(11)) ≈ 10.5 / 11
    @test issorted(pp(31))
    @test all(p -> 0 < p < 1, pp(31))
    @test pp(31) .+ reverse(pp(31)) ≈ ones(31)
    d = (rank = [2, 1, 3, 1, 2], theoretical = [0.0, -1.0, 1.0, -0.6, 0.6])
    y = [2.0, -2.0, 4.0, -3.0, 1.0]
    env = D._adequacy_envelope(d, y)
    @test env.x == [-1.0, 0.0, 1.0]
    @test env.lo == [-3.0, 1.0, 4.0]
    @test env.hi == [-2.0, 2.0, 4.0]
    @test all(env.lo .<= env.hi)
    @test_throws DimensionMismatch D._adequacy_envelope(d, y[1:4])
    @test_throws DimensionMismatch D._adequacy_envelope(d, [y; 0.0])
    @test_throws DimensionMismatch D._adequacy_envelope((rank = [1], theoretical = Float64[]), [1.0])
    @test_throws DimensionMismatch D._adequacy_envelope((rank = Int[], theoretical = [1.0]), Float64[])
    emptyenv = D._adequacy_envelope((rank = Int[], theoretical = Float64[]), Float64[])
    @test isempty(emptyenv.x) && isempty(emptyenv.lo) && isempty(emptyenv.hi)
end

@testset "Centile focal grids and reference values" begin
    focal = D._centile_focal_values
    ref = D._centile_reference
    x = Union{Missing,Float64}[3, missing, -1, NaN, 2, 3, Inf, -Inf, 1]
    @test focal(x, 10) == [-1.0, 1.0, 2.0, 3.0]
    @test focal(x, 4) == [-1.0, 1.0, 2.0, 3.0]
    @test focal(view(x, :), 4) == [-1.0, 1.0, 2.0, 3.0]
    @test focal(x, 3) == [-1.0, 1.0, 3.0]
    @test focal(x, 2) == [-1.0, 3.0]
    @test focal(x, 1) == [-1.0]
    @test focal([7, 7, 7], 1) == [7.0]
    @test focal([7, 7, 7], 100) == [7.0]
    @test eltype(focal([1, 2], 2)) === Float64
    @test_throws ArgumentError focal([1, 2], 0)
    @test_throws ArgumentError focal([1, 2], -1)
    @test_throws ArgumentError focal(Float64[], 10)
    @test_throws ArgumentError focal([missing, missing], 2)
    @test_throws ArgumentError focal([NaN, Inf, -Inf], 2)
    @test_throws ArgumentError focal(Union{Missing,Float64}[missing, NaN], 1)
    @test_throws ArgumentError focal(["a", "b"], 2)
    @test_throws ArgumentError focal([big(10)^400], 1)
    @test ref([1, 2, 3]) == 2.0
    @test ref(Union{Missing,Float64}[missing, 2, 4]) == 3.0
    @test ref(view(Union{Missing,Int}[missing, 2, 4], :)) == 3.0
    @test ref(view(Union{Missing,String}[missing, "b", "a"], :)) == "a"
    @test ref(["z", "a", "z"]) == "a"
    @test ref(Union{Missing,String}[missing, "b", "a"]) == "a"
    @test_throws ArgumentError ref(Float64[])
    @test_throws ArgumentError ref(String[])
    @test_throws ArgumentError ref([missing, missing])
    @test_throws ArgumentError ref(Union{Missing,String}[missing])
    @test_throws ArgumentError ref([1.0, NaN])
    @test_throws ArgumentError ref([1.0, Inf])
    @test_throws ArgumentError ref([-Inf, 2.0])
end

@testset "Centile curves preserve distinct probability and x order" begin
    d = (prob = [0.9, 0.9, 0.1, 0.1, 0.9, 0.9],
         x = [1, 2, 1, 2, 1, 2], value = [4, 5, -2, -1, 4, 5])
    curves = D._centile_curves(d)
    @test length(curves) == 2
    @test [c.prob for c in curves] == [0.1, 0.9]
    @test curves[1].x == [1.0, 2.0]
    @test curves[1].value == [-2.0, -1.0]
    @test curves[2].x == [1.0, 2.0]
    @test curves[2].value == [4.0, 5.0]
    @test eltype(curves[2].value) === Float64
    @test isempty(D._centile_curves((prob = Float64[], x = Float64[], value = Float64[])))
    @test_throws DimensionMismatch D._centile_curves((prob = [0.5], x = [1, 2], value = [3]))
    @test_throws DimensionMismatch D._centile_curves((prob = [0.5], x = [1], value = Float64[]))
    @test_throws DimensionMismatch D._centile_curves((prob = Float64[], x = [1], value = [3]))
end

@testset "Structured marker identity and unsupported formula functions" begin
    # Build FunctionTerms with the same argument representation as StatsModels.
    ordinary = (@formula(y ~ log(x))).rhs
    @test ordinary isa D.FunctionTerm
    @test D._structured_marker_kind_symbol(ordinary) === nothing
    @test !D._is_structured_marker(ordinary)
    @test !D._is_structured_or_temporal_marker(ordinary)
    @test_throws ArgumentError D._structured_marker_kind(ordinary)
    for (f, kind) in ((D.relmat, :relmat), (D.animal, :animal),
                      (D.phylo, :phylo), (D.spatial, :spatial), (D.temporal, :temporal))
        term = D.FunctionTerm(f, ordinary.args, Expr(:call, kind, :x))
        @test D._structured_marker_kind_symbol(term) === kind
        @test D._structured_marker_kind(term) === kind
        @test D._is_structured_marker(term) == (kind !== :temporal)
        @test D._is_structured_or_temporal_marker(term)
        @test D._STRUCTURED_MARKER_NAMES[f] == String(kind)
    end
end

# A user-defined formula function may overload equality. Only actual marker
# identities should be classified as structured effects.
struct MarkerLookalike <: Function end
(::MarkerLookalike)(x) = x
Base.:(==)(::MarkerLookalike, ::typeof(D.relmat)) = true
Base.show(::IO, ::MarkerLookalike) = error("marker classification must not display the callable")

@testset "Custom equality does not confer marker identity" begin
    ordinary = (@formula(y ~ log(x))).rhs
    fake = MarkerLookalike()
    term = D.FunctionTerm(fake, ordinary.args, :(fake(x)))
    @test fake == D.relmat
    @test D._structured_marker_kind_symbol(term) === nothing
    @test !D._is_structured_marker(term)
    @test !D._is_structured_or_temporal_marker(term)
    @test_throws ArgumentError D._structured_marker_kind(term)
end

end # module TestProvenanceLcAdequacyGuardsW12A
