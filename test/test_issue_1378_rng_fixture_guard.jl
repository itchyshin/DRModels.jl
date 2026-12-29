# refs #1378 — guard: fixture row orders must not use Julia-version-dependent RNG draws.
#
# `randperm` / `shuffle` on `MersenneTwister`, `Xoshiro`, or the default RNG can change
# between Julia versions and silently change test data. A test file that calls them must
# build its generators with `StableRNG(seed)` (see test/README.md), or use a fixed
# permutation. The 66 files listed here on 2026-11-23 were migrated on 2026-12-25, except
# the files named below.
#
# Limit: only row orders are checked. Many other test files draw plain `rand` / `randn` from a
# `MersenneTwister`, whose numbers also differ between Julia 1.10 and 1.13; none is reported.
using Test

const _UNSTABLE_RNG = r"\b(MersenneTwister|Xoshiro|TaskLocalRNG|default_rng|RandomDevice|seed!)\b"

# True when the call opening at `open` (index of its "(") has no comma at its own level, so
# it names no generator and draws from the default one: `randperm(n)`, `shuffle(x)`.
function _draws_from_default_rng(s::AbstractString, open::Int)
    depth = 0
    for c in SubString(s, open)
        c in ('(', '[', '{') && (depth += 1)
        c in (')', ']', '}') && (depth -= 1)
        c == ',' && depth == 1 && return false
        depth == 0 && return true
    end
    return false                      # the call continues on the next line
end

# A file is reported when a line calls `randperm` or `shuffle` without `StableRNG` on it and
# either the call names no generator or the file builds a version-dependent one. The order of
# uniforms, `sortperm(rand(rng, n))`, is a row order too: `rand` on a `MersenneTwister` differs
# between versions just as `randperm` does.
function _uses_unstable_fixture_rng(lines)
    code = filter(s -> !startswith(s, '#'), strip.(lines))
    unstable = any(s -> occursin(_UNSTABLE_RNG, s), code)
    return any(code) do s
        occursin("StableRNG", s) && return false
        unstable && occursin(r"\bsortperm\(\s*rand\(", s) && return true
        any(eachmatch(r"\b(randperm|shuffle)!?\s*\(", s)) do m
            unstable || _draws_from_default_rng(s, m.offset + ncodeunits(m.match) - 1)
        end
    end
end

function _fixture_rng_violators(dir::AbstractString)
    files = sort(filter(f -> occursin(r"^test_.*\.jl$", f) && f != basename(@__FILE__), readdir(dir)))
    return filter(f -> _uses_unstable_fixture_rng(readlines(joinpath(dir, f))), files)
end

# Among the files kept, three keep the `MersenneTwister` generator that wrote their committed data
# (test/fixtures/gap_close, test/fixtures/q2_stable) as a record of where the data came from; no
# test calls it. test_binomial_sd_regression.jl draws its data from `StableRNG` and uses
# `MersenneTwister(seed)` once, to repeat the draw `bootstrap_result` makes from that seed.
#
# test_binomial_animal_iid_sd_regression.jl and test_nb2_spatial_slope_sd_regression.jl still
# draw their data, row order included, from `MersenneTwister`: they were not migrated. On the
# `StableRNG` data they failed on some CPUs (Julia 1.13.5, OPENBLAS_CORETYPE=Haswell), so their
# data can still differ between Julia versions. Migrating them is open (refs #1378).
const _MERSENNE_TWISTER_KEPT = [
    "test_binomial_animal_iid_sd_regression.jl",
    "test_binomial_sd_regression.jl",
    "test_gap_close_q2.jl",
    "test_labelled_phylo_spatial_q2_sd.jl",
    "test_nb2_spatial_slope_sd_regression.jl",
    "test_phylo_spatial_q2_sd.jl",
]

@testset "#1378 fixture RNG guard" begin
    @test _fixture_rng_violators(@__DIR__) == _MERSENNE_TWISTER_KEPT
end

@testset "#1378 fixture RNG guard: what it reports" begin
    bad(s) = _uses_unstable_fixture_rng(split(s, '\n'))
    @test bad("rng = MersenneTwister(1)\nord = randperm(rng, n)")
    @test bad("rng = Random.Xoshiro(1)\nord = shuffle(rng, ids)")
    @test bad("Random.seed!(1)\nord = shuffle(ids)")
    @test bad("ord = randperm(length(y))")
    @test bad("shuffle!(level)")
    @test bad("perm(rng, n) = sortperm(rand(rng, n))\nord = perm(MersenneTwister(1), n)")
    @test !bad("rng = StableRNG(1)\nord = randperm(rng, n)")
    @test !bad("ord = randperm(StableRNG(3), length(y))")
    @test !bad("perm(rng, n) = sortperm(rand(rng, n))\nord = perm(StableRNG(1), n)")
    @test !bad("# MersenneTwister seed 1\nrng = StableRNG(1)\nord = shuffle(rng, repeat(1:p, inner = 3))")
end
