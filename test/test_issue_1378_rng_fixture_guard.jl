# refs #1378 — guard: fixture row orders must not use Julia-version-dependent RNG draws.
#
# `randperm` / `shuffle` on `MersenneTwister`, `Xoshiro`, or the default RNG can change
# between Julia versions and silently change test data. New tests should use `StableRNGs`
# or a fixed permutation (see test/README.md). This file lists known legacy call sites;
# shrink the set when migrating a file, and fail if a new file appears.
using Test

function _fixture_rng_violators(dir::AbstractString)
    violators = String[]
    for f in sort(filter(f -> occursin(r"^test_.*\.jl$", f), readdir(dir)))
        path = joinpath(dir, f)
        for line in eachline(path)
            s = strip(line)
            startswith(s, '#') && continue
            occursin(r"\b(randperm|shuffle)\s*\(", s) || continue
            occursin("StableRNG", s) && continue
            push!(violators, f)
            break
        end
    end
    return violators
end

# Migrated 2026-12-26 (refs #1378): allow-list for fixtures left on legacy RNG.
const _KNOWN_MT_FIXTURE_FILES = [
    "test_binomial_animal_iid_sd_regression.jl",
    "test_binomial_phylo_interaction_slope_sd.jl",
]

@testset "#1378 fixture RNG guard" begin
    found = _fixture_rng_violators(@__DIR__)
    @test sort(found) == sort(_KNOWN_MT_FIXTURE_FILES)
    extra = setdiff(found, _KNOWN_MT_FIXTURE_FILES)
    @test isempty(extra)
end