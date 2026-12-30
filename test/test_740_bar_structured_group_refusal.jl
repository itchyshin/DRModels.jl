# A structured marker used as the group of a bar term, `(1 | p | phylo(g))`, on a
# route without that spelling used to fail with `type FunctionTerm has no field sym`
# (DRModels.jl#740). It must be refused by name.

using DRModels
using Test, Random

@testset "bar term grouped by a structured marker is refused by name (#740)" begin
    rng = MersenneTwister(740)
    phy = random_balanced_tree(8; branch_length = 0.25)
    species = repeat(1:8, inner = 10)
    x = randn(rng, 80)
    successes = Float64.(rand(rng, 0:10, 80))
    data = (; successes, failures = 10 .- successes, x, species)

    forms = (
        bf(@formula(cbind(successes, failures) ~ x + (1 | p | phylo(species))),
           @formula(sigma ~ 1 + (1 | p | phylo(species)))),
        bf(@formula(cbind(successes, failures) ~ x + (1 | p | phylo(species))), @formula(sigma ~ 1)),
        bf(@formula(cbind(successes, failures) ~ x), @formula(sigma ~ 1 + (1 | p | phylo(species)))),
        bf(@formula(cbind(successes, failures) ~ x + (1 | phylo(species))), @formula(sigma ~ 1)),
    )
    for f in forms
        err = try
            drm(f, BetaBinomial(); data = data, tree = phy, se = false)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        err isa ArgumentError && @test occursin("phylo(species)", err.msg) &&
                                       occursin("phylo(1 | group)", err.msg)
    end
end
