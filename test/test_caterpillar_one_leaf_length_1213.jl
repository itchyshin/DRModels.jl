using DRModels
using Test

# random_caterpillar_tree(1) builds its one-leaf tree directly instead of going
# through make_phy, so it skipped make_phy's branch-length check: 0 gave an
# Inf precision, a negative length gave a negative precision, and NaN/Inf
# passed through. It must refuse them as every p >= 2 tree already does.
@testset "random_caterpillar_tree(1) checks branch_length" begin
    for b in (0.0, -0.1, NaN, Inf)
        err = try
            random_caterpillar_tree(1; branch_length = b)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test err !== nothing && occursin("must be finite and > 0", sprint(showerror, err))
    end
    phy = random_caterpillar_tree(1; branch_length = 0.1)
    @test Matrix(phy.Q_topology) == fill(10.0, 1, 1)
    @test_throws ArgumentError random_caterpillar_tree(4; branch_length = 0.0)
end
