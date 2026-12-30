using DRModels
using Test

@testset "phylo_interaction requires two observed levels per partner" begin
    single = ones(1, 1)
    three = [1.0 0.4 0.1; 0.4 1.0 0.1; 0.1 0.1 1.0]
    y = [0.5, -1.0, 0.8]
    X = ones(3, 1)
    for (A, B) in ((single, three), (three, single))
        @test_throws r"at least two observed levels in each partner clade" fit_phylo_interaction(y, X, A, B)
    end
end
