using DRModels
using Test

# #1011 item 3: bridge bootstrap status must not report `"bootstrap"` when too few
# refits survive (e.g. B = 199 with only two converged replicates).

@testset "#1011 bootstrap status requires enough retained refits" begin
    @test DRModels._bootstrap_status(2, 197, false) == "bootstrap_unavailable"
    @test DRModels._bootstrap_status(9, 10, false) == "bootstrap_unavailable"
    @test DRModels._bootstrap_status(10, 0, false) == "bootstrap"
    @test DRModels._bootstrap_status(12, 4, false) == "bootstrap_incomplete"
    @test DRModels._bootstrap_status(1, 0, false) == "bootstrap_unavailable"
end