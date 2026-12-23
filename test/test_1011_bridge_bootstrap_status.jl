using DRModels
using Test

# #1011 item 3: the bootstrap status must not report `"bootstrap"` when too few
# refits survive (for example B = 199 with only two usable replicates).

@testset "#1011 bootstrap status requires enough retained refits" begin
    @test DRModels._bootstrap_status(2, 197, false) == "bootstrap_unavailable"
    @test DRModels._bootstrap_status(9, 10, false) == "bootstrap_unavailable"
    @test DRModels._bootstrap_status(98, 101, false) == "bootstrap_unavailable"
    @test DRModels._bootstrap_status(99, 100, false) == "bootstrap_incomplete"
    @test DRModels._bootstrap_status(10, 0, false) == "bootstrap"
    @test DRModels._bootstrap_status(12, 4, false) == "bootstrap_incomplete"
    @test DRModels._bootstrap_status(9, 0, true) == "bootstrap_unavailable"
    # Dropped refits are still reported when too few remain.
    st = @test_logs (:warn, r"dropping 197 of 199 refits") DRModels._finish_bootstrap_status(
        2, 197, String[])
    @test st == "bootstrap_unavailable"
end
