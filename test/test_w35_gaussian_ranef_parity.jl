using Test
using DRModels

@testset "Random-effect grouping follows drmTMB for signed zero" begin
    # factor(c(-0, 1, 0, 1, -0)) has two levels in R.
    for T in (Float32, Float64)
        labels = T[-0.0, 1, 0.0, 1, -0.0]
        idx, groups = DRModels._group_index(labels)
        @test groups == 2
        @test idx == [1, 2, 1, 2, 1]
        @test signbit(labels[1])
    end
    @test DRModels._group_index(["-0", "0", "-0"]) == ([1, 2, 1], 2)
end
