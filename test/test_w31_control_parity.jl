using Test
using DRModels

@testset "Wave 31 control validation" begin
    control = DRModels.DRMControl
    # R/control.R accepts whole numeric counts and distinguishes flags from numbers.
    @test control(multi_start = 2.0).multi_start === 2
    for bad in (true, false, 0.0, 1.5, Inf, NaN)
        @test_throws ArgumentError control(multi_start = bad)
    end
    @test_throws ArgumentError control(nothing, nothing, true, true, 1, 0.5)
    @test_throws ArgumentError control(nothing, nothing, 1, 1, 1, 0.5)

    # R rejects logical start values and logical likelihood weights before coercion.
    for flags in ([true, false], BitVector([true, false]))
        @test_throws ArgumentError control(start = flags)
        @test_throws ArgumentError control(nothing, flags, 1, true, 1, 0.5)
        @test_throws ArgumentError DRModels._check_prior_weights(flags)
    end
    @test control(start = [1, 0]).start == [1.0, 0.0]
    @test DRModels._check_prior_weights([1, 0]) == [1.0, 0.0]
    @test_throws ArgumentError control(nothing, [big"1e400"], 1, true, 1, 0.5)
end
