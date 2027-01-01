using DRModels
using Test

@testset "W31 temporal parity" begin
    @testset "HOMTOEP pools signed zero across series" begin
        tt = (structure = :homtoep, group = :id, time = :time)
        data = (id = repeat(1:3, inner = 3),
                time = [0.0, 1, 2, -0.0, 1, 2, 0.0, 1, 2])
        layout = DRModels._temporal_layout(tt, data; has_ordinary = false)
        @test isequal(layout.occasions, [0.0, 1.0, 2.0])
    end

    @testset "AR1 preserves subnormal innovation variance" begin
        expected = Float64(inv(cosh(BigFloat(360))^2))
        for θ in (-360.0, 360.0)
            _, fraction = DRModels._temporal_transition(:ar1, θ, 1)
            @test fraction > 0
            @test fraction ≈ expected rtol = 1e-10
        end
    end
end
