using DRModels
using Test

@testset "Gaussian relatedness with an ordinary bar checks both triangles" begin
    data = (y = [0.2, 1.1, -0.3, 0.7, 1.8, 0.1, -0.1, 0.6, -0.4],
            id = repeat(1:3, outer = 3), h = repeat(1:3, inner = 3))
    rel = bf(@formula(y ~ 1 + relmat(1 | id) + (1 | h)), @formula(sigma ~ 1))
    ani = bf(@formula(y ~ 1 + animal(1 | id) + (1 | h)), @formula(sigma ~ 1))

    # Either triangle alone defines a positive definite matrix. Factoring
    # the marginal covariance cannot substitute for checking the input.
    K = [1.0 0.0 0.0; 0.25 1.0 0.0; 0.0 0.0 1.0]
    for (formula, kwargs) in ((rel, (; K = K)), (ani, (; A = copy(K'))))
        err = try
            drm(formula, Gaussian(); data = data, kwargs...)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        if err isa ArgumentError
            @test occursin("`id`", err.msg)
            @test occursin("not symmetric", err.msg)
        end
    end

    # Roundoff and exact duplicate rows remain valid for the symmetry check.
    near = [1.0 0.25; (0.25 + eps(Float64)) 1.0]
    @test DRModels._checked_relmat_symmetric(near, :id) == near
    @test DRModels._checked_relmat_symmetric(ones(2, 2), :id) == ones(2, 2)
end
