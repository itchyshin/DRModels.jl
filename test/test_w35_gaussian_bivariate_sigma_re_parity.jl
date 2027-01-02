using Test, DRModels

@testset "Bivariate sigma random effects need at least one repeated group" begin
    f = bf(mu1 = @formula(y1 ~ 1), mu2 = @formula(y2 ~ 1),
           sigma1 = @formula(sigma1 ~ 1 + (1 | p | g)),
           sigma2 = @formula(sigma2 ~ 1 + (1 | p | g)),
           rho12 = @formula(rho12 ~ 1))

    # A constant response stops the control case at the next check, before optimisation.
    function fit_error(g)
        data = (y1 = ones(6), y2 = [2., 5., 1., 4., 6., 3.], g = g)
        try
            drm(f, Gaussian(); data = data)
        catch err
            err isa ArgumentError || rethrow()
            return err.msg
        end
        return ""
    end

    msg = fit_error(collect(1:6))
    @test occursin("`g`", msg)
    @test occursin("only singleton groups", msg)
    @test occursin("fits the response `y1` exactly", fit_error([1, 2, 3, 4, 5, 1]))
end
