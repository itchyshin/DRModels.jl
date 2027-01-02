using Test
using DRModels

@testset "Ordinary bivariate covariance labels follow drmTMB" begin
    for axes in ((:mu1, :mu2), (:sigma1, :sigma2))
        paired(term) = Dict(axis => term for axis in axes)
        for term in ((@formula(y ~ (1 | rho12 | g))).rhs,
                     (@formula(y ~ (1 | sigma1 | g))).rhs,
                     (@formula(y ~ (1 | shape | g))).rhs)
            @test_throws ArgumentError DRModels._extract_ordinary_biv_re(paired(term), axes)
        end

        # Only the block label is reserved. A grouping column may share a parameter name.
        valid = (@formula(y ~ (1 | p | rho12))).rhs
        _, spec = DRModels._extract_ordinary_biv_re(paired(valid), axes)
        @test spec == (:p, :rho12)
    end
end
