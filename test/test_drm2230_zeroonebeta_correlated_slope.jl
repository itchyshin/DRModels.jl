# ZeroOneBeta `(1 + x | id)` on the logit mean, with and without coefficient-specific SD
# formulas (twin of itchyshin/drmTMB#2230). See drm2230_helpers.jl.
include(joinpath(@__DIR__, "drm2230_helpers.jl"))

@testset "ZeroOneBeta correlated slope (drmTMB#2230)" begin
    fam = ZeroOneBeta()
    drm2230_parity("zero_one_beta", fam)
    drm2230_recovery("zero_one_beta", fam)
    drm2230_layout("zero_one_beta", fam)
    drm2230_refusals("zero_one_beta", fam)

    aux(lsigma) = (; lsigma = [lsigma], lzoi = [-2.0], lcoi = [-0.4])

    @testset "row weights" begin
        # Rows at 0 and 1 carry no information on the Beta mean.
        for y in (0.0, 1.0)
            @test DRModels._cslope_obs(fam, y, 0.3, aux(-1.0), 1)[2:4] == (0.0, 0.0, 0.0)
        end
        # The observed weight is the second derivative of the row's negative log density.
        for (y, eta) in ((0.2, 0.4), (0.97, -1.5))
            d2 = ForwardDiff.derivative(
                e -> ForwardDiff.derivative(v -> DRModels._cslope_obs(fam, y, v, aux(-1.0), 1)[1], e), eta)
            @test DRModels._cslope_obs(fam, y, eta, aux(-1.0), 1)[3] ≈ d2
        end
    end

    @testset "indefinite curvature falls back to Fisher weights and is flagged" begin
        # Two mirrored rows far from their linear predictors: the group gradient is zero at u = 0
        # and both observed weights are negative, so H_g there is indefinite.
        a, tiny = 3.0, 1e-9
        y, x = [1 - tiny, tiny], [1.0, 1.0]
        X = [reshape([-a, a], 2, 1), ones(2, 1), ones(2, 1), ones(2, 1)]
        nll = DRModels._CorrelatedSlopeNll(fam, y, x, X, (ones(1, 1), ones(1, 1)), (true, true),
                                           [[1, 2]], [k:k for k in 1:7])
        theta = [1.0, log(0.7), -2.0, -0.4, log(2.0), log(2.0), 0.5]
        eta0, ax, sds, rho = DRModels._cslope_unpack(nll, theta)
        _, _, _, hobs, hE = DRModels._cslope_group(fam, y, x, eta0, ax, [1, 2], sds[1][1], sds[2][1], rho, 0.0, 0.0)
        @test DRModels._cslope_obs(fam, y[1], eta0[1], ax, 1)[3] < 0
        @test DRModels._cslope_det(hobs) < 0                    # its log determinant does not exist
        @test DRModels._cslope_pd(hE)
        @test DRModels._cslope_curvature(hobs, hE) == (hE, DRModels._CSLOPE_FISHER)
        value, status, _ = DRModels._cslope_evaluate(nll, theta)
        @test isfinite(value)
        @test status == [DRModels._CSLOPE_FISHER]
        @test isfinite(nll(theta))
        @test all(isfinite, ForwardDiff.gradient(nll, theta))

        # One informative row more breaks the symmetry. The search starts where H_g is indefinite,
        # leaves that region, and ends at a proper mode with the observed curvature.
        y2, x2 = [y; 0.9], [x; 0.5]
        X2 = [[X[1]; 0.0;;], ones(3, 1), ones(3, 1), ones(3, 1)]
        nll2 = DRModels._CorrelatedSlopeNll(fam, y2, x2, X2, (ones(1, 1), ones(1, 1)), (true, true),
                                            [[1, 2, 3]], [k:k for k in 1:7])
        value2, status2, _ = DRModels._cslope_evaluate(nll2, theta)
        @test isfinite(value2)
        @test status2 == [DRModels._CSLOPE_OK]
    end

    @testset "quadrature nodes are not offered for the block" begin
        dat = DRM2230.data("zero_one_beta", "small")
        @test_throws ArgumentError drm(DRM2230.form("both"), fam; data = dat, nAGQ = 5)
    end
end
