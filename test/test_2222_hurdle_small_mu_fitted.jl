using Test
using DRModels
using DRModels.StatsModels

@testset "#2222 hurdle/truncated Poisson and NB2 fitted means as mu -> 0" begin
    @testset "Hurdle Poisson with all positive counts equal to 1" begin
        for (N, nz) in ((200, 80), (2000, 800), (100, 1), (1000, 999))
            y = vcat(zeros(Int, nz), ones(Int, N - nz))
            fit = drm(bf(@formula(y ~ 1), @formula(hu ~ 1)), TruncatedPoisson(); data = (y = y,))
            expected = (N - nz) / N
            @test fit.converged
            @test all(isfinite, fitted(fit))
            @test isapprox(fitted(fit)[1], expected; atol = 1e-6, rtol = 1e-6)
        end
    end

    @testset "direct _mean_from_parameters limit as mu -> 0" begin
        for mu_val in (1e-6, 1e-10, 1e-16, 1e-25, 1e-66, 0.0)
            m_tp = DRModels._mean_from_parameters(TruncatedPoisson(), [mu_val], nothing, nothing, nothing)
            @test isfinite(m_tp[1])
            @test isapprox(m_tp[1], 1.0 + mu_val / 2; atol = 1e-12, rtol = 1e-12)

            m_hp = DRModels._mean_from_parameters(TruncatedPoisson(), [mu_val], nothing, nothing, [0.4])
            @test isapprox(m_hp[1], 0.6 * (1.0 + mu_val / 2); atol = 1e-12, rtol = 1e-12)

            # TruncatedNegBinomial2 and hurdle NB2
            for sig in (0.5, 2.0)
                s2 = sig^2
                expected_nb = 1.0 + (1.0 + s2) * mu_val / 2
                m_tnb = DRModels._mean_from_parameters(TruncatedNegBinomial2(), [mu_val], [sig], nothing, nothing)
                @test isfinite(m_tnb[1])
                @test isapprox(m_tnb[1], expected_nb; atol = 1e-11, rtol = 1e-11)

                m_hnb = DRModels._mean_from_parameters(TruncatedNegBinomial2(), [mu_val], [sig], nothing, [0.4])
                @test isapprox(m_hnb[1], 0.6 * expected_nb; atol = 1e-11, rtol = 1e-11)
            end
        end

        # Moderate and large mu remain accurate
        for mu_val in (0.1, 1.5, 10.0, 100.0)
            expected_tp = mu_val / (-expm1(-mu_val))
            m_tp = DRModels._mean_from_parameters(TruncatedPoisson(), [mu_val], nothing, nothing, nothing)
            @test isapprox(m_tp[1], expected_tp; rtol = 1e-14)

            sig = 0.8
            s2 = sig^2
            p0 = (1 + s2 * mu_val)^(-1 / s2)
            expected_tnb = mu_val / (1 - p0)
            m_tnb = DRModels._mean_from_parameters(TruncatedNegBinomial2(), [mu_val], [sig], nothing, nothing)
            @test isapprox(m_tnb[1], expected_tnb; rtol = 1e-13)
        end

        # Extreme overdispersion with tiny mu (s2 * mu = 1): limit is 1 / log(2)
        m_ext = DRModels._mean_from_parameters(TruncatedNegBinomial2(), [1e-10], [1e5], nothing, nothing)
        @test isapprox(m_ext[1], 1.0 / log(2.0); rtol = 1e-9)
    end

    @testset "Hurdle NB2 with all positive counts equal to 1" begin
        y = vcat(zeros(Int, 40), ones(Int, 60))
        fit = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1), @formula(hu ~ 1)),
                  TruncatedNegBinomial2(); data = (y = y,))
        @test all(isfinite, fitted(fit))
        @test isapprox(fitted(fit)[1], 0.6; atol = 1e-4, rtol = 1e-4)
    end
end
