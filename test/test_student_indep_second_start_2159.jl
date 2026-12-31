# refs #2159: `Student()` with an independent random slope stopped at slope SD = 0, with the
# log-likelihood of the no-random-effect fit, on near-Gaussian data. When the first fit is not
# `:converged`, the fit now also tries a second start and keeps the higher likelihood. Data and
# reference values (drmTMB 0.7.0): fixtures/student_indep_start_2159/gen_ref.R; o302.csv comes from
# gen_outlier.jl, d155.csv and bad112.csv from gen_d155.jl.
using DRModels, Test, DelimitedFiles

function _data_2159(tag)
    m = readdlm(joinpath(@__DIR__, "fixtures", "student_indep_start_2159", "$tag.csv"), ',';
                header = true)[1]
    return (x = Float64.(m[:, 1]), g = String.(m[:, 2]), y = Float64.(m[:, 3]))
end

@testset "#2159 Student independent slope: second start" begin
    form = bf(@formula(y ~ x + (0 + x | g)), @formula(sigma ~ 1), @formula(nu ~ 1))
    # (seed, drmTMB logLik, drmTMB slope SD); one start gave -252.6596 and -258.8875
    @testset "seed $seed" for (seed, ll, sd) in ((505, -252.343439, exp(-1.9433)),
                                                  (526, -258.600257, exp(-2.03686)))
        fit = drm(form, Student(); data = _data_2159("s$seed"))
        @test loglik(fit) ≈ ll atol = 1e-3
        @test exp(only(coef(fit, :resd))) ≈ sd rtol = 2e-2
    end
    # Outlier data where the first start wins: the second start alone stops at slope SD = 0
    # (-236.5375). The fit still reports `:boundary` here (nu runs to 2).
    @testset "first start wins" begin
        fit = drm(form, Student(); data = _data_2159("o302"))
        @test loglik(fit) ≈ -186.740614 atol = 1e-3
        @test exp(only(coef(fit, :resd))) ≈ exp(-0.778627) rtol = 2e-2
    end
    # A second start ends higher on the Laplace value here, with `nu` coefficients in the thousands
    # and a lower exact (quadrature) likelihood. A converged first start is kept: on bad112 (d155
    # with y jittered) that degenerate point's pseudo-inverse covariance reads as `:converged` too.
    # (data, drmTMB logLik, drmTMB `nu` coefficients)
    @testset "converged first start is kept: $tag" for (tag, ll, nu) in (
            ("d155", -195.989045, [1.235, 0.434]), ("bad112", -195.651362, [1.287, 0.373]))
        m = readdlm(joinpath(@__DIR__, "fixtures", "student_indep_start_2159", "$tag.csv"), ',';
                    header = true)[1]
        data = (x = Float64.(m[:, 1]), g = String.(m[:, 2]), w = Float64.(m[:, 3]),
                y = Float64.(m[:, 4]))
        fit = drm(bf(@formula(y ~ x + (0 + x | g)), @formula(sigma ~ w), @formula(nu ~ w)),
                  Student(); data = data)
        @test is_converged(fit)
        @test all(isfinite, vcov(fit))
        @test loglik(fit) ≈ ll atol = 1e-3
        @test coef(fit, :nu) ≈ nu atol = 2e-3
    end
end
