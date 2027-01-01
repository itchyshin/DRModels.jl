module TestW21BDistributionFamilyGuard

using Test
using DRModels
import Distributions

const check_family = DRModels._check_family_object

function check_error(call, fragments...)
    err = try
        call()
    catch ex
        ex
    end
    @test err isa ArgumentError
    if err isa ArgumentError
        for fragment in fragments
            @test occursin(fragment, err.msg)
        end
    end
end

@testset "Distribution family markers" begin
    for (marker, custom) in (
        (Poisson(), Poisson(3)),
        (Gamma(), Gamma(2, 5)),
        (Beta(), Beta(2, 3)),
        (LogNormal(), LogNormal(1, 2)),
        (SkewNormal(), SkewNormal(1, 2, 3)),
        (Distributions.Binomial(), Distributions.Binomial(10, 0.3)),
    )
        @test check_family(marker) === nothing
        check_error(() -> check_family(custom), "would ignore", "Pass `$(nameof(typeof(marker)))()`")
    end
    check_error(() -> check_family(Distributions.Binomial(2, 0.5)), "cbind(successes, failures)")

    for marker in (Gaussian(), Student(), NegBinomial2(), DRModels.BetaBinomial(), DRModels.Binomial())
        @test check_family(marker) === nothing
    end
end

@testset "Unsupported distributions name the replacement" begin
    formula = bf(@formula(y ~ 1))
    for (fam, hint) in (
        (Distributions.Normal(), "Gaussian()"),
        (Distributions.Normal(1, 2), "Gaussian()"),
        (Distributions.Bernoulli(), "DRModels.Binomial()"),
        (Distributions.Bernoulli(0.3), "DRModels.Binomial()"),
        (Distributions.NegativeBinomial(), "NegBinomial2()"),
        (Distributions.NegativeBinomial(5, 0.5), "NegBinomial2()"),
        (Distributions.TDist(5), "Student()"),
        (Distributions.BetaBinomial(10, 2, 3), "DRModels.BetaBinomial()"),
        (Distributions.Exponential(), "DRModels family"),
    )
        name = "Distributions.$(nameof(typeof(fam)))"
        check_error(() -> check_family(fam), name, hint)
        check_error(() -> drm(formula, fam; data = (y = [0, 1],)), name, hint)
    end
end

@testset "Mixed family validation" begin
    @test check_family((Gaussian(), Poisson())) === nothing
    check_error(() -> check_family((Distributions.Normal(), Poisson())), "Gaussian()")
    check_error(() -> check_family((Gaussian(), Distributions.NegativeBinomial(5, 0.5))),
                "NegBinomial2()")
    check_error(() -> check_family((Gaussian(), Poisson(3))), "would ignore")

    form = bf(mu1 = @formula(y1 ~ 1), mu2 = @formula(y2 ~ 1),
              sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
              rho12 = @formula(rho12 ~ 1))
    data = (y1 = [0, 1], y2 = [1, 2])
    check_error(() -> drm(form, (Distributions.Normal(), Poisson()); data), "Gaussian()")
    check_error(() -> drm(form, Poisson(); data), "Poisson()", "BivariateDrmFormula")
end

end
