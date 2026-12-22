# fitted_distribution against the committed drmTMB 0.7.0 bridge-minus-term
# coefficients. The Gaussian mean and log-scale are the recorded values; the
# per-row normal is the distribution drmTMB's fitted_distribution documents
# for this family. No drmTMB source is used.
using DRModels
using Test
using TOML
using DelimitedFiles
using Distributions: Normal, cdf, pdf
using Random

const _FD_FIX = joinpath(@__DIR__, "parity", "fixtures", "bridge-minus-term")

function _fd_fixture()
    expected = TOML.parsefile(joinpath(_FD_FIX, "expected.toml"))
    raw, hdr = readdlm(joinpath(_FD_FIX, "data.csv"), ',', Any; header = true)
    cols = String.(vec(hdr))
    data = NamedTuple{Tuple(Symbol.(cols))}(Tuple(Float64.(raw[:, j]) for j in eachindex(cols)))
    coefs = expected["coef"]
    mu = coefs["mu_(Intercept)"] .+ coefs["mu_x"] .* data.x
    sigma = fill(exp(coefs["sigma_(Intercept)"]), length(data.y))
    return data, mu, sigma
end

@testset "fitted_distribution matches the drmTMB Gaussian coefficients (#1699)" begin
    data, mu_r, sigma_r = _fd_fixture()
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = data)
    fd = fitted_distribution(fit)
    @test fd.model_type == "gaussian"
    @test fd.status == "reference"
    @test fd.discrete == false
    @test fd.has_atom == false
    @test isempty(fd.atoms)
    @test fd.params.mu ≈ mu_r atol = 1e-6
    @test fd.params.sigma ≈ sigma_r atol = 1e-6
    # The density is O(1), so a 1e-6 coefficient residual moves p and d by
    # about 1e-6. The recorded coefficients are the drmTMB reference.
    @test fd.p(data.y) ≈ cdf.(Normal.(mu_r, sigma_r), data.y) atol = 1e-6
    @test fd.d(data.y) ≈ pdf.(Normal.(mu_r, sigma_r), data.y) atol = 1e-6
    @test fd.p(data.y; lower_tail = false) ≈ 1 .- cdf.(Normal.(mu_r, sigma_r), data.y) atol = 1e-6
    @test fd.p(data.y) ≈ cdf.(Normal.(fd.params.mu, fd.params.sigma), data.y) atol = 1e-12
    nd = (y = data.y[1:2], x = data.x[1:2], z = data.z[1:2])
    fd2 = fitted_distribution(fit, nd)
    @test fd2.params.mu ≈ mu_r[1:2] atol = 1e-6
    @test fd2.params.sigma ≈ sigma_r[1:2] atol = 1e-6
    @test_throws ArgumentError fitted_distribution(fit, nothing, 1)
    y = [0, 1, 2, 1, 0]
    x = [-1.0, -0.5, 0.0, 0.5, 1.0]
    pois = drm(bf(@formula(y ~ x)), Poisson(); data = (; y, x))
    @test_throws ArgumentError fitted_distribution(pois)
end

# The stored rows of these fits are conditional means, or sqrt(v + sigma^2), so they would
# not match the population values computed for `newdata`.
@testset "fitted_distribution refuses random-effect, structured and meta_V fits" begin
    Random.seed!(1699)
    phy = random_balanced_tree(16; branch_length = 0.25)
    g = repeat(1:16, inner = 4)
    n = length(g)
    x = randn(n)
    v = fill(0.05, n)
    y = 0.3 .+ 0.5 .* x .+ 0.6 .* randn(16)[g] .+ 0.5 .* randn(n)
    data = (; y, x, g, v)
    s1 = @formula(sigma ~ 1)
    fits = (
        drm(bf(@formula(y ~ x + (1 | g)), s1), Gaussian(); data),
        drm(bf(@formula(y ~ x + phylo(1 | g)), s1), Gaussian(); data, tree = phy),
        drm(bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | g))), Gaussian(); data),
        drm(bf(@formula(y ~ x + meta_V(v)), s1), Gaussian(); data),
    )
    for (fit, what) in zip(fits, ("term on `mu`", "term on `mu`", "term on `sigma`", "meta_V"))
        for nd in (nothing, data)
            err = try; fitted_distribution(fit, nd); nothing; catch e; e; end
            @test err isa ArgumentError
            @test occursin(what, sprint(showerror, err))
        end
    end
end
