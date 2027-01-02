module Test2138PhyloPenaltySweep

using Test, DRModels

tree = "(((a:0.5,b:0.5):0.25,(c:0.5,d:0.5):0.25):0.25,((e:0.5,f:0.5):0.25,(g:0.5,h:0.5):0.25):0.25);"
i = 1:96
g = repeat(1:8, inner = 12)
x = cos.(0.47 .* i)
u = [-1.0, -0.6, 0.3, 0.8, -0.3, 0.5, 0.1, 1.2][g]
y = @. 0.2 + 0.5*x + u + exp(-0.6 + 0.45*u + 0.2*cos(2*g)) * (sin(1.25*i) + cos(2.12*i))
data = (; y, x, species = string.(collect('a':'h'))[g])
form = bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1 + phylo(1 | species)))

# Totoro, drmTMB main 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b, pkgload::load_all().
# Same data, ape::read.tree and bf(y ~ x + phylo(1 | species, tree = tree),
# sigma ~ 1 + phylo(1 | species, tree = tree)). R's rho_phylo uses
# 0.999999*tanh(eta), while Julia penalizes atanh(rho) directly.
@testset "drmTMB coupled Gaussian sweep, including repeated scales" begin
    cs = [0.5, 0.25, 0.5, 1.0]
    # drm_phylo_penalty_sweep(form, d, cor_sd = c(0.5, 0.25, 0.5, 1))
    ll = [-100.91567785896989, -102.93440234776055, -100.91567785896989, -99.19625859673481]
    rho = [0.6707908235148018, 0.2903281764576987, 0.6707908235148018, 0.9120721851417188]
    sw = drm_phylo_penalty_sweep(form, data; tree, cor_sd = cs, compat = :drmtmb)
    @test sw.fit_names == ["cor_sd=0.5", "cor_sd=0.25", "cor_sd=0.5", "cor_sd=1"]
    @test length(sw.summary) == length(sw.fits) == length(cs)
    @test sw.fits[1] !== sw.fits[3]
    for (j, row) in enumerate(sw.summary)
        fit = sw.fits[j]
        @test keys(row) == (:cor_sd, :convergence, :pdHess, :logLik, :error)
        @test row.cor_sd == fit.penalty.cor_sd == cs[j]
        @test row.logLik == loglik(fit)
        @test row.logLik ≈ ll[j] atol = 2e-5
        @test only(fit.scales[:lambda_cor]) ≈ rho[j] atol = 2e-6
        @test row.pdHess === true
        @test ismissing(row.error)
        @test fit.converged # R returned convergence = 0 throughout.
        @test ismissing(row.convergence) # DrmFit has no numeric optimizer code.
    end

    # Multiplying R's edge lengths by two leaves the default sweep unchanged.
    tall = replace(tree, ":0.5" => ":1.0", ":0.25" => ":0.5")
    defaults = drm_phylo_penalty_sweep(form; data, tree = tall, compat = :drmtmb)
    @test [r.cor_sd for r in defaults.summary] == [0.25, 0.5, 1.0]
    @test all(isapprox.(getproperty.(defaults.summary, :logLik), ll[[2, 1, 4]]; atol = 2e-5))

    # drm_phylo_penalty_sweep(form, d, gaussian(), 0.4, 0.8, 0.1, drm_control(se = FALSE))
    single = drm_phylo_penalty_sweep(form, data, Gaussian(), 0.4, 0.8, 0.1,
                                     DRMControl(se = false); tree, compat = :drmtmb)
    @test only(single.summary).logLik ≈ -101.6151949546914 atol = 2e-5
    @test only(single.summary).pdHess === false
end

@testset "sweep call forms and refusals" begin
    opts = (; data, tree, cor_sd = [0.5])
    native = drm_phylo_penalty_sweep(form, Gaussian(); opts...)
    @test drm_phylo_penalty_sweep(form; opts...).summary == native.summary
    @test drm_phylo_penalty_sweep(form; opts..., family = Gaussian()).summary == native.summary
    @test drm_phylo_penalty_sweep(form, data, Gaussian(); tree, cor_sd = 0.5).summary == native.summary
    for bad in (true, [true], nothing, "0.5", [missing], [Inf], [NaN], [0.0], [-1], Float64[])
        @test_throws ArgumentError drm_phylo_penalty_sweep(form; data, tree, cor_sd = bad, compat = :drmtmb)
    end
    uneven = replace(tree, "a:0.5" => "a:0.25")
    @test_throws "ultrametric" drm_phylo_penalty_sweep(form, data; tree = uneven, compat = :drmtmb)
    location = bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1))
    @test_throws PhyloCorPenaltyNeedsTwoSD drm_phylo_penalty_sweep(location, data; tree, compat = :drmtmb)
end

@testset "sweep rejects invalid arguments before fitting" begin
    @test_throws ArgumentError drm_phylo_penalty_sweep(form; data, tree, compat = :unknown)
    @test_throws ArgumentError drm_phylo_penalty_sweep(form, Gaussian(); data, family = Gaussian(), tree)
    @test_throws ArgumentError drm_phylo_penalty_sweep(form; data, tree, cor_sd = missing)
    @test_throws ArgumentError drm_phylo_penalty_sweep(form; data, tree, sd_u = true)
    @test_throws ArgumentError drm_phylo_penalty_sweep(form; data, tree, sd_alpha = "0.1")
end

end
