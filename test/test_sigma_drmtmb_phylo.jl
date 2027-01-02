# #2023: drmTMB-rule conditional residual SDs of the split phylogenetic location-scale fit.
# Fixtures come from pinned drmTMB 99bb72f65: `scale_modes_r_99bb72f65.tsv` holds its
# sigma1/sigma2 species modes, and the two row means below are those of its `sigma(fit)`.
using DRModels, Test

@testset "sigma(fit; rule=:drmtmb) on the split phylogenetic fit (#2023)" begin
    dir = joinpath(@__DIR__, "fixtures", "sigma_drmtmb_2023")
    read_tsv(name) = [split(line, '\t') for line in readlines(joinpath(dir, name))[2:end]]
    rows = read_tsv("input.tsv")
    taxon = String[row[1] for row in rows]
    data = (; taxon,
            x=[parse(Float64, row[2]) for row in rows],
            height=[parse(Float64, row[3]) for row in rows],
            mass=[parse(Float64, row[4]) for row in rows])
    tree = read(joinpath(dir, "tree.nwk"), String)
    formula = bf(mu1=@formula(height ~ x + phylo(1 | location | taxon)),
                 mu2=@formula(mass ~ x + phylo(1 | location | taxon)),
                 sigma1=@formula(sigma1 ~ 1 + phylo(1 | scale | taxon)),
                 sigma2=@formula(sigma2 ~ 1 + phylo(1 | scale | taxon)))
    fit = drm(formula, Gaussian(); data, tree, q4_vcov=false, q4_f_reltol=1e-12,
              q4_g_tol=1e-7, q4_iterations=550)

    population = sigma(fit)
    conditional = sigma(fit; rule=:drmtmb)
    @test sigma(fit; rule=:native) == population
    @test conditional[:rho12] == population[:rho12]

    modes = Dict(String(r[3]) => parse(Float64, r[4])
                 for r in read_tsv("scale_modes_r_99bb72f65.tsv"))
    for (key, r_mean) in ((:sigma1, 0.4918709855), (:sigma2, 0.3646688791))
        # Row by row, so a wrong species-to-row mapping cannot pass on the mean alone.
        r_log_ratio = [modes["$key:$t"] for t in taxon]
        @test maximum(abs, log.(conditional[key] ./ population[key]) .- r_log_ratio) < 5e-5
        @test sum(conditional[key]) / length(taxon) ≈ r_mean atol=5e-6
    end

    @test_throws "rule must be" sigma(fit; rule=:other)
    fixed = drm(bf(@formula(height ~ x), @formula(sigma ~ 1)), Gaussian(); data)
    @test_throws "implemented only for" sigma(fixed; rule=:drmtmb)
    # Phylogenetic effects on mu1 and mu2 only (q=2): no species modes on the scales.
    q2 = drm(bf(mu1=@formula(height ~ x + phylo(1 | taxon)),
                mu2=@formula(mass ~ x + phylo(1 | taxon)),
                sigma1=@formula(sigma1 ~ 1), sigma2=@formula(sigma2 ~ 1),
                rho12=@formula(rho12 ~ 1)), Gaussian(); data, tree)
    @test q2.ranef.axes == (:mu1, :mu2)
    @test_throws ArgumentError sigma(q2; rule=:drmtmb)
    @test_throws "implemented only for" sigma(q2; rule=:drmtmb)
end
