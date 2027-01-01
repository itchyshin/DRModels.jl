# test_j3_se_reference.jl -- #1073 lane J3: SEs from the exact gradient vs native drmTMB sdreport.
# One @testset per route, see j3_se_harness.jl for what each route is checked against.
include("j3_se_harness.jl")

function j3_data(route; numeric = Symbol[])
    c = j3_read_csv(route)
    return NamedTuple{Tuple(keys(c))}(Tuple(k in numeric ? j3_float(v) : v for (k, v) in c))
end

# Ordinary Laplace (#1091): the reported SEs come from the exact gradient and match the dense
# calculation to 1.5e-10 relative; second differences of the likelihood are 4e-8 to 5e-7 off.
j3_exact_se(fit, spec) =
    @test maximum(abs.(sqrt.(diag(vcov(fit))) ./ dense_laplace_se(fit.theta, spec) .- 1)) < 1e-8

@testset "J3: Hessian from the exact gradient vs drmTMB sdreport (#1073)" begin
    @testset "Poisson phylo (sparse_laplace_glmm.jl :619)" begin
        d = j3_data("poisson_phylo"; numeric = [:x, :y])
        fit = drm(bf(@formula(y ~ x + phylo(1 | species))), Poisson(); data = d,
                  tree = j3_tree("poisson_phylo"))
        C, tips = j3_cov("poisson_phylo"); sidx = [findfirst(==(s), tips) for s in d.species]
        spec = DenseSpec(2, hcat(ones(length(d.y)), d.x), indicator(sidx, length(tips)),
                         obs_poisson(d.y), prior_cov(C, 3))
        j3_check("poisson_phylo", fit; dense_se = th -> dense_laplace_se(th, spec))
    end
    @testset "NB2 phylo (:898)" begin
        d = j3_data("nb2_phylo"; numeric = [:x, :y])
        fit = drm(bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1)), NegBinomial2();
                  data = d, tree = j3_tree("nb2_phylo"))
        C, tips = j3_cov("nb2_phylo"); sidx = [findfirst(==(s), tips) for s in d.species]
        spec = DenseSpec(2, hcat(ones(length(d.y)), d.x), indicator(sidx, length(tips)),
                         obs_nb2(d.y, 3), prior_cov(C, 4))
        j3_check("nb2_phylo", fit; dense_se = th -> dense_laplace_se(th, spec))
    end
    @testset "NB2 phylo, covariate dispersion (:1091)" begin
        d = j3_data("nb2_phylo_hetero"; numeric = [:x, :y])
        fit = drm(bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ x)), NegBinomial2();
                  data = d, tree = j3_tree("nb2_phylo_hetero"))
        C, tips = j3_cov("nb2_phylo_hetero"); sidx = [findfirst(==(s), tips) for s in d.species]
        spec = DenseSpec(2, hcat(ones(length(d.y)), d.x), indicator(sidx, length(tips)),
                         obs_nb2_hetero(d.y, d.x, 3), prior_cov(C, 5))
        j3_check("nb2_phylo_hetero", fit; dense_se = th -> dense_laplace_se(th, spec))
    end
    @testset "Binomial phylo (:1244)" begin
        d = j3_data("binomial_phylo"; numeric = [:x, :succ, :fail])
        fit = drm(bf(@formula(cbind(succ, fail) ~ x + phylo(1 | species))), Binomial();
                  data = d, tree = j3_tree("binomial_phylo"))
        C, tips = j3_cov("binomial_phylo"); sidx = [findfirst(==(s), tips) for s in d.species]
        spec = DenseSpec(2, hcat(ones(length(d.x)), d.x), indicator(sidx, length(tips)),
                         obs_binomial(d.succ, d.succ .+ d.fail), prior_cov(C, 3))
        j3_check("binomial_phylo", fit; dense_se = th -> dense_laplace_se(th, spec))
    end
    @testset "Poisson crossed, two intercepts (:1851)" begin
        d = j3_data("poisson_crossed2"; numeric = [:x, :y])
        fit = drm(bf(@formula(y ~ x + (1 | a) + (1 | b))), Poisson(); data = d)
        ai, Ga = j3_levels(d.a); bi, Gb = j3_levels(d.b)
        spec = DenseSpec(2, hcat(ones(length(d.y)), d.x), hcat(indicator(ai, Ga), indicator(bi, Gb)),
                         obs_poisson(d.y), prior_iid([Ga, Gb], [3, 4]))
        j3_check("poisson_crossed2", fit; dense_se = th -> dense_laplace_se(th, spec))
    end
    @testset "Poisson crossed, three components (:2023)" begin
        d = j3_data("poisson_crossed3"; numeric = [:x, :y])
        fit = drm(bf(@formula(y ~ x + (1 | a) + (1 | b) + (1 | c))), Poisson(); data = d)
        ai, Ga = j3_levels(d.a); bi, Gb = j3_levels(d.b); ci, Gc = j3_levels(d.c)
        spec = DenseSpec(2, hcat(ones(length(d.y)), d.x),
                         hcat(indicator(ai, Ga), indicator(bi, Gb), indicator(ci, Gc)),
                         obs_poisson(d.y), prior_iid([Ga, Gb, Gc], [3, 4, 5]))
        j3_check("poisson_crossed3", fit; dense_se = th -> dense_laplace_se(th, spec))
    end
    @testset "Binomial crossed (:2997)" begin
        d = j3_data("binomial_crossed"; numeric = [:x, :succ, :fail])
        fit = drm(bf(@formula(cbind(succ, fail) ~ x + (1 | a) + (1 | b))), Binomial(); data = d)
        ai, Ga = j3_levels(d.a); bi, Gb = j3_levels(d.b)
        spec = DenseSpec(2, hcat(ones(length(d.x)), d.x), hcat(indicator(ai, Ga), indicator(bi, Gb)),
                         obs_binomial(d.succ, d.succ .+ d.fail), prior_iid([Ga, Gb], [3, 4]))
        j3_check("binomial_crossed", fit; dense_se = th -> dense_laplace_se(th, spec))
    end
    @testset "cumulative logit phylo (cumulative.jl :614)" begin
        d = j3_data("cumulative_phylo"; numeric = [:x])
        d = merge(d, (; y = parse.(Int, d.y)))
        fit = drm(bf(@formula(y ~ x + phylo(1 | species))), CumulativeLogit(); data = d,
                  tree = j3_tree("cumulative_phylo"))
        C, tips = j3_cov("cumulative_phylo"); sidx = [findfirst(==(s), tips) for s in d.species]
        # the cumulative model has NO intercept: eta = beta * x
        spec = DenseSpec(1, reshape(d.x, :, 1), indicator(sidx, length(tips)),
                         obs_cumlogit3(d.y, 2), prior_cov(C, 4))
        j3_check("cumulative_phylo", fit; dense_se = th -> dense_laplace_se(th, spec))
    end
    @testset "ordinary Laplace Poisson (ordinary_laplace.jl)" begin
        d = j3_data("ordinary_poisson"; numeric = [:x, :y])
        fit = drm(bf(@formula(y ~ x + (1 | g))), Poisson(); data = d, marginal = :Laplace)
        gi, Gg = j3_levels(d.g)
        spec = DenseSpec(2, hcat(ones(length(d.y)), d.x), indicator(gi, Gg), obs_poisson(d.y),
                         prior_iid([Gg], [3]))
        j3_check("ordinary_poisson", fit; dense_se = th -> dense_laplace_se(th, spec))
        j3_exact_se(fit, spec)
    end
    @testset "ordinary Laplace NB2 (ordinary_laplace.jl, scale kernel)" begin
        d = j3_data("ordinary_nb2"; numeric = [:x, :y])
        fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), NegBinomial2();
                  data = d, marginal = :Laplace)
        gi, Gg = j3_levels(d.g)
        spec = DenseSpec(2, hcat(ones(length(d.y)), d.x), indicator(gi, Gg), obs_nb2(d.y, 3),
                         prior_iid([Gg], [4]))
        j3_check("ordinary_nb2", fit; dense_se = th -> dense_laplace_se(th, spec))
        j3_exact_se(fit, spec)
    end
    # Gaussian phylo mean, ML and REML (location_only.jl), on simulated data and ape::carnivora.
    # theta has all four entries under REML too: the two mean SEs are the joint ones, as drmTMB's.
    for (route, response, covariate, method) in
        (("gaussian_phylo", :y, :x, :ML), ("carnivora_ml", :lSB, :lSW, :ML),
         ("carnivora_reml", :lSB, :lSW, :REML))
        @testset "Gaussian phylo mean, $method: $route" begin
            raw = j3_data(route; numeric = [response, covariate])
            d = (; y = raw[response], x = raw[covariate], species = raw.species)
            fit = drm(bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1)), Gaussian();
                      data = d, tree = j3_tree(route), method)
            C, tips = j3_cov(route); sidx = [findfirst(==(s), tips) for s in d.species]
            X = hcat(ones(length(d.y)), d.x)
            dense(t) = dense_gaussian_phylo_nll(t, d.y, X, C[sidx, sidx]; reml = method === :REML)
            dense_se(th) = sqrt.(diag(inv(Symmetric(ForwardDiff.hessian(dense, th)))))
            j3_check(route, fit; dense_se)
            # The stored score is exact at the optimum and away from it (refs #1091; under REML it
            # was a finite difference inside the optimiser and absent from the fit).
            for θ in (copy(fit.theta), fit.theta .+ [0.05, -0.02, 0.1, -0.08])
                g = zeros(4); fit.nllgrad(g, θ)
                @test g ≈ ForwardDiff.gradient(dense, θ) atol = 1e-6 rtol = 1e-7
            end
        end
    end
end
