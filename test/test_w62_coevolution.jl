module TestW62Coevolution

using DRModels, Test, LinearAlgebra, DelimitedFiles
include(joinpath(@__DIR__, "..", "tools", "DrmTMBCoevolution.jl"))
using .DrmTMBCoevolution: DrmTMBScale

const ROOT = joinpath(@__DIR__, "fixtures", "w62_coevolution")
const AXES = (:mu1, :mu2, :sigma1, :sigma2)
const RULE = DrmTMBScale()

function inputs()
    v, _ = readdlm(joinpath(ROOT, "data.tsv"), '\t'; header=true)
    data = (; taxon=String.(v[:, 1]), x=Float64.(v[:, 2]),
            height=Float64.(v[:, 3]), mass=Float64.(v[:, 4]))
    tree = read(joinpath(ROOT, "tree.nwk"), String)
    doubled = replace(tree, r":[0-9.eE+-]+" => s -> ":" * string(2 * parse(Float64, s[2:end])))
    phy = augmented_phy(tree)
    # Match the order in which the labels occur in the data, independently of the tree.
    order = [only(findall(==(label), phy.leaf_names)) for label in unique(data.taxon)]
    C = sigma_phy_dense(phy)[order, order]
    D = Diagonal(1 ./ sqrt.(diag(C)))
    return data, tree, doubled, D * C * D
end

function reference(provider)
    rows, header = readdlm(joinpath(ROOT, "reference.tsv"), '\t'; header=true)
    col = only(findall(==(provider), vec(header)))
    return Dict(String(row[1]) => Float64(row[col]) for row in eachrow(rows))
end

function check_report(fit, ref)
    native = deepcopy(coevolution_summary(fit))
    h = ref["multiplier"]
    vc = coevolution_vc(fit, RULE)
    s = coevolution_summary(fit, RULE)
    r = coevolution_cor(fit, RULE)
    @test fit.converged
    @test nobs(fit) == 216
    @test fit.loglik ≈ ref["logLik"] atol=5e-8 rtol=0
    @test vc.axes == s.axes == r.axes == AXES
    @test vc.cov == s.cov
    @test s.cov ≈ h * native.cov rtol=1e-12
    @test s.cor == r.cor == native.cor
    @test s.correlation == native.correlation
    @test s.covariance ≈ h * native.covariance rtol=1e-12
    @test s.pair == [(AXES[i], AXES[j]) for i in 1:3 for j in (i+1):4]
    @test s.cov == transpose(s.cov)
    @test all(iszero, s.cov[1:2, 3:4])
    @test all(iszero, s.cor[1:2, 3:4])
    @test diag(s.cor) == ones(4)
    for (i, a) in pairs(AXES)
        @test vc.variance[a] == s.variance[i] == vc.cov[i, i]
        @test vc.sd[a] == s.sd[i]
        @test vc.sd[a]^2 ≈ vc.variance[a] rtol=1e-14
        @test vc.sd[a] ≈ sqrt(h) * native.sd[i] rtol=1e-12
        # Independent optimizations differ slightly. A fixed tolerance in
        # branch units multiplies by h on the output scale. Also bound SDs
        # directly in the R units, independently of h.
        @test vc.variance[a] / h ≈ ref["variance.$a"] / h atol=2.5e-5 rtol=0
        @test vc.variance[a] ≈ ref["variance.$a"] atol=5e-5 rtol=0
        @test vc.sd[a] ≈ ref["sd.$a"] atol=2e-5 rtol=0
    end
    for (k, (a, b)) in pairs(s.pair)
        i, j = findfirst(==(a), AXES), findfirst(==(b), AXES)
        @test s.covariance[k] == vc.cov[i, j]
        @test s.covariance[k] ≈ ref["covariance.$a:$b"] atol=4e-5 rtol=0
        @test s.correlation[k] == r.cor[i, j]
        @test s.correlation[k] ≈ ref["correlation.$a:$b"] atol=4e-5 rtol=0
    end
    @test coevolution_summary(fit) == native
    @test fit.ranef.Sigma_a == native.cov
    @test coevolution_vc(fit).cov == native.cov
    @test coevolution_cor(fit).cor == native.cor
    @test coevolution_summary(fit, RULE) == s
    return s
end

@testset "Tree covariance needs a common tip variance" begin
    scale = DrmTMBCoevolution._multiplier
    phy = augmented_phy("((A:1,B:1):2,(C:2,D:2):1);")
    @test scale((; phy), :covariance) ≈ 3
    @test scale((; phy), :correlation) == 1
    @test scale((; phy=nothing, structured_type=:relmat), :covariance) == 1
    @test_throws ArgumentError scale((; phy), :unknown)
    @test_throws ArgumentError scale((; phy=nothing), :covariance)
    @test_throws ArgumentError scale((; phy=nothing, structured_type=:spatial), :covariance)
    uneven = augmented_phy("((A:1,B:2):2,(C:2,D:2):1);")
    @test_throws ArgumentError scale((; phy=uneven), :covariance)
end

@testset "drmTMB coevolution scale (#2039)" begin
    data, tree, doubled, K = inputs()
    phylo_model = bf(mu1=@formula(height ~ x + phylo(1 | location | taxon)),
                     mu2=@formula(mass ~ x + phylo(1 | location | taxon)),
                     sigma1=@formula(sigma1 ~ 1 + phylo(1 | scale | taxon)),
                     sigma2=@formula(sigma2 ~ 1 + phylo(1 | scale | taxon)))
    relmat_model = bf(mu1=@formula(height ~ x + relmat(1 | location | taxon)),
                      mu2=@formula(mass ~ x + relmat(1 | location | taxon)),
                      sigma1=@formula(sigma1 ~ 1 + relmat(1 | scale | taxon)),
                      sigma2=@formula(sigma2 ~ 1 + relmat(1 | scale | taxon)))
    control = (; q4_vcov=false, q4_f_reltol=1e-12, q4_g_tol=1e-7, q4_iterations=550)
    reports = Dict{String,NamedTuple}()
    fits = Dict{String,DrmFit}()
    for (provider, model, opts) in (("tree", phylo_model, (; tree)),
                                    ("doubled", phylo_model, (; tree=augmented_phy(doubled))),
                                    ("relmat", relmat_model, (; K)))
        @testset "$provider" begin
            fit = drm(model, Gaussian(); data, control..., opts...)
            fits[provider] = fit
            reports[provider] = check_report(fit, reference(provider))
            if provider == "relmat"
                @test reports[provider] == coevolution_summary(fit)
            elseif provider == "tree"
                @test coevolution_vc(fit).variance[:mu1] < 1.6
                @test reports[provider].variance[1] > 1.9
            end
        end
    end
    # Transfer a single fit to each provider. This checks the direction
    # of the scale change without relying on optimizer agreement.
    original = fits["tree"]
    beta, _ = DRModels.unpack_theta(original.ranef.prob, original.theta)
    # Compare fresh evaluations to each other. The stored optimizer value
    # is checked separately against R in check_report.
    baseline = DRModels.pack_theta(beta, coevolution_vc(original).cov)
    @test baseline ≈ original.theta rtol=1e-12
    nll = original.nll(baseline)
    @test nll ≈ -original.loglik atol=5e-8 rtol=0
    for provider in ("tree", "doubled", "relmat")
        fit = fits[provider]
        h = reference(provider)["multiplier"]
        transferred = DRModels.pack_theta(beta, reports["tree"].cov / h)
        @test fit.nll(transferred) ≈ nll atol=1e-8 rtol=0
        @test maximum(abs, reports[provider].cov - reports["tree"].cov) < 4e-5
        # Each fitted correlation is checked against R to 4e-5 above.
        @test maximum(abs, reports[provider].cor - reports["tree"].cor) < 2 * 4e-5
    end
    ordinary = drm(bf(@formula(height ~ x)), Gaussian(); data)
    for report in (coevolution_vc, coevolution_summary, coevolution_cor)
        @test_throws ErrorException report(ordinary, RULE)
    end
end

end
