module TestWave64PhyloInteraction
using DRModels, LinearAlgebra, Test
import Distributions

const tree1 = "((h1:1,h2:1):1,(h3:1,h4:1):1);"
const tree2 = "((p1:0.4,p2:0.4):0.3,(p3:0.4,p4:0.4):0.3);"
const group = Symbol("host:partner")

function fixture(name)
    lines = readlines(joinpath(@__DIR__, "fixtures", "w64_phylo_interaction", name * ".tsv"))
    columns = Tuple(Symbol.(split(first(lines), '\t')))
    [NamedTuple{columns}(Tuple(split(line, '\t'))) for line in lines[2:end]]
end
number(s) = parse(Float64, s)
function predictors(rows)
    (; host = String.(getproperty.(rows, :host)), partner = String.(getproperty.(rows, :partner)),
       x = number.(getproperty.(rows, :x)), z = number.(getproperty.(rows, :z)))
end

# Compute tree correlations from the known branches, independently of tree parsing.
function pair_correlations(h, p)
    function correlation(a, b, r)
        a == b && return 1.0
        clade(s) = s[2] in ('1', '2')
        clade(a) == clade(b) ? r : 0.0
    end
    correlation.(h, permutedims(h), 0.5) .* correlation.(p, permutedims(p), 3/7)
end

function check_gaussian(fit, data, loading, sd)
    h, p = data.host, data.partner
    K = pair_correlations(h, p)
    B = sd^2 .* K .* (loading * loading')
    b = coef(fit, :sigma)
    scale = length(b) == 1 ? fill(exp(b[1]), length(h)) : exp.(b[1] .+ b[2] .* data.z)
    F = cholesky(Symmetric(B + Diagonal(scale.^2)))
    mu = fitted(fit; re = :zero)
    r = data.y .- mu
    @test loglikelihood(fit) ≈ -0.5 * (length(h)*log(2π) + logdet(F) + dot(r, F \ r)) atol=1e-8
    @test fitted(fit) ≈ mu + B * (F \ r) atol=1e-8
end

# Reconstruct the joint score and the Laplace log determinant from the
# conditional response means. An accidental population prediction cannot pass.
function check_count(fit, data, eta, sd)
    pairs = collect(zip(data.host, data.partner))
    levels = sort(unique(pairs))
    Z = Float64.(pairs .== permutedims(levels))
    K = pair_correlations(first.(levels), last.(levels))
    Q = inv(Symmetric(sd^2 .* K))
    mu = fitted(fit)
    b = Z \ (log.(mu) - eta)
    @test Z * b ≈ log.(mu) - eta atol=1e-10
    if fit.family isa Poisson
        dist = Distributions.Poisson.(mu)
        score = data.y .- mu
        curvature = mu
    else
        r = exp(-2 * only(coef(fit, :sigma)))
        dist = Distributions.NegativeBinomial.(r, r ./ (r .+ mu))
        score = r .* (data.y .- mu) ./ (r .+ mu)
        curvature = (data.y .+ r) .* mu .* r ./ (r .+ mu).^2
    end
    @test Z' * score ≈ Q * b atol=1e-7
    H = Q + Z' * Diagonal(curvature) * Z
    joint = sum(Distributions.logpdf.(dist, data.y)) - dot(b, Q * b) / 2
    @test loglikelihood(fit) ≈ joint + (logdet(Q) - logdet(H)) / 2 atol=1e-7
end

@testset "Two-tree mean effects against drmTMB (#2080)" begin
    inputs, training, fresh = fixture.(("data", "fitted", "fresh"))
    intercept = @formula(y ~ x + phylo_interaction(1 | host:partner))
    forms = (varying = bf(intercept, @formula(sigma ~ z)),
             slope = bf(@formula(y ~ x + phylo_interaction(0 + x | host:partner)), @formula(sigma ~ 1)),
             poisson = bf(intercept), nb2 = bf(intercept, @formula(sigma ~ 1)))
    families = (varying = Gaussian(), slope = Gaussian(), poisson = Poisson(), nb2 = NegBinomial2())
    for ref in fixture("expected")
        @testset "$(ref.case) $(ref.model)" begin
            model = Symbol(ref.model)
            rows = filter(r -> r.case == ref.case, inputs)
            y = Union{Missing,Float64}[r[model] == "NA" ? missing : number(r[model]) for r in rows]
            data = (; predictors(rows)..., y)
            measured = findall(!ismissing, y)
            matches(r) = (r.case, r.model) == (ref.case, ref.model)
            observed, grid = filter(matches, training), filter(matches, fresh)
            @test getproperty.(rows[measured], :row) == getproperty.(observed, :row)
            fit = if model in (:poisson, :nb2) && ref.case == "subset"
                drm(forms[model]; family=families[model], data, tree1, tree2, se=false)
            else
                drm(forms[model], families[model]; data, tree1, tree2)
            end
            @test fit isa DrmFit
            @test nobs(fit) == parse(Int, ref.nobs) == length(measured)
            @test loglikelihood(fit) ≈ number(ref.loglik) atol=1e-6
            @test coef(fit, :mu) ≈ number.([ref.mu0, ref.mu_x]) atol=1e-6
            if model !== :poisson
                @test coef(fit, :sigma) ≈ number.(filter(!=("NA"), [ref.sigma0, ref.sigma_z])) atol=1e-6
            end
            sd = re_sd(fit)[group]
            @test sd ≈ number(ref.sd) atol=1e-6
            @test maximum(abs.(fitted(fit) .- number.(getproperty.(observed, :fitted)))) < 1e-6
            nd = predictors(grid)
            population = number.(getproperty.(grid, :predicted))
            @test maximum(abs.(predict(fit, nd) .- population)) < 1e-6
            predictions = predict_parameters(fit, nd)
            @test maximum(abs.(predictions[:mu] .- population)) < 1e-6
            if model === :varying
                @test predictions[:sigma] ≈ exp.(number(ref.sigma0) .+ number(ref.sigma_z) .* nd.z) atol=1e-6
            end
            @test maximum(abs.(predict(fit, (; nd.x, nd.z)) .- population)) < 1e-6
            d = (; predictors(rows[measured])..., y=Float64.(y[measured]))
            design = fit.formula.schema_cache[][:phylo_interaction]
            @test design.levels[design.index] == collect(zip(d.host, d.partner))
            @test design.K[design.index, design.index] ≈ pair_correlations(d.host, d.partner)
            @test design.loading == (model === :slope ? d.x : nothing)
            b = coef(fit, :mu)
            eta = b[1] .+ b[2] .* d.x
            shift = ranef(fit)[group][design.index]
            if families[model] isa Gaussian
                @test fitted(fit; re=:zero) ≈ eta
                @test fitted(fit) ≈ eta .+ shift .* (model === :slope ? d.x : 1)
                check_gaussian(fit, d, model === :slope ? d.x : ones(length(eta)), sd)
            else
                @test fitted(fit; re=:zero) ≈ exp.(eta)
                @test fitted(fit) ≈ exp.(eta .+ shift)
                @test DRModels.structured_conditional(fit).eta_re == shift
                check_count(fit, d, eta, sd)
            end
        end
    end
end

@testset "Index the measured pairs, including partially observed blocks" begin
    rows = filter(r -> r.case == "full", fixture("data"))
    d = predictors(rows)
    y = Union{Missing,Float64}[number(r.varying) for r in rows]
    y[1:3] .= missing                 # remove a whole pair
    y[11] = NaN
    x = Union{Missing,Float64}[d.x...]
    x[13] = missing
    host = Union{Missing,String}[d.host...]
    host[1] = "unused"               # absent from the tree, also unmeasured
    host[24] = missing
    data = (; y, x, host, d.partner)
    form = bf(@formula(y ~ x + phylo_interaction(1 | host & partner)))
    fit = drm(form; data, tree1=augmented_phy(tree1), tree2)
    measured = setdiff(1:48, [1, 2, 3, 11, 13, 24])
    clean = (; predictors(rows[measured])..., y=Float64.(y[measured]))
    design = fit.formula.schema_cache[][:phylo_interaction]
    @test size(design.K) == (15, 15)
    @test design.levels[design.index] == collect(zip(clean.host, clean.partner))
    @test nobs(fit) == length(measured)
    # drmTMB 58d51ecda (Gaussian ML, sigma ~ 1) on the same 42 complete rows.
    @test loglikelihood(fit) ≈ -8.002535354222225 atol=1e-6
    @test coef(fit, :mu) ≈ [0.37449719736098752, 0.38860002210920230] atol=1e-6
    @test only(coef(fit, :sigma)) ≈ -1.81811841174603583 atol=1e-6
    @test re_sd(fit)[group] ≈ 0.5571658182343637 atol=1e-6
    check_gaussian(fit, clean, ones(length(measured)), re_sd(fit)[group])
    # Neither the caller's columns nor the retained fit may be overwritten by a refit.
    earlier = copy(fitted(fit))
    refit = drm(form; family=Gaussian(), data=clean, tree1, tree2)
    @test loglikelihood(refit) ≈ loglikelihood(fit) atol=1e-9
    @test fitted(refit) ≈ earlier atol=1e-8
    @test fitted(fit) == earlier
    @test ismissing(data.host[24]) && !haskey(data, group)
end

@testset "Two-tree formula dispatch and safeguards" begin
    data = (; host=["h1","h2","h3","h4"], partner=["p1","p2","p3","p4"],
              x=[1.0, 0.0, -1.0, 0.5], y=[1.0, 2.0, 3.0, 4.0])
    f = bf(@formula(y ~ x + phylo_interaction(1 | host:partner)))
    slope = bf(@formula(y ~ x + phylo_interaction(0 + x | host:partner)))
    @test_throws ArgumentError drm(f; data, tree1, tree2, REML=true)
    @test_throws ArgumentError drm(f, Gaussian(); data, tree1, tree2, method=:REML)
    @test_throws ArgumentError drm(f; data, tree1)
    @test_throws ArgumentError drm(f; data, tree1=tree2, tree2=tree1)
    @test_throws ArgumentError drm(f; data, tree1="((h1:1,h2:2):1,(h3:1,h4:1):1);", tree2)
    @test_throws ArgumentError drm(f; data=(;data.host, data.x, data.y), tree1, tree2)
    @test_throws ArgumentError drm(f; data=merge(data, (;host=fill("h1",4))), tree1, tree2)
    @test_throws ArgumentError drm(f; data=merge(data, (;partner=["p1","p2"])), tree1, tree2)
    @test_throws ArgumentError drm(f; data=merge(data, (;y=fill(missing,4))), tree1, tree2)
    @test_throws ArgumentError drm(f; data=merge(data, NamedTuple{(group,)}((1:4,))), tree1, tree2)
    @test_throws ArgumentError drm(f; data, tree1, tree2, weights=ones(4))
    @test_throws ArgumentError drm(slope, Poisson(); data, tree1, tree2)
    @test_throws ArgumentError drm(slope; data=merge(data, (;x=zeros(4))), tree1, tree2)
    @test_throws ArgumentError drm(slope; data=merge(data, (;x=fill("z",4))), tree1, tree2)
    @test_throws ArgumentError drm(slope; data=merge(data, (;y=[Inf,1,1,1])), tree1, tree2)
    @test_throws ArgumentError drm(bf(@formula(y ~ x + phylo_interaction(1 | host:host)));
                                    data, tree1, tree2)
    @test_throws ArgumentError drm(bf(@formula(y ~ x + phylo_interaction(1 | host:partner) +
                                               phylo_interaction(1 | partner:host)));
                                    data, tree1, tree2)
    @test bf(@formula(y ~ x + z)) isa DrmFormula
    @test bf(@formula(y ~ x + relmat(1 | host))) isa DrmFormula
    legacy = bf(@formula(cbind(y, failures) ~ 1 + phylo_interaction(0 + x | host & partner)),
                @formula(sd(pair, phylogenetic_interaction, coef(x)) ~ z))
    @test legacy isa DrmFormula
    @test only(DRModels._sd_target_parts(legacy)).target.member === :x
end
end
