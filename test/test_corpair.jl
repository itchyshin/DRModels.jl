using DRModels, Test, LinearAlgebra, DelimitedFiles

# Inputs from the experimental Gaussian examples (afa37963). Refit on Totoro
# with pkgload::load_all() at drmTMB main 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b,
# biv_gaussian(), eval.max = iter.max = 800. All fits converged with pdHess.
@testset "Gaussian corpair" begin
    dir = joinpath(@__DIR__, "fixtures", "corpair")
    raw = first(readdlm(joinpath(dir, "group.tsv"), '\t'; header=true))
    data = (id=Int.(raw[:, 1]), x=raw[:, 2], ecology=raw[:, 3], y1=raw[:, 4], y2=raw[:, 5])
    form = bf(mu1=@formula(y1 ~ x + (1 | p | id)), mu2=@formula(y2 ~ x + (1 | p | id)))
    pair = corpair(@formula(id ~ ecology); block=:p)
    fit = drm(form, Gaussian(); data, corpair=pair)
    @test loglikelihood(fit) ≈ -475.5694521733439 atol=1e-7 rtol=0
    @test nobs(fit) == 350
    @test dof(fit) == 11
    @test is_converged(fit; include_hessian=true)
    @test isposdef(Symmetric(vcov(fit)))
    @test coef(fit)[5:9] ≈ [-1.100155468019296, -0.8799981867329928, 0.2122822641983393,
                           log(0.6397238846111308), log(0.8097617673907712)] atol=1e-6 rtol=0
    @test length(coefnames(fit)) == dof(fit)
    @test all(≈(0.999999 * tanh(0.2122822641983393); atol=1e-6, rtol=0), predict(fit; dpar=:rho12))
    @test predict(fit, (x=[0.0, 1.0],); dpar=:mu1) ≈
        [0.1807004711182231, 0.1807004711182231 + 0.4015627815321205] atol=1e-6 rtol=0
    @test coef(fit; dpar=:corpair) ≈ [0.2558418050756427, 1.2564165324133516] atol=1e-6 rtol=0
    @test predict(fit; dpar=:corpair, newdata=(ecology=[0.1, 1.5],)) ≈
        [0.3639950696084260, 0.9727177961230887] atol=1e-6 rtol=0
    ci = confint(fit; parm=:corpair)
    @test ci.lower ≈ [0.02311533246431344, 0.9120035090053482] atol=1e-6 rtol=0
    @test ci.upper ≈ [0.488568277686972, 1.600829555821355] atol=1e-6 rtol=0

    # Columns are predict(fit, dpar=target) and the two ranef(fit,"mu") latent
    # coordinates. Transform with the fitted SDs and each group's own rho
    # as in the likelihood. The R report in drmTMB #2218 used a constant rho.
    reference = [
        -0.9258880628591 -0.353482492082642 -0.27976086493394
        -0.917684337169594 -0.908828342075059 0.0819244688593877
        -0.908615600344276 -0.0153296947054854 0.314391888257148
        -0.898600587072786 0.00827499625148779 -0.226509325499092
        -0.887552670665079 1.21469149880998 -1.7809329626399
        -0.875380044075923 0.676357664396039 0.120291074525137
        -0.861986056688893 -0.476033617886698 0.61927727183788
        -0.847269739096116 -0.931059669369104 -0.317489856035874
        -0.83112655023941 -0.191792613073955 -1.16064504598151
        -0.813449382212517 -0.174291004846929 0.96810178483968
        -0.794129857207416 0.751818364272355 0.536159014434066
        -0.773059947876254 0.506348941698839 -0.572146765098983
        -0.75013394607205 -0.836465708560354 1.01422903258088
        -0.725250794819903 0.912869596773353 0.8037001781172
        -0.698316783831034 -2.58765658631771 0.438808822643385
        -0.669248589478223 -1.99811565880985 -2.64391555416026
        -0.637976615823233 0.454635359485888 -1.91966734821875
        -0.604448564460228 -0.540371272803687 0.584774134871387
        -0.568633128733052 -0.283646508150857 -0.0485317752430505
        -0.530523674237333 0.318561837176632 0.949618507458283
        -0.490141735248681 0.859557410392751 -0.418204106105713
        -0.447540129457537 1.25788322914381 -1.06654065271995
        -0.402805475348934 0.567336661159079 0.685489117266098
        -0.35605989209606 1.91294528418593 0.626482790212537
        -0.307461674819382 -0.375817083044475 -1.04394580483498
        -0.257204771154853 -1.21496177657378 0.480200819543185
        -0.205516938950503 0.926013125018901 -1.15708187127566
        -0.152656537654574 -0.646616606852745 -1.20740001956947
        -0.0989079927829551 0.426224680289799 -0.572629254561667
        -0.0445760662958134 -0.390812072562587 1.99518942079779
        0.0100208436262098 0.61766912294735 -0.334586290389252
        0.064558072144469 0.609989551647606 -1.71717487969335
        0.118712369808959 -0.502459474819738 1.22181343445657
        0.172169513760904 -0.66206818331389 2.36245022943109
        0.224631470793316 1.36205172479499 -0.945932595734879
        0.275822772730469 1.19202674817938 -1.08940039386441
        0.325495829278388 1.74982144907531 1.50891569176043
        0.373434987155523 -0.775367379061049 -0.733410455084629
        0.419459237161326 -0.687640385636359 0.0849183982542223
        0.463423562865923 -0.306265370578707 0.693029428702087
        0.505219006998047 0.646510370100328 -0.199887802310683
        0.544771597832568 -0.0130263508560249 0.346140272018183
        0.582040324204308 1.75453904985066 -1.17052384643623
        0.617014373290016 0.326191158290222 0.814871577441011
        0.649709851489844 -0.814530540546392 1.04515914832404
        0.680166198799565 0.473297365554201 -0.106459219726718
        0.708442485130533 -0.804557320038416 1.37228041963201
        0.734613747470317 -0.505485517623119 -0.153024223853372
        0.758767493620039 -0.517602436673142 1.94266691052242
        0.781000464845456 -1.89891471831382 -0.611137283422236
        0.801415718633152 0.287195149512385 -0.36462490228446
        0.820120065476771 -0.102478992254496 -1.22773844365065
        0.837221871081036 -0.590749145584835 -0.542867399842233
        0.852829217789695 0.86223611906634 -0.743693260377559
        0.867048406191677 0.887975200027389 -0.222644956577187
        0.879982769222726 0.554047728296912 0.420784789859615
        0.891731765990928 0.273010539866596 0.136137911891827
        0.902390320301134 -0.423481187375298 0.8670190944731
        0.912048368749426 1.44830238401415 -0.98417432522048
        0.920790584690698 0.645167149156216 1.11522500183708
        0.928696246830902 1.02848982384061 -0.16571426819711
        0.935839224242177 1.24967441409401 0.327006417772159
        0.94228805292207 0.13959075082871 0.855109726766795
        0.948106082381477 1.07163442508525 0.101563725028296
        0.953351673986159 -0.185061604969754 0.305466112207077
        0.958078435788453 1.43799576036605 -0.25126332615276
        0.962335481308849 -0.27159162589984 0.0421636636196651
        0.966167702134552 -0.54655267673221 -0.682730682366701
        0.969616046290796 0.630439671513314 0.663794174191541
        0.972717796123089 1.19068649946247 -0.259579481030675
    ]
    rho, a, b = eachcol(reference)
    u = 0.6397238846111308 .* a
    v = 0.8097617673907712 .* (rho .* a .+ sqrt.(1 .- rho.^2) .* b)
    function check_effects(model, groups, index, correlations, first_effect, second_effect, fixed)
        effects = ranef(model)
        @test effects.group == groups
        @test maximum(abs, predict(model; dpar=:corpair) - correlations) < 1e-6
        @test maximum(abs, effects.mu1 - first_effect) < 1e-6
        @test maximum(abs, effects.mu2 - second_effect) < 1e-6
        @test maximum(abs, fitted(model; re=:zero, format=:drmtmb) - fixed) < 1e-6
        expected = fixed + hcat(first_effect, second_effect)[index, :]
        @test maximum(abs, fitted(model; format=:drmtmb) - expected) < 1e-6
        @test maximum(abs, predict(model; dpar=:mu2) - expected[:, 2]) < 1e-6
    end
    fixed = hcat(0.1807004711182231 .+ 0.4015627815321205 .* data.x,
                 -0.06467791683252559 .- 0.27410810081984821 .* data.x)
    check_effects(fit, 1:70, data.id, rho, u, v, fixed)
    reversed = map(reverse, data)
    reordered = drm(form; data=reversed, corpair=pair)
    check_effects(reordered, 1:70, reversed.id, rho, u, v, reverse(fixed; dims=1))
    @test predict(fit; dpar=:corpair, type=:link) ≈
        0.2558418050756427 .+ 1.2564165324133516 .* data.ecology[1:5:end] atol=1e-5 rtol=0
    @test_throws ArgumentError drm(form; data, corpair=corpair(@formula(id ~ x); block=:p))
    @test_throws ArgumentError drm(form; data, corpair=corpair(@formula(id ~ ecology); block=:wrong))
    @test_throws ArgumentError drm(form; data, corpair=pair, method=:REML)
    @test_throws ArgumentError drm(form; data, corpair=pair, weights=ones(350))
    @test_throws ArgumentError corpair(@formula(id ~ ecology); block=:p, level=:residual)
    @test_throws ArgumentError corpair(@formula(id ~ ecology); block=:p, to=:sigma2)
    @test_throws ArgumentError drm(form; data, corpair=pair, REML=true)
    @test_throws ArgumentError drm(form; data=merge(data, (ecology=ones(350),)), corpair=pair)
    @test_throws ArgumentError drm(form; data=merge(data, (y1=[missing; data.y1[2:end]],)), corpair=pair)
    @test_throws ArgumentError predict(fit, (x=[0.0],); dpar=:corpair)
    for label in (:rho12, :zi, :hu, :zoi, :coi, :nu, :phi)
        @test_throws ArgumentError corpair(@formula(id ~ ecology); block=label)
    end

    raw = first(readdlm(joinpath(dir, "phylo.tsv"), '\t'; header=true))
    tips = (y1=Float64.(raw[:, 1]), y2=Float64.(raw[:, 2]), x=Float64.(raw[:, 3]),
            species=String.(raw[:, 4]), z_species=Float64.(raw[:, 5]))
    tree = strip(read(joinpath(dir, "tree.nwk"), String))
    phyform = bf(mu1=@formula(y1 ~ x + phylo(1 | p | species)),
                 mu2=@formula(y2 ~ x + phylo(1 | p | species)))
    phypair = corpair(@formula(species ~ z_species); block=:p, level=:phylogenetic)
    phyfit = drm(phyform; data=tips, tree, corpair=phypair)
    @test nobs(phyfit) == 160
    @test coef(phyfit)[5:9] ≈ [-2.17211893950727, -2.0828252246753, 0.06223073854044505,
                              log(0.7250092877382354), log(0.8596322108472968)] atol=1e-6 rtol=0
    @test loglik(phyfit) ≈ 139.1562083217724 atol=1e-8 rtol=0
    @test coef(phyfit; dpar=:corpair) ≈ [0.1343396872862991, 0.5853008720966014] atol=1e-6 rtol=0
    @test predict(phyfit; dpar=:corpair, newdata=(z_species=[0.1, 1.5],)) ≈
        [0.1905131357180217, 0.7667071656699974] atol=1e-6 rtol=0
    ci = confint(phyfit; parm=:corpair)
    @test ci.lower ≈ [-0.3441811366921719, -0.5877762588277146] atol=1e-6 rtol=0
    @test ci.upper ≈ [0.612860511264770, 1.758378003020917] atol=1e-6 rtol=0

    # Fitted rho and ranef(fit,"phylo_mu") latent axes in tip order.
    # drmTMB #2219 reported the raw axes. The fitted means use the scaled
    # sum and difference, with separate loadings at each tip.
    reference = [
        -0.422688357142039 0.362720016928175 -0.267831968450764
        -0.356543738469097 0.216708467242671 0.376254214899653
        -0.286620740712388 0.0387057377714897 -0.853152109350643
        -0.213504734799632 -0.989023174756924 -0.450304489357829
        -0.137916036130309 -2.05941083831254 -0.204570136444506
        -0.0606858799522101 -2.23248736629524 -1.34335247416264
        0.0172777760132278 -1.82827124657108 -0.424564486625117
        0.0950318934152557 -1.98935426806496 -0.176760457274565
        0.171643505553995 0.588069737287322 1.14730614893772
        0.24623385509871 0.983627086859887 1.38104267370592
        0.318017164451394 -0.202569614012185 1.13772984075777
        0.386330577678997 0.156997238680128 -0.100654332020817
        0.450653203751696 1.96886395624386 -1.36084548334128
        0.510613758522995 2.17586439951583 -0.289720917511378
        0.565987724907908 1.47634902126872 0.396738086441576
        0.616685991065384 1.17306700206248 0.492421078442779
    ]
    rho, a, b = eachcol(reference)
    common = sqrt.((1 .+ rho) ./ 2) .* a
    contrast = sqrt.((1 .- rho) ./ 2) .* b
    u = 0.7250092877382354 .* (common .+ contrast)
    v = 0.8596322108472968 .* (common .- contrast)
    fixed = hcat(0.3901176019956539 .+ 0.2604494223899179 .* tips.x,
                 0.01555061608631786 .- 0.21084053878605244 .* tips.x)
    groups = "sp_" .* string.(1:16)
    check_effects(phyfit, groups, indexin(tips.species, groups), rho, u, v, fixed)
    selected = reverse(findall(t -> t ∉ ("sp_4", "sp_11"), tips.species))
    subset = map(col -> col[selected], tips)
    shrunk = drm(phyform, Gaussian(); data=subset, tree, corpair=phypair)
    @test loglik(shrunk) ≈ 113.4887778079492 atol=1e-7 rtol=0
    @test ranef(shrunk).group == unique(subset.species)
    @test_throws ArgumentError drm(phyform; data=tips, corpair=phypair)
    @test_throws ArgumentError drm(phyform; data=tips, tree, corpair=pair)
end
