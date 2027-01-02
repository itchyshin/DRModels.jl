# test_gaussian_structured_missing_response.jl — univariate Gaussian with ONE relmat / animal / spatial
# term (or the dense phylo fallback) and a missing response.
#
# drmTMB fits these by dropping the rows with a missing response (na.omit, `miss_control(response =
# "drop")`); nobs, fitted() and residuals() then cover the observed rows only, and a level (animal, site,
# tip) whose rows are all missing leaves the model. DRModels.jl refused (#482: the fitters match rows to
# levels by position, which a dropped row or level breaks). The fit now drops the rows and re-indexes the
# relatedness matrix / coordinates to the levels that remain, in the order the observed rows show them.
#
# All data are literal (a seeded draw differs between Julia 1.10 and 1.12). The reference numbers are
# drmTMB 0.9.0 log-likelihoods on the same data (outputs only): R fits with
# `drmTMB(..., REML = FALSE/TRUE)`, the missing rows and, for the "level 2 all NA" cases, every
# `s002` response set to NA.
using DRModels
using Test, LinearAlgebra

@testset "Gaussian structured mean with missing responses (observed-rows fit)" begin
    # --- literal data: 40 rows, 10 levels (4 rows each) -------------------------------------------
    x1 = [-2.0161778354476922, -0.23232185107174361, 1.3950758723800154, 1.4906659738968451, 1.5214300755302097, 1.7035697501600628, -0.59502480816112391, 1.0276182317454821, 1.1929700085454065, 0.88932987831593013, -0.99016548432979001, -0.23461892558910144, 0.80264872504159557, -0.91183491847532061, -0.17583233246354255, 0.75086687812476671, -0.41188432391557461, 0.97190147547445749, -0.75120311801250184, 0.34165309489827989, 0.22449351323416564, -0.069399747574264384, 0.039715108434434508, -0.13915934010177389, -0.47590148104682367, -1.0655260399295963, 1.6147454244685777, -0.033905584644701461, -2.538948636790527, 0.34204029704784644, 0.79693601203938258, -1.5348287260328266, -0.74383608917283128, -0.42183860306063381, 0.10267351656120338, 0.33005033618969454, -0.9442772212050059, -0.68345940903452562, 0.92981971041328815, 1.1404883140270095]
    f = ["c", "a", "b", "c", "c", "a", "a", "b", "b", "b", "c", "a", "c", "a", "b", "b", "c", "c", "a", "c", "c", "a", "b", "c", "c", "c", "c", "a", "c", "c", "c", "a", "b", "a", "c", "b", "c", "a", "b", "b"]
    sp = ["s001", "s001", "s001", "s001", "s002", "s002", "s002", "s002", "s003", "s003", "s003", "s003", "s004", "s004", "s004", "s004", "s005", "s005", "s005", "s005", "s006", "s006", "s006", "s006", "s007", "s007", "s007", "s007", "s008", "s008", "s008", "s008", "s009", "s009", "s009", "s009", "s010", "s010", "s010", "s010"]
    y = Union{Missing,Float64}[-0.22198656165465439, 0.56579091493265998, 2.3068014934306085, missing, 2.201559487974623, 2.0369232695787538, 2.657941915858629, 2.2146883384277944, missing, 0.94254255179345958, 1.2846467117694003, -0.1011314964045289, -1.2910195446219668, missing, -1.1327280548793746, -1.2581903104453547, 0.33219630508373588, 1.1045414265555336, 0.33231921946855758, -0.38000561711070013, 0.31121720255664831, 0.48350758144568656, 0.63161527881653834, 1.3104484534109113, 1.1734160941698426, 0.1393589996328525, missing, -0.30668262104419974, -0.025234815657775966, 1.2769591989846327, 0.81212027816216814, 0.72315518902981524, -1.1888959254439595, -0.84931005008655669, -0.31799354074833441, 0.050153685396869152, 1.058929392802141, -0.023940277461925619, 1.2444366984639037, 1.108391876885535]
    K = [1  -0.071712236342912197  0.21397821871924505  0.14382346079795266  0.23872317694782133  0.23702023051200855  0.048744091094159746  0.18550143795608978  0.13079751535142062  -0.037665910654964621
     -0.071712236342912197  0.99999999999999989  -0.042378426255750647  -0.063256580171897295  0.092346744185252017  0.35534785374586292  -0.14259540796693218  0.096194858040545519  -0.31866644059650906  -0.11327769886922977
     0.21397821871924505  -0.042378426255750647  0.99999999999999978  0.07708873269188514  0.24651292312237091  0.044406272494819425  -0.13696064722293733  0.20872795007023304  -0.1292491645039405  -0.0809987503940124
     0.14382346079795266  -0.063256580171897295  0.07708873269188514  1  0.029314956731590833  0.052233754958077895  -0.27194387722358626  0.17737213632701976  0.33710662178073786  -0.060324265183036824
     0.23872317694782133  0.092346744185252017  0.24651292312237091  0.029314956731590833  1.0000000000000002  -0.1424547834614176  -0.12408930605568518  0.13814744043126889  0.093339127374181416  -0.027244102223581364
     0.23702023051200855  0.35534785374586292  0.044406272494819425  0.052233754958077895  -0.1424547834614176  1  -0.12222281095160754  -0.033086124083865083  -0.32715753034789463  -0.018070898421207897
     0.048744091094159746  -0.14259540796693218  -0.13696064722293733  -0.27194387722358626  -0.12408930605568518  -0.12222281095160754  1  -0.19273980504481464  -0.080877344373002286  0.034686205324137645
     0.18550143795608978  0.096194858040545519  0.20872795007023304  0.17737213632701976  0.13814744043126889  -0.033086124083865083  -0.19273980504481464  1  0.11725648398528819  -0.23840486301525965
     0.13079751535142062  -0.31866644059650906  -0.1292491645039405  0.33710662178073786  0.093339127374181416  -0.32715753034789463  -0.080877344373002286  0.11725648398528819  1.0000000000000002  -0.096681856115704887
     -0.037665910654964621  -0.11327769886922977  -0.0809987503940124  -0.060324265183036824  -0.027244102223581364  -0.018070898421207897  0.034686205324137645  -0.23840486301525965  -0.096681856115704887  1]
    # spatial: 10 sites
    xs = [-1.6609842591752104, 0.26399240415311914, -0.067349979848593131, -0.58490169400689396, 2.5679957736723953, -1.2986472126688509, 0.64510987434598122, 0.42418644854379312, 0.092222337388753406, 2.7103391749731536, 1.2408845910787276, 0.84738879670354994, 0.86196706621665542, 0.90340383254299039, 0.030802398535007949, 0.10545603210691415, 0.18187900112414357, -0.37833047163995653, 0.1376177182009295, 1.6963539235526599, 0.086887296769378133, 1.3571241427336656, -0.71445129305907407, -0.56037657752433001, 1.1202142734766913, -1.0280129775043005, -0.87182076598816349, -1.9005310426156656, 0.39736994030395578, 1.4721333175329847, -1.6166308846700455, -0.39273453164818084, 1.3538340798293582, -0.0095947544634579617, 0.19780102172774441, 2.866356366825153, -1.331167562677007, 0.86972844979892749, -0.65810078080590184, 0.9765269341284154]
    sps = ["s001", "s001", "s001", "s001", "s002", "s002", "s002", "s002", "s003", "s003", "s003", "s003", "s004", "s004", "s004", "s004", "s005", "s005", "s005", "s005", "s006", "s006", "s006", "s006", "s007", "s007", "s007", "s007", "s008", "s008", "s008", "s008", "s009", "s009", "s009", "s009", "s010", "s010", "s010", "s010"]
    ys = Union{Missing,Float64}[0.45167389705101046, -0.46797084971974151, -0.18434447132438875, 0.91791686439170972, missing, 0.78713359056814214, 0.98784768395422939, 0.039269800787144815, 1.4264334163888934, 0.38800796529092652, missing, 0.30548799417308647, 0.38555461921000028, 0.44807578870742204, missing, 0.37670842106652169, missing, -0.37346292047958912, 0.28220211178917642, -0.37307576179041679, -0.75510549211151512, 0.23609787627769857, -0.65430591619852385, -0.12923090490825795, -0.29498596142892353, -0.27497097215133776, -1.5876584353601659, 1.6606722231298012, -0.55526014306510652, -0.68138316459477988, -1.3863668851925779, -1.3285132727786542, 0.73789606212227477, 2.6218835392506987, 0.43088717111167607, -0.047284285319013658, 2.2823802890938261, -0.25547921554911046, 0.45172467848650505, -0.14548544648363262]
    coords = [0.6386079853400588 0.73350415658205748
     0.063639129744842649 0.37995111639611423
     0.72972743189893663 0.24881599750369787
     0.12125806557014585 0.50303150061517954
     0.89887372846715152 0.053823978640139103
     0.3851967987138778 0.955502595519647
     0.11359230987727642 0.98628390091471374
     0.81626753625459969 0.28896707971580327
     0.94342259061522782 0.14308175584301353
     0.87077320530079305 0.44718126184307039]
    # phylo: 60 rows, 20 tips
    px1 = [0.97698680088515166, 0.73895707024535862, -1.0817481400368985, -0.72522914051069765, -0.84317280823365615, 0.900615630500747, -0.19712070548484775, 0.13004040670446357, 1.4356041176581051, 2.2400478709603093, 0.79263257838029688, 1.1991374835772992, 0.96599664650969885, 0.70879002875582153, -0.88303110811944285, 0.62882848303152961, 0.62998687259368225, -0.43112565451106066, -0.034647294825618652, -0.013115233046286234, 0.8766694028238915, 0.14426196031028807, 0.22082988256967653, 0.093757832440866107, 0.79642269585941339, 0.079447962206489128, 0.16767648799840476, -0.93819242016530502, 0.33424485168649859, 0.032071343946614393, 0.33869060507172594, 0.41510476868874713, 2.0445295383654427, 0.36286546466913722, -0.93863050308871032, 0.88243445972813772, 1.627365285530783, -0.023271441238506198, 1.0044892211882701, 0.54176955862724918, -0.093199483276190417, -0.19531040067006319, -0.85004060552208593, -0.91423163033697818, -0.77257808351195012, -0.79917611971105906, 0.19529264571830132, 1.2612769588201735, 1.7786387358699738, -1.6982932851667814, -0.84600021019870708, -0.57408826722463879, -0.89878755048406156, -1.2960696669446519, 1.7097942508722062, 0.56670432055234565, -1.0881202423315042, 0.33230008010811735, -1.0149291615395375, -0.89650518442648441]
    px2 = [0.90860746335238218, -0.56022095261141658, -0.24515044782310724, -0.73029592074453831, 0.36402408732101321, -0.34265034971758723, 0.34676274145022035, 0.50815216824412346, -0.35289720166474581, 0.93337198859080672, -0.89247667510062456, -0.43987776199355721, 0.5216448144055903, -0.48657076247036457, -0.61148807732388377, 0.8525958857499063, 0.58174211671575904, -0.23943908885121346, 0.28086510766297579, -0.42982658045366406, -0.6599512342363596, 0.89403430791571736, -0.0023257862776517868, 0.89843133324757218, 0.036060941871255636, -0.39679856784641743, -0.13591531757265329, -0.048986114095896482, -0.3276591501198709, 0.72938391659408808, 0.70205361070111394, 0.97472102288156748, 0.47211242094635963, -0.58557108603417873, -0.44180874386802316, -0.46820950461551547, -0.96008174540475011, 0.74801891390234232, 0.36939854873344302, 0.59281676029786468, -0.62825333094224334, 0.12986765429377556, 0.68111460749059916, 0.67669439222663641, -0.53551159100607038, -0.55221249116584659, 0.081465283874422312, 0.23812977271154523, 0.0090803778730332851, -0.60781380767002702, -0.31171962339431047, -0.3970606941729784, -0.003947060089558363, 0.44036725023761392, -0.48365934612229466, -0.14832082390785217, -0.15127842640504241, -0.72922877734526992, -0.66119254333898425, -0.38182025915011764]
    psp = ["s001", "s001", "s001", "s002", "s002", "s002", "s003", "s003", "s003", "s004", "s004", "s004", "s005", "s005", "s005", "s006", "s006", "s006", "s007", "s007", "s007", "s008", "s008", "s008", "s009", "s009", "s009", "s010", "s010", "s010", "s011", "s011", "s011", "s012", "s012", "s012", "s013", "s013", "s013", "s014", "s014", "s014", "s015", "s015", "s015", "s016", "s016", "s016", "s017", "s017", "s017", "s018", "s018", "s018", "s019", "s019", "s019", "s020", "s020", "s020"]
    py = Union{Missing,Float64}[0.27511662668973724, 0.54903626843128339, 0.52765728087123842, 0.2686567217909625, 1.1024900216771896, 1.2125709309754957, missing, -0.12693043650680763, -0.064318872664560378, 0.039749941990249393, 1.7905278354728229, missing, 0.44863581553262188, 0.28367241761445716, 0.45948652966839115, -0.20592795262906671, 1.1916506270809915, 0.032346509400967061, -0.22799138862164581, 0.42263109818064648, 0.072977243427383764, 0.13725924062517403, 0.48045649169434068, -1.1128089630239513, 0.1786479185530066, 0.76570287448198227, 1.5274849599492937, 0.043806272528185586, 0.80948735730623167, missing, 0.38490808665889426, 0.82241815851974387, 0.25493237518310774, 0.53468149574678059, 1.2094468129612252, 0.82511619061286212, 1.0897390989664308, -0.39610685845783733, 0.79229930293149731, -0.30544614443507812, missing, missing, 0.097716337491098704, 1.5487423527895805, 1.6782629004406155, 0.74371964763665577, 0.99895430316920697, 0.38445493304860429, 1.3933021457997752, missing, 0.75994355064876984, 1.0867244201459099, 0.025366214268890463, 0.81415665384896996, 0.58282690193435649, 0.37865045294353977, 0.5250130083325012, 0.79575091475156712, 0.057514878066415198, 0.87049008216128976]
    tree = "((s004:0.09383378827,(s019:0.04923561415,(((s005:0.02154293964,(s015:0.0109706001,s012:0.0109706001):0.01057233954):0.02470868109,(s011:0.03747022378,(s009:0.0095697725,s003:0.0095697725):0.02790045128):0.008781396944):0.001478765726,((s006:0.01893701471,s020:0.01893701471):0.01504150562,(s014:0.0126770686,(s002:0.01229846193,s008:0.01229846193):0.0003786066749):0.02130145172):0.01375186613):0.001505227697):0.04459817412):0.9061662117,((s010:0.265020416,(s013:0.16112621,s001:0.16112621):0.103894206):0.2682330763,(((s016:0.02140194554,s007:0.02140194554):0.004919928274,s017:0.02632187382):0.2785465192,s018:0.304868393):0.2283850993):0.4667465077);"

    quiet(fn) = redirect_stderr(fn, devnull)
    blank(y, labels, lvl) = [l == lvl ? missing : v for (l, v) in zip(labels, y)]
    complete(cols, y) = (keep = .!ismissing.(y); map(c -> c[keep], cols))
    order(labels) = unique(labels)
    # drmTMB log-likelihood (ML, REML) from the same data
    atol = 1e-6

    @testset "relmat: rows with a missing response" begin
        for (label, yy, ml, reml, nobs_) in (("4 NA rows", y, -39.41330461, -42.17161876, 36),
                                             ("level s002 all NA", blank(y, sp, "s002"), -33.05441563, -35.74444886, 32))
            form = bf(@formula(y ~ f + x1 + relmat(1 | species)), @formula(sigma ~ 1))
            xc, fc, spc, yc = complete((x1, f, sp, yy), yy)
            ix = [findfirst(==(l), order(sp)) for l in order(spc)]
            ref(method) = quiet(() -> drm(form, Gaussian(); data = (; y = Float64.(yc), x1 = xc, f = fc, species = spc), K = K[ix, ix], method))
            for (method, expected) in ((:ML, ml), (:REML, reml))
                @testset "$label, $method" begin
                    fit = @test_logs (:warn, r"rows have a missing/NaN response") match_mode = :any drm(form, Gaussian(); data = (; y = yy, x1, f, species = sp), K, method)
                    r = ref(method)
                    @test fit.converged
                    @test isapprox(fit.loglik, expected; atol)             # drmTMB
                    @test fit.loglik == r.loglik && fit.theta == r.theta   # rows dropped by hand
                    @test nobs(fit) == nobs_
                    @test length(fitted(fit; re = :zero)) == nobs_
                    @test length(residuals(fit; re = :zero)) == nobs_
                end
            end
        end
    end

    @testset "relmat: independent dense likelihood keeps the all-missing level in the prior" begin
        yy = blank(y, sp, "s002")
        form = bf(@formula(y ~ f + x1 + relmat(1 | species)), @formula(sigma ~ 1))
        fit = quiet(() -> drm(form, Gaussian(); data = (; y = yy, x1, f, species = sp), K))
        keep = .!ismissing.(yy); lev = order(sp)
        X = hcat(ones(40), Float64.(f .== "b"), Float64.(f .== "c"), x1)[keep, :]
        Z = zeros(count(keep), length(lev)); for (r, l) in enumerate(sp[keep]); Z[r, findfirst(==(l), lev)] = 1; end
        σ = exp(coef(fit, :sigma)[1]); σa = re_sd(fit)[:species]
        V = σa^2 .* (Z * K * Z') .+ σ^2 .* I(count(keep))
        r = Float64.(yy[keep]) .- X * coef(fit, :mu)
        dense = -0.5 * (count(keep) * log(2π) + logdet(cholesky(Symmetric(V))) + dot(r, cholesky(Symmetric(V)) \ r))
        @test isapprox(dense, fit.loglik; atol = 1e-8)
    end

    @testset "animal: A, labelled A, and Ainv give the same fit as dropping the rows" begin
        yy = blank(y, sp, "s002")
        form = bf(@formula(y ~ f + x1 + animal(1 | species)), @formula(sigma ~ 1))
        xc, fc, spc, yc = complete((x1, f, sp, yy), yy)
        ix = [findfirst(==(l), order(sp)) for l in order(spc)]
        ref = quiet(() -> drm(form, Gaussian(); data = (; y = Float64.(yc), x1 = xc, f = fc, species = spc), A = K[ix, ix]))
        d = (; y = yy, x1, f, species = sp)
        fit_A = quiet(() -> drm(form, Gaussian(); data = d, A = K))
        fit_ids = quiet(() -> drm(form, Gaussian(); data = d, A = K, ids = order(sp)))
        fit_inv = quiet(() -> drm(form, Gaussian(); data = d, Ainv = inv(Symmetric(K))))
        @test fit_A.loglik == ref.loglik && fit_A.theta == ref.theta
        @test fit_ids.loglik == ref.loglik && fit_ids.theta == ref.theta
        @test isapprox(fit_inv.loglik, ref.loglik; atol = 1e-8)
        # subsetting the PRECISION is the wrong marginal: it must not agree
        wrong = quiet(() -> drm(form, Gaussian(); data = (; y = Float64.(yc), x1 = xc, f = fc, species = spc), Ainv = inv(Symmetric(K))[ix, ix]))
        @test abs(wrong.loglik - ref.loglik) > 1e-3
    end

    @testset "relmat: rows in an order where a level's first row is missing (positional K)" begin
        n = length(y); perm = [mod1(7i, n) for i in 1:n]
        yp = y[perm]; spp = sp[perm]; xp = x1[perm]; fp = f[perm]
        Kpos = K[[findfirst(==(l), order(sp)) for l in order(spp)], [findfirst(==(l), order(sp)) for l in order(spp)]]
        yp = Union{Missing,Float64}[i <= 6 ? missing : v for (i, v) in enumerate(yp)]
        yp = blank(yp, spp, order(spp)[4])
        form = bf(@formula(y ~ f + x1 + relmat(1 | species)), @formula(sigma ~ 1))
        xc, fc, spc, yc = complete((xp, fp, spp, yp), yp)
        ix = [findfirst(==(l), order(spp)) for l in order(spc)]
        @test order(spc) != order(spp)[sort(ix)]       # the observed order really differs
        ref = quiet(() -> drm(form, Gaussian(); data = (; y = Float64.(yc), x1 = xc, f = fc, species = spc), K = Kpos[ix, ix]))
        fit = quiet(() -> drm(form, Gaussian(); data = (; y = yp, x1 = xp, f = fp, species = spp), K = Kpos))
        @test fit.loglik == ref.loglik && fit.theta == ref.theta
        lead = quiet(() -> drm(form, Gaussian(); data = (; y = Float64.(yc), x1 = xc, f = fc, species = spc), K = Kpos[1:length(ix), 1:length(ix)]))
        @test abs(lead.loglik - ref.loglik) > 1e-3     # the leading block is the wrong matrix
    end

    @testset "spatial: sites kept are those with an observed row" begin
        form_x = bf(@formula(y ~ 1 + spatial(1 | species)), @formula(sigma ~ x1))
        form_1 = bf(@formula(y ~ 1 + spatial(1 | species)), @formula(sigma ~ 1))
        for (label, yy, form, method, expected) in (
                ("sigma ~ x1, 4 NA", ys, form_x, :ML, -41.91864530),
                ("sigma ~ x1, s002 all NA", blank(ys, sps, "s002"), form_x, :ML, -38.51914629),
                ("sigma ~ 1, 4 NA", ys, form_1, :ML, -47.30903524),
                ("sigma ~ 1, s002 all NA", blank(ys, sps, "s002"), form_1, :ML, -44.13907770),
                ("sigma ~ 1, 4 NA", ys, form_1, :REML, -48.27964518),
                ("sigma ~ 1, s002 all NA", blank(ys, sps, "s002"), form_1, :REML, -45.04213021))
            xc, spc, yc = complete((xs, sps, yy), yy)
            ix = [findfirst(==(l), order(sps)) for l in order(spc)]
            fit = quiet(() -> drm(form, Gaussian(); data = (; y = yy, x1 = xs, species = sps), coords, method))
            ref = quiet(() -> drm(form, Gaussian(); data = (; y = Float64.(yc), x1 = xc, species = spc), coords = coords[ix, :], method))
            @testset "$label, $method" begin
                @test isapprox(fit.loglik, expected; atol)
                @test fit.loglik == ref.loglik && fit.theta == ref.theta
                @test nobs(fit) == length(yc)
            end
        end
    end

    @testset "phylo with a non-constant sigma (dense fallback) and the constant-sigma REML" begin
        yy = blank(py, psp, "s002")
        for (label, form, method, y1, y2) in (
                ("sigma ~ x1 ML", bf(@formula(y ~ x2 + x1 + phylo(1 | species)), @formula(sigma ~ x1)), :ML, -41.54658250, -38.71678305),
                ("sigma ~ 1 ML", bf(@formula(y ~ x2 + x1 + phylo(1 | species)), @formula(sigma ~ 1)), :ML, -41.91819620, -39.04369530),
                ("sigma ~ 1 REML", bf(@formula(y ~ x2 + x1 + phylo(1 | species)), @formula(sigma ~ 1)), :REML, -46.32504069, -43.39817307))
            for (yv, expected) in ((py, y1), (yy, y2))
                xc1, xc2, spc, yc = complete((px1, px2, psp, yv), yv)
                fit = quiet(() -> drm(form, Gaussian(); data = (; y = yv, x1 = px1, x2 = px2, species = psp), tree, method))
                ref = quiet(() -> drm(form, Gaussian(); data = (; y = Float64.(yc), x1 = xc1, x2 = xc2, species = spc), tree, method))
                @testset "$label, $(count(ismissing, yv)) missing" begin
                    @test isapprox(fit.loglik, expected; atol)
                    @test fit.loglik == ref.loglik && fit.theta == ref.theta
                    @test nobs(fit) == length(yc)
                end
            end
        end
    end

    @testset "shapes that are still refused, and a complete response is unchanged" begin
        g2 = repeat(1:5, 8)
        # `(1 | g2)` beside the marker drops the rows (#2046); a slope beside it, or
        # `response = "include"`, is still refused.
        slope = bf(@formula(y ~ x1 + relmat(1 | species) + (0 + x1 | g2)), @formula(sigma ~ 1))
        form = bf(@formula(y ~ x1 + relmat(1 | species) + (1 | g2)), @formula(sigma ~ 1))
        for (f_, kw) in ((slope, (;)), (form, (; missing = miss_control(response = "include"))))
            err = try; quiet(() -> drm(f_, Gaussian(); data = (; y, x1, f, species = sp, g2), K, kw...)); nothing; catch e; e; end
            @test err isa ArgumentError
            @test occursin("ROUTE-level", sprint(showerror, err))
        end
        yc = Float64.(coalesce.(y, 0.0))
        fit = quiet(() -> drm(bf(@formula(y ~ x1 + relmat(1 | species)), @formula(sigma ~ 1)), Gaussian(); data = (; y = yc, x1, f, species = sp), K))
        @test nobs(fit) == 40
    end
end
