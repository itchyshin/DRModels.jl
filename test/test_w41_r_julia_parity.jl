using Test, DRModels
using LinearAlgebra: cholesky
import Distributions

# Numerical references generated with drmTMB 0.9.0, commit
# 99bb72f653ab9517475752b94b8da2b4022c4bb3. Compare independently fitted
# models at optimizer precision and check the formulas on every Julia row.
@testset "drmTMB bivariate Gaussian and staged association parity" begin
    i = collect(1:60)
    x = sin.(i ./ 4)
    data = (; x, y=.4 .+ .7 .* x .+ cos.(i),
            y2=-.2 .+ .2 .* x .+ .5 .* cos.(i) .+ sin.(2 .* i))
    form = bf(mu1=@formula(y ~ x), mu2=@formula(y2 ~ x))
    v1, v2 = .09 .+ .002 .* i, .03 .+ .001 .* i
    V = meta_vcov_bivariate(v1, v2, .025)
    plain = drm(form, Gaussian(); data)
    meta = drm(form, Gaussian(); data, V)
    w = ones(60)
    w[[3, 17]] .= 0
    weighted = drm(form, Gaussian(); data, weights=w)

    @testset "#1957 response-order Cholesky whitening" begin
        @test_throws ArgumentError residuals(plain; type=:pearson)
        @test residuals(plain) isa AbstractDict
        for (fit, sampling) in ((plain, nothing), (meta, V), (weighted, nothing))
            z = residuals(fit; type=:pearson, rule=:drmtmb)
            @test size(z) == (60, 2)
            @test isequal(z, DRModels.R.residuals(fit, "pearson"))
            @test isequal(z, residuals(fit, "pearson"; rule=:drmtmb))
            for j in i
                if fit === weighted && w[j] == 0
                    @test all(ismissing, z[j, :])
                    continue
                end
                a, b, r = (fit.scales[k][j] for k in (:sigma1, :sigma2, :rho12))
                S = [a^2 r*a*b; r*a*b b^2]
                sampling === nothing || (S += [v1[j] .025; .025 v2[j]])
                e = [data.y[j] - fit.means[:mu1][j], data.y2[j] - fit.means[:mu2][j]]
                @test z[j, :] ≈ cholesky(S).L \ e atol=3e-15 rtol=0
            end
        end
        @test residuals(plain; type=:pearson, rule=:drmtmb)[[1, 23, 60], :] ≈
              [0.796017410280231 1.255361145224174; -0.736459227319875 1.275566352302081;
               -1.306393434053843 0.839252857548698] atol=1e-8 rtol=0
        @test residuals(meta; type=:pearson, rule=:drmtmb)[[1, 23, 60], :] ≈
              [0.844766664247783 1.260072319550501; -0.745723660047067 1.293158112322734;
               -1.232346166395794 0.728180271190451] atol=1e-8 rtol=0
        @test residuals(weighted; type=:pearson, rule=:drmtmb)[1, :] ≈
              [0.764889941266141, 1.247130296320517] atol=1e-8 rtol=0
        partial = deepcopy(data)
        partial.y[2] = partial.y2[3] = NaN
        inc = drm(form, Gaussian(); data=partial, missing=miss_control(response="include"))
        zi = residuals(inc; type="pearson", rule=:drmtmb)
        @test ismissing(zi[2, 1]) && ismissing(zi[3, 2])
        @test zi[2, 2] ≈ (data.y2[2] - inc.means[:mu2][2]) / inc.scales[:sigma2][2]
        @test [zi[2, 2], zi[3, 1]] ≈ [-1.201575061677198, -1.350136403325127] atol=1e-8 rtol=0
        @test_throws ArgumentError residuals(plain; type=:pearson, rule=:unknown)

        # R stacks the two responses within each row. Check a full 120 x 120
        # solve with a different fitted covariance block at each x.
        varying = bf(mu1=@formula(y ~ x), mu2=@formula(y2 ~ x),
                     sigma1=@formula(sigma1 ~ x), sigma2=@formula(sigma2 ~ x),
                     rho12=@formula(rho12 ~ x))
        dense = drm(varying, Gaussian(); data, V=Matrix(V))
        joint = Matrix(V)
        for j in i
            a, b, r = (dense.scales[k][j] for k in (:sigma1, :sigma2, :rho12))
            rows = (2j-1):(2j)
            joint[rows, rows] .+= [a^2 r*a*b; r*a*b b^2]
        end
        errors = hcat(data.y .- dense.means[:mu1], data.y2 .- dense.means[:mu2])
        expected = cholesky(joint).L \ vec(permutedims(errors))
        @test vec(permutedims(residuals(dense; type=:pearson, rule=:drmtmb))) ≈ expected rtol=1e-15
        @test fitted_distribution(dense; response=2, rule=:drmtmb).params.V_known == v2
    end

    @testset "#1963 fitted and new Gaussian marginals" begin
        @test_throws ArgumentError fitted_distribution(meta, nothing, 1)
        @test_throws ArgumentError fitted_distribution(meta; rule=:drmtmb)
        @test_throws ArgumentError fitted_distribution(meta; response=3, rule=:drmtmb)
        @test_throws ArgumentError fitted_distribution(meta; response=missing, rule=:drmtmb)
        @test_throws ArgumentError fitted_distribution(meta; response=true, rule=:drmtmb)
        for (j, v, m, s) in ((1, v1, :mu1, :sigma1), (2, v2, :mu2, :sigma2))
            fd = DRModels.R.fitted_distribution(meta; response=j)
            @test fd.model_type == "biv_gaussian"
            @test fd.params == fitted_distribution(meta; rule=:drmtmb, response=j).params
            @test fd.params.V_known == v
            @test fd.params.sigma == meta.scales[s]
            @test fd.params.mu == meta.means[m]
            sd = sqrt.(meta.scales[s].^2 .+ v)
            normal = Distributions.Normal()
            z = (.25 .- meta.means[m]) ./ sd
            @test fd.d(.25) ≈ Distributions.pdf.(normal, z) ./ sd rtol=1e-15
            @test fd.p(.25) ≈ Distributions.cdf.(normal, z) rtol=1e-15
            @test fd.q(.8) ≈ meta.means[m] .+ sd .* Distributions.quantile(normal, .8) rtol=1e-15
            @test fd.p(fd.q(.8)) ≈ fill(.8, 60) rtol=1e-15
            @test exceedance(meta, .25; response=j, rule=:drmtmb) ≈ 1 .- fd.p(.25) rtol=1e-15
            @test DRModels.R.exceedance(meta, .25; response=j, lower_tail=true) == fd.p(.25)
            @test DRModels.R.exceedance(meta, .25; response=j, var"lower.tail"=true) == fd.p(.25)
            @test DRModels.R.predict(meta; type="quantile", dpar=String(m), prob=[.2, .8]) ≈
                  hcat(fd.q(.2), fd.q(.8)) rtol=1e-15
            # R uses meta_V(V=V) with response-interleaved 2 x 2 blocks.
            targets = ([.540758440564019, .326022603798925, 1.111388870982828, .220874172625118],
                       [.445459265797555, .697954026416308, .502958812238355, .655986728676238])
            @test [fd.d(.25)[1], fd.p(.25)[1], fd.q(.8)[1], fd.p(.25)[60]] ≈
                  targets[j] atol=1e-8 rtol=0
            fresh = fitted_distribution(meta, data; response=j, rule=:drmtmb)
            @test fresh.params.V_known == zeros(60)
            @test fresh.p(.25)[1] ≈ (.306282898502794, .702691116253229)[j] atol=1e-8 rtol=0
            @test fresh.p(.25) ≈ Distributions.cdf.(normal, (.25 .- meta.means[m]) ./ meta.scales[s])
            @test size(DRModels.R.predict(meta, (; x=x[1:4]); type="quantile", dpar=s, prob=.8)) == (4, 1)
            @test fitted_distribution(plain; response=j, rule=:drmtmb).params.V_known == zeros(60)
            fd.params.V_known[1] = 100
            @test fitted_distribution(meta; response=j, rule=:drmtmb).params.V_known == v
        end
        # Neither the caller's compact covariance nor a returned variance
        # vector should be a mutable handle on the fitted model.
        before = residuals(meta; type=:pearson, rule=:drmtmb)
        V.v1[1] = 90
        V.cov12[1] = 0
        @test residuals(meta; type=:pearson, rule=:drmtmb) == before
        @test DRModels.R.fitted_distribution(meta; response=1).params.V_known[1] == .092
    end

    @testset "#1970 frozen margins must be in the same order" begin
        # R: set.seed(91); z <- rnorm(144)
        # b <- as.integer(.43*z + sqrt(1-.43^2)*rnorm(144) > 0)
        z = [
            0.044562915239039477, 0.021522119600587798, 1.8438759785059671, 2.4709446838973679,
            -0.90704825737246508, 2.0330929414942176, 0.21770638647041718, -0.31626266794956764,
            -0.66227140982044375, -0.040625242167240089, -0.85393422329092405, -0.85348023539299989,
            -0.11384292751326106, 0.5155295290760028, -0.96037627292464078, -0.65069277120820856,
            -0.42184961767517998, -0.062139659771566151, 0.20785771655849589, 0.057219414828101264,
            -0.68954019023546786, 1.3361492592738893, -0.28838826549394425, -0.83544020722118695,
            -1.3116143760206593, 0.99272817320435913, 0.33409695933841438, -2.5512562903557479,
            -0.27842238362310223, 2.3829109038159539, 0.40750448235581072, -0.69611879513084429,
            0.64113345176412195, -1.1322751077902875, -0.70117899368842862, 1.2831478568862991,
            -2.0060592162403448, 0.34980266369340696, -1.9726394671813681, 0.062859085150729355,
            0.4075362714363101, 0.2183965331460061, 0.036551864177371392, -0.15611537127563885,
            -0.18370777068731922, 3.3103350814727568, -0.53504365260383224, 1.9820133391352548,
            -2.9905581408778832, 0.21866401034296265, -2.6089798190196425, -0.99285060943161352,
            -1.6131741710881313, -0.63554488800526332, -0.19110574286678728, 0.24726008736697422,
            -1.8204649054412756, -0.42924340089704188, -0.068712320970234594, 0.40815761344070167,
            -2.2082850807999552, 1.961183490323539, 0.030097533835434051, 0.8044027938305286,
            -0.038085887764060432, -0.083809935529404717, -0.1989794113920989, 1.3523635453293394,
            0.60044397790599557, 1.1078596261404856, 0.25335441649250012, -0.3045266864897524,
            1.2383789112828985, 2.1538027008734675, -1.1591074880063355, -1.3761591557402797,
            1.2097405896407247, 0.68045773863156656, -1.897619749902854, -0.42163768137715257,
            -0.098884342174666406, 0.51753761527504627, 0.8273384620133627, -1.8678413823132558,
            -1.5347231725507853, 1.1208910285763831, -0.68428867523800019, 0.71352773488081878,
            -1.1878075774699637, -0.80986649753802886, -0.7171631889616249, 0.36102071912744371,
            -1.4216477391925761, -0.78128623867015701, -0.57941323570804004, -0.53441585521848067,
            0.35649549764212629, 1.5081341222156786, 0.44752125693486988, 0.71856898313034767,
            0.2824463418938295, -0.031389250876846131, -0.95887829957021253, 1.1635724477896841,
            -1.7277299650516258, 0.11949090758084184, -0.071196926259879917, -1.4156588226499549,
            0.53045162484770902, 2.3546344375523178, -0.70526727131516831, -1.3239225215142529,
            0.036145470105658821, 1.0666970324875282, -0.051403634987023598, -1.135427069013879,
            0.52263935590648092, 0.0049674735013349718, -1.569025418794757, 0.85400366592936983,
            -0.2614246305962854, -0.60125790858147898, -0.096713735349713684, -0.27298479105626661,
            -0.73452014634806773, -0.40388263723766737, 1.6405419636863889, 0.047144765849788099,
            0.11247743560775589, -1.1556847454816876, 0.022758592864944957, -0.56807630851893798,
            -0.34991218485112008, -0.13186509888456552, -0.69789031090747811, -1.1138376944152264,
            0.49370768166002538, -0.47877384994308986, 0.52987733865757014, 0.59353149848589681,
            -1.6096631791899165, -0.66094377775082414, -0.51437712136757741, 0.218290280677432,
        ]
        b = Int.(collect("111101001011010111111011001011100010100100011101000010111001010000111110110001011100010100111110110110000010110011000100101000111100100001110001") .== '1')
        x = collect(range(-1., 1.; length=144))
        d = (; x, g=.3 .+ .7 .* x .+ z, b)
        backwards = map(reverse, d)
        control = DRMControl()
        fg = drm(bf(@formula(g ~ x)), Gaussian(); data=d, control)
        fb = drm(bf(@formula(b ~ x)), Binomial(); data=map(copy, d), control)
        wrong = drm(bf(@formula(b ~ x)), Binomial(); data=backwards, control)
        pair(a, b) = associate_pairs(a, b; kernel=latent_normal())
        ok = pair(fg, fb)
        @test ok.eta ≈ .46529721532224705 atol=1e-7 rtol=0
        @test ok.loglik ≈ -302.87398855159438 atol=1e-9 rtol=0
        # Independent conditional Bernoulli probabilities given the Gaussian score.
        N = Distributions.Normal()
        score = (d.g .- fg.means[:mu]) ./ fg.scales[:sigma]
        probit = Distributions.quantile.(N, fb.means[:mu])
        p = Distributions.cdf.(N, (probit .+ ok.eta .* score) ./ sqrt(1 - ok.eta^2))
        @test ok.loglik ≈ loglik(fg) + sum(log.(ifelse.(b .== 1, p, 1 .- p))) atol=1e-12 rtol=0
        @test_throws "identical row order" pair(fg, wrong)
        @test_throws ArgumentError pair(wrong, fg)

        # No shared predictor. A later mutation cannot change the fitted order.
        g0 = drm(bf(@formula(g ~ 1)), Gaussian(); data=d, control)
        b0 = drm(bf(@formula(b ~ 1)), Binomial(); data=d, control)
        bad0 = drm(bf(@formula(b ~ 1)), Binomial(); data=backwards, control)
        @test isfinite(pair(g0, b0).eta)
        @test_throws ArgumentError pair(g0, bad0)
        foreach(reverse!, values(backwards))
        @test d == backwards
        @test_throws ArgumentError pair(g0, bad0)

        # Ordinary fits without retained tables still record shared predictors.
        g1 = drm(bf(@formula(g ~ x)), Gaussian(); data=(; d.g, x))
        b1 = drm(bf(@formula(b ~ x)), Binomial(); data=(; b, x))
        @test pair(g1, b1).eta ≈ ok.eta atol=1e-12
        reversed_x = drm(bf(@formula(b ~ x)), Binomial(); data=map(reverse, d))
        @test_throws ArgumentError pair(g1, reversed_x)
        @test_throws ArgumentError pair(g0, reversed_x)
        # With no common evidence the caller still owns alignment.
        isolated = drm(bf(@formula(b ~ 1)), Binomial(); data=(; b))
        @test pair(g0, isolated).eta ≈ pair(g0, b0).eta atol=1e-12
    end
end
