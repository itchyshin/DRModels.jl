# profile_sigma_a limits must be verified roots or honestly "not found" (issue: the lower
# limit was returned equal to the point estimate, bounded = true, no warning).
#
# Three layers:
#  (1) `_bisect_dev` on synthetic deviance curves: a non-straddling bracket is NaN, never an end
#      point; a straddling one gives an evaluated end point within 1e-3 of the root; a failed
#      (non-finite) midpoint is retried nearby.
#  (2) A fixed small q=4 dataset (p = 24 species, 3 rows each; numbers pasted so the data do not
#      depend on the Julia RNG stream) fitted at q4_g_tol = 1e-4, where the old code returned
#      lower == estimate (0.3808) for sd_mu1. The checks are rules that hold for ANY data.
#  (3) `_q4_profile_limits` on synthetic curves: the search is on log(sd), so it does not depend
#      on the size of the SD, and lower = 0 needs a solved point (#1786).
using DRModels, Test, LinearAlgebra

@testset "profile_sigma_a limits (lower limit == estimate regression)" begin
    @testset "profile_sigma_a: limits are roots or not found, never the estimate" begin
        p, m = 24, 3
        phy = random_balanced_tree(p; branch_length = 0.3)
        species = repeat(1:p, inner = m)
        y1 = [
        0.32102717608012382, 1.2839454765649019, 0.98952016619904193, -0.70162955499858481,
        1.1642277296474979, 0.41203640024494703, 0.51700762886908835, 0.256067479728317,
        0.47729905310142873, 0.40217766899499541, -0.017079540841498986, 1.2283943427040787,
        0.91011163846428955, -0.71885295612977895, -0.17943980244613639, -0.70782130118709896,
        0.64290218891694673, -0.15038827189906673, 0.81352068227770657, 0.3202351874440546,
        0.65982825000531209, 1.1243475383173471, 0.7943729264168643, 0.9152582666363196,
        0.84697451493944209, 0.78248507873347184, -0.0094760471006569147, 0.71475593379459967,
        1.1539487862716382, 0.27952886727604542, -0.076383022477239812, 0.031679899080339191,
        -0.14533168400352001, -0.4578212239061149, 0.25254042065711124, -1.3026610680556576,
        0.1938397881935813, 1.0996907286015585, 0.7914734527701861, 0.54144870255683575,
        0.20371777400354138, 0.84012896274908044, 1.1803133136212682, 0.50172425078723348,
        0.80783967715239369, 0.94947891874196833, 1.2528681735173672, 0.96895108653837336,
        1.8860383613759808, 0.70124035952617869, 2.0339216402312843, 1.2732685758104401,
        1.2378378226476874, 1.0343294733133748, 1.5334900205391135, 0.24985576882924754,
        0.77697674516336679, 0.3356947295241195, 0.68733917503027608, 0.95867866697784798,
        0.025059126720227393, 0.093333119825950828, 0.46331878359163242, 0.50634164236082868,
        0.78321406985997999, 0.76286977860997784, 0.52313250820435964, -0.0062541836839345374,
        0.1617240229230992, -1.0368792652960488, -0.93309088147340169, -0.21967747789282949
        ]
        y2 = [
        -0.32108119308757388, 0.48636481985612973, -0.091087823782278782, -0.8896292711052507,
        0.60814996873737337, 0.54660573373083388, -0.63783133447682427, 0.27568740583208251,
        0.50848565558184944, 0.43307991447656374, -1.0765793610033105, 0.12945645090914346,
        -0.10300573693798276, -1.9025251324257084, -0.80559713563053725, -1.1859740464845776,
        -0.53931868788041948, -1.4059087351563622, 0.015503930497994742, 0.19021785929882096,
        -0.73144480926244293, 0.40029485383222596, 0.6558971639978346, -0.4301840682144501,
        0.79157431998994787, 0.45611416477735722, 0.12788276917366934, -0.39897688374842111,
        -0.42915339797694685, -0.28150816701307463, -0.15742986777883727, -0.16118996332785104,
        -0.067396387536953234, 0.082830605354642067, -0.048897869374584568, -0.38066364222610455,
        -1.1438963393911266, 0.040568885636896923, 0.66824501211441456, -0.93111301302771043,
        -0.59049976450821695, -0.41878487566893491, 0.29523654671452038, 0.0044893122522836892,
        -1.5547472362322152, -0.90037328405489714, -0.52185618860959759, -1.0203728708234723,
        0.66245059996241085, -0.50590845068268653, 1.202614804042319, 0.77771430461361246,
        0.81439581507220349, -0.012419195455823262, 0.23523365276861091, -0.54754178964876665,
        -0.79572511577188365, -0.84031898747003375, -0.40845952266176927, 0.17846061018306653,
        0.13543774401142866, -1.3014773594541491, 0.42434129080863003, -0.34663075590869091,
        -0.38199769722198884, -0.59548007714832707, -0.16556341126145274, -1.7259516041068144,
        0.21123147457557812, -2.1356597333306775, -1.3475898537061062, -0.4751658708774128
        ]
        x = [
        -0.78418189370180236, 0.68018760859660865, -1.0442534405708745, -2.1556976454743677,
        0.31906907444967719, 0.42192652847762552, 1.1516061315429311, 0.51882817740223874,
        1.1389840782774208, 0.074216347060415688, 0.19662694038875972, 1.294981078267091,
        -0.30040779250758709, -1.3493092287186057, -0.49077443612956401, -1.0881018277636529,
        0.90378786074129702, -1.0503190841803629, -0.51162004973534714, -0.20330490633459,
        0.28740955308453792, 1.1375306146703621, 0.45890970138227011, 0.35726457587949073,
        0.2732878227026318, 0.11279687074080491, 0.051782872222742124, 1.5542447040513783,
        0.090653841287391013, -0.81991561841459326, -0.47783864322976299, 0.050704295217794584,
        -0.68207950193993805, 0.21247938232358751, -0.85445015020559445, -0.22830801671386047,
        -0.42807284700414538, 1.0761415680646249, 2.0981331178039739, 0.1449890984228383,
        -0.18891596805932237, -0.70216451482601328, 1.5638256744293852, 0.31501999859282148,
        -0.15725261308256949, -0.2397436476822376, 0.39621947253981821, -0.49030928386862183,
        1.3834356734456439, -0.02092615927810702, 1.1239799408601663, 1.6018269697875549,
        0.32055913407903236, 0.1303973083630289, 1.1127100419577416, -1.4817376569913752,
        0.084476697308060733, -0.47246708976487745, 0.054738263600056472, 0.1803766549981998,
        -0.42069353289478328, 0.016988774544103104, 0.19877795671153303, -0.36961797297525495,
        0.64248972639008928, -0.1587101880167727, 0.43185965189646025, -0.35484714067955953,
        0.7077088326908747, -1.9918357322367723, -1.6053636400671409, 1.456862727287151
        ]
        dat = (; y1, y2, x, species)
        form = bf(mu1 = @formula(y1 ~ x + phylo(1 | species)),
                  mu2 = @formula(y2 ~ x + phylo(1 | species)),
                  sigma1 = @formula(sigma1 ~ 1 + phylo(1 | species)),
                  sigma2 = @formula(sigma2 ~ 1 + phylo(1 | species)),
                  rho12 = @formula(rho12 ~ 1))
        fit = drm(form, Gaussian(); data = dat, tree = phy, q4_g_tol = 1e-4, q4_vcov = false)
        pr = profile_sigma_a(fit; level = 0.90, axes = [1])         # sd_mu1
        @test [r.param for r in pr.summary] == [:sd_mu1]
        for r in pr.summary
            # a lower limit is 0 (boundary), NaN (not found) or strictly below the estimate
            @test r.lower == 0.0 || isnan(r.lower) || r.lower < r.estimate - 1e-3
            # an upper limit is Inf (not found) or strictly above the estimate
            @test isinf(r.upper) || r.upper > r.estimate + 1e-3
            # bounded = both limits were found
            @test r.bounded == (!isnan(r.lower) && isfinite(r.upper))
        end
        r = only(pr.summary)
        # reference limits from an independent cold multi-start profile (g_tol 1e-5, 3 starts per
        # point, bisected to 3e-3): lower 0.2640, upper 0.5382; the old code returned lower == estimate
        @test isapprox(r.lower, 0.264; atol = 0.03)
        @test isapprox(r.upper, 0.538; atol = 0.03)
        @test r.bounded
    end

    @testset "profile_sigma_a: _bisect_dev never returns an unverified end point" begin
        thr = 2.7
        bis = DRModels._bisect_dev
        f(s) = 10 * (1 - s)                                  # decreasing; root at 0.73
        @test isnan(bis(f, 0.9, f(0.9), 1.0, f(1.0), thr, 14))           # same sign (both < thr)
        @test isnan(bis(f, 0.001, f(0.001), 0.3, f(0.3), thr, 14))       # same sign (both > thr)
        @test isnan(bis(f, 0.001, Inf, 1.0, 0.0, thr, 14))               # non-finite end deviance
        r = bis(f, 0.001, f(0.001), 1.0, f(1.0), thr, 14)
        @test abs(r - 0.73) < 1e-3
        @test abs(f(r) - thr) < 0.05                                      # deviance at the limit ≈ thr
        calls = Ref(0)
        g(s) = (calls[] += 1; calls[] == 1 ? Inf : f(s))                  # first midpoint solve fails
        r2 = bis(g, 0.001, f(0.001), 1.0, f(1.0), thr, 14)
        @test abs(r2 - 0.73) < 1e-3
        h(s) = 10 * s                                                     # increasing (upper-side shape)
        r3 = bis(h, 0.0, h(0.0), 1.0, h(1.0), thr, 14)
        @test abs(r3 - 0.27) < 1e-3
    end

    @testset "profile_sigma_a: the search does not depend on the size of the SD (refs #1786)" begin
        thr = 3.84
        limits(D, s_c) = DRModels._q4_profile_limits(l -> D(exp(l)), log(s_c), D(s_c), thr, 14)
        # The curve of the issue. Its lower crossing, 9.04e-5, lies below the old floor of 1e-4,
        # where the deviance is 1, so the lower limit was reported as 0.
        for c in (1.0, 1e-8, 1e4)
            D(s) = ((s / c - 1.1e-4) / 1e-5)^2
            lower, upper, dfloor, bounded = limits(D, 1.1e-4 * c)
            @test lower ≈ c * (1.1e-4 - 1e-5 * sqrt(thr)) rtol = 2e-3
            @test upper ≈ c * (1.1e-4 + 1e-5 * sqrt(thr)) rtol = 2e-3
            @test dfloor > thr
            @test bounded
        end
        # An SD estimated at almost 0: below the threshold all the way down, so lower = 0, and
        # the upper limit is found although it is six orders of magnitude above the estimate.
        lower, upper, dfloor, bounded = limits(s -> (s / 0.1)^2, 1e-7)
        @test lower == 0.0
        @test dfloor < thr
        @test upper ≈ 0.1 * sqrt(thr) rtol = 2e-3
        @test bounded
        # The profile cannot be solved at the tiny SD: the lower limit is not found, never 0.
        lower, upper, _, bounded = limits(s -> s < 0.1 ? Inf : (s - 0.5)^2, 0.5)
        @test isnan(lower)
        @test upper ≈ 0.5 + sqrt(thr) rtol = 2e-3
        @test !bounded
        # No upper crossing: Inf, and not bounded.
        lower, upper, _, bounded = limits(s -> 3 * log(s / 0.5)^2 / (1 + log(s / 0.5)^2), 0.5)
        @test lower == 0.0
        @test isinf(upper)
        @test !bounded
    end
end
