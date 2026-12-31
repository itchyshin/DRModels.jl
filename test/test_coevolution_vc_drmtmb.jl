using DRModels, Test, LinearAlgebra

# Totoro, drmTMB fe68249fe0a67e2e74edbbe062f3e7ac61174790, pkgload::load_all().
# Same deterministic data and labels in R, with biv_gaussian(), se = FALSE,
# nlminb rel.tol = 1e-13. K = A = ape::vcv(tree, corr = TRUE) for the balanced
# 16-tip tree. The spatial fit uses the default range on a 4 by 4 grid.
@testset "coevolution_vc against drmTMB (#2138)" begin
    id = repeat(1:16; inner = 16)
    t = repeat(1:16, 16) .* (pi / 8)
    y1 = @. sin(2id) + exp(-1 + 0.6cos(3id)) * sin(t)
    y2 = @. cos(id) + 0.3sin(2id) + exp(-0.7 + 0.5sin(4id)) * (cos(t) + 0.2sin(t))
    data = (; id, y1, y2)
    K = [count(d -> i ÷ d == j ÷ d, (1, 2, 4, 8)) / 4 for i in 0:15, j in 0:15]
    coords = hcat((0:15) .% 4, (0:15) .÷ 4)
    # The q4 optimizer checks the gradient per observation.
    fit_vc(f; kwargs...) = drm(f, Gaussian(); data, q4_vcov = false,
                                q4_g_tol = 1e-7, q4_f_reltol = 1e-14, kwargs...)

    # R printed the same matrices for phylo, relmat(K) and animal(A).
    dense = [ 1.649652190170  0.783386281746 -0.207219030735  0.205587920717
              0.783386281746  1.180101047729 -0.118910660905 -0.051641642375
             -0.207219030735 -0.118910660905  0.308957776796  0.078368992813
              0.205587920717 -0.051641642375  0.078368992813  0.255497613020 ]
    dense_sd = [1.284387865939, 1.086324559112, 0.555839704228, 0.505467717090]
    split = [1.650935480724 0.784071505045 0 0
             0.784071505045 1.173841821542 0 0
             0 0 0.311495351065 0.074193858398
             0 0 0.074193858398 0.244162712519]
    split_sd = [1.284887341647, 1.083439809838, 0.558117685676, 0.494128234894]

    # Allow for separate optimizers only on refits. Check the reporting
    # algebra exactly on every fit, and against R at a common point below.
    function check(fit, expected, expected_sd, ll; height = 1)
        # Compare the stored objective only. With q4_vcov=false these
        # point estimates cannot certify convergence for model comparison.
        @test !fit.failed
        @test fit.loglik ≈ ll atol = 1e-6
        stored = copy(fit.ranef.Sigma_a)
        result = coevolution_vc(fit; rule = :drmtmb)
        @test keys(result) == (:axes, :variance, :sd, :cov)
        @test result.axes == (:mu1, :mu2, :sigma1, :sigma2)
        @test keys(result.variance) == keys(result.sd) == result.axes
        @test maximum(abs, result.cov - expected) < 1e-4
        for (i, axis) in enumerate(result.axes)
            @test result.variance[axis] ≈ expected[i, i] atol = 1e-4
            @test result.sd[axis] ≈ expected_sd[i] atol = 1e-4
            @test result.variance[axis] == result.cov[i, i]
            @test result.sd[axis] == sqrt(result.cov[i, i])
        end
        if iszero(expected[1:2, 3:4])
            @test iszero(result.cov[1:2, 3:4])
            @test iszero(result.cov[3:4, 1:2])
        end
        @test result.cov == height * stored
        @test coevolution_vc(fit).cov == fit.ranef.Sigma_a == stored
        sds = collect(values(result.sd))
        @test result.cov ./ (sds * sds') ≈ coevolution_cor(fit).cor
    end

    full = bf(
        mu1 = @formula(y1 ~ 1 + phylo(1 | p | id)),
        mu2 = @formula(y2 ~ 1 + phylo(1 | p | id)),
        sigma1 = @formula(sigma1 ~ 1 + phylo(1 | p | id)),
        sigma2 = @formula(sigma2 ~ 1 + phylo(1 | p | id)),
        rho12 = @formula(rho12 ~ 1))
    blocks = bf(
        mu1 = @formula(y1 ~ 1 + phylo(1 | m | id)),
        mu2 = @formula(y2 ~ 1 + phylo(1 | m | id)),
        sigma1 = @formula(sigma1 ~ 1 + phylo(1 | s | id)),
        sigma2 = @formula(sigma2 ~ 1 + phylo(1 | s | id)),
        rho12 = @formula(rho12 ~ 1))
    for h in (2.0, 4.0)
        tree = random_balanced_tree(16; branch_length = h / 4)
        fitted_tree = fit_vc(full; tree)
        check(fitted_tree, dense, dense_sd, -248.408271675; height = h)
        check(fit_vc(blocks; tree), split, split_sd, -250.616285934; height = h)
        if h == 2.0
            # R: t(chol(coevolution_vc(fit)$cov / 2)) on the raw tree scale.
            L = [ 0.9081993696788800  0                   0                  0
                  0.4312854136989596  0.6356440952254152  0                  0
                 -0.1140823467035016 -0.01613053347852954 0.3757710905036285 0
                  0.1131843555395242 -0.11741725180963325 0.1335995015428943 0.2886216733654761]
            at_r = DRModels._withranef(fitted_tree, merge(fitted_tree.ranef, (; Sigma_a = L * L')))
            r = coevolution_vc(at_r; rule = :drmtmb)
            @test maximum(abs, r.cov - dense) < 1e-12
            @test collect(values(r.variance)) ≈ diag(dense) atol = 1e-12
            @test collect(values(r.sd)) ≈ dense_sd atol = 1e-12
        end
    end

    rel = bf(
        mu1 = @formula(y1 ~ 1 + relmat(1 | p | id)),
        mu2 = @formula(y2 ~ 1 + relmat(1 | p | id)),
        sigma1 = @formula(sigma1 ~ 1 + relmat(1 | p | id)),
        sigma2 = @formula(sigma2 ~ 1 + relmat(1 | p | id)),
        rho12 = @formula(rho12 ~ 1))
    check(fit_vc(rel; K), dense, dense_sd, -248.408271675)
    check(fit_vc(rel; K = Matrix{Float64}(I, 16, 16)),
        [ 0.508263033328  0.196503697504 -0.052925152882  0.064084864827
          0.196503697504  0.558139020203 -0.027458958766 -0.004209046663
         -0.052925152882 -0.027458958766  0.094512347443  0.014837427161
          0.064084864827 -0.004209046663  0.014837427161  0.091432600108 ],
        [0.712925685698, 0.747087023179, 0.307428605440, 0.302378240136], -233.518332194)
    check(fit_vc(bf(
        mu1 = @formula(y1 ~ 1 + relmat(1 | m | id)),
        mu2 = @formula(y2 ~ 1 + relmat(1 | m | id)),
        sigma1 = @formula(sigma1 ~ 1 + relmat(1 | s | id)),
        sigma2 = @formula(sigma2 ~ 1 + relmat(1 | s | id)),
        rho12 = @formula(rho12 ~ 1)); K), split, split_sd, -250.616285934)
    check(fit_vc(bf(
        mu1 = @formula(y1 ~ 1 + animal(1 | p | id)),
        mu2 = @formula(y2 ~ 1 + animal(1 | p | id)),
        sigma1 = @formula(sigma1 ~ 1 + animal(1 | p | id)),
        sigma2 = @formula(sigma2 ~ 1 + animal(1 | p | id)),
        rho12 = @formula(rho12 ~ 1)); A = K), dense, dense_sd, -248.408271675)
    check(fit_vc(bf(
        mu1 = @formula(y1 ~ 1 + animal(1 | m | id)),
        mu2 = @formula(y2 ~ 1 + animal(1 | m | id)),
        sigma1 = @formula(sigma1 ~ 1 + animal(1 | s | id)),
        sigma2 = @formula(sigma2 ~ 1 + animal(1 | s | id)),
        rho12 = @formula(rho12 ~ 1)); A = K), split, split_sd, -250.616285934)

    check(fit_vc(bf(
        mu1 = @formula(y1 ~ 1 + spatial(1 | p | id)),
        mu2 = @formula(y2 ~ 1 + spatial(1 | p | id)),
        sigma1 = @formula(sigma1 ~ 1 + spatial(1 | p | id)),
        sigma2 = @formula(sigma2 ~ 1 + spatial(1 | p | id)),
        rho12 = @formula(rho12 ~ 1)); coords),
        [ 1.699809562373  0.671658926575 -0.229271052703  0.255839420450
          0.671658926575  1.614119674135 -0.084306737380 -0.028139309827
         -0.229271052703 -0.084306737380  0.279950664874  0.075190593830
          0.255839420450 -0.028139309827  0.075190593830  0.324798044140 ],
        [1.303767449499, 1.270480095922, 0.529103642847, 0.569910558018], -249.291389800)
    check(fit_vc(bf(
        mu1 = @formula(y1 ~ 1 + spatial(1 | m | id)),
        mu2 = @formula(y2 ~ 1 + spatial(1 | m | id)),
        sigma1 = @formula(sigma1 ~ 1 + spatial(1 | s | id)),
        sigma2 = @formula(sigma2 ~ 1 + spatial(1 | s | id)),
        rho12 = @formula(rho12 ~ 1)); coords),
        [1.697375464434 0.672697320915 0 0
         0.672697320915 1.613305730745 0 0
         0 0 0.274699936973 0.078645634852
         0 0 0.078645634852 0.315793789303],
        [1.302833628839, 1.270159726469, 0.524118247129, 0.561955326786], -251.419934532)

    # R refused this layout at formula construction for all four providers.
    trait = fit_vc(bf(
        mu1 = @formula(y1 ~ 1 + relmat(1 | a | id)),
        mu2 = @formula(y2 ~ 1 + relmat(1 | b | id)),
        sigma1 = @formula(sigma1 ~ 1 + relmat(1 | a | id)),
        sigma2 = @formula(sigma2 ~ 1 + relmat(1 | b | id)),
        rho12 = @formula(rho12 ~ 1)); K)
    @test coevolution_vc(trait).cov == trait.ranef.Sigma_a
    @test_throws "block layout" coevolution_vc(trait; rule = :drmtmb)
    @test_throws ArgumentError coevolution_vc(trait; rule = :other)

    # A relative spread of 1e-7 passes Julia's usual 1e-6 check, but
    # exceeds drmTMB's sqrt(eps()) tolerance.
    uneven = fit_vc(full; tree = DRModels.make_phy(
        [(17, i, i == 1 ? 1.0000001 : 1.0) for i in 1:16], 16))
    @test_throws "ultrametric" coevolution_vc(uneven; rule = :drmtmb)
    logged = drm(rel, LogNormal(); K, q4_vcov = false,
                 data = (; id, y1 = exp.(y1), y2 = exp.(y2)))
    @test_throws "bivariate Gaussian" coevolution_vc(logged; rule = :drmtmb)
end
