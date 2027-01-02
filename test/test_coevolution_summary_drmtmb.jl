using DRModels, Test, LinearAlgebra

# Totoro reference fits: drmTMB 0.9.0 (R 4.6.1, OPENBLAS_NUM_THREADS=1),
# biv_gaussian(), drm_control(se = FALSE, optimizer = list(rel.tol = 1e-13)).
# Same deterministic 16-tip balanced dataset for phylo (height 2 and height 4),
# block-diagonal phylo (mu1/mu2 vs sigma1/sigma2), relmat(K = ape::vcv(tree, corr=TRUE)),
# animal(A = K), and spatial(4x4 grid).
@testset "coevolution_summary against drmTMB (#2138, #2039)" begin
    id = repeat(1:16; inner = 16)
    t = repeat(1:16, 16) .* (pi / 8)
    y1 = @. sin(2id) + exp(-1 + 0.6cos(3id)) * sin(t)
    y2 = @. cos(id) + 0.3sin(2id) + exp(-0.7 + 0.5sin(4id)) * (cos(t) + 0.2sin(t))
    data = (; id, y1, y2)
    K = [count(d -> i ÷ d == j ÷ d, (1, 2, 4, 8)) / 4 for i in 0:15, j in 0:15]
    coords = hcat((0:15) .% 4, (0:15) .÷ 4)

    fit_cs(f; kwargs...) = drm(f, Gaussian(); data, q4_vcov = false,
                               q4_g_tol = 1e-7, q4_f_reltol = 1e-14, kwargs...)

    expected_axes = (:mu1, :mu2, :sigma1, :sigma2)
    expected_pairs = [
        (:mu1, :mu2), (:mu1, :sigma1), (:mu1, :sigma2),
        (:mu2, :sigma1), (:mu2, :sigma2), (:sigma1, :sigma2),
    ]
    expected_pair_keys = (
        Symbol("mu1:mu2"), Symbol("mu1:sigma1"), Symbol("mu1:sigma2"),
        Symbol("mu2:sigma1"), Symbol("mu2:sigma2"), Symbol("sigma1:sigma2"),
    )

    # drmTMB 0.9.0 coevolution_summary() on full q=4 (phylo h=2, phylo h=4, relmat K, animal A)
    dense_var = (mu1 = 1.649652190170, mu2 = 1.180101047729,
                 sigma1 = 0.308957776796, sigma2 = 0.255497613020)
    dense_sd  = (mu1 = 1.284387865939, mu2 = 1.086324559112,
                 sigma1 = 0.555839704228, sigma2 = 0.505467717090)
    dense_cor = (
        var"mu1:mu2" = 0.561461743814, var"mu1:sigma1" = -0.290257786028,
        var"mu1:sigma2" = 0.316670768954, var"mu2:sigma1" = -0.196929885903,
        var"mu2:sigma2" = -0.094047449933, var"sigma1:sigma2" = 0.278933885227,
    )
    dense_cov = (
        var"mu1:mu2" = 0.783386281746, var"mu1:sigma1" = -0.207219030735,
        var"mu1:sigma2" = 0.205587920717, var"mu2:sigma1" = -0.118910660904,
        var"mu2:sigma2" = -0.051641642375, var"sigma1:sigma2" = 0.078368992813,
    )

    # drmTMB 0.9.0 coevolution_summary() on block-diagonal q=4 (mu1/mu2 vs sigma1/sigma2)
    split_var = (mu1 = 1.650935480724, mu2 = 1.173841821542,
                 sigma1 = 0.311495351065, sigma2 = 0.244162712519)
    split_sd  = (mu1 = 1.284887341647, mu2 = 1.083439809838,
                 sigma1 = 0.558117685676, sigma2 = 0.494128234894)
    split_cor = (
        var"mu1:mu2" = 0.563230067393, var"mu1:sigma1" = 0.0,
        var"mu1:sigma2" = 0.0, var"mu2:sigma1" = 0.0,
        var"mu2:sigma2" = 0.0, var"sigma1:sigma2" = 0.269031108828,
    )
    split_cov = (
        var"mu1:mu2" = 0.784071505045, var"mu1:sigma1" = 0.0,
        var"mu1:sigma2" = 0.0, var"mu2:sigma1" = 0.0,
        var"mu2:sigma2" = 0.0, var"sigma1:sigma2" = 0.074193858398,
    )

    function check_summary(fit, exp_var, exp_sd, exp_cor, exp_cov, ll;
                           height = 1.0, block_diag = false)
        @test !fit.failed
        @test fit.loglik ≈ ll atol = 1e-6
        stored = copy(fit.ranef.Sigma_a)

        s = coevolution_summary(fit; rule = :drmtmb)
        @test keys(s) == (:axes, :variance, :sd, :pair, :correlation, :covariance, :cor, :cov)
        @test s.axes == expected_axes
        @test keys(s.variance) == expected_axes
        @test keys(s.sd) == expected_axes
        @test s.pair == expected_pairs
        @test keys(s.correlation) == expected_pair_keys
        @test keys(s.covariance) == expected_pair_keys

        for (i, ax) in enumerate(expected_axes)
            @test s.variance[ax] ≈ exp_var[ax] atol = 1e-4
            @test s.sd[ax] ≈ exp_sd[ax] atol = 1e-4
            @test s.variance[ax] == s.cov[i, i]
            @test s.sd[ax] == sqrt(s.cov[i, i])
        end
        for (k, pk) in enumerate(expected_pair_keys)
            @test s.correlation[pk] ≈ exp_cor[pk] atol = 1e-4
            @test s.covariance[pk] ≈ exp_cov[pk] atol = 1e-4
            a, b = s.pair[k]
            i = findfirst(==(a), expected_axes)
            j = findfirst(==(b), expected_axes)
            @test s.correlation[pk] == s.cor[i, j]
            @test s.covariance[pk] == s.cov[i, j]
        end
        if block_diag
            for pk in (Symbol("mu1:sigma1"), Symbol("mu1:sigma2"),
                       Symbol("mu2:sigma1"), Symbol("mu2:sigma2"))
                @test iszero(s.correlation[pk])
                @test iszero(s.covariance[pk])
            end
        end

        # Exact algebraic scaling relative to native stored Sigma_a (without mutating fit)
        @test s.cov == height * stored
        @test fit.ranef.Sigma_a == stored
        nat = coevolution_summary(fit)
        @test nat.cov == stored
        @test nat.variance isa Vector{Float64}
        @test nat.sd isa Vector{Float64}
        @test nat.correlation isa Vector{Float64}
        @test nat.covariance isa Vector{Float64}
        @test s.cor == nat.cor
        @test collect(values(s.correlation)) == nat.correlation
        @test collect(values(s.covariance)) ≈ height .* nat.covariance atol = 1e-12
        @test collect(values(s.variance)) ≈ height .* nat.variance atol = 1e-12
        @test collect(values(s.sd)) ≈ sqrt(height) .* nat.sd atol = 1e-12
    end

    full_phylo = bf(
        mu1 = @formula(y1 ~ 1 + phylo(1 | p | id)),
        mu2 = @formula(y2 ~ 1 + phylo(1 | p | id)),
        sigma1 = @formula(sigma1 ~ 1 + phylo(1 | p | id)),
        sigma2 = @formula(sigma2 ~ 1 + phylo(1 | p | id)),
        rho12 = @formula(rho12 ~ 1),
    )
    blk_phylo = bf(
        mu1 = @formula(y1 ~ 1 + phylo(1 | m | id)),
        mu2 = @formula(y2 ~ 1 + phylo(1 | m | id)),
        sigma1 = @formula(sigma1 ~ 1 + phylo(1 | s | id)),
        sigma2 = @formula(sigma2 ~ 1 + phylo(1 | s | id)),
        rho12 = @formula(rho12 ~ 1),
    )

    # Branch-length invariance across tree heights 2 and 4
    s_h2 = nothing
    s_h4 = nothing
    for h in (2.0, 4.0)
        tree = random_balanced_tree(16; branch_length = h / 4)
        f_full = fit_cs(full_phylo; tree)
        check_summary(f_full, dense_var, dense_sd, dense_cor, dense_cov, -248.408271675;
                      height = h)
        if h == 2.0
            s_h2 = coevolution_summary(f_full; rule = :drmtmb)
            # Exact algebra at the R optimum (reconstructed Sigma_a = dense / 2)
            Σ_r = [
                dense_var.mu1            dense_cov.var"mu1:mu2"     dense_cov.var"mu1:sigma1"  dense_cov.var"mu1:sigma2"
                dense_cov.var"mu1:mu2"   dense_var.mu2              dense_cov.var"mu2:sigma1"  dense_cov.var"mu2:sigma2"
                dense_cov.var"mu1:sigma1" dense_cov.var"mu2:sigma1" dense_var.sigma1           dense_cov.var"sigma1:sigma2"
                dense_cov.var"mu1:sigma2" dense_cov.var"mu2:sigma2" dense_cov.var"sigma1:sigma2" dense_var.sigma2
            ] ./ 2.0
            at_r = DRModels._withranef(f_full, merge(f_full.ranef, (; Sigma_a = Σ_r)))
            sr = coevolution_summary(at_r; rule = :drmtmb)
            for ax in expected_axes
                @test sr.variance[ax] ≈ dense_var[ax] atol = 1e-11
                @test sr.sd[ax] ≈ dense_sd[ax] atol = 1e-11
            end
            for pk in expected_pair_keys
                @test sr.correlation[pk] ≈ dense_cor[pk] atol = 1e-11
                @test sr.covariance[pk] ≈ dense_cov[pk] atol = 1e-11
            end
        else
            s_h4 = coevolution_summary(f_full; rule = :drmtmb)
        end
        f_blk = fit_cs(blk_phylo; tree)
        check_summary(f_blk, split_var, split_sd, split_cor, split_cov, -250.616285934;
                      height = h, block_diag = true)
    end
    # Uniform branch rescaling leaves the unit-height report invariant
    @test maximum(abs, s_h2.cov .- s_h4.cov) < 1e-4
    @test maximum(abs, s_h2.cor .- s_h4.cor) < 1e-4

    # Unit-diagonal relmat and animal providers retain their fitted scale
    f_rel = fit_cs(bf(
        mu1 = @formula(y1 ~ 1 + relmat(1 | p | id)),
        mu2 = @formula(y2 ~ 1 + relmat(1 | p | id)),
        sigma1 = @formula(sigma1 ~ 1 + relmat(1 | p | id)),
        sigma2 = @formula(sigma2 ~ 1 + relmat(1 | p | id)),
        rho12 = @formula(rho12 ~ 1)); K)
    check_summary(f_rel, dense_var, dense_sd, dense_cor, dense_cov, -248.408271675; height = 1.0)

    f_ani = fit_cs(bf(
        mu1 = @formula(y1 ~ 1 + animal(1 | p | id)),
        mu2 = @formula(y2 ~ 1 + animal(1 | p | id)),
        sigma1 = @formula(sigma1 ~ 1 + animal(1 | p | id)),
        sigma2 = @formula(sigma2 ~ 1 + animal(1 | p | id)),
        rho12 = @formula(rho12 ~ 1)); A = K)
    check_summary(f_ani, dense_var, dense_sd, dense_cor, dense_cov, -248.408271675; height = 1.0)

    # Spatial provider retains fitted scale and produces consistent correlation/covariance
    f_sp = fit_cs(bf(
        mu1 = @formula(y1 ~ 1 + spatial(1 | p | id)),
        mu2 = @formula(y2 ~ 1 + spatial(1 | p | id)),
        sigma1 = @formula(sigma1 ~ 1 + spatial(1 | p | id)),
        sigma2 = @formula(sigma2 ~ 1 + spatial(1 | p | id)),
        rho12 = @formula(rho12 ~ 1)); coords)
    s_sp = coevolution_summary(f_sp; rule = :drmtmb)
    @test s_sp.cov == f_sp.ranef.Sigma_a
    @test s_sp.cor == coevolution_cor(f_sp).cor

    # Negative controls: split-by-trait layout, non-ultrametric tree, non-Gaussian, unknown rule
    f_trait = fit_cs(bf(
        mu1 = @formula(y1 ~ 1 + relmat(1 | a | id)),
        mu2 = @formula(y2 ~ 1 + relmat(1 | b | id)),
        sigma1 = @formula(sigma1 ~ 1 + relmat(1 | a | id)),
        sigma2 = @formula(sigma2 ~ 1 + relmat(1 | b | id)),
        rho12 = @formula(rho12 ~ 1)); K)
    @test coevolution_summary(f_trait).cov == f_trait.ranef.Sigma_a
    @test_throws ArgumentError coevolution_summary(f_trait; rule = :drmtmb)
    @test_throws ArgumentError coevolution_summary(f_trait; rule = :other)
    @test_throws ArgumentError coevolution_summary(f_trait; rule = "drmtmb")

    uneven = fit_cs(full_phylo; tree = DRModels.make_phy(
        [(17, i, i == 1 ? 1.0000001 : 1.0) for i in 1:16], 16))
    @test_throws ArgumentError coevolution_summary(uneven; rule = :drmtmb)

    rel_form = bf(
        mu1 = @formula(y1 ~ 1 + relmat(1 | p | id)),
        mu2 = @formula(y2 ~ 1 + relmat(1 | p | id)),
        sigma1 = @formula(sigma1 ~ 1 + relmat(1 | p | id)),
        sigma2 = @formula(sigma2 ~ 1 + relmat(1 | p | id)),
        rho12 = @formula(rho12 ~ 1))
    f_ln = drm(rel_form, LogNormal(); K, q4_vcov = false,
               data = (; id, y1 = exp.(y1), y2 = exp.(y2)))
    @test_throws ArgumentError coevolution_summary(f_ln; rule = :drmtmb)
end
