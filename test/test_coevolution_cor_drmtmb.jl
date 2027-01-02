using DRModels, LinearAlgebra, Test

@testset "coevolution_cor against native drmTMB (#2138)" begin
    # Identical deterministic data in both languages. Each group spans a full
    # period so its two means and log scales can vary independently.
    n = 16
    labels = ["s" * lpad(i, 2, '0') for i in 1:n]
    g = repeat(1:n, inner = 24)
    t = repeat(1:24, n) .* π ./ 12
    u, v = sin.(1.7 .* g), cos.(2.3 .* g)
    w, z = sin.(0.8 .* g), cos.(1.1 .* g)
    y1 = @. u + exp(-0.9 + 0.5*w + 0.15*u) * sin(t)
    y2 = @. 0.4*u + v + exp(-0.7 + 0.55*z - 0.18*w + 0.12*v) * (cos(t) + 0.2*sin(t))
    data = (; id = labels[g], y1, y2)

    A = [i == j ? 1.0 : cld(i, 2) == cld(j, 2) ? 0.25 : 0.0 for i in 1:n, j in 1:n]
    K = [0.35^abs(i-j) for i in 1:n, j in 1:n]
    cell = mod.(7 .* (1:n), n)
    coords = hcat(mod.(cell, 4), div.(cell, 4))
    # ape::stree(16, type = "balanced") with unit branches. Height four
    # changes the covariance scale but cancels from the correlations.
    nodes = labels
    while length(nodes) > 1
        nodes = ["($(nodes[i]):1,$(nodes[i+1]):1)" for i in 1:2:length(nodes)]
    end
    tree = only(nodes) * ";"

    # Totoro, drmTMB fe68249fe0a67e2e74edbbe062f3e7ac61174790, pkgload::load_all().
    # biv_gaussian(), ML, se = FALSE, nlminb rel.tol = 1e-12. All fits converged.
    # coevolution_cor(fit)$cor[lower.tri(...)] in R column order for the full
    # block (12, 13, 14, 23, 24, 34), then the two free entries (12, 34)
    # for separate mean and scale blocks. R names both dimensions with axes.
    cases = (
        (animal, (; A),
         (0.239279510173, 0.402090399691, 0.145563840617, 0.238541569832, 0.158059837642, -0.434962088954),
         (0.239949021677, -0.441234266952)),
        (spatial, (; coords),
         (-0.005026575412, 0.322878349090, 0.103442580500, 0.059989193831, 0.210473284693, -0.540693052534),
         (-0.004831201431, -0.513544055962)),
        (phylo, (; tree),
         (0.244397744436, 0.497010369523, 0.147132421234, 0.504002992327, 0.040853462232, -0.352773470431),
         (0.244790251914, -0.377701239745)),
        (relmat, (; K = Matrix{Float64}(I, n, n)),
         (0.235502888623, 0.379820002194, 0.164025198586, 0.091355727223, 0.250387234113, -0.479071952456),
         (0.236498084574, -0.479059058833)),
        (relmat, (; K),
         (0.188746124530, 0.456198233275, 0.186189722954, 0.113971726528, 0.323554241421, -0.356659367083),
         (0.189480077117, -0.380755718895)),
    )
    for (marker, provider, full, split) in cases
        name = marker === relmat ? (isdiag(provider.K) ? "relmat identity" : "relmat correlated") :
               string(marker)
        @testset "$name split=$separate" for separate in (false, true)
            model = bf(
                mu1 = @formula(y1 ~ 1 + marker(1 | p | id)),
                mu2 = @formula(y2 ~ 1 + marker(1 | p | id)),
                sigma1 = separate ? @formula(sigma1 ~ 1 + marker(1 | q | id)) :
                                    @formula(sigma1 ~ 1 + marker(1 | p | id)),
                sigma2 = separate ? @formula(sigma2 ~ 1 + marker(1 | q | id)) :
                                    @formula(sigma2 ~ 1 + marker(1 | p | id)),
                rho12 = @formula(rho12 ~ 1),
            )
            fit = drm(model, Gaussian(); data, provider..., q4_g_tol = 1e-9,
                      q4_f_reltol = 1e-15, q4_vcov = !separate)
            if separate
                # Check stationarity only on the free parameters. The public
                # fit diagnostic also scores the four fixed Cholesky entries.
                lc = Dict(fit.blocks)[:phylocov]
                pinned = lc[[3, 4, 6, 7]]
                @test DRModels._q4_fit_status(fit.ranef.prob, fit.ranef.Q_cond,
                    fit.theta, fit.loglik, fit.converged; pinned) == :converged
            else
                @test is_converged(fit)
            end
            result = coevolution_cor(fit)
            @test keys(result) == (:cor, :axes)
            @test result.axes == (:mu1, :mu2, :sigma1, :sigma2)
            @test issymmetric(result.cor)
            @test diag(result.cor) == ones(4)

            a, b, c, d, e, f = separate ? (split[1], 0, 0, 0, 0, split[2]) : full
            expected = [1 a b c; a 1 d e; b d 1 f; c e f 1]
            # Separate optimizers and inner mode solves. Compare each entry,
            # including the small negative spatial correlations, in absolute units.
            @test maximum(abs, result.cor - expected) < 5e-5
            if separate
                @test iszero(result.cor[1:2, 3:4])
            elseif marker === phylo
                # Isolate the accessor from fitting error. Use the native R
                # coevolution_vc(fit)$cov on both tree scales (#2039).
                cov_r = [
                    1.6767077784594444  0.4206393368081341  0.2736412909803561  0.0920857222651267
                    0.4206393368081341  1.7667211253285950  0.2848423808905639  0.0262463004649535
                    0.2736412909803561  0.2848423808905639  0.1807902405127443 -0.0725001051040635
                    0.0920857222651267  0.0262463004649535 -0.0725001051040635  0.2336202341139822
                ]
                for height in (1, 4)
                    re = merge(fit.ranef, (; Sigma_a = cov_r / height))
                    fixed = coevolution_cor(DRModels._withranef(fit, re))
                    @test maximum(abs, fixed.cor - expected) < 1e-12
                end
            end
        end
    end
end
