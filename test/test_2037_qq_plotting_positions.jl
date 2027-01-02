# refs #2037: keep R plotting positions when nonfinite Q–Q residuals are omitted.
# Native Julia still ranks the finite residuals first. The explicit drmTMB rule
# assigns ppoints on the ranked sample (Inf included, NaN excluded) and then
# applies the same finite mask to the plot coordinates.
using DRModels
using Test, Random, Distributions

function _issue_2037_gaussian_y()
    # 400 standard-normal quantiles plus the two extremes named in #2037.
    return vcat(quantile.(Normal(), DRModels._ppoints(400)), 16.0, -16.0)
end

function _issue_2037_fit()
    y = _issue_2037_gaussian_y()
    return drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), Gaussian(); data = (; y))
end

# Coordinates a Q–Q / worm figure consumes from realization 1.
_qq_plot_xy(d) = (Float64.(d.theoretical[d.sim .== 1]), Float64.(d.sample[d.sim .== 1]))
_worm_plot_xy(d) = (Float64.(d.theoretical[d.sim .== 1]), Float64.(d.deviation[d.sim .== 1]))

@testset "refs #2037 Q–Q plotting positions when nonfinite residuals are omitted" begin
    @testset "native finite-first ranking is unchanged" begin
        z = [-1.0, 0.0, Inf, 1.0, NaN]
        native = DRModels._qq_rank_realization(z, :native)
        @test native.sample == [-1.0, 0.0, 1.0]
        @test native.rank == [1, 2, 3]
        @test native.theoretical ≈ quantile.(Normal(), DRModels._ppoints(3))
        @test native.deviation ≈ native.sample .- native.theoretical
    end

    @testset "drmTMB ranks Inf with the sample, then omits it" begin
        # Positive Inf is last after sorting 402 ranked residuals.
        z = vcat(collect(range(-3.0, 3.0; length = 401)), Inf)
        drm = DRModels._qq_rank_realization(z, :drmtmb)
        grid402 = quantile.(Normal(), DRModels._ppoints(402))
        grid401 = quantile.(Normal(), DRModels._ppoints(401))
        @test length(drm.sample) == 401
        @test all(isfinite, drm.sample)
        @test drm.rank == collect(1:401)
        @test drm.theoretical ≈ grid402[1:401]
        @test maximum(drm.theoretical) ≈ 2.675459605692732 atol = 1e-12
        @test maximum(drm.theoretical) ≈ grid402[401] atol = 1e-12
        # Finite-first ranking of the same 401 values uses the 401-point grid.
        native = DRModels._qq_rank_realization(z, :native)
        @test native.theoretical ≈ grid401
        @test maximum(native.theoretical) ≈ 3.024096890448567 atol = 1e-12
        @test maximum(drm.theoretical) != maximum(native.theoretical)

        # Negative Inf is first; remaining ranks keep the full-sample grid.
        zneg = vcat(-Inf, collect(range(-3.0, 3.0; length = 401)))
        drmneg = DRModels._qq_rank_realization(zneg, :drmtmb)
        @test drmneg.rank == collect(2:402)
        @test drmneg.theoretical ≈ grid402[2:402]
        @test drmneg.sample == collect(range(-3.0, 3.0; length = 401))
    end

    @testset "drmTMB drops NaN before ranking, as R sort() does" begin
        z = [-2.0, NaN, -1.0, 0.5, Inf, 1.5]
        drm = DRModels._qq_rank_realization(z, :drmtmb)
        # Ranked length is 5 (NaN excluded, Inf included); Inf is omitted after.
        @test drm.rank == [1, 2, 3, 4]
        @test drm.sample == [-2.0, -1.0, 0.5, 1.5]
        @test drm.theoretical ≈ quantile.(Normal(), DRModels._ppoints(5))[1:4]
        native = DRModels._qq_rank_realization(z, :native)
        @test native.rank == [1, 2, 3, 4]
        @test native.theoretical ≈ quantile.(Normal(), DRModels._ppoints(4))
    end

    @testset "issue Gaussian fit: native vs explicit drmTMB rule" begin
        fit = _issue_2037_fit()
        r = residuals(fit; type = :quantile)
        @test length(r) == 402
        q_native = qq_data(fit)
        q_native_rule = qq_data(fit; rule = :native)
        q_drm = qq_data(fit; rule = :drmtmb)
        w_native = worm_data(fit)
        w_drm = worm_data(fit; rule = :drmtmb)
        @test q_native.sample == q_native_rule.sample
        @test q_native.theoretical == q_native_rule.theoretical
        @test q_native.kind === :qq && q_drm.kind === :qq
        @test w_native.kind === :worm && w_drm.kind === :worm
        @test w_drm.sample == q_drm.sample
        @test w_drm.theoretical == q_drm.theoretical
        @test w_drm.deviation ≈ q_drm.sample .- q_drm.theoretical

        n_inf = count(!isfinite, r)
        if n_inf == 0
            # Current Gaussian quantile residuals stay finite (exact z-score),
            # so both rules keep all 402 points and the same plotting grid.
            @test all(isfinite, r)
            @test length(q_native.sample) == 402
            @test length(q_drm.sample) == 402
            @test q_native.theoretical ≈ q_drm.theoretical
            @test maximum(q_drm.theoretical) ≈
                  quantile(Normal(), DRModels._ppoints(402)[402]) atol = 1e-12
        else
            # drmTMB overflow path: omit the infinite residual, keep the
            # 402-point theoretical grid. Native re-ranks the finite remainder.
            @test n_inf == 1
            @test count(isinf, r) == 1
            @test length(q_drm.sample) == 401
            @test length(q_native.sample) == 401
            @test maximum(q_drm.theoretical) ≈ 2.675459605692732 atol = 1e-5
            @test maximum(q_native.theoretical) ≈ 3.024096890448567 atol = 1e-5
            @test q_drm.theoretical ≈
                  quantile.(Normal(), DRModels._ppoints(402))[q_drm.rank]
        end

        # Plot coordinates are the same tables the Q–Q and worm figures draw.
        xq, yq = _qq_plot_xy(q_drm)
        xw, yw = _worm_plot_xy(w_drm)
        @test xq == q_drm.theoretical
        @test yq == q_drm.sample
        @test xw == w_drm.theoretical
        @test yw ≈ w_drm.deviation
        @test xq == xw
        xn, yn = _qq_plot_xy(q_native)
        @test xn == q_native.theoretical
        @test yn == q_native.sample
    end

    @testset "public qq_data and worm_data pass the rule through" begin
        # Gaussian quantile residuals are exact z-scores, so an infinite one is
        # made by hand: one observed value of the fitted issue data set to Inf.
        fit = _issue_2037_fit()
        fit.obs[:mu][401] = Inf
        @test count(isinf, residuals(fit; type = :quantile)) == 1
        for data in (qq_data, worm_data)
            @test maximum(data(fit).theoretical) ≈ 3.024096890448567 atol = 1e-10
            @test maximum(data(fit; rule = :drmtmb).theoretical) ≈ 2.675459605692732 atol = 1e-10
        end
    end

    @testset "rule validation and plot entry points accept the keyword" begin
        fit = _issue_2037_fit()
        @test_throws ArgumentError qq_data(fit; rule = :other)
        @test_throws ArgumentError worm_data(fit; rule = :other)
        # `rule` is consumed while preparing the data. Without Makie the drawing
        # stub then throws; with Makie the figure is returned.
        err_qq = try
            qq_plot(fit; rule = :drmtmb)
            nothing
        catch e
            e
        end
        err_worm = try
            worm_plot(fit; rule = :drmtmb)
            nothing
        catch e
            e
        end
        if isempty(methods(drm_figure))
            @test err_qq isa MethodError && occursin("drm_figure", sprint(showerror, err_qq))
            @test err_worm isa MethodError && occursin("drm_figure", sprint(showerror, err_worm))
        else
            @test err_qq === nothing
            @test err_worm === nothing
        end
        @test_throws ArgumentError qq_plot(fit; rule = :other)
        @test_throws ArgumentError worm_plot(fit; rule = :other)
    end
end

# Optional rendered-plot check: default CI has no Makie, so this block is skipped
# unless CairoMakie and AlgebraOfGraphics are already available.
const _HAS_MAKIE_2037 = Base.find_package("CairoMakie") !== nothing &&
    Base.find_package("AlgebraOfGraphics") !== nothing

@testset "refs #2037 rendered Q–Q and worm plot positions" begin
    if !_HAS_MAKIE_2037
        @test_skip "CairoMakie + AlgebraOfGraphics not installed"
    else
        using CairoMakie, AlgebraOfGraphics
        fit = _issue_2037_fit()
        q = qq_data(fit; rule = :drmtmb)
        w = worm_data(fit; rule = :drmtmb)
        fig_qq = qq_plot(fit; rule = :drmtmb)
        fig_worm = worm_plot(fit; rule = :drmtmb)
        @test fig_qq isa CairoMakie.Figure
        @test fig_worm isa CairoMakie.Figure
        ax_qq = fig_qq.content[1]
        ax_worm = fig_worm.content[1]
        scatter_qq = only(p for p in ax_qq.scene.plots if p isa CairoMakie.Scatter)
        scatter_worm = only(p for p in ax_worm.scene.plots if p isa CairoMakie.Scatter)
        pts_qq = scatter_qq[1][]
        pts_worm = scatter_worm[1][]
        @test [p[1] for p in pts_qq] ≈ q.theoretical
        @test [p[2] for p in pts_qq] ≈ q.sample
        @test [p[1] for p in pts_worm] ≈ w.theoretical
        @test [p[2] for p in pts_worm] ≈ w.deviation
        @test maximum(p[1] for p in pts_qq) ≈ maximum(q.theoretical)
        @test maximum(p[1] for p in pts_worm) ≈ maximum(w.theoretical)
    end
end
