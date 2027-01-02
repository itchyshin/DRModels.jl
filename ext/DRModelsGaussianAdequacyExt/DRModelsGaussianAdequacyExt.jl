module DRModelsGaussianAdequacyExt

import DRModels
import Makie: Axis

include("panel.jl")

function adequacy_plot(plot, fit, kind, rule; seed=nothing, nsim=1, response=nothing, kwargs...)
    if rule === :native
        # Leave the package's marginal reference and drawing defaults alone.
        return invoke(plot, Tuple{DRModels.DrmFit}, fit; seed, nsim, response, kwargs...)
    end
    rule === :drmtmb || throw(ArgumentError("rule must be :native or :drmtmb"))
    # Only the named plot can choose its kind. Changing it in the renderer
    # would put the Q–Q guide on a worm plot, or vice versa.
    haskey(kwargs, :kind) && throw(ArgumentError("choose qq_plot or worm_plot instead of passing kind"))
    panel = conditional_panel(fit, kind; seed, nsim, response)
    fig = DRModels.drm_figure(panel; kind, kwargs...)
    ax = only(a for a in fig.content if a isa Axis)
    guide = kind === :qq ? "compare the ordered residuals with the diagonal." :
                           "look for a flat trend near zero."
    ax.subtitle[] = "Conditional-model adequacy: " * guide * "\nNot a validity or calibration claim."
    return fig
end

"""
    qq_plot(fit::DrmFit{Gaussian}; rule=:native, seed=nothing, nsim=1)

Use `rule=:drmtmb` to assess the univariate Gaussian distribution conditional on the
fitted group effects. The default keeps the native quantile reference.
For example, call `qq_plot(fit; rule=:drmtmb, seed=74, nsim=3)` after loading
a Makie backend and AlgebraOfGraphics.
"""
function DRModels.qq_plot(fit::DRModels.DrmFit{DRModels.Gaussian}; rule=:native, kwargs...)
    return adequacy_plot(DRModels.qq_plot, fit, :qq, rule; kwargs...)
end

"""
    worm_plot(fit::DrmFit{Gaussian}; rule=:native, seed=nothing, nsim=1)

Draw the deviations from the Gaussian Q–Q line. For the conditional reference
in `qq_plot(fit; rule=:drmtmb)`, use `worm_plot(fit; rule=:drmtmb)`.
"""
function DRModels.worm_plot(fit::DRModels.DrmFit{DRModels.Gaussian}; rule=:native, kwargs...)
    return adequacy_plot(DRModels.worm_plot, fit, :worm, rule; kwargs...)
end

end
