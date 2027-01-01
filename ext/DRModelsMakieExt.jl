module DRModelsMakieExt

# Makie/AoG drawing extension for DRModels's backend-free visualization preparers.
# Loads only when a Makie backend and AlgebraOfGraphics are in scope
# (`using CairoMakie, AlgebraOfGraphics`). Arc 0 drawings are mostly raw Makie;
# AlgebraOfGraphics is in the extension gate to match the HSquared house pattern.
# Florence's Confidence Eye contract applies to `:profile`.

using DRModels
using AlgebraOfGraphics
using Makie
using Printf: @sprintf
import DRModels: drm_figure

function _infer_kind(d::NamedTuple)
    hasproperty(d, :kind) && d.kind in (:worm, :qq, :centile) && return d.kind
    hasproperty(d, :deviance) && hasproperty(d, :cutoff) && hasproperty(d, :estimate) &&
        return :profile
    hasproperty(d, :z) && hasproperty(d, :k1) && hasproperty(d, :k2) &&
        return :parameter_surface
    hasproperty(d, :rho) && hasproperty(d, :constant) && return :corpairs
    throw(ArgumentError(
        "drm_figure: cannot infer the figure kind from this data; pass " *
        "`kind = :profile | :parameter_surface | :corpairs | :worm | :qq | :centile`",
    ))
end

function drm_figure(data::NamedTuple; kind::Symbol=_infer_kind(data), kwargs...)
    kind === :profile && return _profile(data; kwargs...)
    kind === :parameter_surface && return _parameter_surface(data; kwargs...)
    kind === :corpairs && return _corpairs(data; kwargs...)
    kind === :worm && return _qq_like(data, :worm; kwargs...)
    kind === :qq && return _qq_like(data, :qq; kwargs...)
    kind === :centile && return _centile(data; kwargs...)
    throw(ArgumentError(
        "drm_figure: unknown kind :$kind (supported: :profile, :parameter_surface, " *
        ":corpairs, :worm, :qq, :centile)",
    ))
end

# ── :profile — profile deviance + Confidence Eye ────────────────────────────────
# Pale compatibility region (deviance ≤ cutoff), darker outline, hollow estimate.
function _profile(
    d::NamedTuple;
    title="Profile likelihood",
    hue=:steelblue,
    kwargs...,
)
    _check_drawing_options(:profile, kwargs, :title, :hue)
    !isempty(d.x) && length(d.x) == length(d.deviance) || throw(ArgumentError(
        "drm_figure(kind = :profile): x and deviance must be non-empty and of equal length"))
    level = get(d, :level, 0.95)
    level isa Real && isfinite(level) && 0 < level < 1 || throw(ArgumentError(
        "drm_figure(kind = :profile): level must be finite and strictly between 0 and 1"))
    x = Float64.(d.x)
    dev = Float64.(d.deviance)
    all(_finite_float, (d.estimate, d.cutoff)) || throw(ArgumentError(
        "drm_figure(kind = :profile): estimate and cutoff must be finite"))
    est = Float64(d.estimate)
    cutoff = Float64(d.cutoff)
    lo, hi, lo_found, hi_found = _profile_interval(x, dev, cutoff, est)
    param = hasproperty(d, :param) ? string(d.param) : "θ"
    coef = hasproperty(d, :coef) ? string(d.coef) : ""
    xlab = isempty(coef) ? param : "$param · $coef"
    # An endpoint is named only where the sampled deviance crosses the cutoff (#1990).
    ends = join((lo_found ? @sprintf("%.3g", lo) : "not reached",
                 hi_found ? @sprintf("%.3g", hi) : "not reached"), ", ")
    caveat = lo_found && hi_found ?
        @sprintf("Confidence Eye: pale region = %.0f%% profile interval [%s]; hollow = MLE",
                 100 * level, ends) :
        @sprintf("%.0f%% profile interval [%s]; hollow = MLE\nPale region stops at the grid edge; widen `span`",
                 100 * level, ends)

    fig = Figure(; size=(720, 420))
    ax = Axis(
        fig[1, 1];
        title=title,
        subtitle=caveat,
        xlabel=xlab,
        ylabel="profile deviance 2(ℓ̂ − ℓ)",
    )
    # Pale fill under the curve inside the compatibility region.
    inside = (x .>= lo) .& (x .<= hi)
    if any(inside)
        xs = x[inside]
        ys = min.(dev[inside], cutoff)
        band!(ax, xs, zero(xs), ys; color=(hue, 0.18))
        lines!(ax, xs, ys; color=hue, linewidth=1.5)          # darker upper outline
        lines!(ax, [lo, hi], [0.0, 0.0]; color=hue, linewidth=1.5)
        lo_found && lines!(ax, [lo, lo], [0.0, min(cutoff, _interp_dev(x, dev, lo))]; color=hue, linewidth=1.2)
        hi_found && lines!(ax, [hi, hi], [0.0, min(cutoff, _interp_dev(x, dev, hi))]; color=hue, linewidth=1.2)
    end
    lines!(ax, x, dev; color=:black, linewidth=2.0)
    hlines!(ax, [cutoff]; color=(:gray, 0.7), linestyle=:dash)
    # Hollow point estimate at the MLE (deviance ≈ 0).
    scatter!(
        ax,
        [est],
        [0.0];
        marker=:circle,
        color=:white,
        strokecolor=hue,
        strokewidth=1.8,
        markersize=12,
    )
    return fig
end

# `(lo, hi, lo_found, hi_found)`: the sampled region with deviance ≤ cutoff, and for each end
# whether a crossing was bracketed. An end that was not is only the grid edge (or the estimate).
function _profile_interval(x::AbstractVector, dev::AbstractVector, cutoff::Real, est::Real)
    n = length(x)
    # Leftmost / rightmost grid points with deviance ≤ cutoff, then linear refine.
    inside = findall(d -> d <= cutoff + 1e-12, dev)
    isempty(inside) && return (est, est, false, false)
    iL, iR = first(inside), last(inside)
    lo = Float64(x[iL])
    hi = Float64(x[iR])
    lo_found = iL > 1 && isfinite(dev[iL - 1])
    hi_found = iR < n && isfinite(dev[iR + 1])
    if lo_found
        lo = _cross(x[iL - 1], dev[iL - 1], x[iL], dev[iL], cutoff)
    end
    if hi_found
        hi = _cross(x[iR], dev[iR], x[iR + 1], dev[iR + 1], cutoff)
    end
    return (lo, hi, lo_found, hi_found)
end

function _cross(x0, y0, x1, y1, c)
    dy = y1 - y0
    abs(dy) < 1e-15 && return x0
    t = (c - y0) / dy
    return x0 + t * (x1 - x0)
end

function _interp_dev(x, dev, t)
    i = searchsortedlast(x, t)
    i < 1 && return Float64(dev[1])
    i >= length(x) && return Float64(dev[end])
    x0, x1 = x[i], x[i + 1]
    abs(x1 - x0) < 1e-15 && return Float64(dev[i])
    w = (t - x0) / (x1 - x0)
    return (1 - w) * Float64(dev[i]) + w * Float64(dev[i + 1])
end

# ── :parameter_surface — 2-D profile deviance ───────────────────────────────────
function _parameter_surface(
    d::NamedTuple;
    title="Profile deviance surface",
    kwargs...,
)
    _check_drawing_options(:parameter_surface, kwargs, :title)
    !isempty(d.x) && !isempty(d.y) || throw(ArgumentError(
        "drm_figure(kind = :parameter_surface): x and y must be non-empty"))
    size(d.z) == (length(d.x), length(d.y)) || throw(ArgumentError(
        "drm_figure(kind = :parameter_surface): size(z) must equal (length(x), length(y))"))
    x = Float64.(d.x)
    y = Float64.(d.y)
    z = Matrix{Float64}(d.z)
    fig = Figure(; size=(720, 480))
    ax = Axis(
        fig[1, 1];
        title=title,
        subtitle="profile deviance 2(ℓ̂ − ℓ); χ²₂ contours = joint regions",
        xlabel="θ[$(d.k1)]",
        ylabel="θ[$(d.k2)]",
    )
    hm = heatmap!(ax, x, y, z; colormap=:viridis)
    Colorbar(fig[1, 2], hm; label="profile deviance")
    # Hollow marker near the MLE (grid minimum).
    ij = argmin(z)
    scatter!(
        ax,
        [x[ij[1]]],
        [y[ij[2]]];
        marker=:circle,
        color=:white,
        strokecolor=:black,
        strokewidth=1.6,
        markersize=11,
    )
    return fig
end

# ── :corpairs — residual ρ12 summary ────────────────────────────────────────────
function _corpairs(
    d::NamedTuple;
    title="Residual correlation ρ12",
    kwargs...,
)
    _check_drawing_options(:corpairs, kwargs, :title)
    all(_finite_float, d.rho) || throw(ArgumentError(
        "drm_figure(kind = :corpairs): rho values must be finite"))
    ρ = Float64.(d.rho)
    fig = Figure(; size=(640, 360))
    if isempty(ρ)
        ax = Axis(fig[1, 1]; title=title, subtitle="no ρ12 (univariate / absent)")
        text!(ax, 0.5, 0.5; text="(no between-response correlation)", align=(:center, :center))
        hidedecorations!(ax)
        return fig
    end
    if d.constant
        ax = Axis(
            fig[1, 1];
            title=title,
            subtitle=@sprintf("constant ρ12 = %.4f", ρ[1]) * (get(d, :modelled, false) ? "" : " (rho12 ~ 1)"),
            xlabel="ρ12",
            ylabel="",
        )
        ylims!(ax, 0.0, 1.0)
        xlims!(ax, -1.05, 1.05)
        vlines!(ax, [0.0]; color=(:gray, 0.4), linestyle=:dash)
        scatter!(
            ax,
            [ρ[1]],
            [0.5];
            marker=:circle,
            color=:white,
            strokecolor=:steelblue,
            strokewidth=2.0,
            markersize=16,
        )
    else
        n = length(ρ)
        ax = Axis(
            fig[1, 1];
            title=title,
            subtitle="observation-wise ρ12 = tanh(Xρ·β̂_ρ)",
            xlabel="observation index",
            ylabel="ρ12",
        )
        lines!(ax, 1:n, ρ; color=:steelblue, linewidth=1.5)
        scatter!(ax, 1:n, ρ; color=:steelblue, markersize=5)
        hlines!(ax, [0.0]; color=(:gray, 0.4), linestyle=:dash)
        ylims!(ax, -1.05, 1.05)
    end
    return fig
end

_finite_float(v) = v isa Real && isfinite(Float64(v))

# Explicit drawing keywords have already been consumed by the caller.
function _check_drawing_options(kind::Symbol, kwargs, allowed...)
    isempty(kwargs) && return nothing
    hint = isempty(allowed) ? "this figure takes no drawing options" :
           "allowed keyword(s): " * join(allowed, ", ")
    throw(ArgumentError(
        "drm_figure(kind = :$kind): unsupported keyword(s) " * join(keys(kwargs), ", ") *
        "; " * hint))
end

# ── :worm / :qq — randomized quantile residuals (drmTMB worm_plot / qq_plot) ────
# Confidence-Eye envelope styling: pale ribbon + darker outline across the nsim
# realizations; hollow points for realization 1; dotted reference line.
function _qq_like(d::NamedTuple, kind::Symbol; kwargs...)
    _check_drawing_options(kind, kwargs)
    worm = kind === :worm
    yall = Float64.(worm ? d.deviation : d.sample)
    primary = d.sim .== 1
    x = Float64.(d.theoretical[primary])
    y = yall[primary]
    fig = Figure(; size=(720, 480))
    ax = Axis(
        fig[1, 1];
        title=worm ? "Worm plot of randomized quantile residuals" :
              "Normal QQ plot of randomized quantile residuals",
        subtitle=worm ?
            "Fixed-effect adequacy: flat = no detectable departure from N(0,1); a bend flags mis-specification." :
            "Fixed-effect adequacy: on the line = no detectable departure from N(0,1).",
        xlabel="Theoretical N(0,1) quantile",
        ylabel=worm ? "Deviation (ordered residual - theoretical quantile)" :
               "Randomized quantile residual",
    )
    if isempty(d.sim)                 # every residual was non-finite: nothing to place
        text!(ax, 0.5, 0.5; text="(no finite quantile residuals)", align=(:center, :center),
              space=:relative)
        return fig
    end
    if maximum(d.sim) > 1
        ex, lo, hi = DRModels._adequacy_envelope(d, yall)
        band!(ax, ex, lo, hi; color=(:gray75, 0.35))
        lines!(ax, ex, lo; color=:gray45, linewidth=0.8)
        lines!(ax, ex, hi; color=:gray45, linewidth=0.8)
    end
    if worm
        hlines!(ax, [0.0]; color=:gray55, linestyle=:dot)
    else
        ablines!(ax, 0.0, 1.0; color=:gray55, linestyle=:dot)
    end
    scatter!(ax, x, y; marker=:circle, color=:white, strokecolor="#0072B2",
             strokewidth=1.2, markersize=8)
    if worm && length(x) >= 4
        # Cubic least-squares trend (drmTMB: geom_smooth(lm, y ~ poly(x, 3))).
        X = hcat(ones(length(x)), x, x .^ 2, x .^ 3)
        b = X \ y
        xs = range(minimum(x), maximum(x); length=200)
        lines!(ax, xs, [b[1] + b[2] * t + b[3] * t^2 + b[4] * t^3 for t in xs];
               color="#D55E00", linewidth=1.5)
    end
    return fig
end

# ── :centile — model-conditional centile curves (drmTMB centile_chart) ──────────
function _centile(d::NamedTuple; kwargs...)
    _check_drawing_options(:centile, kwargs)
    isempty(d.prob) && throw(ArgumentError(
        "drm_figure(kind = :centile): no centiles to draw (`prob` is empty)"))
    caption = DRModels._centile_caption(d.reference)
    fig = Figure(; size=(720, 480))
    ax = Axis(
        fig[1, 1];
        title="Model-conditional centile chart",
        subtitle="Plug-in centiles at θ̂, not a population reference standard.",
        xlabel=string(d.covariate),
        ylabel="Fitted response quantile",
    )
    for curve in DRModels._centile_curves(d)
        lines!(ax, curve.x, curve.value; linewidth=1.5, label=@sprintf("%g%%", 100 * curve.prob))
    end
    axislegend(ax, "Centile"; position=:lt)
    Label(
        fig[2, 1],
        caption;
        word_wrap=true,
        tellwidth=false,
        justification=:left,
        fontsize=12,
        color=:gray35,
    )
    rowgap!(fig.layout, 10)
    return fig
end

end # module
