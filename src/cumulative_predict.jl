# CumulativeLogit prediction design (#1121).
#
# The ordinal fitter drops the location intercept after `_design`, because the
# cutpoints absorb it (src/cumulative.jl), and the fit keeps the user's formula.
# The generic `_predict_design` (src/gaussian_core.jl) rebuilt the `mu` design
# from that formula, so StatsModels' implicit intercept came back and the #1000
# column check refused every `newdata`, the training data included, with a
# message about factor levels. This method makes the fitter's projection: build
# the design with the intercept, so factor contrasts are coded as at fit time,
# then drop that column. The #1000 check then runs on the projected names. η is
# the location linear predictor X·β, which drmTMB returns on both the link and
# the response scale (`_mean_response` is the identity for this family).
function _cumulative_predict_eta(X, β, off, p::Symbol)
    X isa AbstractMatrix || throw(ArgumentError("predict: `$p` design must be a matrix"))
    β isa AbstractVector || throw(ArgumentError("predict: `$p` coefficients must be a vector"))
    size(X, 2) == length(β) || throw(ArgumentError(
        "predict: `$p` design has $(size(X, 2)) columns but $(length(β)) coefficients"))
    finite_real(x) = x isa Real && isfinite(x)
    all(finite_real, X) || throw(ArgumentError("predict: `$p` design contains non-finite or non-real values"))
    all(finite_real, β) || throw(ArgumentError("predict: `$p` coefficients must be finite real values"))
    if off !== nothing
        if off isa Real
            isfinite(off) || throw(ArgumentError("predict: `$p` offset must be finite"))
        elseif off isa AbstractVector
            length(off) == size(X, 1) || throw(ArgumentError(
                "predict: `$p` offset has length $(length(off)); expected $(size(X, 1))"))
            all(finite_real, off) || throw(ArgumentError("predict: `$p` offset must contain finite real values"))
        else
            throw(ArgumentError("predict: `$p` offset must be a real scalar or a vector with one value per row"))
        end
    end
    η = X * β
    off === nothing || (η = η .+ off)
    all(isfinite, η) || throw(ArgumentError("predict: `$p` linear predictor contains non-finite values"))
    return η
end

function _predict_design(fit::DrmFit{<:CumulativeLogit}, resp::Symbol, rhs, ndr, p::Symbol,
                         cache, off)
    _, X, nms = _design(resp, rhs, ndr; schema_cache = cache, schema_key = p,
                        store_schema = false)
    size(X, 2) == length(nms) || throw(ArgumentError(
        "predict: `$p` design column count does not match its column names"))
    ic = findfirst(==("(Intercept)"), nms)
    if p === :mu && ic !== nothing
        keep = setdiff(1:length(nms), ic)
        X = X[:, keep]; nms = nms[keep]
    end
    fitted = _block_coefnames(fit, p)
    if fitted !== nothing && nms != fitted
        throw(ArgumentError("predict: the `$p` design built from `newdata` has columns " *
            "[" * join(nms, ", ") * "] but the fitted coefficients are [" *
            join(fitted, ", ") * "]. A factor in `newdata` probably has a different set " *
            "or order of levels than the data the model was fitted to; supply every " *
            "fitted level (unused rows can be dropped from the result afterwards)."))
    end
    η = _cumulative_predict_eta(X, coef(fit, p), off, p)
    return X, η
end
