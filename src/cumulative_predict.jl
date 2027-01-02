# The cutpoints absorb the location intercept (#1121). Use the same projection
# for direct calls and for predict / predict_parameters, which pass the keyword
# explicitly. The shared helper applies fitted contrasts before dropping the
# intercept, checks the remaining column names and adds the offset once.
function _predict_design(fit::DrmFit{<:CumulativeLogit}, resp::Symbol, rhs, ndr, p::Symbol,
                         cache, off; drop_intercept::Bool = (p === :mu))
    return invoke(_predict_design, Tuple{DrmFit,Symbol,Any,Any,Symbol,Any,Any},
                  fit, resp, rhs, ndr, p, cache, off; drop_intercept)
end
