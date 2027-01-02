# Seeded sampler algorithms shared with the GLLVModels Julia implementation
# (MIT, copyright 2026 Shinichi Nakagawa). The ordinary DRM training-row
# admission and masking rules live separately in drmtmb_draws.jl.

# R's default statistical stream in a fit-local state.
# The first 50 words are the initialization warm-up; the next is the index.
mutable struct _RUniformStream
    words::Vector{UInt32}
    next::Int
end

function _RUniformStream(seed::Int)
    words = Vector{UInt32}(undef, 624)
    word = seed % UInt32
    for _ in 1:51
        word = UInt32(69069) * word + UInt32(1)
    end
    for j in eachindex(words)
        word = UInt32(69069) * word + UInt32(1)
        words[j] = word
    end
    return _RUniformStream(words, 625)
end

function _r_uniform!(stream::_RUniformStream)
    words = stream.words
    if stream.next > length(words)
        for j in eachindex(words)
            following = words[mod1(j + 1, 624)]
            word = (words[j] & 0x80000000) | (following & 0x7fffffff)
            adjustment = isodd(word) ? 0x9908b0df : UInt32(0)
            words[j] = words[mod1(j + 397, 624)] ⊻ (word >> 1) ⊻ adjustment
        end
        stream.next = 1
    end
    word = words[stream.next]
    stream.next += 1
    word ⊻= word >> 11
    word ⊻= (word << 7) & 0x9d2c5680
    word ⊻= (word << 15) & 0xefc60000
    word ⊻= word >> 18
    return iszero(word) ? 0.5 / Float64(typemax(UInt32)) : ldexp(Float64(word), -32)
end

function _r_uniforms(seed::Int, n::Int)
    stream = _RUniformStream(seed)
    draws = Vector{Float64}(undef, n)
    for i in eachindex(draws)
        draws[i] = _r_uniform!(stream)
    end
    return draws
end

function _r_normal!(stream::_RUniformStream)
    first = _r_uniform!(stream)
    second = _r_uniform!(stream)
    base = 1 << 27
    return Distributions.quantile(Distributions.Normal(), (floor(base * first) + second) / base)
end

# Ahrens and Dieter's Poisson generator (1982, Algorithm PD,
# doi:10.1145/355993.355997), in the precision tier used by R 4.5.3.
# Stream consumption is part of the seeded compatibility contract.

const _R_EXP_LOG2 = log(2.0)
const _R_EXP_BREAKPOINTS = (Tuple(cumsum([_R_EXP_LOG2^i / factorial(i) for i in 1:15]))..., 1.0)

# Ahrens and Dieter (1972), exponential Algorithm SA. Splitting a
# positive uniform's leading binary zeros from its mantissa gives
# the integral-log(2) part of the exponential.
function _r_exponential!(stream)
    mantissa, exponent = frexp(_r_uniform!(stream))
    offset = -exponent * _R_EXP_LOG2
    remainder = 2 * mantissa - 1
    if iszero(remainder)
        # Exact powers of two lie on the preceding bin's upper boundary.
        offset += _R_EXP_LOG2
        remainder = 1.0
    end
    remainder <= _R_EXP_LOG2 && return offset + remainder
    smallest = _r_uniform!(stream)
    for j in 2:length(_R_EXP_BREAKPOINTS)
        smallest = min(smallest, _r_uniform!(stream))
        remainder <= _R_EXP_BREAKPOINTS[j] && break
    end
    return offset + _R_EXP_LOG2 * smallest
end

function _r_small_poisson!(stream, rate)
    first_mass = exp(-rate)
    while true
        u = _r_uniform!(stream)
        probability = cumulative = first_mass
        u <= cumulative && return 0.0
        for count in 1:35
            probability *= rate / count
            cumulative += probability
            u <= cumulative && return Float64(count)
        end
        # Like the PD inversion table, restart in the truncated far tail.
    end
end

# PD Table I, first (seven-digit) tier, rounded for the R oracle.
const _R_PD_COEFFICIENTS = (-0.5, 0.3333333, -0.2500068, 0.2000118,
                            -0.1661269, 0.1421878, -0.1384794, 0.1250060)

function _r_pd_poisson_logmass(count, rate)
    if count < 10
        return -rate + log(rate^count / factorial(Int(count)))
    end
    relative_gap = (rate - count) / count
    deviance = if abs(relative_gap) <= 0.25
        count * relative_gap^2 * evalpoly(relative_gap, _R_PD_COEFFICIENTS)
    else
        count * log1p(relative_gap) - (rate - count)
    end
    stirling = (1 - inv(30 * count^2)) / (12 * count)
    return deviance - stirling - log(2π * count) / 2
end

function _r_pd_normal_logmass(count, rate, sigma)
    standardized = ((count - rate) + 0.5) / sigma
    correction₁ = inv(24 * rate)
    correction₂ = 0.3 * correction₁^2
    correction₃ = correction₁ * correction₂ / 7
    squared = standardized^2
    hermite₄ = evalpoly(squared, (3, -6, 1))
    hermite₆ = evalpoly(squared, (-15, 45, -15, 1))
    correction = 1 + correction₁ * (squared - 1) +
                     correction₂ * hermite₄ + correction₃ * hermite₆
    return log(correction) - squared / 2 - log(2π * rate) / 2
end

function _r_large_poisson!(stream, rate)
    sigma = sqrt(rate)
    normal = _r_normal!(stream)
    proposal = floor(rate + sigma * normal)
    if proposal >= 0
        proposal >= floor(rate - 1.1484) && return proposal
        u = _r_uniform!(stream)
        6 * rate^2 * u >= (rate - proposal)^3 && return proposal
        log_ratio = _r_pd_poisson_logmass(proposal, rate) -
                    _r_pd_normal_logmass(proposal, rate, sigma)
        log1p(-u) <= log_ratio && return proposal
    end
    while true
        tail = _r_exponential!(stream)
        sign_draw = 2 * _r_uniform!(stream) - 1
        standardized = 1.8 + copysign(tail, sign_draw)
        standardized <= -0.6744 && continue
        proposal = floor(rate + sigma * standardized)
        log_normal = _r_pd_normal_logmass(proposal, rate, sigma)
        log_ratio = _r_pd_poisson_logmass(proposal, rate) - log_normal
        excess = exp(tail + log_normal) * expm1(log_ratio)
        0.1069 * abs(sign_draw) / rate <= excess && return proposal
    end
end

function _r_poisson!(stream, rate::Float64)
    isfinite(rate) && rate >= 0 || throw(ArgumentError("Poisson rates must be finite and nonnegative."))
    iszero(rate) && return 0.0
    return rate < 10 ? _r_small_poisson!(stream, rate) : _r_large_poisson!(stream, rate)
end

# Inversion and BTPE from Kachitvichyanukul and Schmeiser (1988,
# doi:10.1145/42372.42381), with the R 4.5.3 stream conventions.
function _r_small_binomial!(stream, trials, p, q)
    probability_ratio = p / q
    recurrence = (trials + 1) * probability_ratio
    first_mass = q^trials
    while true
        remaining = _r_uniform!(stream)
        mass = first_mass
        for count in 0:min(trials, 111)
            remaining < mass && return count
            remaining -= mass
            mass *= recurrence / (count + 1) - probability_ratio
        end
    end
end

# The final BTPE test in this version of R adds the candidate's
# Stirling terms. Its threshold is the log mass ratio plus twice
# those terms. Keep this version detail local to the seeded rule.
function _r_btpe_stirling(x)
    inverse = inv(Float64(x))
    return inverse * evalpoly(inverse^2, (1/12, -1/360, 1/1260, -1/1680, 1/1188))
end

function _r_btpe_accept(count, mode, weight, variance, law)
    distance = abs(count - mode)
    log_weight = log(weight)
    if 20 < distance < variance / 2 - 1
        # The pinned runtime forms -distance^2 in a signed 32-bit
        # integer before division. Widely separated counts can wrap.
        signed_distance = Int32(distance)
        normal_bound = Float64(-signed_distance * signed_distance) / (2 * variance)
        error_bound = distance / variance *
                      ((distance * (distance / 3 + 0.625) + 1/6) / variance + 0.5)
        log_weight < normal_bound - error_bound && return true
        log_weight > normal_bound + error_bound && return false
        correction = 2 * (_r_btpe_stirling(count + 1) + _r_btpe_stirling(law.n - count + 1))
        return log_weight <= Distributions.logpdf(law, count) - Distributions.logpdf(law, mode) + correction
    end
    return log_weight <= Distributions.logpdf(law, count) - Distributions.logpdf(law, mode)
end

function _r_btpe_binomial!(stream, trials, p, q, mean)
    variance = mean * q
    mode_center = mean + p
    mode = floor(Int, mode_center)
    center = mode + 0.5
    half_width = floor(2.195 * sqrt(variance) - 4.6 * q) + 0.5
    left, right = center - half_width, center + half_width
    height = 0.134 + 20.5 / (15.3 + mode)
    left_shape = (mode_center - left) / (mode_center - left * p)
    right_shape = (right - mode_center) / (right * q)
    left_rate = left_shape * (1 + left_shape / 2)
    right_rate = right_shape * (1 + right_shape / 2)
    triangle_area = half_width
    center_area = triangle_area + 2 * half_width * height
    left_area = center_area + height / left_rate
    envelope_area = left_area + height / right_rate
    law = Distributions.Binomial(trials, p)

    while true
        area = _r_uniform!(stream) * envelope_area
        height_fraction = _r_uniform!(stream)
        if area <= triangle_area
            return trunc(Int, center - half_width * height_fraction + area)
        end
        point, weight = if area <= center_area
            x = left + (area - triangle_area) / height
            w = height_fraction * height + 1 - abs(center - x) / half_width
            0 < w <= 1 || continue
            x, w
        elseif area <= left_area
            left + log(height_fraction) / left_rate,
                height_fraction * (area - center_area) * left_rate
        else
            right - log(height_fraction) / right_rate,
                height_fraction * (area - left_area) * right_rate
        end
        count = trunc(Int, point)
        0 <= count <= trials || continue
        _r_btpe_accept(count, mode, weight, variance, law) && return count
    end
end

function _r_binomial!(stream, trials::Int, probability::Float64)
    trials >= 0 && 0 <= probability <= 1 ||
        throw(ArgumentError("Binomial trials must be nonnegative and probabilities must be in [0, 1]."))
    (iszero(trials) || iszero(probability)) && return 0
    isone(probability) && return trials
    trials >= typemax(Int32) &&
        return Int(Distributions.cquantile(Distributions.Binomial(trials, probability), _r_uniform!(stream)))
    p = min(probability, 1 - probability)
    q = 1 - p
    mean = trials * p
    count = mean < 30 ? _r_small_binomial!(stream, trials, p, q) :
                        _r_btpe_binomial!(stream, trials, p, q, mean)
    return probability > 0.5 ? trials - count : count
end
