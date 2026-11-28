# Real-time denoising of joint encoders and image keypoints, run before the AD
# pass. Everything here is causal and allocation-free per sample, so it fits a
# 30–60 Hz (or kHz encoder) loop.
#
# For *offline* cleaning of recorded encoder / keypoint logs (CSV, Parquet, …)
# load KaosCleaner.jl, which enables `clean_sensor_log` (package extension).

"""
    HampelFilter(nchannels; window=7, k=3.0, floor=0.0)

Causal, streaming, slope-compensated Hampel filter. For each channel the next
sample is predicted as `last + median(increments)` over the previous `window`
samples; a sample further than `max(k · 1.4826 · MAD(increments), floor)` from
that prediction is replaced by the prediction. Kills encoder spikes and
single-frame jumps without the lag of a low-pass.

A plain (non-detrended) causal Hampel filter flags genuine motion right after a
slope reversal, where the window clusters around the turning point; predicting
from the median increment avoids that. `floor` keeps quantised or constant
signals (MAD = 0) from flagging every one-tick change.

The window keeps the *raw* samples (a spike there only produces two outlier
increments, which the median ignores); the prediction is anchored on the last
*cleaned* sample. If more than `(window-1)÷2` consecutive samples of a channel
are flagged, the change is taken to be real (a level shift, e.g. after an
impact) and accepted.
"""
mutable struct HampelFilter
    window::Int
    k::Float64
    floor::Float64
    buf::Matrix{Float64}     # nchannels × window ring buffer of raw samples
    last::Vector{Float64}    # last cleaned sample per channel (prediction anchor)
    streak::Vector{Int}      # consecutive flagged samples per channel
    scratch::Vector{Float64}
    chrono::Vector{Float64}
    count::Int
    head::Int
end

function HampelFilter(nchannels::Integer; window::Integer=7, k::Real=3.0, floor::Real=0.0)
    window >= 4 || throw(ArgumentError("window must be ≥ 4"))
    k > 0 || throw(ArgumentError("k must be positive"))
    floor >= 0 || throw(ArgumentError("floor must be non-negative"))
    return HampelFilter(window, k, floor, zeros(nchannels, window), zeros(nchannels), zeros(Int, nchannels),
                        zeros(window), zeros(window), 0, 0)
end

"Forget the filter history."
function reset!(h::HampelFilter)
    h.count = 0; h.head = 0; fill!(h.streak, 0)
    return h
end

"""
    hampel!(h, x) -> (y, flagged)

Push sample vector `x`; returns the cleaned sample and a `BitVector` of the
channels that were replaced. Non-finite inputs are always replaced (by the
prediction, or by the last value while the window fills).
"""
function hampel!(h::HampelFilter, x::AbstractVector)
    nch = size(h.buf, 1)
    length(x) == nch || throw(DimensionMismatch("expected $nch channels"))
    y = Vector{Float64}(undef, nch)
    flagged = falses(nch)
    n = min(h.count, h.window)               # samples in history (excluding x)
    oldest = h.count >= h.window ? mod1(h.head + 1, h.window) : 1
    for c in 1:nch
        xc = Float64(x[c])
        if n >= 4
            for j in 1:n                      # history in chronological order
                h.chrono[j] = h.buf[c, mod1(oldest + j - 1, h.window)]
            end
            for j in 1:n-1
                h.scratch[j] = h.chrono[j + 1] - h.chrono[j]
            end
            slope = median!(view(h.scratch, 1:n-1))
            for j in 1:n-1
                h.scratch[j] = abs(h.chrono[j + 1] - h.chrono[j] - slope)
            end
            mad = 1.4826 * median!(view(h.scratch, 1:n-1))
            pred = h.last[c] + slope
            if !isfinite(xc)
                y[c] = pred; flagged[c] = true
            elseif abs(xc - pred) > max(h.k * mad, h.floor) && h.streak[c] < (h.window - 1) ÷ 2
                y[c] = pred; flagged[c] = true
            else
                y[c] = xc                     # inlier, or a persistent (real) change
            end
        elseif !isfinite(xc)
            y[c] = n > 0 ? h.last[c] : 0.0; flagged[c] = true
        else
            y[c] = xc
        end
        h.streak[c] = flagged[c] ? h.streak[c] + 1 : 0
    end
    h.head = mod1(h.head + 1, h.window)
    @inbounds for c in 1:nch
        xc = Float64(x[c])
        h.buf[c, h.head] = isfinite(xc) ? xc : y[c]
        h.last[c] = y[c]
    end
    h.count += 1
    return y, flagged
end

"""
    EncoderFilter(njoints; window=7, k=3.0, floor=1e-3, α=1.0)

Joint-encoder cleaner: [`HampelFilter`](@ref) spike rejection (`floor` in rad,
about a few encoder ticks) followed by an
optional exponential low-pass (`α = 1` disables it; smaller is smoother but
adds lag of ≈ (1-α)/α samples).
"""
mutable struct EncoderFilter
    hampel::HampelFilter
    α::Float64
    state::Vector{Float64}
    initialized::Bool
end
EncoderFilter(njoints::Integer; window::Integer=7, k::Real=3.0, floor::Real=1e-3, α::Real=1.0) =
    (0 < α <= 1 || throw(ArgumentError("α must be in (0, 1]"));
     EncoderFilter(HampelFilter(njoints; window, k, floor), Float64(α), zeros(njoints), false))

"Clean one encoder reading."
function filter_encoders!(f::EncoderFilter, q::AbstractVector)
    y, _ = hampel!(f.hampel, q)
    if !f.initialized
        f.state .= y; f.initialized = true
    else
        @. f.state = f.α * y + (1 - f.α) * f.state
    end
    return copy(f.state)
end

"""
    KeypointFilter(nlandmarks; window=5, k=4.0, floor_px=3.0)

Per-landmark temporal spike detector for 2-D keypoints. A detection that jumps
more than `max(k·MAD, floor_px)` from its recent median (walking-induced motion
blur, mismatches) is *dropped* (returned as `NaN`) rather than repaired, so the
calibrator simply ignores it. Missing detections should be passed as `NaN`.
"""
mutable struct KeypointFilter
    window::Int
    k::Float64
    floor_px::Float64
    hist::Array{Float64, 3}       # 2 × nlandmarks × window
    valid::BitMatrix              # nlandmarks × window
    head::Int
    count::Int
    scratch::Vector{Float64}
end
function KeypointFilter(nlandmarks::Integer; window::Integer=5, k::Real=4.0, floor_px::Real=3.0)
    window >= 3 || throw(ArgumentError("window must be ≥ 3"))
    KeypointFilter(window, k, floor_px, zeros(2, nlandmarks, window), falses(nlandmarks, window), 0, 0, zeros(window))
end

"""
    filter_keypoints!(f, u) -> Vector{SVector{2,Float64}}

Push one frame of keypoints (vector of 2-vectors, `NaN` = undetected); returns
the frame with spikes replaced by `NaN`. Note that this assumes slow image
motion between frames; disable it (or widen `floor_px`) during fast saccades.
"""
function filter_keypoints!(f::KeypointFilter, u::AbstractVector)
    nl = size(f.hist, 2)
    length(u) == nl || throw(DimensionMismatch("expected $nl keypoints"))
    out = Vector{SVector{2, Float64}}(undef, nl)
    n = min(f.count, f.window)
    for i in 1:nl
        ui = SVector{2, Float64}(u[i][1], u[i][2])
        ok = all(isfinite, ui)
        if ok && n >= 3
            spike = false
            for d in 1:2
                m = 0
                for j in 1:n
                    if f.valid[i, j]
                        m += 1; f.scratch[m] = f.hist[d, i, j]
                    end
                end
                m < 3 && continue
                med = median!(view(f.scratch, 1:m))
                m2 = 0
                for j in 1:n
                    if f.valid[i, j]
                        m2 += 1; f.scratch[m2] = abs(f.hist[d, i, j] - med)
                    end
                end
                mad = 1.4826 * median!(view(f.scratch, 1:m2))
                spike |= abs(ui[d] - med) > max(f.k * mad, f.floor_px)
            end
            ok = !spike
        end
        out[i] = ok ? ui : SVector(NaN, NaN)
    end
    f.head = mod1(f.head + 1, f.window)
    for i in 1:nl
        # store raw finite detections so a genuine sustained move is accepted
        # after a few frames instead of being rejected forever
        ui = u[i]
        good = isfinite(ui[1]) && isfinite(ui[2])
        f.valid[i, f.head] = good
        if good
            f.hist[1, i, f.head] = ui[1]; f.hist[2, i, f.head] = ui[2]
        end
    end
    f.count += 1
    return out
end

"""
    residual_inliers(r, valid; k=4.0, floor=8.0) -> BitVector

Robust gate on residual norms `r`: inliers are `valid` entries with
`r ≤ max(median + k · 1.4826 · MAD, floor)`.
"""
function residual_inliers(r::AbstractVector, valid::AbstractVector{Bool}; k=4.0, floor=8.0)
    rv = r[valid]
    isempty(rv) && return falses(length(r))
    med = median(rv)
    mad = 1.4826 * median(abs.(rv .- med))
    thr = max(med + k * mad, floor)
    return BitVector(valid .& (r .<= thr))
end

"""
    clean_sensor_log(path; kwargs...)

Offline cleaning of a recorded encoder / keypoint log with KaosCleaner.jl
(Hampel / MAD / IQR outliers, resampling, timestamp handling). Available after
`using KaosCleaner`; see the extension's docstring for the keywords.
"""
function clean_sensor_log end
