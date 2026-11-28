# Perception helpers: motion-compensated keypoint gating, multi-view
# triangulation, and a colour-blob detector for synthetic (rendered) images.

# ---------------------------------------------------------------------------
# Motion-compensated keypoint filter

"""
    MotionKeypointFilter(nlandmarks, K; k=4.0, floor_px=4.0)

Keypoint spike filter that knows how the head moved. Between frames it
predicts each keypoint with the infinite homography of the camera rotation,
`ũ' = K R_rel K⁻¹ ũ` (exact for distant points; the parallax of close points is
absorbed by the robust gate), and drops detections whose prediction error
exceeds `max(median + k·1.4826·MAD, floor_px)` over all landmarks.

Unlike [`KeypointFilter`](@ref) it keeps working during fast saccades, because
the image motion caused by the head is predicted rather than treated as noise.
Pixels must be undistorted (see [`undistort_points`](@ref)).
"""
mutable struct MotionKeypointFilter
    K::CameraIntrinsics
    k::Float64
    floor_px::Float64
    prev::Vector{SVector{2, Float64}}
    prev_R::SMatrix{3, 3, Float64, 9}
    initialized::Bool
end
MotionKeypointFilter(n::Integer, K::CameraIntrinsics; k=4.0, floor_px=4.0) =
    MotionKeypointFilter(K, Float64(k), Float64(floor_px), fill(SVector(NaN, NaN), n), SMatrix{3, 3}(1.0I), false)

"""
    predict_keypoint(K, R_rel, u) -> SVector{2}

Where a distant point seen at pixel `u` appears after the camera rotates by
`R_rel` (previous-camera → current-camera rotation of point coordinates).
"""
function predict_keypoint(K::CameraIntrinsics, R_rel::AbstractMatrix, u::AbstractVector)
    x = SVector((u[1] - K.cx) / K.fx, (u[2] - K.cy) / K.fy, 1.0)
    y = R_rel * x
    return SVector(K.fx * y[1] / y[3] + K.cx, K.fy * y[2] / y[3] + K.cy)
end

"""
    filter_keypoints!(f::MotionKeypointFilter, u, T_base_cam) -> Vector{SVector{2,Float64}}

Gate one frame of keypoints given the camera pose at that frame (e.g.
`forward_kinematics(chain, q) * X`). Rejected detections are `NaN`.
"""
function filter_keypoints!(f::MotionKeypointFilter, u::AbstractVector, T_bc::AbstractMatrix)
    n = length(f.prev)
    length(u) == n || throw(DimensionMismatch("expected $n keypoints"))
    U = [SVector{2, Float64}(x[1], x[2]) for x in u]
    R = rotation_part(T_bc)
    out = copy(U)
    if f.initialized
        R_rel = R' * f.prev_R                      # previous camera coords → current camera coords
        err = fill(Inf, n)
        for i in 1:n
            (all(isfinite, U[i]) && all(isfinite, f.prev[i])) || continue
            err[i] = norm(U[i] - predict_keypoint(f.K, R_rel, f.prev[i]))
        end
        valid = BitVector(isfinite.(err))
        if count(valid) >= 3
            ok = residual_inliers(err, valid; k=f.k, floor=f.floor_px)
            for i in 1:n
                valid[i] && !ok[i] && (out[i] = SVector(NaN, NaN))
            end
        end
    end
    # remember raw finite detections: a landmark wrongly dropped once is re-acquired next frame
    for i in 1:n
        all(isfinite, U[i]) && (f.prev[i] = U[i])
        all(isfinite, U[i]) || (f.prev[i] = SVector(NaN, NaN))
    end
    f.prev_R = R; f.initialized = true
    return out
end

# ---------------------------------------------------------------------------
# Triangulation

"""
    triangulate(poses, cameras, pixels; refine=true) -> (P, residual_px)

Triangulate one 3-D point (base frame) from ≥ 2 views: camera poses
`T_base^cam`, models (`CameraModel` or `CameraIntrinsics`) and observed pixels
(`NaN` views are skipped). Linear DLT on undistorted normalised coordinates,
then Gauss–Newton on the reprojection error. Returns `P = NaN` with fewer than
two usable views. Used for stereo targets feeding a [`TargetTracker`](@ref).
"""
function triangulate(poses::AbstractVector, cameras::AbstractVector, pixels::AbstractVector; refine::Bool=true)
    cms = [c isa CameraModel ? c : CameraModel(c) for c in cameras]
    use = [k for k in eachindex(pixels) if all(isfinite, pixels[k])]
    length(use) >= 2 || return SVector(NaN, NaN, NaN), Inf
    A = zeros(2length(use), 4)
    for (row, k) in enumerate(use)
        x = normalized_coordinates(cms[k], pixels[k])
        Tcb = inv_se3(poses[k])
        M = Tcb[1:3, :]                          # 3×4 projection in normalised coordinates
        A[2row-1, :] = x[1] * M[3, :] - M[1, :]
        A[2row, :] = x[2] * M[3, :] - M[2, :]
    end
    h = svd(A).V[:, end]
    P = SVector{3}(h[1:3] / h[4])
    res(Pv) = reduce(vcat, [project(cms[k], transform_point(inv_se3(poses[k]), Pv)) - pixels[k] for k in use])
    if refine
        for _ in 1:10
            r = res(P)
            J = ForwardDiff.jacobian(res, Vector(P))
            Δ = -(J' * J + 1e-12I) \ (J' * r)
            P = P + SVector{3}(Δ)
            norm(Δ) < 1e-12 && break
        end
    end
    r = res(P)
    return P, sqrt(sum(abs2, r) / length(use))
end

# ---------------------------------------------------------------------------
# Colour blob detector (for rendered images)

"""
    landmark_colors(n) -> Vector{NTuple{3,UInt8}}

`n` distinct, saturated colours (golden-angle hues) to render landmarks with,
so [`detect_color_blobs`](@ref) can identify each one.
"""
function landmark_colors(n::Integer)
    map(0:n-1) do k
        h = mod(k * 137.50776405, 360.0) / 60
        v = (k ÷ 12) % 2 == 0 ? 1.0 : 0.7              # alternate brightness to separate near hues
        c = v; x = c * (1 - abs(mod(h, 2) - 1))
        r, g, b = h < 1 ? (c, x, 0.0) : h < 2 ? (x, c, 0.0) : h < 3 ? (0.0, c, x) :
                  h < 4 ? (0.0, x, c) : h < 5 ? (x, 0.0, c) : (c, 0.0, x)
        (round(UInt8, 255r), round(UInt8, 255g), round(UInt8, 255b))
    end
end

"""
    detect_color_blobs(img, colors; tol=12, min_pixels=2) -> Vector{SVector{2,Float64}}

Find each colour of `colors` in `img` (a matrix of `(r, g, b)` tuples, row 1
at the top, as returned by SpatialRender's `render_offscreen`) and return the
centroid of its pixels in image coordinates (pixel centres at `col - 0.5,
row - 0.5`), or `NaN` when fewer than `min_pixels` pixels match within `tol`
per channel. A simple stand-in for a fiducial (AprilTag) detector in
synthetic tests.
"""
function detect_color_blobs(img::AbstractMatrix, colors::AbstractVector; tol::Integer=12, min_pixels::Integer=2)
    n = length(colors)
    su = zeros(n); sv = zeros(n); cnt = zeros(Int, n)
    lut = Dict{NTuple{3, UInt8}, Int}()
    for (k, c) in enumerate(colors)
        lut[c] = k
    end
    for j in axes(img, 2), i in axes(img, 1)
        p = img[i, j]
        p[1] == p[2] == p[3] && continue                 # grey background / grid
        k = get(lut, (p[1], p[2], p[3]), 0)
        if k == 0
            best = 0; bd = typemax(Int)
            for (kk, c) in enumerate(colors)
                d = max(abs(Int(p[1]) - c[1]), abs(Int(p[2]) - c[2]), abs(Int(p[3]) - c[3]))
                d < bd && (bd = d; best = kk)
            end
            bd <= tol || continue
            k = best
        end
        su[k] += j - 0.5; sv[k] += i - 0.5; cnt[k] += 1
    end
    return [cnt[k] >= min_pixels ? SVector(su[k] / cnt[k], sv[k] / cnt[k]) : SVector(NaN, NaN) for k in 1:n]
end
