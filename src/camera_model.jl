# Camera models with lens distortion and refinable intrinsics, plus a zoom lens.
#
# The intrinsic parameter vector θ = [fx, fy, cx, cy, k1, k2, p1, p2] uses the
# OpenCV radial–tangential ("plumb bob") model:
#
#   x' = x(1 + k1 r² + k2 r⁴) + 2 p1 x y + p2 (r² + 2x²)
#   y' = y(1 + k1 r² + k2 r⁴) + p1 (r² + 2y²) + 2 p2 x y,   r² = x² + y²
#   u  = fx x' + cx,  v = fy y' + cy
#
# All functions are generic in the element type, so the calibrator can refine
# θ with ForwardDiff duals.

"""
    CameraModel(fx, fy, cx, cy; k1=0, k2=0, p1=0, p2=0, width=640, height=480)
    CameraModel(K::CameraIntrinsics; k1=0, k2=0, p1=0, p2=0)

Pinhole camera with radial–tangential distortion. `params(cm)` returns
`θ = [fx, fy, cx, cy, k1, k2, p1, p2]`.
"""
struct CameraModel
    θ::SVector{8, Float64}
    width::Int
    height::Int
end
CameraModel(fx, fy, cx, cy; k1=0.0, k2=0.0, p1=0.0, p2=0.0, width::Integer=640, height::Integer=480) =
    CameraModel(SVector{8, Float64}(fx, fy, cx, cy, k1, k2, p1, p2), width, height)
CameraModel(K::CameraIntrinsics; k1=0.0, k2=0.0, p1=0.0, p2=0.0) =
    CameraModel(K.fx, K.fy, K.cx, K.cy; k1, k2, p1, p2, width=K.width, height=K.height)
CameraModel(θ::AbstractVector, width::Integer, height::Integer) = CameraModel(SVector{8, Float64}(θ), width, height)

"Intrinsic/distortion vector `θ = [fx, fy, cx, cy, k1, k2, p1, p2]`."
params(cm::CameraModel) = cm.θ
"The pinhole part of a camera model."
CameraIntrinsics(cm::CameraModel) = CameraIntrinsics(cm.θ[1], cm.θ[2], cm.θ[3], cm.θ[4], cm.width, cm.height)

"Apply radial–tangential distortion to normalised coordinates `(x, y)`."
@inline function distort_normalized(θ::AbstractVector, x, y)
    k1, k2, p1, p2 = θ[5], θ[6], θ[7], θ[8]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2p1 * x * y + p2 * (r2 + 2x * x)
    yd = y * radial + p1 * (r2 + 2y * y) + 2p2 * x * y
    return xd, yd
end

"""
    project_params(θ, p) -> SVector{2}

Project a camera-frame point with intrinsic/distortion parameters `θ` (any
element type). Depth is clamped like [`project`](@ref).
"""
@inline function project_params(θ::AbstractVector, p::AbstractVector)
    z = max(p[3], MIN_DEPTH)
    xd, yd = distort_normalized(θ, p[1] / z, p[2] / z)
    return SVector(θ[1] * xd + θ[3], θ[2] * yd + θ[4])
end

project(cm::CameraModel, p::AbstractVector) = project_params(cm.θ, p)
in_image(cm::CameraModel, u::AbstractVector; margin=0.0) =
    -margin <= u[1] <= cm.width + margin && -margin <= u[2] <= cm.height + margin
is_visible(cm::CameraModel, p::AbstractVector; margin=0.0) =
    p[3] > MIN_DEPTH && in_image(cm, project(cm, p); margin)

"""
    undistort_pixel(cm, u; iters=20) -> SVector{2}

The pixel an ideal (distortion-free) camera with the same `fx, fy, cx, cy`
would have seen. Fixed-point iteration, accurate to ~1e-10 px for typical lenses.
"""
function undistort_pixel(cm::CameraModel, u::AbstractVector; iters::Integer=20)
    θ = cm.θ
    xd = (u[1] - θ[3]) / θ[1]; yd = (u[2] - θ[4]) / θ[2]
    x, y = xd, yd
    for _ in 1:iters
        k1, k2, p1, p2 = θ[5], θ[6], θ[7], θ[8]
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2
        dx = 2p1 * x * y + p2 * (r2 + 2x * x)
        dy = p1 * (r2 + 2y * y) + 2p2 * x * y
        x = (xd - dx) / radial
        y = (yd - dy) / radial
    end
    return SVector(θ[1] * x + θ[3], θ[2] * y + θ[4])
end

"Undistort a vector of pixels (`NaN` entries pass through)."
undistort_points(cm::CameraModel, us::AbstractVector) =
    [all(isfinite, u) ? undistort_pixel(cm, u) : SVector(NaN, NaN) for u in us]

"Normalised (undistorted) image coordinates `[x, y]` of a pixel."
function normalized_coordinates(cm::CameraModel, u::AbstractVector)
    v = undistort_pixel(cm, u)
    return SVector((v[1] - cm.θ[3]) / cm.θ[1], (v[2] - cm.θ[4]) / cm.θ[2])
end

# ---------------------------------------------------------------------------
# Zoom

"""
    ZoomLens(f_min, f_max; width=640, height=480, cx=width/2, cy=height/2, aspect=1.0)

A zoom lens whose focal length (pixels) follows the zoom command `z ∈ [0, 1]`
log-linearly, `f(z) = f_min · (f_max/f_min)^z`, so equal zoom steps give equal
magnification ratios. `fy = aspect · fx`.
"""
struct ZoomLens
    f_min::Float64
    f_max::Float64
    aspect::Float64
    cx::Float64
    cy::Float64
    width::Int
    height::Int
    function ZoomLens(f_min, f_max; width::Integer=640, height::Integer=480, cx=width / 2, cy=height / 2, aspect=1.0)
        0 < f_min <= f_max || throw(ArgumentError("need 0 < f_min ≤ f_max"))
        new(f_min, f_max, aspect, cx, cy, width, height)
    end
end

"Focal length (px) at zoom `z` (differentiable)."
focal_length(lens::ZoomLens, z) = lens.f_min * (lens.f_max / lens.f_min)^z

"Zoom command that gives focal length `f` (clamped to the lens range)."
zoom_for_focal(lens::ZoomLens, f) = clamp(log(f / lens.f_min) / log(lens.f_max / lens.f_min), 0.0, 1.0)

"Pinhole intrinsics of the lens at zoom `z`."
function intrinsics(lens::ZoomLens, z::Real)
    f = focal_length(lens, z)
    return CameraIntrinsics(f, lens.aspect * f, lens.cx, lens.cy, lens.width, lens.height)
end
