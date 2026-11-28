# Differentiable active gaze control (image-based visual servoing).
#
# With the hand-eye transform X fixed, the same projection pipeline is
# differentiated w.r.t. the joint angles q. Its Jacobian is the classical IBVS
# interaction matrix composed with the full kinematic chain, obtained
# automatically through the FK rrule.

"""
    SphereOccluder(center, radius)

A spherical obstacle (base frame) that can block the line of sight.
"""
struct SphereOccluder
    center::SVector{3, Float64}
    radius::Float64
end
SphereOccluder(c::AbstractVector, r::Real) = SphereOccluder(SVector{3, Float64}(c), Float64(r))

"""
    GazeController(chain, X, K; limits=JointLimits(chain), dt=1/60, λ_vel=0.05,
                   λ_lim=10.0, limit_margin=0.05, gain=0.5, method=:gauss_newton)

Drives the projection of a base-frame target point toward a desired pixel `u★`.

    L(q) = ‖(û(q) - u★)/f‖² + λ_vel ‖q - q_prev‖² + λ_lim P_limits(q)

Pixel errors are divided by the focal length so `λ`s are scale-free.
`P_limits` is a quadratic barrier that switches on `limit_margin` before each
hard stop. `method` is `:gauss_newton` (damped GN on the stacked residuals,
the IBVS pseudo-inverse law) or `:gradient` (plain `Zygote.gradient` descent
with step `gain`).

With `occluders` (a vector of [`SphereOccluder`](@ref)), a penalty
`λ_occ · Σ max(0, r + occlusion_margin - d)²` on the clearance `d` between each
sphere and the camera→target line of sight makes the head move the camera to
see around obstacles where its kinematics allow.

Every command returned by [`gaze_step`](@ref) goes through
[`safe_command`](@ref), which enforces the position and velocity limits.
"""
struct GazeController{C <: KinematicChain}
    chain::C
    X::SMatrix{4, 4, Float64, 16}
    K::CameraIntrinsics
    limits::JointLimits
    dt::Float64
    λ_vel::Float64
    λ_lim::Float64
    limit_margin::Float64
    gain::Float64
    method::Symbol
    occluders::Vector{SphereOccluder}
    λ_occ::Float64
    occlusion_margin::Float64
end

function GazeController(chain::KinematicChain, X::AbstractMatrix, K::CameraIntrinsics;
                        limits::JointLimits=JointLimits(chain), dt=1 / 60, λ_vel=0.05, λ_lim=10.0,
                        limit_margin=0.05, gain=0.5, method::Symbol=:gauss_newton,
                        occluders=SphereOccluder[], λ_occ=50.0, occlusion_margin=0.05)
    method in (:gauss_newton, :gradient) || throw(ArgumentError("method must be :gauss_newton or :gradient"))
    length(limits) == num_dofs(chain) || throw(DimensionMismatch("limits do not match the chain"))
    dt > 0 || throw(ArgumentError("dt must be positive"))
    is_se3(X; atol=1e-6) || throw(ArgumentError("X is not a rigid transform"))
    return GazeController(chain, SMatrix{4, 4, Float64}(X), K, limits, Float64(dt), Float64(λ_vel),
                          Float64(λ_lim), Float64(limit_margin), Float64(gain), method,
                          collect(SphereOccluder, occluders), Float64(λ_occ), Float64(occlusion_margin))
end

"""
    line_of_sight_clearance(cam_pos, target, occluder) -> distance

Distance from the occluder's centre to the segment camera → target minus its
radius (negative = the target is hidden). Differentiable.
"""
function line_of_sight_clearance(c::AbstractVector, P::AbstractVector, o::SphereOccluder)
    d = P - c
    t = min(max(dot(o.center - c, d) / max(dot(d, d), 1e-12), 0.0), 1.0)
    return norm(c + t * d - o.center) - o.radius
end

"Clearance of each occluder for the camera at joint angles `q`."
line_of_sight_clearance(ctrl::GazeController, q::AbstractVector, P::AbstractVector) =
    [line_of_sight_clearance(translation_part(forward_kinematics(ctrl.chain, q) * ctrl.X), P, o)
     for o in ctrl.occluders]

"Image centre of the controller's camera, the default fixation pixel."
image_center(K::CameraIntrinsics) = SVector(K.cx, K.cy)

"""
    gaze_error(q, ctrl, P_target, u★) -> SVector{3}

Normalised image error `[(û - u★)/f; 0]` of the target. If the target is at or
behind the image plane's horizon, returns the bearing error `d̂ - b̂★` (unit
vectors) instead, which is defined everywhere and still turns the head the
right way.
"""
gaze_error(q::AbstractVector, ctrl::GazeController, P::AbstractVector, u★::AbstractVector) =
    _gaze_error(forward_kinematics(ctrl.chain, q) * ctrl.X, ctrl.K.fx, ctrl.K.fy, ctrl.K.cx, ctrl.K.cy, P, u★)

# Error for camera pose T_bc and focal lengths (fx, fy may be differentiable, e.g. zoom).
function _gaze_error(T_bc::AbstractMatrix, fx, fy, cx, cy, P::AbstractVector, u★::AbstractVector)
    p = transform_point(inv_se3(T_bc), P)
    if p[3] > 0.05 * norm(p)
        return SVector(p[1] / p[3] - (u★[1] - cx) / fx, p[2] / p[3] - (u★[2] - cy) / fy, zero(eltype(p)))
    else
        b = SVector((u★[1] - cx) / fx, (u★[2] - cy) / fy, one(fx))
        return p / norm(p) - b / norm(b)
    end
end

"""
    limit_penalty(q, limits, margin)

`Σ max(0, q - (upper - margin))² + max(0, (lower + margin) - q)²`.
"""
limit_penalty(q::AbstractVector, l::JointLimits, margin) =
    sum(max.(0, q .- (l.upper .- margin)) .^ 2 .+ max.(0, (l.lower .+ margin) .- q) .^ 2)

"""
    gaze_loss(q, ctrl, P_target, u★, q_prev)

The scalar gaze objective (see [`GazeController`](@ref)), differentiable in `q`.
"""
gaze_loss(q::AbstractVector, ctrl::GazeController, P::AbstractVector, u★::AbstractVector, q_prev::AbstractVector) =
    sum(abs2, _gaze_residuals(q, ctrl, P, u★, q_prev))

_limit_violation(q, l::JointLimits, m) = max.(0, q .- (l.upper .- m)) .+ max.(0, (l.lower .+ m) .- q)

function _occlusion_residuals(T_bc, ctrl::GazeController, P)
    isempty(ctrl.occluders) && return zeros(eltype(T_bc), 0)
    c = translation_part(T_bc)
    return [sqrt(ctrl.λ_occ) * max(0, ctrl.occlusion_margin - line_of_sight_clearance(c, P, o)) for o in ctrl.occluders]
end

function _gaze_residuals(q, ctrl::GazeController, P, u★, q_prev; λ_vel=ctrl.λ_vel)
    T_bc = forward_kinematics(ctrl.chain, q) * ctrl.X
    e = _gaze_error(T_bc, ctrl.K.fx, ctrl.K.fy, ctrl.K.cx, ctrl.K.cy, P, u★)
    return vcat(e, sqrt(λ_vel) .* (q .- q_prev), sqrt(ctrl.λ_lim) .* _limit_violation(q, ctrl.limits, ctrl.limit_margin),
                _occlusion_residuals(T_bc, ctrl, P))
end

# Damped Gauss–Newton increment (the IBVS pseudo-inverse law). The Jacobian is
# forward-mode AD through the kinematics: a few duals per joint, ~10× faster
# than reverse mode for a neck.
function _gn_increment(ctrl::GazeController, q::AbstractVector, P, u★, q_prev; gain=ctrl.gain, λ_vel=ctrl.λ_vel)
    r = _gaze_residuals(q, ctrl, P, u★, q_prev; λ_vel)
    J = ForwardDiff.jacobian(q_ -> _gaze_residuals(q_, ctrl, P, u★, q_prev; λ_vel), q)
    return -gain * ((J' * J + 1e-6I) \ (J' * r))
end

"""
    gaze_step(ctrl, q, P_target; u★=image_center(ctrl.K), q_prev=q) -> q_cmd

One control update from the current (cleaned) joint angles `q`. Returns the
next joint command, already clamped by [`safe_command`](@ref). Non-finite
inputs make the controller hold its position.
"""
function gaze_step(ctrl::GazeController, q::AbstractVector, P::AbstractVector;
                   u★::AbstractVector=image_center(ctrl.K), q_prev::AbstractVector=q)
    qf = collect(Float64, q)
    (all(isfinite, qf) && all(isfinite, P) && all(isfinite, u★) && all(isfinite, q_prev)) ||
        return safe_command(qf, qf, ctrl.limits, ctrl.dt)
    Δ = if ctrl.method === :gauss_newton
        _gn_increment(ctrl, qf, P, u★, q_prev)
    else
        g = Zygote.gradient(q_ -> gaze_loss(q_, ctrl, P, u★, q_prev), qf)[1]
        -ctrl.gain * g
    end
    all(isfinite, Δ) || return safe_command(qf, qf, ctrl.limits, ctrl.dt)
    return safe_command(qf .+ Δ, qf, ctrl.limits, ctrl.dt)
end

"""
    safe_command(q_cmd, q_now, limits, dt) -> Vector{Float64}

Safety filter applied to every joint command:

1. a non-finite command is replaced by the current position (hold);
2. the target is clamped into `[lower, upper]`;
3. the step from `q_now` is clamped to `±vmax·dt`.

Invariants (checked in `test/verification.jl`): `|q_out - q_now| ≤ vmax·dt`
always, and `q_out` stays within the limits whenever `q_now` does (otherwise it
moves toward them at the maximum allowed speed).
"""
function safe_command(q_cmd::AbstractVector, q_now::AbstractVector, l::JointLimits, dt::Real)
    out = Vector{Float64}(undef, length(q_now))
    for i in eachindex(out)
        qn = Float64(q_now[i])
        qc = isfinite(q_cmd[i]) ? Float64(q_cmd[i]) : qn
        isfinite(qn) || (out[i] = clamp(0.0, l.lower[i], l.upper[i]); continue)
        out[i] = safe_position(qc, qn, l.lower[i], l.upper[i], l.vmax[i] * dt)
    end
    return out
end

# The safety filter for one joint, built only from min/max so that it can be
# evaluated in interval arithmetic (test/verification.jl proves its bounds over
# the whole input domain).
_clamp(x, lo, hi) = min(max(x, lo), hi)

"""
    safe_position(q_cmd, q_now, lower, upper, step)

`clamp(clamp(q_cmd, lower, upper), q_now - step, q_now + step)`: the next
position of one joint. Equal to `q_now + safe_step(...)` (translation
invariance of clamp); this form makes the position bound evident.
"""
safe_position(qc, qn, lo, hi, s) = _clamp(_clamp(qc, lo, hi), qn - s, qn + s)

"""
    safe_step(q_cmd, q_now, lower, upper, step)

`clamp(clamp(q_cmd, lower, upper) - q_now, -step, step)`: the increment of one
joint; this form makes the velocity bound evident.
"""
safe_step(qc, qn, lo, hi, s) = _clamp(_clamp(qc, lo, hi) - qn, -s, s)

"""
    ibvs_interaction_matrix(x, y, Z) -> SMatrix{2,6}

Classical point-feature interaction matrix (Chaumette & Hutchinson 2006) for
normalised image coordinates `(x, y)` at depth `Z`, w.r.t. the camera twist
`[v; ω]` expressed in the camera frame. Provided as a reference: the AD
Jacobian of the projection reproduces it exactly (see the tests).
"""
ibvs_interaction_matrix(x, y, Z) = SMatrix{2, 6}(
    -1 / Z, 0.0,
    0.0, -1 / Z,
    x / Z, y / Z,
    x * y, 1 + y^2,
    -(1 + x^2), -x * y,
    y, -x)
