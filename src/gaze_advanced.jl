# Target tracking, pursuit/saccade switching, receding-horizon (MPC) gaze
# control and pan–tilt–zoom control.

# ---------------------------------------------------------------------------
# Target tracker

"""
    TargetTracker(; σ_acc=2.0, σ_meas=0.01, gate=16.27)

Constant-velocity Kalman filter for a 3-D target in the base frame (state:
position, velocity). `σ_acc` is the white-acceleration noise (m/s²), `σ_meas`
the position-measurement noise (m, e.g. from stereo triangulation). Measurements
whose normalised innovation squared exceeds `gate` (χ²₃, default 99.9 %) are
rejected as outliers.
"""
mutable struct TargetTracker
    x::SVector{6, Float64}
    P::SMatrix{6, 6, Float64, 36}
    σ_acc::Float64
    σ_meas::Float64
    gate::Float64
    initialized::Bool
end
TargetTracker(; σ_acc=2.0, σ_meas=0.01, gate=16.27) =
    TargetTracker(zeros(SVector{6}), SMatrix{6, 6}(1.0I), Float64(σ_acc), Float64(σ_meas), Float64(gate), false)

"Propagate the tracker by `dt` seconds."
function predict!(tr::TargetTracker, dt::Real)
    tr.initialized || return tr
    I3 = SMatrix{3, 3}(1.0I); Z3 = zeros(SMatrix{3, 3})
    F = [I3 dt*I3; Z3 I3]
    q = tr.σ_acc^2
    Q = [q*dt^4/4*I3 q*dt^3/2*I3; q*dt^3/2*I3 q*dt^2*I3]
    tr.x = F * tr.x
    tr.P = F * tr.P * F' + Q
    return tr
end

"""
    correct!(tr, z; σ=tr.σ_meas) -> Bool

Fuse a position measurement `z` (NaN entries are ignored). Returns whether it
was accepted. The first accepted measurement initialises the filter.
"""
function correct!(tr::TargetTracker, z::AbstractVector; σ=tr.σ_meas)
    all(isfinite, z) || return false
    zs = SVector{3, Float64}(z)
    if !tr.initialized
        tr.x = vcat(zs, zeros(SVector{3}))
        tr.P = SMatrix{6, 6}(Diagonal(SVector(σ^2, σ^2, σ^2, 1.0, 1.0, 1.0)))
        tr.initialized = true
        return true
    end
    H = hcat(SMatrix{3, 3}(1.0I), zeros(SMatrix{3, 3}))
    S = H * tr.P * H' + SMatrix{3, 3}(σ^2 * I)
    ν = zs - H * tr.x
    dot(ν, S \ ν) > tr.gate && return false
    Kg = tr.P * H' / S
    tr.x = tr.x + Kg * ν
    tr.P = (SMatrix{6, 6}(1.0I) - Kg * H) * tr.P
    tr.P = (tr.P + tr.P') / 2
    return true
end

"Predicted target position `horizon` seconds ahead."
target_position(tr::TargetTracker, horizon::Real=0.0) = tr.x[SVector(1, 2, 3)] + horizon * tr.x[SVector(4, 5, 6)]
"Estimated target velocity."
target_velocity(tr::TargetTracker) = tr.x[SVector(4, 5, 6)]

# ---------------------------------------------------------------------------
# Pursuit / saccade

"""
    track_step(ctrl, q, tracker; latency=ctrl.dt, saccade_px=50.0, u★=image_center(ctrl.K),
               q_prev=q) -> (q_cmd, mode)

One step of human-like gaze tracking of a moving target:

* `:saccade` — when the predicted target is more than `saccade_px` from `u★`
  (or behind the camera): a full Gauss–Newton step with no velocity damping, so
  the head moves as fast as the velocity limits allow;
* `:pursuit` — otherwise: a damped feedback step plus velocity feed-forward
  `q̇_ff = -J_q⁺ (∂e/∂P) v̂`, which cancels the image motion the target's own
  velocity `v̂` would cause, removing the steady-state lag of pure feedback.

The target is predicted `latency` seconds ahead to compensate for the
camera/actuation delay. The command passes through [`safe_command`](@ref).
"""
function track_step(ctrl::GazeController, q::AbstractVector, tr::TargetTracker; latency=ctrl.dt,
                    saccade_px=50.0, u★::AbstractVector=image_center(ctrl.K), q_prev::AbstractVector=q)
    qf = collect(Float64, q)
    (tr.initialized && all(isfinite, qf)) || return safe_command(qf, qf, ctrl.limits, ctrl.dt), :hold
    P = target_position(tr, latency)
    v = target_velocity(tr)
    e = gaze_error(qf, ctrl, P, u★)
    err_px = e[3] == 0 ? hypot(e[1] * ctrl.K.fx, e[2] * ctrl.K.fy) : Inf
    if err_px > saccade_px
        Δ = _gn_increment(ctrl, qf, P, u★, q_prev; gain=1.0, λ_vel=1e-6)
        mode = :saccade
    else
        Δ = _gn_increment(ctrl, qf, P, u★, q_prev)
        Jq = ForwardDiff.jacobian(q_ -> gaze_error(q_, ctrl, P, u★)[SVector(1, 2)], qf)
        JP = ForwardDiff.jacobian(P_ -> gaze_error(qf, ctrl, P_, u★)[SVector(1, 2)], Vector(P))
        Δ = Δ .- ctrl.dt .* ((Jq' * Jq + 1e-8I) \ (Jq' * (JP * v)))
        mode = :pursuit
    end
    all(isfinite, Δ) || return safe_command(qf, qf, ctrl.limits, ctrl.dt), :hold
    return safe_command(qf .+ Δ, qf, ctrl.limits, ctrl.dt), mode
end

# ---------------------------------------------------------------------------
# Receding-horizon gaze control

"""
    GazeMPC(ctrl; horizon=10, λ_acc=0.05, iters=3)

Receding-horizon gaze controller. Each call to [`mpc_step!`](@ref) optimises
the next `horizon` joint increments `Δq₁…Δq_H` against the predicted target
trajectory,

    Σₖ ‖e(qₖ, Pₖ)‖² + λ_vel‖Δqₖ‖² + λ_acc‖Δqₖ - Δqₖ₋₁‖² + λ_lim P_limits(qₖ) + occlusion,

with `qₖ = q + Δq₁ + … + Δqₖ` and the box constraints `|Δqₖ| ≤ vmax·dt`,
`lower ≤ qₖ ≤ upper` enforced by projection after each Gauss–Newton iteration.
Warm-started from the previous solution. Only the first increment is applied
(through [`safe_command`](@ref)).
"""
mutable struct GazeMPC{G <: GazeController}
    ctrl::G
    horizon::Int
    λ_acc::Float64
    iters::Int
    U::Matrix{Float64}            # n × horizon increments (warm start)
end
function GazeMPC(ctrl::GazeController; horizon::Integer=10, λ_acc=0.05, iters::Integer=3)
    horizon >= 1 || throw(ArgumentError("horizon must be ≥ 1"))
    GazeMPC(ctrl, Int(horizon), Float64(λ_acc), Int(iters), zeros(num_dofs(ctrl.chain), Int(horizon)))
end

# Stage residual of the MPC at joint angles q: image error, limit violation and
# occlusion terms (velocity/acceleration terms are linear and added separately).
function _mpc_stage(q::AbstractVector, c::GazeController, P, u★)
    T_bc = forward_kinematics(c.chain, q) * c.X
    return vcat(_gaze_error(T_bc, c.K.fx, c.K.fy, c.K.cx, c.K.cy, P, u★),
                sqrt(c.λ_lim) .* _limit_violation(q, c.limits, c.limit_margin), _occlusion_residuals(T_bc, c, P))
end

# Residuals and Jacobian of the whole horizon w.r.t. the stacked increments.
# qₖ = q₀ + Σ_{j≤k} Δqⱼ, so stage k depends on Δq₁…Δqₖ through the same n-wide
# stage Jacobian Gₖ: the full Jacobian is block lower-triangular and is built
# from H small forward-mode Jacobians instead of one (n·H)-wide one.
function _mpc_system(mpc::GazeMPC, q0::Vector{Float64}, Ps, u★, Δprev::Vector{Float64})
    c = mpc.ctrl; n = length(q0); H = mpc.horizon
    sv = sqrt(c.λ_vel); sa = sqrt(mpc.λ_acc)
    ms = length(_mpc_stage(q0, c, Ps[1], u★))
    rows = ms + 2n
    r = zeros(rows * H); J = zeros(rows * H, n * H)
    q = copy(q0)
    for k in 1:H
        Δ = view(mpc.U, :, k)
        q .+= Δ
        o = (k - 1) * rows
        f = qq -> _mpc_stage(qq, c, Ps[k], u★)
        r[o+1:o+ms] = f(q)
        G = ForwardDiff.jacobian(f, q)
        for j in 1:k
            J[o+1:o+ms, (j-1)*n+1:j*n] = G
        end
        Δlast = k == 1 ? Δprev : view(mpc.U, :, k - 1)
        for i in 1:n
            r[o+ms+i] = sv * Δ[i]
            J[o+ms+i, (k-1)*n+i] = sv
            r[o+ms+n+i] = sa * (Δ[i] - Δlast[i])
            J[o+ms+n+i, (k-1)*n+i] = sa
            k > 1 && (J[o+ms+n+i, (k-2)*n+i] = -sa)
        end
    end
    return r, J
end

# Reference (dense AD over all increments); kept for the tests.
function _mpc_residuals(u::AbstractVector, mpc::GazeMPC, q0, Ps, u★, Δprev)
    c = mpc.ctrl; n = length(q0); H = mpc.horizon
    U = reshape(u, n, H)
    T = eltype(u)
    r = T[]
    q = collect(T, q0); Δlast = collect(T, Δprev)
    for k in 1:H
        Δ = U[:, k]
        q = q .+ Δ
        append!(r, _mpc_stage(q, c, Ps[k], u★))
        append!(r, sqrt(c.λ_vel) .* Δ)
        append!(r, sqrt(mpc.λ_acc) .* (Δ .- Δlast))
        Δlast = Δ
    end
    return r
end

function _mpc_project!(U::Matrix{Float64}, q0, l::JointLimits, dt)
    q = collect(Float64, q0)
    for k in axes(U, 2)
        for i in axes(U, 1)
            s = l.vmax[i] * dt
            qn = clamp(q[i] + clamp(U[i, k], -s, s), l.lower[i], l.upper[i])
            U[i, k] = qn - q[i]; q[i] = qn
        end
    end
    return U
end

"""
    mpc_step!(mpc, q, target; u★=image_center(mpc.ctrl.K), q_prev=q) -> q_cmd

`target` is a [`TargetTracker`](@ref) (its constant-velocity prediction is
used), a function `t -> P(t)` of the look-ahead time, or a fixed point.
"""
function mpc_step!(mpc::GazeMPC, q::AbstractVector, target; u★::AbstractVector=image_center(mpc.ctrl.K),
                   q_prev::AbstractVector=q)
    c = mpc.ctrl
    qf = collect(Float64, q)
    Pfun = target isa TargetTracker ? (t -> target_position(target, t)) :
           target isa Function ? target : (t -> SVector{3, Float64}(target))
    Ps = [SVector{3, Float64}(Pfun(k * c.dt)) for k in 1:mpc.horizon]
    (all(isfinite, qf) && all(all(isfinite, P) for P in Ps)) || return safe_command(qf, qf, c.limits, c.dt)
    Δprev = qf .- q_prev
    # warm start: shift the previous plan by one step
    mpc.U = hcat(mpc.U[:, 2:end], mpc.U[:, end:end])
    _mpc_project!(mpc.U, qf, c.limits, c.dt)
    for _ in 1:mpc.iters
        r, J = _mpc_system(mpc, qf, Ps, u★, Δprev)
        δ = -((J' * J + 1e-6I) \ (J' * r))
        all(isfinite, δ) || break
        mpc.U .+= reshape(δ, size(mpc.U))
        _mpc_project!(mpc.U, qf, c.limits, c.dt)
    end
    return safe_command(qf .+ mpc.U[:, 1], qf, c.limits, c.dt)
end

# ---------------------------------------------------------------------------
# Pan–tilt–zoom

"""
    PTZController(ctrl, lens; zoom_rate=0.5, λ_size=0.5)

Joint pan–tilt–zoom control: the head joints centre the target (as in `ctrl`)
while the zoom command `z ∈ [0, 1]` of `lens` sets its apparent size. The
size residual is `log(f(z) · radius / distance / desired_px)`, so zooming is
scale-free. `zoom_rate` is the maximum zoom change per second. `ctrl.K` is
only used for the principal point; focal lengths come from the lens.
"""
struct PTZController{G <: GazeController}
    ctrl::G
    lens::ZoomLens
    zoom_rate::Float64
    λ_size::Float64
end
PTZController(ctrl::GazeController, lens::ZoomLens; zoom_rate=0.5, λ_size=0.5) =
    PTZController(ctrl, lens, Float64(zoom_rate), Float64(λ_size))

function _ptz_residuals(v::AbstractVector, ptz::PTZController, P, u★, q_prev, radius, desired_px)
    c = ptz.ctrl; n = num_dofs(c.chain)
    q = v[1:n]; z = v[n+1]
    f = focal_length(ptz.lens, z)
    T_bc = forward_kinematics(c.chain, q) * c.X
    e = _gaze_error(T_bc, f, ptz.lens.aspect * f, ptz.lens.cx, ptz.lens.cy, P, u★)
    dist = norm(transform_point(inv_se3(T_bc), P))
    size_err = sqrt(ptz.λ_size) * log(f * radius / dist / desired_px)
    return vcat(e, size_err, sqrt(c.λ_vel) .* (q .- q_prev),
                sqrt(c.λ_lim) .* _limit_violation(q, c.limits, c.limit_margin), _occlusion_residuals(T_bc, c, P))
end

"""
    ptz_step(ptz, q, z, P; target_radius, desired_px=80.0, u★=image centre, q_prev=q) -> (q_cmd, z_cmd)

One pan–tilt–zoom update. Joint commands go through [`safe_command`](@ref);
the zoom command is clamped to `[0, 1]` and rate-limited.
"""
function ptz_step(ptz::PTZController, q::AbstractVector, z::Real, P::AbstractVector; target_radius::Real,
                  desired_px::Real=80.0, u★::AbstractVector=SVector(ptz.lens.cx, ptz.lens.cy),
                  q_prev::AbstractVector=q)
    c = ptz.ctrl
    qf = collect(Float64, q)
    hold = (safe_command(qf, qf, c.limits, c.dt), clamp(Float64(z), 0.0, 1.0))
    (all(isfinite, qf) && isfinite(z) && all(isfinite, P)) || return hold
    v = vcat(qf, Float64(z))
    r = _ptz_residuals(v, ptz, P, u★, q_prev, target_radius, desired_px)
    J = ForwardDiff.jacobian(x -> _ptz_residuals(x, ptz, P, u★, q_prev, target_radius, desired_px), v)
    Δ = -c.gain * ((J' * J + 1e-6I) \ (J' * r))
    all(isfinite, Δ) || return hold
    n = length(qf)
    dz = clamp(Δ[n+1], -ptz.zoom_rate * c.dt, ptz.zoom_rate * c.dt)
    return safe_command(qf .+ Δ[1:n], qf, c.limits, c.dt), clamp(z + dz, 0.0, 1.0)
end

"Apparent radius (px) of a sphere of `radius` at `P` for camera pose `T_bc` and focal length `f`."
apparent_size(T_bc::AbstractMatrix, P::AbstractVector, radius, f) = f * radius / norm(transform_point(inv_se3(T_bc), P))
