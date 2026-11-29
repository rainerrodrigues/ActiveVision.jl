# Synthetic plant for closed-loop tests: keypoint-level pinhole camera,
# walking-induced head perturbations, gearbox backlash and noisy encoders.
#
# Rendering actual images is optional (SpatialRender.jl extension); the
# calibrator and controller consume keypoints, which is what this module makes.

"""
    random_landmarks(n; center=(2.0, 0.0, 0.6), spread=(0.4, 1.2, 0.8), rng) -> Vector{SVector{3}}

`n` landmarks uniformly in a box in the base frame (default: in front of a head
at the origin looking along +x).
"""
function random_landmarks(n::Integer; center=(2.0, 0.0, 0.6), spread=(0.4, 1.2, 0.8),
                          rng::AbstractRNG=Random.default_rng())
    c = SVector{3, Float64}(center); s = SVector{3, Float64}(spread)
    return [c + s .* (rand(rng, SVector{3, Float64}) .- 0.5) for _ in 1:n]
end

"""
    optical_mount(; offset=(0.05, 0.0, 0.03), rpy=(0, 0, 0)) -> SMatrix{4,4}

`T_head^cam` for a camera looking along the head's +x axis (optical z forward,
x right, y down), offset in the head frame, optionally with small extra
mounting rotations (roll/pitch/yaw in rad, about the optical axes).
"""
function optical_mount(; offset=(0.05, 0.0, 0.03), rpy=(0.0, 0.0, 0.0))
    # columns: optical x = -head y, optical y = -head z, optical z = head x
    R0 = SMatrix{3, 3, Float64}(0, -1, 0, 0, 0, -1, 1, 0, 0)
    R = R0 * exp_so3(SVector{3, Float64}(rpy))
    return homogeneous(R, SVector{3, Float64}(offset))
end

"""
    simulate_observations(T_base_head, X_true, K, P; σ_px=0.5, outlier_frac=0.0,
                          outlier_px=40.0, rng) -> (u_obs, visible)

Pixels of landmarks `P` seen by a camera at `T_base^head · X_true`, with
Gaussian noise `σ_px` and a fraction of gross outliers. Landmarks behind the
camera or outside the image are `NaN` and `visible[i] == false`.
"""
function simulate_observations(T_bh::AbstractMatrix, X_true::AbstractMatrix, K::CameraIntrinsics,
                               P::AbstractVector; σ_px=0.5, outlier_frac=0.0, outlier_px=40.0,
                               rng::AbstractRNG=Random.default_rng())
    Tcb = inv_se3(T_bh * X_true)
    u = Vector{SVector{2, Float64}}(undef, length(P))
    vis = falses(length(P))
    for i in eachindex(P)
        p = transform_point(Tcb, P[i])
        if is_visible(K, p)
            ui = project(K, p) + σ_px * randn(rng, SVector{2, Float64})
            if rand(rng) < outlier_frac
                ui += outlier_px * normalize(randn(rng, SVector{2, Float64})) * (1 + rand(rng))
            end
            u[i] = ui; vis[i] = true
        else
            u[i] = SVector(NaN, NaN)
        end
    end
    return u, vis
end

"""
    WalkingPerturbation(n; amplitude=0.02, frequency=1.8, harmonics=2, rng)

Quasi-periodic joint-space disturbance mimicking gait-induced head motion:
a sum of `harmonics` harmonics of the step `frequency` (Hz) per joint, with
random phases. Call `wp(t)` for the perturbation vector at time `t` (s).
"""
struct WalkingPerturbation
    amplitude::Vector{Float64}
    frequency::Float64
    phases::Matrix{Float64}      # joint × harmonic
end
function WalkingPerturbation(n::Integer; amplitude=0.02, frequency=1.8, harmonics::Integer=2,
                             rng::AbstractRNG=Random.default_rng())
    a = amplitude isa Number ? fill(Float64(amplitude), n) : collect(Float64, amplitude)
    return WalkingPerturbation(a, Float64(frequency), 2π .* rand(rng, n, harmonics))
end
function (wp::WalkingPerturbation)(t::Real)
    h = size(wp.phases, 2)
    return [wp.amplitude[j] * sum(sin(2π * k * wp.frequency * t + wp.phases[j, k]) / k for k in 1:h)
            for j in eachindex(wp.amplitude)]
end

"""
    BacklashPlant(q0; backlash=0.002, τ=0.03)

Joint actuator model with gearbox backlash (dead band of total width `backlash`
rad, per joint, as in a cycloidal or harmonic reducer with clearance) behind a
first-order servo lag with time constant `τ` (s). `step!(plant, q_cmd, dt)`
returns the true output-shaft angles.
"""
mutable struct BacklashPlant
    motor::Vector{Float64}      # motor side (after servo lag)
    output::Vector{Float64}     # output shaft (after backlash)
    backlash::Vector{Float64}
    τ::Float64
end
function BacklashPlant(q0::AbstractVector; backlash=0.002, τ=0.03)
    b = backlash isa Number ? fill(Float64(backlash), length(q0)) : collect(Float64, backlash)
    return BacklashPlant(collect(Float64, q0), collect(Float64, q0), b, Float64(τ))
end

"""
    step!(plant::BacklashPlant, q_cmd, dt) -> q_output

Advance the actuator model by `dt` toward the command and return the output-shaft angles.
"""
function step!(p::BacklashPlant, q_cmd::AbstractVector, dt::Real)
    a = p.τ > 0 ? 1 - exp(-dt / p.τ) : 1.0
    @. p.motor += a * (q_cmd - p.motor)
    for i in eachindex(p.output)
        h = p.backlash[i] / 2
        d = p.motor[i] - p.output[i]
        if d > h
            p.output[i] = p.motor[i] - h
        elseif d < -h
            p.output[i] = p.motor[i] + h
        end
    end
    return copy(p.output)
end

"""
    EncoderModel(; σ=1e-4, spike_prob=0.0, spike_mag=0.2, rng)

Encoder readout: `measure(enc, q)` adds Gaussian noise `σ` (rad) and, with
probability `spike_prob` per joint, a spike of up to `±spike_mag`.
"""
struct EncoderModel{R <: AbstractRNG}
    σ::Float64
    spike_prob::Float64
    spike_mag::Float64
    rng::R
end
EncoderModel(; σ=1e-4, spike_prob=0.0, spike_mag=0.2, rng::AbstractRNG=Random.default_rng()) =
    EncoderModel(Float64(σ), Float64(spike_prob), Float64(spike_mag), rng)

"""
    measure(enc::EncoderModel, q) -> q_measured

One noisy (and possibly spiky) encoder reading of the true angles `q`.
"""
function measure(e::EncoderModel, q::AbstractVector)
    return [qi + e.σ * randn(e.rng) +
            (rand(e.rng) < e.spike_prob ? e.spike_mag * (2rand(e.rng) - 1) : 0.0) for qi in q]
end

"""
    simulate_calibration(chain, X_true, K, P; ξ0, nframes=300, dt=1/30, kwargs...) -> NamedTuple

Closed-loop online calibration run: the head sweeps a Lissajous scan inside its
limits, walking perturbations and backlash corrupt the true pose, encoders add
noise/spikes (sampled `encoder_oversample`× per frame), keypoints get pixel
noise/outliers, everything is cleaned by
[`EncoderFilter`](@ref) / [`KeypointFilter`](@ref), and the
[`OnlineHandEyeCalibrator`](@ref) is updated every frame.

Returns `(; X, calibrator, rot_err, trans_err)` with the error histories in rad
and m.
"""
function simulate_calibration(chain::KinematicChain, X_true::AbstractMatrix, K::CameraIntrinsics,
                              P::AbstractVector; ξ0=zeros(6), nframes::Integer=300, dt=1 / 30,
                              σ_px=0.5, outlier_frac=0.02, walking_amp=0.01, backlash=0.002,
                              encoder_σ=2e-4, spike_prob=0.01, scan_amp=nothing, encoder_oversample::Integer=10,
                              rng::AbstractRNG=Random.default_rng(), calibrator_kwargs=(;))
    n = num_dofs(chain)
    lim = JointLimits(chain)
    amp = scan_amp === nothing ? 0.4 .* min.(1.0, (lim.upper .- lim.lower) ./ 2) : scan_amp
    mid = [isfinite(lo + hi) ? (lo + hi) / 2 : 0.0 for (lo, hi) in zip(lim.lower, lim.upper)]
    cal = OnlineHandEyeCalibrator(K, P; ξ0, calibrator_kwargs...)
    walk = WalkingPerturbation(n; amplitude=walking_amp, rng)
    plant = BacklashPlant(mid; backlash)
    enc = EncoderModel(; σ=encoder_σ, spike_prob, rng)
    ef = EncoderFilter(n)
    kf = KeypointFilter(length(P); floor_px=max(6.0, 8σ_px))
    rot_err = Float64[]; trans_err = Float64[]
    q_true = copy(mid); q_meas = copy(mid)
    for k in 1:nframes
        t = k * dt
        # Encoders run `encoder_oversample`× faster than the camera, as on real
        # hardware; the spike filter sees every encoder sample.
        for s in 1:encoder_oversample
            ts = t - dt + s * dt / encoder_oversample
            q_cmd = mid .+ amp .* [sin(2π * (0.13 + 0.07j) * ts + j) for j in 1:n]
            # encoders sit on the output shaft; the walking perturbation is a real head motion
            q_true = step!(plant, q_cmd, dt / encoder_oversample) .+ walk(ts)
            q_meas = filter_encoders!(ef, measure(enc, q_true))
        end
        u, vis = simulate_observations(forward_kinematics(chain, q_true), X_true, K, P;
                                       σ_px, outlier_frac, rng)
        u = filter_keypoints!(kf, u)
        update!(cal, chain, q_meas, u)
        X = handeye_transform(cal)
        push!(rot_err, rotation_angle_error(X, X_true)); push!(trans_err, translation_error(X, X_true))
    end
    return (; X=handeye_transform(cal), calibrator=cal, rot_err, trans_err)
end

"""
    render_camera_view(landmarks, T_base_cam, K; kwargs...)

Render a synthetic camera image of the landmarks (and optional meshes) with
SpatialRender.jl. Available after `using SpatialRender`.
"""
function render_camera_view end

"""
    spatialrender_camera(T_base_cam, K)

A `SpatialRender.Camera` matching an optical-frame pose and pinhole intrinsics.
Available after `using SpatialRender`.
"""
function spatialrender_camera end

# ---------------------------------------------------------------------------
# Full rig simulation (target pose, time offset, joint offsets, intrinsics,
# several cameras) with passive or active (next-best-view) head motion.

"""
    RigTruth(; X, cameras, T_bt=I, td=0.0, dq=zeros(n))

Ground truth for [`simulate_rig_calibration`](@ref): per-camera mounts `X`
and models `cameras`, base → target `T_bt`, time offset `td ≥ 0` (s, image
exposed `td` after its stamp) and joint zero offsets `dq` (true angle =
encoder + dq).
"""
Base.@kwdef struct RigTruth
    X::Vector{SMatrix{4, 4, Float64, 16}}
    cameras::Vector{CameraModel}
    T_bt::SMatrix{4, 4, Float64, 16} = SMatrix{4, 4, Float64}(I)
    td::Float64 = 0.0
    dq::Vector{Float64} = Float64[]
end

"""
    calibration_errors(state, truth) -> NamedTuple

Errors of a [`CalibrationState`](@ref) against a [`RigTruth`](@ref): per-camera
mount rotation (rad) / translation (m), target rotation/translation, time
offset (s), max joint offset error (rad) and max focal-length error (px).
"""
function calibration_errors(s::CalibrationState, t::RigTruth)
    dq = isempty(t.dq) ? zeros(length(s.dq)) : t.dq
    return (; X_rot=[rotation_angle_error(s.X[c], t.X[c]) for c in eachindex(t.X)],
            X_trans=[translation_error(s.X[c], t.X[c]) for c in eachindex(t.X)],
            target_rot=rotation_angle_error(s.T_bt, t.T_bt), target_trans=translation_error(s.T_bt, t.T_bt),
            td=abs(s.td - t.td), dq=maximum(abs.(s.dq .- dq); init=0.0),
            focal=maximum(max(abs(s.θ[c][1] - t.cameras[c].θ[1]), abs(s.θ[c][2] - t.cameras[c].θ[2]))
                          for c in eachindex(t.cameras)))
end

"""
    simulate_rig_calibration(chain, truth, landmarks, cal; nframes=200, dt=1/30,
                             strategy=:scan, σ_px=0.5, encoder_σ=1e-4, speed=0.8,
                             nbv_every=12, ncandidates=40, rng) -> NamedTuple

Run `cal` (an [`OnlineCalibrator`](@ref)) on synthetic frames. `landmarks` are
in the target frame. Head motion:

* `strategy = :scan`   — a Lissajous sweep over ±40 % of the joint range (or `scan_amp`);
* `strategy = :active` — every `nbv_every` frames pick the
  [`next_best_view`](@ref) among `ncandidates` random configurations and move
  there at `speed` rad/s.

Encoders report `q_true - dq` at the image stamp (exposure time `- td`) with
finite-difference velocity and, if `second_order`, acceleration. Returns `(; cal, errors, q_history)` with
`errors[k]` the [`calibration_errors`](@ref) after frame k.
"""
function simulate_rig_calibration(chain::KinematicChain, truth::RigTruth, landmarks::AbstractVector,
                                  cal::OnlineCalibrator; nframes::Integer=200, dt=1 / 30, strategy::Symbol=:scan,
                                  σ_px=0.5, encoder_σ=1e-4, speed=0.8, nbv_every::Integer=12,
                                  ncandidates::Integer=40, scan_amp=nothing, substeps::Integer=10,
                                  second_order::Bool=true,
                                  rng::AbstractRNG=Random.default_rng())
    strategy in (:scan, :active) || throw(ArgumentError("strategy must be :scan or :active"))
    truth.td >= 0 || throw(ArgumentError("the simulation needs td ≥ 0"))
    n = num_dofs(chain)
    lim = JointLimits(chain)
    dq = isempty(truth.dq) ? zeros(n) : truth.dq
    mid = [isfinite(lo + hi) ? (lo + hi) / 2 : 0.0 for (lo, hi) in zip(lim.lower, lim.upper)]
    amp = scan_amp === nothing ? 0.4 .* min.(1.0, (lim.upper .- lim.lower) ./ 2) : scan_amp
    h = dt / substeps
    ts = [0.0]; qs = [copy(mid)]                 # true trajectory, sampled every h
    qinterp(t) = (k = clamp(floor(Int, t / h) + 1, 1, length(qs) - 1); a = (t - ts[k]) / h;
                  (1 - a) .* qs[k] .+ a .* qs[k + 1])
    goal = copy(mid)
    errors = NamedTuple[]
    for k in 1:nframes
        t_k = k * dt
        if strategy === :active && (k - 1) % nbv_every == 0 && !isempty(cal.frames)
            q_enc_now = qs[end] .- dq
            cands = candidate_views(lim, ncandidates; rng)
            goal, _ = next_best_view(cal, cands; q_current=q_enc_now, move_time=nbv_every * dt)
            goal .+= dq                              # candidates are in encoder coordinates
        end
        for _ in 1:substeps
            t = ts[end] + h
            q = if strategy === :scan
                mid .+ amp .* [sin(2π * (0.13 + 0.07j) * t + j) for j in 1:n]
            else
                safe_command(goal, qs[end], JointLimits(lim.lower, lim.upper, fill(speed, n)), h)
            end
            push!(ts, t); push!(qs, q)
        end
        q_exp = qinterp(t_k)                         # true pose at exposure
        stamp = t_k - truth.td
        q_enc = qinterp(stamp) .- dq .+ encoder_σ .* randn(rng, n)
        qdot = (qinterp(stamp + h) .- qinterp(stamp - h)) ./ (2h)
        qddot = (qinterp(stamp + h) .- 2 .* qinterp(stamp) .+ qinterp(stamp - h)) ./ h^2
        T_bh = forward_kinematics(chain, q_exp)
        obs = map(eachindex(truth.cameras)) do c
            cm = truth.cameras[c]
            Tcb = inv_se3(T_bh * truth.X[c])
            map(landmarks) do P
                p = transform_point(Tcb, transform_point(truth.T_bt, P))
                is_visible(cm, p) ? project(cm, p) + σ_px * randn(rng, SVector{2, Float64}) : SVector(NaN, NaN)
            end
        end
        update!(cal, q_enc, qdot, obs; qddot=second_order ? qddot : nothing)
        push!(errors, calibration_errors(cal.state, truth))
    end
    return (; cal, errors, q_history=qs)
end

"""
    render_landmarks_image(landmarks, T_base_cam, K; colors, point_size)

Render landmarks as uniquely coloured dots for [`detect_color_blobs`](@ref).
Available after `using SpatialRender`.
"""
function render_landmarks_image end

"""
    simulate_image_calibration(chain, X_true, K, landmarks; kwargs...)

Closed-loop hand-eye calibration from rendered images. Available after
`using SpatialRender`.
"""
function simulate_image_calibration end

"""
    write_calibration_bag(path; kwargs...)

Record joint states and keypoints to an MCAP file. Available after `using SpatialRender`.
"""
function write_calibration_bag end

"""
    read_bag_streams(path; kwargs...)

Decode joint states and keypoints from an MCAP file. Available after `using SpatialRender`.
"""
function read_bag_streams end

"""
    replay_bag(path, calibrator, [chain]; kwargs...)

Run a calibrator over a recorded ROS 2 session. Available after `using SpatialRender`.
"""
function replay_bag end
