module ActiveVisionSpatialRenderExt

using ActiveVision
using ActiveVision: CameraIntrinsics, rotation_part, translation_part, KinematicChain, OnlineCalibrator,
                    OnlineHandEyeCalibrator, forward_kinematics, update!, num_dofs
using LinearAlgebra
using Random
using StaticArrays
import SpatialRender

# SpatialRender cameras follow the OpenGL convention (look along -z, y up);
# ActiveVision's optical frame is OpenCV's (look along +z, y down).
const CV_TO_GL = SMatrix{3, 3, Float64}(1, 0, 0, 0, -1, 0, 0, 0, -1)

"""
    spatialrender_camera(T_base_cam, K; near=0.05, far=100.0) -> SpatialRender.Camera

A SpatialRender camera at optical-frame pose `T_base^cam` with the vertical
field of view and aspect ratio of `K`. (SpatialRender's projection is
symmetric, so a principal point away from the image centre is not modelled.)
"""
function ActiveVision.spatialrender_camera(T::AbstractMatrix, K::CameraIntrinsics; near=0.05, far=100.0)
    fov = 2atan(K.height / (2K.fy))
    cam = SpatialRender.Camera(; position=SpatialRender.Vec3d(translation_part(T)...),
                               target=SpatialRender.Vec3d((translation_part(T) + rotation_part(T)[:, 3])...),
                               fov, near, far, aspect=K.width / K.height)
    R = rotation_part(T) * CV_TO_GL               # camera(GL) → world
    cam.orientation = SpatialRender.Quat(SMatrix{3, 3, Float64, 9}(R))
    cam.distance = 1.0
    return cam
end

"""
    render_camera_view(landmarks, T_base_cam, K; meshes=(), point_size=6.0,
                       settings=SpatialRender.RenderSettings()) -> Matrix{NTuple{3,UInt8}}

Render what the camera sees: the landmarks as a point cloud plus any extra
SpatialRender layers in `meshes` (e.g. a `TriMesh` of the room). Needs an
OpenGL 4.1 context (a display, or a headless GL such as EGL/OSMesa).
"""
function ActiveVision.render_camera_view(landmarks::AbstractVector, T::AbstractMatrix, K::CameraIntrinsics;
                                         meshes=(), point_size=6.0,
                                         settings=SpatialRender.RenderSettings())
    scene = SpatialRender.Scene()
    pts = [SpatialRender.Vec3f(p[1], p[2], p[3]) for p in landmarks]
    SpatialRender.add!(scene, SpatialRender.PointCloud(pts; name="landmarks", point_size))
    for m in meshes
        SpatialRender.add!(scene, m)
    end
    cam = ActiveVision.spatialrender_camera(T, K)
    return SpatialRender.render_offscreen(scene; width=K.width, height=K.height, camera=cam, settings)
end


# ---------------------------------------------------------------------------
# Image-space closed loop

const DETECTION_SETTINGS = SpatialRender.RenderSettings(; edl=false, grid=false, hud=false)

"""
    render_landmarks_image(landmarks, T_base_cam, K; colors=landmark_colors(n), point_size=6.0)

Render the base-frame landmarks as uniquely coloured dots (no lighting
effects, grid or HUD) for [`detect_color_blobs`](@ref). `K` must have its
principal point at the image centre (SpatialRender's frustum is symmetric).
"""
function ActiveVision.render_landmarks_image(landmarks::AbstractVector, T::AbstractMatrix, K::CameraIntrinsics;
                                             colors=ActiveVision.landmark_colors(length(landmarks)), point_size=6.0)
    isapprox(K.cx, K.width / 2; atol=0.5) && isapprox(K.cy, K.height / 2; atol=0.5) ||
        throw(ArgumentError("SpatialRender needs the principal point at the image centre"))
    scene = SpatialRender.Scene()
    pts = [SpatialRender.Vec3f(p[1], p[2], p[3]) for p in landmarks]
    SpatialRender.add!(scene, SpatialRender.PointCloud(pts; rgb=colors, name="landmarks", point_size))
    return SpatialRender.render_offscreen(scene; width=K.width, height=K.height,
                                          camera=ActiveVision.spatialrender_camera(T, K), settings=DETECTION_SETTINGS)
end

"""
    simulate_image_calibration(chain, X_true, K, landmarks; ξ0, nframes=60, σ_q=0.0,
                               point_size=6.0, rng) -> NamedTuple

Closed-loop calibration through rendered images: every frame is rendered with
SpatialRender at the true camera pose, the landmarks are found by
[`detect_color_blobs`](@ref), and an [`OnlineHandEyeCalibrator`](@ref) is
updated with the detections. Exercises the projection conventions, image
orientation and detector end to end. Returns `(; X, calibrator, rot_err,
trans_err, detected)`.
"""
function ActiveVision.simulate_image_calibration(chain::KinematicChain, X_true::AbstractMatrix, K::CameraIntrinsics,
                                                 landmarks::AbstractVector; ξ0=zeros(6), nframes::Integer=60,
                                                 point_size=6.0, rng::AbstractRNG=Random.default_rng(),
                                                 calibrator_kwargs=(;))
    lim = ActiveVision.JointLimits(chain)
    n = num_dofs(chain)
    colors = ActiveVision.landmark_colors(length(landmarks))
    cal = OnlineHandEyeCalibrator(K, landmarks; ξ0, calibrator_kwargs...)
    rot_err = Float64[]; trans_err = Float64[]; detected = Int[]
    for k in 1:nframes
        q = [0.4 * min(1.0, (lim.upper[j] - lim.lower[j]) / 2) * sin(0.25k + 1.3j) for j in 1:n]
        T = forward_kinematics(chain, q) * X_true
        img = ActiveVision.render_landmarks_image(landmarks, T, K; colors, point_size)
        u = ActiveVision.detect_color_blobs(img, colors)
        push!(detected, count(x -> all(isfinite, x), u))
        update!(cal, chain, q, u)
        X = ActiveVision.handeye_transform(cal)
        push!(rot_err, ActiveVision.rotation_angle_error(X, X_true))
        push!(trans_err, ActiveVision.translation_error(X, X_true))
    end
    return (; X=ActiveVision.handeye_transform(cal), calibrator=cal, rot_err, trans_err, detected)
end

# ---------------------------------------------------------------------------
# ROS 2 bags (MCAP)
#
# Joint angles: sensor_msgs/msg/JointState. Keypoints: geometry_msgs/msg/PolygonStamped,
# one point per landmark in landmark order, x = u and y = v in pixels (z unused),
# NaN for undetected landmarks.

const CDR = SpatialRender

function _encode_joint_state(stamp::Integer, names, pos, vel)
    w = CDR.CDRWriter()
    CDR.cdr_header!(w, stamp, "")
    CDR.cdr!(w, UInt32(length(names))); foreach(n -> CDR.cdr_string!(w, n), names)
    for v in (pos, vel, Float64[])
        CDR.cdr!(w, UInt32(length(v))); foreach(x -> CDR.cdr!(w, Float64(x)), v)
    end
    return CDR.cdr_bytes(w)
end

function _decode_joint_state(d::AbstractVector{UInt8})
    c = CDR.CDRReader(d)
    stamp, _ = CDR.cdr_header(c)
    names = [CDR.cdr_string(c) for _ in 1:Int(CDR.cdr(c, UInt32))]
    f64s() = [CDR.cdr(c, Float64) for _ in 1:Int(CDR.cdr(c, UInt32))]
    pos = f64s(); vel = f64s()
    return (; stamp, names, position=pos, velocity=vel)
end

function _encode_keypoints(stamp::Integer, frame, pixels)
    w = CDR.CDRWriter()
    CDR.cdr_header!(w, stamp, frame)
    CDR.cdr!(w, UInt32(length(pixels)))
    for u in pixels
        CDR.cdr!(w, Float32(u[1])); CDR.cdr!(w, Float32(u[2])); CDR.cdr!(w, 0.0f0)
    end
    return CDR.cdr_bytes(w)
end

function _decode_keypoints(d::AbstractVector{UInt8})
    c = CDR.CDRReader(d)
    stamp, frame = CDR.cdr_header(c)
    n = Int(CDR.cdr(c, UInt32))
    px = map(1:n) do _
        x = CDR.cdr(c, Float32); y = CDR.cdr(c, Float32); CDR.cdr(c, Float32)
        SVector{2, Float64}(x, y)
    end
    return (; stamp, frame, pixels=px)
end

"""
    write_calibration_bag(path; joint_names, joint_stamps, joint_positions,
                          joint_velocities=nothing, cameras, joint_topic="/joint_states")

Record a calibration session as an MCAP file: `joint_stamps` (ns) with
position vectors, and `cameras`, a vector of `(topic, stamps, pixels)` named
tuples with one vector of pixels per stamp. Useful for fixtures and for
logging live sessions from Julia.
"""
function ActiveVision.write_calibration_bag(path::AbstractString; joint_names, joint_stamps, joint_positions,
                                            joint_velocities=nothing, cameras, joint_topic="/joint_states")
    w = SpatialRender.MCAPWriter(path)
    sj = SpatialRender.add_schema!(w, "sensor_msgs/msg/JointState")
    sk = SpatialRender.add_schema!(w, "geometry_msgs/msg/PolygonStamped")
    cj = SpatialRender.add_channel!(w, joint_topic, sj)
    msgs = Tuple{Int64, UInt16, Vector{UInt8}}[]
    for (k, t) in enumerate(joint_stamps)
        v = joint_velocities === nothing ? Float64[] : joint_velocities[k]
        push!(msgs, (Int64(t), cj, _encode_joint_state(t, joint_names, joint_positions[k], v)))
    end
    for cam in cameras
        ch = SpatialRender.add_channel!(w, cam.topic, sk)
        for (t, px) in zip(cam.stamps, cam.pixels)
            push!(msgs, (Int64(t), ch, _encode_keypoints(t, cam.topic, px)))
        end
    end
    sort!(msgs; by=first)
    for (t, ch, data) in msgs
        SpatialRender.write_message!(w, ch, t, data)
    end
    close(w)
    return path
end

"""
    read_bag_streams(path; joint_topic="/joint_states", keypoint_topics=["/camera/keypoints"])
        -> (; joint_names, joint_stamps, joint_positions, joint_velocities, keypoints)

Decode the joint-state stream and the keypoint streams of an MCAP file (or
rosbag2 directory). Stamps are header stamps in ns; `keypoints[c]` is a vector
of `(stamp, pixels)` for `keypoint_topics[c]`.
"""
function ActiveVision.read_bag_streams(path::AbstractString; joint_topic="/joint_states",
                                       keypoint_topics=["/camera/keypoints"])
    f = SpatialRender.open_mcap(path)
    topic_of = Dict(id => ch.topic for (id, ch) in f.channels)
    js = []; kp = [Tuple{Int64, Vector{SVector{2, Float64}}}[] for _ in keypoint_topics]
    for m in f.messages
        t = get(topic_of, m.channel, "")
        if t == joint_topic
            push!(js, _decode_joint_state(SpatialRender.message_data(f, m)))
        else
            c = findfirst(==(t), keypoint_topics)
            c === nothing && continue
            k = _decode_keypoints(SpatialRender.message_data(f, m))
            push!(kp[c], (k.stamp, k.pixels))
        end
    end
    isempty(js) && throw(ArgumentError("no messages on $joint_topic"))
    sort!(js; by=j -> j.stamp)
    foreach(v -> sort!(v; by=first), kp)
    return (; joint_names=js[1].names, joint_stamps=[j.stamp for j in js],
            joint_positions=[j.position for j in js], joint_velocities=[j.velocity for j in js], keypoints=kp)
end

# joint angles and velocity at time t (ns) by linear interpolation
function _joint_at(s, t::Integer, perm)
    ts = s.joint_stamps
    k = clamp(searchsortedlast(ts, t), 1, length(ts) - 1)
    a = (t - ts[k]) / (ts[k + 1] - ts[k])
    q0 = s.joint_positions[k][perm]; q1 = s.joint_positions[k + 1][perm]
    q = (1 - a) .* q0 .+ a .* q1
    v = s.joint_velocities[k]
    qd = length(v) == length(s.joint_names) ? ((1 - a) .* v[perm] .+ a .* s.joint_velocities[k + 1][perm]) :
         (q1 .- q0) ./ ((ts[k + 1] - ts[k]) * 1e-9)
    return q, qd, ts[1] <= t <= ts[end]
end

function _joint_permutation(s, chain::KinematicChain, joint_names)
    names = joint_names === nothing ? [string(j) for j in ActiveVision.tree_joints(chain.mechanism)] : joint_names
    perm = [findfirst(==(n), s.joint_names) for n in names]
    any(isnothing, perm) && throw(ArgumentError("joint names $(names) not all found in bag joints $(s.joint_names)"))
    return Int.(perm)
end

"""
    replay_bag(path, cal::OnlineCalibrator; joint_topic, keypoint_topics, joint_names=nothing) -> nframes
    replay_bag(path, cal::OnlineHandEyeCalibrator, chain; joint_topic, keypoint_topic, joint_names=nothing) -> nframes

Run a calibrator over a recorded session. For every keypoint message the joint
angles (and velocities, from the message or by differencing) are interpolated
at its header stamp and fed to `update!`; the other cameras of a rig get `NaN`
for that frame. `joint_names` maps chain joints to bag joint names (default:
the chain's joint names). Returns the number of frames fed.
"""
function ActiveVision.replay_bag(path::AbstractString, cal::OnlineCalibrator; joint_topic="/joint_states",
                                 keypoint_topics=["/camera/keypoints"], joint_names=nothing)
    s = ActiveVision.read_bag_streams(path; joint_topic, keypoint_topics)
    perm = _joint_permutation(s, cal.chain, joint_names)
    events = sort!([(t, c, px) for c in eachindex(s.keypoints) for (t, px) in s.keypoints[c]]; by=first)
    nl = length(cal.landmarks); nfed = 0
    for (t, c, px) in events
        q, qd, inside = _joint_at(s, t, perm)
        inside || continue
        obs = [cc == c ? px : fill(SVector(NaN, NaN), nl) for cc in 1:cal.layout.ncam]
        update!(cal, q, qd, obs); nfed += 1
    end
    return nfed
end

function ActiveVision.replay_bag(path::AbstractString, cal::OnlineHandEyeCalibrator, chain::KinematicChain;
                                 joint_topic="/joint_states", keypoint_topic="/camera/keypoints", joint_names=nothing)
    s = ActiveVision.read_bag_streams(path; joint_topic, keypoint_topics=[keypoint_topic])
    perm = _joint_permutation(s, chain, joint_names)
    nfed = 0
    for (t, px) in s.keypoints[1]
        q, _, inside = _joint_at(s, t, perm)
        inside || continue
        update!(cal, chain, q, px); nfed += 1
    end
    return nfed
end

end
