# Persisting calibrations: TOML files for full rig calibrations and ROS
# `camera_info` YAML for camera intrinsics.

const CALIBRATION_FORMAT = "ActiveVision calibration"
const CALIBRATION_FORMAT_VERSION = 1

_rows(T::AbstractMatrix) = [collect(Float64, T[i, :]) for i in axes(T, 1)]
function _matrix4(rows)
    length(rows) == 4 && all(r -> length(r) == 4, rows) || throw(ArgumentError("expected a 4×4 matrix"))
    M = SMatrix{4, 4, Float64}(reduce(vcat, [permutedims(Float64.(r)) for r in rows]))
    is_se3(M; atol=1e-6) || throw(ArgumentError("matrix is not a rigid transform"))
    return M
end

"""
    save_calibration(path, cal_or_state; joint_names=nothing, camera_names=nothing) -> path

Write a calibration to a TOML file: per-camera mount `T_head^cam`, image size,
intrinsics and distortion, the target pose, the time offset and the joint zero
offsets (with joint names). Accepts an [`OnlineCalibrator`](@ref), a
[`CalibrationState`](@ref) (pass `camera_sizes` or rely on 640×480), or an
[`OnlineHandEyeCalibrator`](@ref) (mount and intrinsics only).
Read it back with [`load_calibration`](@ref).
"""
function save_calibration(path::AbstractString, cal::OnlineCalibrator; camera_names=nothing)
    names = [string(j) for j in tree_joints(cal.chain.mechanism)]
    sizes = [(c.width, c.height) for c in cal.cameras]
    return save_calibration(path, cal.state; joint_names=names, camera_names, camera_sizes=sizes)
end

function save_calibration(path::AbstractString, cal::OnlineHandEyeCalibrator; camera_names=nothing)
    K = cal.K
    s = CalibrationState([handeye_transform(cal)], SMatrix{4, 4, Float64}(I), 0.0, Float64[],
                         [SVector(K.fx, K.fy, K.cx, K.cy, 0.0, 0.0, 0.0, 0.0)])
    return save_calibration(path, s; camera_names, camera_sizes=[(K.width, K.height)])
end

function save_calibration(path::AbstractString, s::CalibrationState; joint_names=nothing, camera_names=nothing,
                          camera_sizes=nothing)
    ncam = length(s.X)
    jn = joint_names === nothing ? ["joint$k" for k in eachindex(s.dq)] : [string(n) for n in joint_names]
    length(jn) == length(s.dq) || throw(DimensionMismatch("need one joint name per joint offset"))
    cn = camera_names === nothing ? ["camera$c" for c in 1:ncam] : [string(n) for n in camera_names]
    sz = camera_sizes === nothing ? fill((640, 480), ncam) : camera_sizes
    d = Dict{String, Any}(
        "format" => CALIBRATION_FORMAT, "version" => CALIBRATION_FORMAT_VERSION,
        "time_offset" => s.td,
        "target" => Dict("T_base_target" => _rows(s.T_bt)),
        "joints" => Dict("names" => jn, "offsets" => collect(s.dq)),
        "camera" => [Dict("name" => cn[c], "width" => sz[c][1], "height" => sz[c][2],
                          "T_head_camera" => _rows(s.X[c]),
                          "intrinsics" => collect(s.θ[c][1:4]), "distortion" => collect(s.θ[c][5:8]))
                     for c in 1:ncam])
    open(io -> TOML.print(io, d; sorted=true), path, "w")
    return path
end

"""
    load_calibration(path) -> (; state, cameras, joint_names, camera_names)

Read a file written by [`save_calibration`](@ref): the
[`CalibrationState`](@ref), a `CameraModel` per camera, and the names.
"""
function load_calibration(path::AbstractString)
    d = TOML.parsefile(path)
    get(d, "format", "") == CALIBRATION_FORMAT || throw(ArgumentError("$path is not an ActiveVision calibration file"))
    get(d, "version", 0) <= CALIBRATION_FORMAT_VERSION ||
        throw(ArgumentError("calibration file version $(d["version"]) is newer than this package supports"))
    cams = d["camera"]
    X = [_matrix4(c["T_head_camera"]) for c in cams]
    θ = [SVector{8, Float64}(vcat(Float64.(c["intrinsics"]), Float64.(c["distortion"]))) for c in cams]
    s = CalibrationState(X, _matrix4(d["target"]["T_base_target"]), Float64(d["time_offset"]),
                         Float64.(d["joints"]["offsets"]), θ)
    models = [CameraModel(θ[k], Int(cams[k]["width"]), Int(cams[k]["height"])) for k in eachindex(cams)]
    return (; state=s, cameras=models, joint_names=String.(d["joints"]["names"]),
            camera_names=[String(c["name"]) for c in cams])
end

# ---------------------------------------------------------------------------
# ROS camera_info YAML (camera_calibration_parsers format)

_yaml_list(v) = "[" * join((repr(Float64(x)) for x in v), ", ") * "]"

"""
    write_camera_info(path, cm::CameraModel; camera_name="camera") -> path

Write intrinsics and distortion as a ROS `camera_info` YAML file (the format
read by `camera_calibration_parsers` / `camera_info_manager`), with the
`plumb_bob` distortion model.
"""
function write_camera_info(path::AbstractString, cm::CameraModel; camera_name::AbstractString="camera")
    fx, fy, cx, cy, k1, k2, p1, p2 = cm.θ
    open(path, "w") do io
        println(io, "image_width: ", cm.width)
        println(io, "image_height: ", cm.height)
        println(io, "camera_name: ", camera_name)
        println(io, "camera_matrix:\n  rows: 3\n  cols: 3\n  data: ", _yaml_list((fx, 0, cx, 0, fy, cy, 0, 0, 1)))
        println(io, "distortion_model: plumb_bob")
        println(io, "distortion_coefficients:\n  rows: 1\n  cols: 5\n  data: ", _yaml_list((k1, k2, p1, p2, 0)))
        println(io, "rectification_matrix:\n  rows: 3\n  cols: 3\n  data: ", _yaml_list((1, 0, 0, 0, 1, 0, 0, 0, 1)))
        println(io, "projection_matrix:\n  rows: 3\n  cols: 4\n  data: ", _yaml_list((fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0)))
    end
    return path
end

"""
    read_camera_info(path) -> CameraModel

Read a ROS `camera_info` YAML file with a `plumb_bob` (or `rational_polynomial`,
truncated to k1 k2 p1 p2) distortion model.
"""
function read_camera_info(path::AbstractString)
    txt = read(path, String)
    scalar(key) = (m = match(Regex("(?m)^$(key):\\s*(\\S+)"), txt); m === nothing ? nothing : m.captures[1])
    function block(key)
        m = match(Regex("(?ms)^$(key):.*?data:\\s*\\[([^\\]]*)\\]"), txt)
        m === nothing && throw(ArgumentError("$path has no $key"))
        return [parse(Float64, strip(x)) for x in split(m.captures[1], ",") if !isempty(strip(x))]
    end
    w = scalar("image_width"); h = scalar("image_height")
    (w === nothing || h === nothing) && throw(ArgumentError("$path has no image size"))
    K = block("camera_matrix")
    D = block("distortion_coefficients")
    model = something(scalar("distortion_model"), "plumb_bob")
    model in ("plumb_bob", "rational_polynomial") || throw(ArgumentError("unsupported distortion model $model"))
    Dp = vcat(D, zeros(max(0, 4 - length(D))))
    return CameraModel(K[1], K[5], K[3], K[6]; k1=Dp[1], k2=Dp[2], p1=Dp[3], p2=Dp[4],
                       width=parse(Int, w), height=parse(Int, h))
end
