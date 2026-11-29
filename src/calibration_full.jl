# Full online calibration of a camera rig on a kinematic chain.
#
# Unknowns (each block optional, see `OnlineCalibrator`):
#   X_c      head → camera-c optical frame, per camera                 (SE(3))
#   T_bt     base → calibration target (landmarks given in the target)  (SE(3))
#   t_d      camera-to-encoder time offset (s)                          (ℝ)
#   Δq       joint zero offsets (rad)                                   (ℝⁿ)
#   θ_c      intrinsics [fx fy cx cy] and distortion [k1 k2 p1 p2]      (ℝ⁴ / ℝ⁸)
#
# Measurement model for landmark i seen by camera c in a frame stamped t with
# encoder reading q(t) and velocity q̇(t):
#
#   q★ = q + t_d q̇ + Δq                 (joint angles at the true exposure time)
#   ûᵢ = π_θc( (T_base^head(q★) X_c)⁻¹ T_bt Pᵢ )
#
# t_d > 0 means the image was exposed t_d seconds *after* its timestamp.
#
# Gauge note: the zero offset of the last joint is indistinguishable from a
# rotation of X about that joint's axis, and (with an unknown target) the first
# joint's offset from a rotation of the target about its axis. Every
# non-SE(3) block therefore carries a weak Gaussian prior; `observability`
# reports which parameters the data actually pin down.

"""
    ParameterLayout

Index ranges of each estimated block in the local perturbation vector `δ`.
"""
struct ParameterLayout
    ncam::Int
    X::Vector{UnitRange{Int}}
    target::UnitRange{Int}
    td::UnitRange{Int}
    dq::UnitRange{Int}
    intr::Vector{UnitRange{Int}}
    dim::Int
    labels::Vector{String}
end

function ParameterLayout(ncam, njoint, joint_names; target, td, dq, intrinsics, distortion)
    labels = String[]; k = 0
    take(n, names) = (r = k+1:k+n; k += n; append!(labels, names); r)
    se3 = ("ρx", "ρy", "ρz", "φx", "φy", "φz")
    X = [take(6, ["X$c.$s" for s in se3]) for c in 1:ncam]
    tr = target ? take(6, ["target.$s" for s in se3]) : (1:0)
    tdr = td ? take(1, ["time_offset"]) : (1:0)
    dqr = dq ? take(njoint, ["joint_offset[$n]" for n in joint_names]) : (1:0)
    inames = ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2")
    ni = intrinsics ? (distortion ? 8 : 4) : (distortion ? 4 : 0)
    first_i = intrinsics ? 1 : 5
    intr = [take(ni, ["cam$c.$(inames[j])" for j in first_i:first_i+ni-1]) for c in 1:ncam]
    return ParameterLayout(ncam, X, tr, tdr, dqr, intr, k, labels)
end

"""
    CalibrationState(X, T_bt, td, dq, θ)

A full rig calibration: per-camera mounts `X`, target pose `T_bt`, time offset
`td`, joint offsets `dq`, and per-camera intrinsic vectors `θ`.
"""
struct CalibrationState
    X::Vector{SMatrix{4, 4, Float64, 16}}
    T_bt::SMatrix{4, 4, Float64, 16}
    td::Float64
    dq::Vector{Float64}
    θ::Vector{SVector{8, Float64}}
end

# intrinsics block update: which components of θ a block of length 0/4/8 touches
function _intr_update(θ::SVector{8}, δ::AbstractVector, r::UnitRange, intrinsics_first::Bool)
    n = length(r)
    n == 0 && return θ
    T = promote_type(eltype(θ), eltype(δ))
    if n == 8
        return SVector{8, T}(ntuple(j -> θ[j] + δ[r[j]], 8))
    elseif intrinsics_first
        return SVector{8, T}(ntuple(j -> j <= 4 ? θ[j] + δ[r[j]] : T(θ[j]), 8))
    else
        return SVector{8, T}(ntuple(j -> j > 4 ? θ[j] + δ[r[j-4]] : T(θ[j]), 8))
    end
end

# One frame: encoder angles, velocities and accelerations at the image stamp,
# per-camera observed pixels and 0/1 weights (visible and inlier).
struct RigFrame
    q::Vector{Float64}
    qdot::Vector{Float64}
    qddot::Vector{Float64}
    obs::Vector{Vector{SVector{2, Float64}}}
    weights::Vector{Vector{Float64}}
end

# Preallocated buffers for the analytic linearisation (one per calibrator).
struct RigWorkspace
    qstar::Vector{Float64}      # joint angles at exposure
    dqdt::Vector{Float64}       # ∂q★/∂t_d
    Jq::Matrix{Float64}         # 6 × n spatial Jacobian of the chain
    J::Matrix{Float64}          # residual Jacobian (rows: 2 per observation)
    Jw::Matrix{Float64}         # IRLS-weighted copy of J
    r::Vector{Float64}
    w::Vector{Float64}
    Htot::Matrix{Float64}       # keyframe selection scratch
    Htmp::Matrix{Float64}
end
function RigWorkspace(n::Integer, rows::Integer, D::Integer)
    RigWorkspace(zeros(n), zeros(n), zeros(6, n), zeros(rows, D), zeros(rows, D), zeros(rows), zeros(rows),
                 zeros(D, D), zeros(D, D))
end

"""
    OnlineCalibrator(chain, cameras, landmarks; X0, kwargs...)

Online estimator of a full camera-rig calibration on a [`KinematicChain`](@ref).
`cameras` is a `CameraModel` (or a vector of them, one per camera rigidly
mounted on the chain tip); `landmarks` are 3-D points in the target frame (or in
the base frame when the target pose is not estimated).

Which blocks are estimated:

| keyword | estimates | prior (σ) |
|---|---|---|
| always | `X_c`, head → camera c | `X_prior=(0.2, 0.5)` (m, rad) around `X0` |
| `estimate_target=false` | `T_bt`, base → target | `target_prior=(0.5, 1.0)` around `T_bt0` |
| `estimate_time_offset=false` | `t_d` (s) | `σ_td=0.05` |
| `estimate_joint_offsets=false` | `Δq` (rad) | `σ_dq=0.02` |
| `estimate_intrinsics=false` | `fx fy cx cy` | `σ_focal=30`, `σ_center=20` px |
| `estimate_distortion=false` | `k1 k2 p1 p2` | `σ_k=0.3`, `σ_p=0.02` |

The SE(3) priors only keep the first frames well-posed (with one frame, the
mount and the target pose cannot be told apart); pass `nothing` to drop them.

Frames are kept as **keyframes**: up to `max_keyframes=40` frames, chosen to
maximise the information `logdet(H)` about the parameters. A new frame replaces
the keyframe whose removal loses the least information (or is skipped if it is
itself the least informative). All keyframes are re-linearised at every step,
so unobservable directions (see [`observability`](@ref)) stay exactly
unobservable instead of picking up spurious information, which happens with
sliding-window marginalisation when the null space depends on the estimate.

Other solver keywords: `steps=1`, `huber_δ=2.0`, `outlier_k=4.0`,
`outlier_floor_px=8.0`, `λ=1e-3`.

Feed frames with `update!(cal, q, qdot, observations)`, where `observations`
is one vector of pixels per camera (`NaN` = not detected).
"""
mutable struct OnlineCalibrator{C <: KinematicChain}
    chain::C
    cameras::Vector{CameraModel}             # nominal models (prior means)
    landmarks::Vector{SVector{3, Float64}}
    layout::ParameterLayout
    intrinsics_first::Bool
    state::CalibrationState
    nominal::CalibrationState                # prior means for the regularised blocks
    X_prior::Union{Nothing, NTuple{2, Float64}}
    target_prior::Union{Nothing, NTuple{2, Float64}}
    σ_td::Float64
    σ_dq::Float64
    σ_θ::SVector{8, Float64}
    huber_δ::Float64
    max_keyframes::Int
    steps::Int
    λ::Float64
    outlier_k::Float64
    outlier_floor_px::Float64
    frames::Vector{RigFrame}                 # keyframes
    frame_info::Vector{Matrix{Float64}}      # cached JᵀWJ per keyframe
    ws::RigWorkspace
    nupdates::Int
    last_cost::Float64
end


function OnlineCalibrator(chain::KinematicChain, cameras, landmarks::AbstractVector;
                          X0=nothing, T_bt0=nothing, td0=0.0, dq0=nothing,
                          estimate_target::Bool=false, estimate_time_offset::Bool=false,
                          estimate_joint_offsets::Bool=false, estimate_intrinsics::Bool=false,
                          estimate_distortion::Bool=false,
                          X_prior=(0.2, 0.5), target_prior=(0.5, 1.0),
                          σ_td=0.05, σ_dq=0.02, σ_focal=30.0, σ_center=20.0, σ_k=0.3, σ_p=0.02,
                          huber_δ=2.0, max_keyframes::Integer=40, steps::Integer=1, λ=1e-3,
                          outlier_k=4.0, outlier_floor_px=8.0)
    cams = cameras isa CameraModel ? [cameras] : collect(CameraModel, cameras)
    ncam = length(cams)
    n = num_dofs(chain)
    X0v = X0 === nothing ? fill(optical_mount(), ncam) :
          X0 isa AbstractMatrix ? [SMatrix{4, 4, Float64}(X0)] : [SMatrix{4, 4, Float64}(x) for x in X0]
    length(X0v) == ncam || throw(DimensionMismatch("need one X0 per camera"))
    T0 = T_bt0 === nothing ? SMatrix{4, 4, Float64}(I) : SMatrix{4, 4, Float64}(T_bt0)
    dqv = dq0 === nothing ? zeros(n) : collect(Float64, dq0)
    jn = [string(j) for j in tree_joints(chain.mechanism)]
    layout = ParameterLayout(ncam, n, jn; target=estimate_target, td=estimate_time_offset,
                             dq=estimate_joint_offsets, intrinsics=estimate_intrinsics,
                             distortion=estimate_distortion)
    s0 = CalibrationState(X0v, T0, Float64(td0), dqv, [c.θ for c in cams])
    σθ = SVector(σ_focal, σ_focal, σ_center, σ_center, σ_k, σ_k, σ_p, σ_p)
    return OnlineCalibrator(chain, cams, [SVector{3, Float64}(p) for p in landmarks], layout,
                            estimate_intrinsics, s0, s0,
                            X_prior === nothing ? nothing : (Float64(X_prior[1]), Float64(X_prior[2])),
                            target_prior === nothing ? nothing : (Float64(target_prior[1]), Float64(target_prior[2])),
                            Float64(σ_td), Float64(σ_dq), σθ, Float64(huber_δ), Int(max_keyframes), Int(steps),
                            Float64(λ), Float64(outlier_k), Float64(outlier_floor_px), RigFrame[], Matrix{Float64}[],
                            RigWorkspace(n, 2ncam * length(landmarks), layout.dim), 0, Inf)
end

Base.show(io::IO, cal::OnlineCalibrator) =
    print(io, "OnlineCalibrator(", cal.layout.ncam, " camera(s), ", cal.layout.dim, " parameters, ",
          length(cal.frames), "/", cal.max_keyframes, " keyframes)")

# ---------------------------------------------------------------------------
# State algebra

# Apply a local perturbation δ (any element type) to a state; returns a NamedTuple.
function _apply(cal::OnlineCalibrator, s::CalibrationState, δ::AbstractVector)
    L = cal.layout
    X = [s.X[c] * exp_se3(view(δ, L.X[c])) for c in 1:L.ncam]
    T = isempty(L.target) ? s.T_bt : s.T_bt * exp_se3(view(δ, L.target))
    td = isempty(L.td) ? s.td : s.td + δ[L.td[1]]
    dq = isempty(L.dq) ? s.dq : s.dq .+ view(δ, L.dq)
    θ = [_intr_update(s.θ[c], δ, L.intr[c], cal.intrinsics_first) for c in 1:L.ncam]
    return (; X, T_bt=T, td, dq, θ)
end

_concrete(g) = CalibrationState([SMatrix{4, 4, Float64}(x) for x in g.X], SMatrix{4, 4, Float64}(g.T_bt),
                                Float64(g.td), collect(Float64, g.dq), [SVector{8, Float64}(t) for t in g.θ])

# Local coordinates of state g relative to s0 (inverse of _apply), in layout order.
function _boxminus(cal::OnlineCalibrator, g, s0::CalibrationState)
    L = cal.layout
    parts = Any[]
    for c in 1:L.ncam
        push!(parts, se3_minus(g.X[c], s0.X[c]))
    end
    isempty(L.target) || push!(parts, se3_minus(g.T_bt, s0.T_bt))
    isempty(L.td) || push!(parts, [g.td - s0.td])
    isempty(L.dq) || push!(parts, g.dq .- s0.dq)
    for c in 1:L.ncam
        n = length(L.intr[c]); n == 0 && continue
        d = g.θ[c] - s0.θ[c]
        push!(parts, n == 8 ? d : cal.intrinsics_first ? d[SVector(1, 2, 3, 4)] : d[SVector(5, 6, 7, 8)])
    end
    return reduce(vcat, [collect(p) for p in parts])
end

"Current calibration (a [`CalibrationState`](@ref))."
calibration_state(cal::OnlineCalibrator) = cal.state
handeye_transform(cal::OnlineCalibrator, c::Integer=1) = cal.state.X[c]
"Estimated base → target transform."
target_pose(cal::OnlineCalibrator) = cal.state.T_bt
"Estimated camera-to-encoder time offset (s)."
time_offset(cal::OnlineCalibrator) = cal.state.td
"Estimated joint zero offsets (rad)."
joint_offsets(cal::OnlineCalibrator) = copy(cal.state.dq)
"Current camera models (with refined intrinsics/distortion)."
camera_models(cal::OnlineCalibrator) = [CameraModel(cal.state.θ[c], cal.cameras[c].width, cal.cameras[c].height)
                                        for c in eachindex(cal.cameras)]

# ---------------------------------------------------------------------------
# Residuals

function _frame_residuals(δ::AbstractVector, cal::OnlineCalibrator, s::CalibrationState, f::RigFrame)
    g = _apply(cal, s, δ)
    q = f.q .+ g.td .* f.qdot .+ (g.td^2 / 2) .* f.qddot .+ g.dq
    T_bh = forward_kinematics(cal.chain, q)
    Pb = [transform_point(g.T_bt, P) for P in cal.landmarks]
    T = promote_type(eltype(T_bh), eltype(g.X[1]), eltype(g.θ[1]), eltype(Pb[1]))
    r = T[]
    for c in 1:cal.layout.ncam
        Tcb = inv_se3(T_bh * g.X[c])
        w = f.weights[c]; o = f.obs[c]
        for i in eachindex(cal.landmarks)
            w[i] > 0 || continue
            e = project_params(g.θ[c], transform_point(Tcb, Pb[i])) - o[i]
            push!(r, e[1], e[2])
        end
    end
    return r
end

# Weak Gaussian priors on the regularised blocks (and optional SE(3) priors), as
# generic residuals. Reference implementation for the tests; the solver uses
# the analytic `_prior_system!`.
function _prior_residuals(δ::AbstractVector, cal::OnlineCalibrator, s::CalibrationState)
    g = _apply(cal, s, δ); L = cal.layout; nom = cal.nominal
    T = eltype(δ)
    r = T[]
    if cal.X_prior !== nothing
        σρ, σφ = cal.X_prior
        for c in 1:L.ncam
            e = se3_minus(g.X[c], nom.X[c])
            append!(r, e[SVector(1, 2, 3)] ./ σρ); append!(r, e[SVector(4, 5, 6)] ./ σφ)
        end
    end
    if !isempty(L.target) && cal.target_prior !== nothing
        σρ, σφ = cal.target_prior
        e = se3_minus(g.T_bt, nom.T_bt)
        append!(r, e[SVector(1, 2, 3)] ./ σρ); append!(r, e[SVector(4, 5, 6)] ./ σφ)
    end
    isempty(L.td) || push!(r, (g.td - nom.td) / cal.σ_td)
    isempty(L.dq) || append!(r, (g.dq .- nom.dq) ./ cal.σ_dq)
    for c in 1:L.ncam
        n = length(L.intr[c]); n == 0 && continue
        idx = n == 8 ? (1:8) : cal.intrinsics_first ? (1:4) : (5:8)
        for j in idx
            push!(r, (g.θ[c][j] - nom.θ[c][j]) / cal.σ_θ[j])
        end
    end
    return r
end

# Projection and its Jacobians w.r.t. the camera-frame point (2×3) and the
# intrinsic vector θ (2×8). Static forward-mode AD: no allocation.
const _ProjJac = Tuple{SVector{2, Float64}, SMatrix{2, 3, Float64, 6}, SMatrix{2, 8, Float64, 16}}
@inline function _project_jacobians(θ::SVector{8, Float64}, p::SVector{3, Float64})::_ProjJac
    J = ForwardDiff.jacobian(y -> project_params(y[SVector(4, 5, 6, 7, 8, 9, 10, 11)], y[SVector(1, 2, 3)]), vcat(p, θ))
    return project_params(θ, p), J[:, SVector(1, 2, 3)], J[:, SVector(4, 5, 6, 7, 8, 9, 10, 11)]
end

@inline _intr_columns(n::Int, intrinsics_first::Bool) = n == 8 ? (1:8) : intrinsics_first ? (1:4) : (5:8)

# Joint angles at exposure, q★ = q + t_d q̇ + ½t_d² q̈ + Δq, and ∂q★/∂t_d, into the workspace.
function _qstar!(ws::RigWorkspace, s::CalibrationState, f::RigFrame)
    @inbounds for k in eachindex(ws.qstar)
        ws.qstar[k] = f.q[k] + s.td * f.qdot[k] + s.td^2 / 2 * f.qddot[k] + s.dq[k]
        ws.dqdt[k] = f.qdot[k] + s.td * f.qddot[k]
    end
    return ws.qstar
end

@inline function _setrows!(J::Matrix{Float64}, m::Int, cols::UnitRange{Int}, B::SMatrix{2})
    @inbounds for (k, col) in enumerate(cols)
        J[m + 1, col] = B[1, k]; J[m + 2, col] = B[2, k]
    end
end

# Jacobian rows (m+1, m+2) of one observation; a function barrier with fully
# concrete arguments so that every static array stays on the stack.
function _observation_rows!(ws::RigWorkspace, L::ParameterLayout, m::Int, c::Int, icols::UnitRange{Int},
                            Jp::SMatrix{2, 3, Float64, 6}, Jθ::SMatrix{2, 8, Float64, 16}, p::SVector{3, Float64},
                            Pt::SVector{3, Float64}, Pb::SVector{3, Float64}, R_cb::SMatrix{3, 3, Float64, 9},
                            R_bt::SMatrix{3, 3, Float64, 9})
    J = ws.J
    @inbounds for col in axes(J, 2)
        J[m + 1, col] = 0.0; J[m + 2, col] = 0.0
    end
    _setrows!(J, m, L.X[c], Jp * _dp_dδ(p))
    isempty(L.target) || _setrows!(J, m, L.target, Jp * R_cb * R_bt * hcat(SMatrix{3, 3}(1.0I), -hat3(Pt)))
    if !isempty(L.td) || !isempty(L.dq)
        JpR = -(Jp * R_cb)
        a1 = 0.0; a2 = 0.0                          # ∂u/∂t_d accumulated over joints
        @inbounds for k in eachindex(ws.dqdt)
            v = SVector(ws.Jq[1, k], ws.Jq[2, k], ws.Jq[3, k])
            ω = SVector(ws.Jq[4, k], ws.Jq[5, k], ws.Jq[6, k])
            gk = JpR * (v + cross(ω, Pb))
            a1 += gk[1] * ws.dqdt[k]; a2 += gk[2] * ws.dqdt[k]
            if !isempty(L.dq)
                J[m + 1, L.dq[k]] = gk[1]; J[m + 2, L.dq[k]] = gk[2]
            end
        end
        if !isempty(L.td)
            J[m + 1, L.td[1]] = a1; J[m + 2, L.td[1]] = a2
        end
    end
    @inbounds for (k, col) in enumerate(L.intr[c])
        j = icols[k]
        J[m + 1, col] = Jθ[1, j]; J[m + 2, col] = Jθ[2, j]
    end
    return nothing
end

"""
Analytic linearisation of one frame: residuals into `ws.r[1:m]`, IRLS weights
into `ws.w`, and (with `jacobian=true`) the residual Jacobian w.r.t. the local
perturbation of every parameter block into `ws.J[1:m, :]`. Returns `m`.

Blocks (p = camera-frame point, Pb = base-frame landmark, R_cb = camera ← base):
* mount X_c (right perturbation):  ∂p/∂δ = [-I  p^]
* target T_bt (right perturbation): ∂p/∂δ = R_cb R_bt [I  -P^]
* joints: ∂p/∂q★ᵢ = -R_cb (vᵢ + ωᵢ × Pb), with (vᵢ, ωᵢ) the base-frame spatial
  Jacobian; chained through ∂q★/∂t_d = q̇ + t_d q̈ and ∂q★/∂Δq = I
* intrinsics: ∂u/∂θ from the projection model
"""
function _frame_linearize!(ws::RigWorkspace, cal::OnlineCalibrator, s::CalibrationState, f::RigFrame;
                           jacobian::Bool=true)
    L = cal.layout
    q★ = _qstar!(ws, s, f)
    T_bh = jacobian ? fk_spatial_jacobian!(ws.Jq, cal.chain, q★) : forward_kinematics(cal.chain, q★)
    R_bt = rotation_part(s.T_bt)
    m = 0
    @inbounds for c in 1:L.ncam
        T_cb = inv_se3(T_bh * s.X[c])
        R_cb = rotation_part(T_cb)
        θ = s.θ[c]
        icols = _intr_columns(length(L.intr[c]), cal.intrinsics_first)
        wts = f.weights[c]; obs = f.obs[c]
        for i in eachindex(cal.landmarks)
            wts[i] > 0 || continue
            Pt = cal.landmarks[i]
            Pb = transform_point(s.T_bt, Pt)
            p = transform_point(T_cb, Pb)
            if jacobian
                u, Jp, Jθ = _project_jacobians(θ, p)
                _observation_rows!(ws, L, m, c, icols, Jp, Jθ, p, Pt, Pb, R_cb, R_bt)
            else
                u = project_params(θ, p)
            end
            e = u - obs[i]
            ws.r[m + 1] = e[1]; ws.r[m + 2] = e[2]
            wi = huber_weight(norm(e), cal.huber_δ)
            ws.w[m + 1] = wi; ws.w[m + 2] = wi
            m += 2
        end
    end
    return m
end

function _frame_cost(cal::OnlineCalibrator, s::CalibrationState, f::RigFrame)
    m = _frame_linearize!(cal.ws, cal, s, f; jacobian=false)
    c = 0.0
    @inbounds for k in 1:2:m
        c += huber(cal.ws.r[k]^2 + cal.ws.r[k + 1]^2, cal.huber_δ)
    end
    return c
end

# Add one frame's JᵀWJ (into Hf, overwritten) and JᵀWr (added to g); returns its cost.
function _frame_system!(Hf::AbstractMatrix, g::AbstractVector, cal::OnlineCalibrator, s::CalibrationState, f::RigFrame)
    ws = cal.ws
    m = _frame_linearize!(ws, cal, s, f)
    m == 0 && (fill!(Hf, 0.0); return 0.0)
    J = view(ws.J, 1:m, :); Jw = view(ws.Jw, 1:m, :)
    @inbounds for col in axes(J, 2), k in 1:m
        Jw[k, col] = ws.w[k] * J[k, col]
    end
    mul!(Hf, transpose(Jw), J)
    mul!(g, transpose(Jw), view(ws.r, 1:m), 1.0, 1.0)
    c = 0.0
    @inbounds for k in 1:2:m
        c += huber(ws.r[k]^2 + ws.r[k + 1]^2, cal.huber_δ)
    end
    return c
end

"Information `JᵀWJ`, gradient `JᵀWr` and cost of one frame (fresh arrays)."
function _frame_system(cal::OnlineCalibrator, s::CalibrationState, f::RigFrame)
    D = cal.layout.dim
    Hf = zeros(D, D); g = zeros(D)
    c = _frame_system!(Hf, g, cal, s, f)
    return Hf, g, c
end

# ---- priors: analytic, block by block (td, Δq, θ are linear; SE(3) blocks
# use a static 6×6 Jacobian of log(X_nom⁻¹ X exp(δ))) ----

@inline function _se3_prior_block(X::SMatrix{4, 4, Float64, 16}, Xnom::SMatrix{4, 4, Float64, 16}, σρ, σφ)
    sc = SVector(1 / σρ, 1 / σρ, 1 / σρ, 1 / σφ, 1 / σφ, 1 / σφ)
    r = sc .* se3_minus(X, Xnom)
    J = ForwardDiff.jacobian(δ -> sc .* se3_minus(X * exp_se3(δ), Xnom), zeros(SVector{6, Float64}))
    return r, J
end

@inline function _addblock!(H, g, cols::UnitRange{Int}, r::SVector{6}, J::SMatrix{6, 6})
    JtJ = J' * J; Jtr = J' * r
    @inbounds for (a, ca) in enumerate(cols)
        g[ca] += Jtr[a]
        for (b, cb) in enumerate(cols)
            H[ca, cb] += JtJ[a, b]
        end
    end
end

# Add the prior terms to H and g (either may be `nothing`); returns their cost.
function _prior_system!(H, g, cal::OnlineCalibrator, s::CalibrationState)
    L = cal.layout; nom = cal.nominal
    cost = 0.0
    if cal.X_prior !== nothing
        for c in 1:L.ncam
            r, J = _se3_prior_block(s.X[c], nom.X[c], cal.X_prior...)
            cost += dot(r, r) / 2
            H === nothing || _addblock!(H, g, L.X[c], r, J)
        end
    end
    if !isempty(L.target) && cal.target_prior !== nothing
        r, J = _se3_prior_block(s.T_bt, nom.T_bt, cal.target_prior...)
        cost += dot(r, r) / 2
        H === nothing || _addblock!(H, g, L.target, r, J)
    end
    isempty(L.td) || (cost += _scalar_prior!(H, g, L.td[1], s.td, nom.td, cal.σ_td))
    for (k, col) in enumerate(L.dq)
        cost += _scalar_prior!(H, g, col, s.dq[k], nom.dq[k], cal.σ_dq)
    end
    for c in 1:L.ncam
        icols = _intr_columns(length(L.intr[c]), cal.intrinsics_first)
        for (k, col) in enumerate(L.intr[c])
            j = icols[k]
            cost += _scalar_prior!(H, g, col, s.θ[c][j], nom.θ[c][j], cal.σ_θ[j])
        end
    end
    return cost
end

# Gaussian prior (x - x0)/σ on one scalar parameter; returns its cost.
@inline function _scalar_prior!(H, g, col::Int, x, x0, σ)
    rr = (x - x0) / σ
    if H !== nothing && isfinite(σ)
        H[col, col] += 1 / σ^2; g[col] += rr / σ
    end
    return rr^2 / 2
end

_prior_cost(cal::OnlineCalibrator, s::CalibrationState) = _prior_system!(nothing, nothing, cal, s)

# Total cost at state s (no linearisation).
function _total_cost(cal::OnlineCalibrator, s::CalibrationState)
    c = 0.0
    for f in cal.frames
        c += _frame_cost(cal, s, f)
    end
    return c + _prior_cost(cal, s)
end

# Normal equations of the pixel terms (frames) and the priors. With
# `cache=true` the per-frame information is stored for keyframe selection.
function _normal_equations(cal::OnlineCalibrator, s::CalibrationState; frames=cal.frames,
                           priors::Bool=true, cache::Bool=false)
    D = cal.layout.dim
    H = zeros(D, D); g = zeros(D); cost = 0.0
    Hf = cache ? nothing : zeros(D, D)
    for (k, f) in enumerate(frames)
        Hk = cache ? cal.frame_info[k] : Hf
        cost += _frame_system!(Hk, g, cal, s, f)
        H .+= Hk
    end
    priors && (cost += _prior_system!(H, g, cal, s))
    return H, g, cost
end

function _lm_step!(cal::OnlineCalibrator)
    H, g, cost0 = _normal_equations(cal, cal.state; cache=true)
    for _ in 1:8
        Δ = -(Symmetric(H + cal.λ * Diagonal(diag(H) .+ 1e-9))) \ g
        sn = _concrete(_apply(cal, cal.state, Δ))
        cost = _total_cost(cal, sn)
        if isfinite(cost) && cost <= cost0
            cal.state = sn
            cal.λ = max(cal.λ / 3, 1e-7)
            cal.last_cost = cost
            return cal
        end
        cal.λ = min(cal.λ * 10, 1e7)
    end
    cal.last_cost = cost0
    return cal
end

_prior_information(cal::OnlineCalibrator) = _normal_equations(cal, cal.state; frames=())[1]

# Keyframe bookkeeping: add `f` (with information Hf) and, above capacity,
# drop whichever frame (possibly `f`) loses the least information.
function _add_keyframe!(cal::OnlineCalibrator, f::RigFrame, Hf::Matrix{Float64})
    push!(cal.frames, f); push!(cal.frame_info, Hf)
    length(cal.frames) <= cal.max_keyframes && return true
    ws = cal.ws
    Htot = ws.Htot
    copyto!(Htot, _prior_information(cal))
    for Hj in cal.frame_info
        Htot .+= Hj
    end
    for d in axes(Htot, 1)
        Htot[d, d] += 1e-9
    end
    copyto!(ws.Htmp, Htot)
    ld = logdet(cholesky!(Symmetric(ws.Htmp)))
    # information lost by dropping each frame (Inf if the rest would be singular)
    best = 0; best_loss = Inf
    for (k, Hj) in enumerate(cal.frame_info)
        @. ws.Htmp = Htot - Hj
        F = cholesky!(Symmetric(ws.Htmp); check=false)
        loss = issuccess(F) ? ld - logdet(F) : Inf
        loss < best_loss && (best = k; best_loss = loss)
    end
    best == 0 && (best = length(cal.frames))
    deleteat!(cal.frames, best); deleteat!(cal.frame_info, best)
    return best != length(cal.frame_info) + 1
end

# ---------------------------------------------------------------------------
# Frames

"""
    predict_observations(cal, q, qdot=zero(q); qddot=zero(q), state=cal.state) -> (pixels, visible)

Pixels each camera would see for encoder reading `q` (one vector per camera).
"""
function predict_observations(cal::OnlineCalibrator, q::AbstractVector, qdot::AbstractVector=zero(q);
                              qddot::AbstractVector=zero(q), state::CalibrationState=cal.state)
    s = state
    T_bh = forward_kinematics(cal.chain, q .+ s.td .* qdot .+ (s.td^2 / 2) .* qddot .+ s.dq)
    us = Vector{Vector{SVector{2, Float64}}}(); vis = Vector{BitVector}()
    for c in 1:cal.layout.ncam
        Tcb = inv_se3(T_bh * s.X[c])
        cm = CameraModel(s.θ[c], cal.cameras[c].width, cal.cameras[c].height)
        pc = [transform_point(Tcb, transform_point(s.T_bt, P)) for P in cal.landmarks]
        push!(us, [project(cm, p) for p in pc])
        push!(vis, BitVector([is_visible(cm, p) for p in pc]))
    end
    return us, vis
end

_as_camera_list(cal, obs) = (length(obs) == length(cal.landmarks) && eltype(obs) <: AbstractVector{<:Real}) &&
                            cal.layout.ncam == 1 ? [obs] : obs

"""
    update!(cal::OnlineCalibrator, q, qdot, observations; steps=cal.steps) -> cal

Add one frame: encoder angles `q` and velocities `qdot` (and optionally
accelerations `qddot`, which make the time-offset model second order) at the
image timestamp, and per-camera pixel observations (for one camera a plain vector of
pixels is accepted). Undetected landmarks are `NaN`.
"""
function update!(cal::OnlineCalibrator, q::AbstractVector{<:Real}, qdot::AbstractVector{<:Real}, observations;
                 qddot::Union{Nothing, AbstractVector{<:Real}}=nothing, steps::Integer=cal.steps)
    qdd = qddot === nothing ? zeros(length(q)) : collect(Float64, qddot)
    (all(isfinite, q) && all(isfinite, qdot) && all(isfinite, qdd)) || return cal
    obs = _as_camera_list(cal, observations)
    length(obs) == cal.layout.ncam || throw(DimensionMismatch("expected observations for $(cal.layout.ncam) camera(s)"))
    pred, _ = predict_observations(cal, q, qdot; qddot=qdd)
    O = Vector{Vector{SVector{2, Float64}}}(); W = Vector{Vector{Float64}}()
    nsupport = 0
    for c in 1:cal.layout.ncam
        length(obs[c]) == length(cal.landmarks) ||
            throw(DimensionMismatch("camera $c: expected $(length(cal.landmarks)) observations"))
        U = [SVector{2, Float64}(u[1], u[2]) for u in obs[c]]
        valid = BitVector([all(isfinite, u) for u in U])
        r = [valid[i] ? norm(pred[c][i] - U[i]) : Inf for i in eachindex(U)]
        w = Float64.(residual_inliers(r, valid; k=cal.outlier_k, floor=cal.outlier_floor_px))
        nsupport += count(>(0), w)
        push!(O, [all(isfinite, u) ? u : SVector(0.0, 0.0) for u in U]); push!(W, w)
    end
    nsupport >= 3 || return cal
    f = RigFrame(collect(Float64, q), collect(Float64, qdot), qdd, O, W)
    _add_keyframe!(cal, f, _frame_system(cal, cal.state, f)[1])
    for _ in 1:steps
        _lm_step!(cal)
    end
    cal.nupdates += 1
    return cal
end

"""
    calibration_covariance(cal::OnlineCalibrator; σ_px=1.0) -> Matrix

First-order covariance of all estimated parameters (layout order, see
`cal.layout.labels`). Pixel information is scaled by `1/σ_px²`; priors are not.
"""
function calibration_covariance(cal::OnlineCalibrator; σ_px=1.0)
    Hd, _, _ = _normal_equations(cal, cal.state; priors=false)
    return inv(Symmetric(Hd ./ σ_px^2 + _prior_information(cal)))
end

# ---------------------------------------------------------------------------
# Observability

"""
    ObservabilityReport

Returned by [`observability`](@ref). Fields:

* `labels` — parameter names;
* `σ` — posterior standard deviation of each parameter;
* `σ_prior` — prior standard deviation (`Inf` if unregularised);
* `data_share` — `1 - σ²/σ_prior²`: the fraction of the parameter's
  certainty that comes from the images (≈ 0 means "only the prior knows it");
* `eigenvalues`, `eigenvectors` — of the Jacobi-scaled data information
  matrix, smallest first: small eigenvalues are poorly excited directions;
* `weak` — labels with `data_share < threshold`.
"""
struct ObservabilityReport
    labels::Vector{String}
    σ::Vector{Float64}
    σ_prior::Vector{Float64}
    data_share::Vector{Float64}
    eigenvalues::Vector{Float64}
    eigenvectors::Matrix{Float64}
    weak::Vector{String}
end

function Base.show(io::IO, ::MIME"text/plain", r::ObservabilityReport)
    println(io, "ObservabilityReport (", length(r.labels), " parameters, ", length(r.weak), " weak)")
    for i in eachindex(r.labels)
        flag = r.labels[i] in r.weak ? "  ← weak" : ""
        @printf(io, "  %-22s σ = %-11.4g data share = %5.1f%%%s\n", r.labels[i], r.σ[i], 100r.data_share[i], flag)
    end
    v = r.eigenvectors[:, 1]
    top = sortperm(abs.(v); rev=true)[1:min(3, length(v))]
    print(io, "  weakest direction (scaled eigenvalue ", @sprintf("%.3g", r.eigenvalues[1]), "): ",
          join(["$(round(v[k], digits=2))·$(r.labels[k])" for k in top], " + "))
end

function _prior_sigmas(cal::OnlineCalibrator)
    L = cal.layout
    σ = fill(Inf, L.dim)
    if cal.X_prior !== nothing
        for c in 1:L.ncam
            σ[L.X[c][1:3]] .= cal.X_prior[1]; σ[L.X[c][4:6]] .= cal.X_prior[2]
        end
    end
    if !isempty(L.target) && cal.target_prior !== nothing
        σ[L.target[1:3]] .= cal.target_prior[1]; σ[L.target[4:6]] .= cal.target_prior[2]
    end
    isempty(L.td) || (σ[L.td] .= cal.σ_td)
    isempty(L.dq) || (σ[L.dq] .= cal.σ_dq)
    for c in 1:L.ncam
        n = length(L.intr[c]); n == 0 && continue
        idx = n == 8 ? (1:8) : cal.intrinsics_first ? (1:4) : (5:8)
        σ[L.intr[c]] .= cal.σ_θ[idx]
    end
    return σ
end

"""
    observability(cal; σ_px=1.0, threshold=0.5) -> ObservabilityReport

How well the current keyframes determine each
parameter; see [`ObservabilityReport`](@ref).
"""
function observability(cal::OnlineCalibrator; σ_px=1.0, threshold=0.5)
    Hd, _, _ = _normal_equations(cal, cal.state; priors=false)
    Hd ./= σ_px^2
    Ht = Symmetric(Hd + _prior_information(cal))
    Σ = inv(Ht)
    σ = sqrt.(max.(diag(Σ), 0.0))
    σp = _prior_sigmas(cal)
    share = [isfinite(σp[i]) ? clamp(1 - σ[i]^2 / σp[i]^2, 0.0, 1.0) : 1.0 for i in eachindex(σ)]
    s = 1 ./ sqrt.(max.(diag(Ht), 1e-300))
    E = eigen(Symmetric(s .* Hd .* s'))
    weak = cal.layout.labels[share .< threshold]
    return ObservabilityReport(copy(cal.layout.labels), σ, σp, share, E.values, E.vectors, weak)
end

# ---------------------------------------------------------------------------
# Active calibration

"""
    view_information(cal, q; qdot=zero(q), σ_px=1.0) -> Matrix

Fisher information about all parameters that one frame taken at encoder
reading `q` (moving at `qdot`) would add, using the current estimate to predict
which landmarks are visible.
"""
function view_information(cal::OnlineCalibrator, q::AbstractVector; qdot::AbstractVector=zero(q), σ_px=1.0)
    pred, vis = predict_observations(cal, q, qdot)
    f = RigFrame(collect(Float64, q), collect(Float64, qdot), zeros(length(q)), pred, [Float64.(v) for v in vis])
    m = _frame_linearize!(cal.ws, cal, cal.state, f)
    J = view(cal.ws.J, 1:m, :)
    return (J' * J) ./ σ_px^2
end

"""
    candidate_views(limits, n; margin=0.05, rng) -> Vector{Vector{Float64}}

`n` joint configurations drawn uniformly inside the position limits (shrunk by
`margin`), for [`next_best_view`](@ref).
"""
function candidate_views(l::JointLimits, n::Integer; margin=0.05, rng::AbstractRNG=Random.default_rng())
    lo = l.lower .+ margin; hi = l.upper .- margin
    return [lo .+ rand(rng, length(lo)) .* (hi .- lo) for _ in 1:n]
end

"""
    next_best_view(cal, candidates; criterion=:d_optimal, q_current=nothing,
                   travel_weight=0.0, move_time=0.5, σ_px=1.0) -> (q_best, scores)

Pick the candidate joint configuration whose frame would add the most
information to the current estimate:

* `:d_optimal` — maximise `logdet(H + H_view)` (shrinks the joint uncertainty volume);
* `:e_optimal` — maximise the smallest eigenvalue of the Jacobi-scaled
  `H + H_view` (fixes the weakest direction, e.g. a poorly excited offset).

With `q_current`, frames are scored as if taken while moving there over
`move_time` seconds (so time-offset information is credited), and
`travel_weight · ‖q - q_current‖` is subtracted from the score.
"""
function next_best_view(cal::OnlineCalibrator, candidates::AbstractVector; criterion::Symbol=:d_optimal,
                        q_current=nothing, travel_weight=0.0, move_time=0.5, σ_px=1.0)
    criterion in (:d_optimal, :e_optimal) || throw(ArgumentError("criterion must be :d_optimal or :e_optimal"))
    isempty(candidates) && throw(ArgumentError("no candidates"))
    Hd, _, _ = _normal_equations(cal, cal.state; priors=false)
    H = Symmetric(Hd ./ σ_px^2 + _prior_information(cal) + 1e-9I)
    s = 1 ./ sqrt.(diag(H))
    scores = map(candidates) do q
        qd = q_current === nothing ? zero(q) : (q .- q_current) ./ move_time
        Hn = Symmetric(Matrix(H) + view_information(cal, q; qdot=qd, σ_px))
        sc = criterion === :d_optimal ? logdet(Hn) - logdet(H) : eigmin(Symmetric(s .* Hn .* s'))
        q_current === nothing ? sc : sc - travel_weight * norm(q .- q_current)
    end
    return collect(Float64, candidates[argmax(scores)]), scores
end
