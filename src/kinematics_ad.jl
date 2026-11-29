# Non-mutating, differentiable forward kinematics on top of RigidBodyDynamics.jl.
#
# RigidBodyDynamics computes kinematics by mutating a `MechanismState`. Zygote
# cannot trace through that, so `forward_kinematics` is a pure function from the
# caller's point of view (the mutation happens on a private, locked cache) and
# gets its reverse-mode rule from `ChainRulesCore.rrule` below.

"""
    KinematicChain(mechanism, base, tip; tip_frame=default_frame(tip), jacobian=:analytic)

A differentiable kinematic chain from body `base` to body `tip` of a
RigidBodyDynamics `Mechanism`. Bodies can be given by name, and a name that is
not a body may be any frame fixed to a body (e.g. a merged URDF link). `tip_frame`
may be any frame fixed to `tip` (e.g. one added with `add_frame!`).

`jacobian` picks how the reverse-mode rule gets ∂T/∂q:

* `:analytic`    — RigidBodyDynamics' geometric Jacobian, `∂T/∂qᵢ = ξ̂ᵢ T`.
  Exact and cheapest. Requires every joint to be `Revolute`, `Prismatic` or
  `Fixed` (so that q̇ = v); otherwise the chain falls back to `:forwarddiff`.
* `:forwarddiff` — forward-mode AD through RigidBodyDynamics. Works for any
  joint type; for the < 15 joints of a neck or an arm it is sub-millisecond.
"""
struct KinematicChain{M, F, S <: MechanismState{Float64}}
    mechanism::Mechanism{M}
    base::RigidBody{M}
    tip::RigidBody{M}
    base_frame::CartesianFrame3D
    tip_frame::CartesianFrame3D
    path::F
    cache::StateCache
    jacobian::Symbol
    lock::ReentrantLock
    jac::GeometricJacobian{Matrix{Float64}}   # buffer: tip-relative-to-base twist Jacobian, in the base frame
    state64::S                                # concretely typed Float64 state (fast path)
end

function KinematicChain(mechanism::Mechanism, base, tip;
                        tip_frame=nothing, jacobian::Symbol=:analytic)
    jacobian in (:analytic, :forwarddiff) ||
        throw(ArgumentError("jacobian must be :analytic or :forwarddiff, got :$jacobian"))
    b, _ = base isa RigidBody ? (base, default_frame(base)) : _find_body_or_frame(mechanism, String(base))
    t, tnamed = tip isa RigidBody ? (tip, default_frame(tip)) : _find_body_or_frame(mechanism, String(tip))
    tf = tip_frame === nothing ? tnamed : tip_frame
    body_fixed_frame_to_body(mechanism, tf) == t ||
        throw(ArgumentError("tip_frame must be attached to body $(t)"))
    if jacobian === :analytic && !all(_qdot_is_v, tree_joints(mechanism))
        @warn "Mechanism has joints with q̇ ≠ v; using ForwardDiff for the FK pullback"
        jacobian = :forwarddiff
    end
    p = RigidBodyDynamics.path(mechanism, b, t)
    nv = num_velocities(mechanism)
    jac = GeometricJacobian(default_frame(t), default_frame(b), default_frame(b), zeros(3, nv), zeros(3, nv))
    return KinematicChain(mechanism, b, t, default_frame(b), tf, p,
                          StateCache(mechanism), jacobian, ReentrantLock(), jac, MechanismState{Float64}(mechanism))
end

_qdot_is_v(j::Joint) = joint_type(j) isa Union{Revolute, Prismatic, Fixed}

# A body by name, or else the body carrying a frame of that name (e.g. a URDF
# link merged into its parent by `remove_fixed_tree_joints`). Returns (body, frame).
function _find_body_or_frame(mechanism::Mechanism, name::String)
    for b in bodies(mechanism)
        string(b) == name && return b, default_frame(b)
    end
    for b in bodies(mechanism), tf in RigidBodyDynamics.frame_definitions(b)
        string(tf.from) == name && return b, tf.from
    end
    throw(ArgumentError("no body or frame named \"$name\" in the mechanism"))
end

"""
    KinematicChain(urdf_path, base_name, tip_name; kwargs...)

Load a URDF and build the chain between two links. Fixed joints are kept, so
every link (including camera links on fixed mounts) can be named.
"""
KinematicChain(urdf::AbstractString, base, tip; floating::Bool=false, kwargs...) =
    KinematicChain(parse_urdf(urdf; floating, remove_fixed_tree_joints=false), base, tip; kwargs...)

"Number of configuration coordinates (joint angles) of the chain."
num_dofs(chain::KinematicChain) = num_positions(chain.mechanism)

Base.show(io::IO, c::KinematicChain) =
    print(io, "KinematicChain(", c.base, " → ", c.tip, ", ", num_dofs(c), " dofs, :", c.jacobian, ")")

"""
    forward_kinematics(chain, q) -> SMatrix{4,4}

Homogeneous transform `T_base^tip(q)` mapping tip-frame coordinates to base-frame
coordinates. Pure from the caller's perspective, safe to call from several
tasks, and differentiable with Zygote (custom `rrule`) and ForwardDiff.
"""
function forward_kinematics(chain::KinematicChain{M}, q::AbstractVector) where {M}
    length(q) == num_dofs(chain) ||
        throw(DimensionMismatch("q has length $(length(q)), chain has $(num_dofs(chain)) dofs"))
    # explicit lock/unlock: a `lock(f, l)` do-block allocates a closure per call
    lock(chain.lock)
    try
        state = eltype(q) === Float64 ? chain.state64 : chain.cache[eltype(q)]
        set_configuration!(state, q)
        # StateCache returns an abstractly typed state: assert the result type so
        # callers stay type-stable (and allocation-free downstream)
        T = promote_type(eltype(q), M)
        return relative_transform(state, chain.tip_frame, chain.base_frame).mat::SMatrix{4, 4, T, 16}
    finally
        unlock(chain.lock)
    end
end

"""
    fk_spatial_jacobian!(J, chain, q) -> T

Write the spatial Jacobian of the tip relative to the base, expressed in the
base frame, into the 6×n matrix `J` (rows `[v; ω]`), so that
`∂T/∂qᵢ = ξ̂ᵢ T` with `ξᵢ = J[:, i]`, and return `T = forward_kinematics(chain, q)`.
Allocation-free; requires q̇ = v joints (revolute, prismatic, fixed).
"""
function fk_spatial_jacobian!(J::AbstractMatrix{Float64}, chain::KinematicChain, q::AbstractVector{<:Real})
    size(J) == (6, num_velocities(chain.mechanism)) || throw(DimensionMismatch("J must be 6×$(num_velocities(chain.mechanism))"))
    lock(chain.lock)
    try
        state = chain.state64
        set_configuration!(state, q)
        geometric_jacobian!(chain.jac, state, chain.path)
        @inbounds for i in axes(J, 2), k in 1:3
            J[k, i] = chain.jac.linear[k, i]
            J[k + 3, i] = chain.jac.angular[k, i]
        end
        return relative_transform(state, chain.tip_frame, chain.base_frame).mat::SMatrix{4, 4, Float64, 16}
    finally
        unlock(chain.lock)
    end
end

"""
    fk_jacobian(chain, q) -> Matrix (16 × n)

Jacobian of `vec(forward_kinematics(chain, q))` with respect to `q`, computed
with the method chosen when the chain was built.
"""
fk_jacobian(chain::KinematicChain, q::AbstractVector) =
    chain.jacobian === :analytic ? fk_jacobian_analytic(chain, q) : fk_jacobian_forwarddiff(chain, q)

fk_jacobian_forwarddiff(chain::KinematicChain, q::AbstractVector) =
    ForwardDiff.jacobian(q_ -> vec(forward_kinematics(chain, q_)), collect(float.(q)))

"""
    fk_jacobian_analytic(chain, q) -> Matrix (16 × n)

`∂T/∂qᵢ = ξ̂ᵢ T`, with `ξᵢ` the base-frame spatial Jacobian column from
[`fk_spatial_jacobian!`](@ref).
"""
function fk_jacobian_analytic(chain::KinematicChain, q::AbstractVector)
    n = num_velocities(chain.mechanism)
    Js = Matrix{Float64}(undef, 6, n)
    T = fk_spatial_jacobian!(Js, chain, float.(q))
    out = Matrix{Float64}(undef, 16, n)
    for i in 1:n
        out[:, i] = vec(hat_se3(SVector{6}(view(Js, :, i))) * T)
    end
    return out
end

function ChainRulesCore.rrule(::typeof(forward_kinematics), chain::KinematicChain, q::AbstractVector)
    T = forward_kinematics(chain, q)
    J = fk_jacobian(chain, q)
    project_q = ProjectTo(q)
    function forward_kinematics_pullback(ΔT)
        Δ = unthunk(ΔT)
        Δ isa AbstractZero && return NoTangent(), NoTangent(), ZeroTangent()
        Δq = J' * vec(collect(Δ))
        return NoTangent(), NoTangent(), project_q(Δq)
    end
    return T, forward_kinematics_pullback
end

# ---------------------------------------------------------------------------
# Joint limits

"""
    JointLimits(lower, upper, vmax)
    JointLimits(chain)

Position (rad or m) and velocity limits for every configuration coordinate.
The chain constructor reads RigidBodyDynamics' `position_bounds` /
`velocity_bounds` (set from URDF `<limit>` tags or by hand).
"""
struct JointLimits
    lower::Vector{Float64}
    upper::Vector{Float64}
    vmax::Vector{Float64}
    function JointLimits(lower, upper, vmax)
        length(lower) == length(upper) == length(vmax) || throw(DimensionMismatch("limit vectors differ in length"))
        all(lower .<= upper) || throw(ArgumentError("lower limits must not exceed upper limits"))
        all(vmax .> 0) || throw(ArgumentError("velocity limits must be positive"))
        new(collect(Float64, lower), collect(Float64, upper), collect(Float64, vmax))
    end
end

function JointLimits(chain::KinematicChain)
    lo, hi, vm = Float64[], Float64[], Float64[]
    for j in tree_joints(chain.mechanism)
        num_positions(j) == num_velocities(j) ||
            throw(ArgumentError("JointLimits(chain) needs q̇ = v joints; build JointLimits by hand"))
        for (pb, vb) in zip(position_bounds(j), velocity_bounds(j))
            push!(lo, RigidBodyDynamics.lower(pb)); push!(hi, RigidBodyDynamics.upper(pb))
            push!(vm, max(abs(RigidBodyDynamics.lower(vb)), abs(RigidBodyDynamics.upper(vb))))
        end
    end
    return JointLimits(lo, hi, vm)
end

Base.length(l::JointLimits) = length(l.lower)

"Whether `q` lies inside the position limits (with tolerance `atol`)."
within_limits(l::JointLimits, q; atol=0.0) = all(l.lower .- atol .<= q .<= l.upper .+ atol)

# ---------------------------------------------------------------------------
# Ready-made mechanisms

_link_inertia(frame) = SpatialInertia(frame; moment_about_com=SMatrix{3, 3}(0.002I), com=zero(SVector{3}), mass=0.3)

"""
    pan_tilt_head(; neck_offset, tilt_offset, pan_limits, tilt_limits, vmax) -> KinematicChain

A humanoid pan–tilt head: `world → pan (revolute z) → tilt (revolute y) → head`.
Head frame convention: x forward, y left, z up. Useful for examples and tests;
real robots should use [`KinematicChain`](@ref) on their URDF.
"""
function pan_tilt_head(; neck_offset=SVector(0.0, 0.0, 0.45), tilt_offset=SVector(0.02, 0.0, 0.06),
                       pan_limits=(-2.0, 2.0), tilt_limits=(-0.8, 0.8), vmax=3.0, jacobian=:analytic)
    world = RigidBody{Float64}("world")
    mech = Mechanism(world; gravity=SVector(0.0, 0.0, -9.81))
    Bounds = RigidBodyDynamics.Bounds{Float64}
    pan = Joint("pan", Revolute(SVector(0.0, 0.0, 1.0));
                position_bounds=[Bounds(pan_limits...)], velocity_bounds=[Bounds(-vmax, vmax)])
    neck = RigidBody("neck", _link_inertia(frame_after(pan)))
    attach!(mech, world, neck, pan; joint_pose=Transform3D(frame_before(pan), default_frame(world), neck_offset))
    tilt = Joint("tilt", Revolute(SVector(0.0, 1.0, 0.0));
                 position_bounds=[Bounds(tilt_limits...)], velocity_bounds=[Bounds(-vmax, vmax)])
    head = RigidBody("head", _link_inertia(frame_after(tilt)))
    attach!(mech, neck, head, tilt; joint_pose=Transform3D(frame_before(tilt), default_frame(neck), tilt_offset))
    return KinematicChain(mech, world, head; jacobian)
end

"""
    serial_chain(axes, offsets; vmax=3.0) -> KinematicChain

A serial chain of revolute joints, `axes[i]` about which joint i turns and
`offsets[i]` the translation from the parent link to joint i. Handy for
humanoid neck/torso chains of arbitrary length.
"""
function serial_chain(axes::AbstractVector, offsets::AbstractVector; limits=(-π, π), vmax=3.0, jacobian=:analytic)
    length(axes) == length(offsets) || throw(DimensionMismatch("axes and offsets differ in length"))
    world = RigidBody{Float64}("world")
    mech = Mechanism(world; gravity=SVector(0.0, 0.0, -9.81))
    Bounds = RigidBodyDynamics.Bounds{Float64}
    parent = world
    for (i, (ax, off)) in enumerate(zip(axes, offsets))
        j = Joint("joint$i", Revolute(normalize(SVector{3, Float64}(ax)));
                  position_bounds=[Bounds(limits...)], velocity_bounds=[Bounds(-vmax, vmax)])
        body = RigidBody("link$i", _link_inertia(frame_after(j)))
        attach!(mech, parent, body, j; joint_pose=Transform3D(frame_before(j), default_frame(parent), SVector{3, Float64}(off)))
        parent = body
    end
    return KinematicChain(mech, world, parent; jacobian)
end
